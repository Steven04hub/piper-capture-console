"""Windows transport/runtime for the piper_ws XYZ v2 gamepad policy."""
import json
import logging
from collections import deque
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from piper_ws_original.servo_bridge.candidate_cadence import CandidateCadence
from piper_ws_original.servo_bridge.core import Feedback, NAMES, load_config
from piper_ws_original.servo_bridge.execution import VelocityTarget
from piper_ws_original.servo_bridge.hold_to_home import HoldToHomePolicy, load_home_reference
from piper_ws_original.servo_bridge.sdk_worker import Worker

from .arm_model import arm_geometry
from .jog import check_flange, start_reason
from .teleop import Pad


SOURCE = Path(__file__).resolve().parents[1] / "piper_ws_original"
XYZ_CONFIG = load_config(SOURCE / "servo_bridge/config.cartesian.example.json")
XYZ_LINEAR_SPEED_M_S = float(XYZ_CONFIG["linear_speed_m_s"])
XYZ_FINE_SPEED_M_S = XYZ_LINEAR_SPEED_M_S * float(XYZ_CONFIG.get("fine_speed_scale", .5))


class XYZOutputFault(RuntimeError):
    """Output or verified hold failed after CAN setup began."""


class JointJogCandidate:
    """Native bounded joint-velocity candidate without MoveIt's 4x position-filter lag."""
    def __init__(self, period, limits, max_velocity):
        self.period, self.limits, self.max_velocity = period, limits, max_velocity

    def reset(self, q):
        pass

    def sample(self, q, requested, clearances):
        velocity = np.asarray(requested, dtype=float)
        peak = float(np.max(np.abs(velocity)))
        if peak > self.max_velocity:
            velocity = velocity * (self.max_velocity / peak)
        positions = q + velocity * self.period
        status = 0
        if clearances and min(clearances.values()) <= 0:
            status = 4
        elif (np.any((positions < self.limits[:, 0] + .05) & (velocity < 0))
              or np.any((positions > self.limits[:, 1] - .05) & (velocity > 0))):
            status = 5
        return positions, velocity, status


class AgxWriter:
    def __init__(self, host):
        self.host = host

    def joint(self, millidegrees):
        try:
            self.host.arm.move_j(np.deg2rad(np.asarray(millidegrees) / 1000.).tolist())
        except Exception as exc:
            raise XYZOutputFault(f"SDK 关节写入未确认：{exc}") from exc

    def gripper(self, micrometers, effort):
        try:
            self.host.gripper.move_gripper_m(micrometers / 1e6, force=effort / 1000.)
        except Exception as exc:
            raise XYZOutputFault(f"SDK 夹爪写入未确认：{exc}") from exc


class XYZSession:
    def __init__(self, writer, geometry, hold_orientation=False, clock=perf_counter, *, servo=None):
        self.cfg = load_config(SOURCE / "servo_bridge/config.cartesian.example.json")
        self.cfg["cartesian_orientation_mode"] = "hold" if hold_orientation else "position"
        mapping = json.loads((SOURCE / "gamepad.servo.example.json").read_text(encoding="utf8"))["gamepad"]
        home = load_home_reference(SOURCE / "config.cartesian.home.local.json")
        self.policy = HoldToHomePolicy(self.cfg, mapping, home, clock=clock)
        self.execution = VelocityTarget(self.cfg)
        self.writer = Worker(self.cfg, writer, clock=clock)
        self.period = self.cfg["publish_period_s"]
        self.candidate = JointJogCandidate(self.period, self.writer.guard.limits,
                                           self.cfg["maximum_joint_velocity_rad_s"])
        self.servo = servo
        self.cadence = CandidateCadence(self.period)
        self.geometry = geometry
        self.clock = clock
        self.quiet_at = None
        self.close_sent = False
        self.notice = ""
        self.trace = deque(maxlen=80)

    def hold(self, feedback):
        moved = self.writer.moved
        try:
            self.writer.hold(feedback)
        except Exception as exc:
            raise XYZOutputFault(f"无法确认实测位置保持：{exc}") from exc
        if moved:
            self.trace.append(("hold_sdk_returned", self.clock(), feedback.received, feedback.q.tolist()))
        self.execution.reset()
        self.candidate.reset(feedback.q)
        self.close_sent = False

    def cycle(self, pad, fb, dt, read_again, close_force_n, before_send):
        now = self.clock()
        age = now - pad["timestamp"]
        if not 0 <= age <= self.cfg["command_max_age_s"] or not fb.ready or not fb.healthy:
            raise ValueError("手柄输入过期或机械臂未就绪")
        if not 0 <= now - fb.received <= self.cfg["feedback_max_age_s"]:
            raise ValueError("位置反馈已过期")
        requested = self.policy.home_requested_at
        quiet = (requested is not None and self.quiet_at is not None
                 and self.quiet_at >= requested and now-self.quiet_at <= self.cfg["command_max_age_s"])
        v = self.policy.step(pad, None, dt, measured_q=fb.q, reference_q=self.execution.position,
                             home_may_start=quiet, measured_width=fb.width)
        self.notice = self.policy.diagnostics.get("message", "")
        if self.policy.faulted:
            raise RuntimeError("手柄断开或设备已变化")
        if not self.policy.active or self.policy.pause:
            if self.writer.moved:
                self.hold(read_again())
            else:
                self.candidate.reset(fb.q)
            if self.policy.pause:
                self.policy.reset_motion()
            self.quiet_at = now
            return
        if self.cadence.should_defer(now):
            return
        if self.servo is None:
            positions, v, status = self.candidate.sample(fb.q, v, self.geometry.distances(fb.q, fb.width))
        else:
            positions, v, status = self.servo.sample(fb, v)
        status_at = self.clock()
        self.quiet_at = now if status == 0 and max(abs(v)) <= .001 else None
        if status in (2, 3, 4, 5):
            if self.writer.moved:
                self.hold(read_again())
            else:
                self.execution.reset()
                self.candidate.reset(fb.q)
            self.policy.reset_motion()
            self.notice = "接近关节边界或碰撞/奇异保护，已保持位置，可反向退回"
            return
        if status not in (0, 1, 6):
            raise ValueError(f"Servo 暂停输出，状态码 {status}")
        self.execution.validate_candidate(NAMES, positions, v, fb)
        _, q, velocity = self.execution.step(NAMES, v, feedback=fb, now=status_at,
                                             stamp_age_s=status_at-pad["timestamp"], horizon_s=self.period)
        axes, buttons = pad["axes"], pad["buttons"]
        grip = 1. if buttons["b"] else axes["right_trigger"]-axes["left_trigger"]
        width = self.policy.reset_gripper_target
        closing = width is None and self.policy.gripper_allowed and grip < -.05
        if not closing:
            self.close_sent = False
        send_close = closing and not self.close_sent
        if send_close:
            width = 0.
        elif width is None and self.policy.gripper_allowed and grip > .05:
            fine = self.cfg["fine_speed_scale"] if buttons.get("rb") else 1.
            width = float(np.clip(fb.width+grip*self.cfg["gripper_speed_m_s"]*fine*min(dt, self.period),
                                  *self.cfg["gripper_limits_m"]))
        # Windows owns the CAN channel in one thread. Independently sample the
        # plant again and check the path of the actual quantized SDK goal.
        measured = read_again()
        issue = self.geometry.check_path(measured.q, q, measured.width, width)
        if issue:
            if self.writer.moved:
                self.hold(measured)
            else:
                self.execution.reset()
                self.candidate.reset(measured.q)
            self.policy.reset_motion()
            self.notice = issue + "，可反向退回"
            return
        packet = dict(version=1, monotonic=pad["timestamp"], joint_names=NAMES,
                      positions=q.tolist(), velocities=velocity.tolist(), horizon_s=self.period,
                      deadman=True, servo_status=status, status_monotonic=status_at)
        if width is not None:
            packet["gripper"] = dict(width_m=width, effort=round(1000*(close_force_n if send_close else .5)))
        before_send()
        self.writer.packet(packet, measured)
        if send_close:
            self.close_sent = True
        self.trace.append(("sdk_returned", self.clock(), measured.received,
                           axes["right_y"], measured.q.tolist(), q.tolist()))
        self.cadence.commit(self.clock())


def run_original_xyz(host, hold_orientation=False, *, candidate_factory=None):
    from piper_controls import Interrupted
    _, joints, flange = host.motion_feedback()
    reason = start_reason(joints, True)
    if reason:
        raise ValueError(reason)
    check_flange(joints, flange)
    session = XYZSession(AgxWriter(host), arm_geometry(), hold_orientation, clock=perf_counter)
    automatic = host.arm.get_auto_set_motion_mode_enabled()
    pad = Pad()
    identity, previous = None, {}
    last = None
    next_tick = None
    last_notice = None

    def feedback(closing_hold=False, *, require_joint_mode=True):
        if closing_hold and host.closing.is_set() and not host.stop_requested.is_set():
            status, _, pose = host.sample(moving=True, interruptible=False)
        else:
            status, _, pose = host.motion_feedback()
        if require_joint_mode and int(status.mode_feedback) != 1:
            raise ValueError("控制器已退出 MOVE_J")
        obs = host.observations.get_observation()
        q = np.deg2rad(obs["state"][:6])
        check_flange(q, pose)
        joint_stamp = obs.get("joints_monotonic", obs["feedback_monotonic"])
        return Feedback(q, joint_stamp, obs["state"][-1], True, True, "pyAgxArm")

    class PadOff(Exception):
        pass

    def before_send():
        host.check_interrupt()
        if host.pad_exit.is_set():
            raise PadOff()

    intentional_stop = False
    keep_moving_for_estop = False
    primed = False
    try:
        if candidate_factory is not None:
            host.events.put(("progress", "正在启动 MoveIt Servo"))
            session.servo = candidate_factory(feedback(require_joint_mode=False),
                                              session.cfg["command_max_age_s"], before_send)
        host.arm.set_auto_set_motion_mode_enabled(False)
        while not host.pad_exit.is_set():
            before_send()
            if next_tick is not None:
                remaining = next_tick - perf_counter()
                if remaining > 0:
                    sleep(remaining)
                elif remaining < -session.period:
                    next_tick = perf_counter()
                next_tick += session.period
            stamp = perf_counter()
            state = pad.poll(before_send)
            if not state or (identity is not None and state["id"] != identity):
                raise RuntimeError("手柄已断开或更换")
            buttons = state["buttons"]
            if buttons["start"]:
                raise Interrupted()
            if identity is None:
                identity, previous = state["id"], buttons
                backend = "MoveIt Servo" if session.servo else "Windows 本地 XYZ"
                last_notice = f"{state['name']} · {backend}，松开 LB 并回中"
                host.events.put(("progress", last_notice))
            for key, event in (("x","record"), ("y","success"), ("back","failure")):
                if buttons[key] and not previous[key]:
                    host.events.put(("pad_key", event))
            previous = buttons
            state.update(instance=identity, connected=True, timestamp=stamp)
            before_send()
            if not primed:
                neutral = (not any(buttons.values()) and not any(state["hat"])
                           and all(abs(axis) < .05 for axis in state["axes"].values()))
                if not neutral:
                    last = perf_counter()
                    next_tick = last + session.period
                    continue
                try:
                    host.select_joint_control(speed=70)
                except Interrupted:
                    raise
                except Exception as exc:
                    keep_moving_for_estop = True
                    raise XYZOutputFault(f"MOVE_J 切换未确认：{exc}") from exc
                primed = True
                # Consume a fresh neutral sample after the mode handoff.
                last = perf_counter()
                next_tick = last + session.period
                continue
            fb = feedback()
            now = perf_counter()
            dt = session.period if last is None else now-last
            if dt > session.cfg["command_max_age_s"]:
                if dt > .6:
                    raise RuntimeError("手柄控制周期长时间阻塞，已退出")
                if session.writer.moved:
                    session.hold(fb)
                    host.moving = False
                else:
                    session.execution.reset()
                session.policy.reset_motion()
                last = perf_counter()
                next_tick = last + session.period
                notice = "控制周期短暂波动，已原位保持"
                if notice != last_notice:
                    host.events.put(("progress", notice))
                    last_notice = notice
                continue
            last = now
            session.cycle(state, fb, min(dt, 2*session.period), feedback, host.next_grip_force_n, before_send)
            host.moving = session.writer.moved
            if session.notice and session.notice != last_notice:
                host.events.put(("progress", session.notice))
                last_notice = session.notice
    except PadOff:
        pass
    except XYZOutputFault:
        keep_moving_for_estop = True
        raise
    except Interrupted as exc:
        intentional_stop = host.stop_requested.is_set() or not host.closing.is_set()
        if intentional_stop:
            host.stop_requested.clear()
            exc.stop_handled = True
            host.stop_arm()
            raise
    finally:
        try:
            if session.writer.moved and not intentional_stop:
                try:
                    session.hold(feedback(closing_hold=True))
                except Interrupted:
                    raise
                except Exception as exc:
                    keep_moving_for_estop = True
                    if isinstance(exc, XYZOutputFault):
                        raise
                    raise XYZOutputFault(f"无法确认实测位置保持：{exc}") from exc
                else:
                    keep_moving_for_estop = False
        finally:
            host.moving = keep_moving_for_estop
            try:
                host.arm.set_auto_set_motion_mode_enabled(automatic)
            finally:
                try:
                    pad.close()
                finally:
                    if session.servo:
                        session.servo.close()
                    if not intentional_stop:
                        logging.getLogger("piper.console").info("piper_ws XYZ 会话末段 %s", list(session.trace))
