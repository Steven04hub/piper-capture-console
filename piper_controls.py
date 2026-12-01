"""PiPER GUI 的单一 CAN 连接和指令执行线程。"""
import queue
import logging
import threading
from dataclasses import dataclass
from math import degrees, isfinite, radians
from time import perf_counter as monotonic, sleep, time

from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config
from pyAgxArm.protocols.can_protocol.msgs.piper.default.transmit.arm_mode_ctrl import ArmMsgModeCtrl
from demo_pyagxarm import FeedbackClock, demo_steps, read_snapshot, run_step, teaching_has_stopped
from capture.session import Observations
from piper_transport import LINK_NAME, WINDOWS, connection_options, control_fault


GRIP_FORCE_LEVELS_N = tuple(step / 4 for step in range(1, 21))


@dataclass(frozen=True)
class Reading:
    ctrl: int
    health: int
    health_name: str
    teach: int
    motion: int
    mode: str
    err: int
    enabled: tuple
    joints: tuple
    pose: tuple
    stamp: float

    @property
    def can_enable(self):
        return (self.ctrl == 1 and self.health == self.err == self.motion == 0
                and teaching_has_stopped(self.teach))

    @property
    def unloaded_recovery(self):
        return (self.ctrl in (0, 1) and self.motion == 1 and len(self.enabled) == 6
                and not any(self.enabled) and not self.health and not self.err
                and teaching_has_stopped(self.teach) and (self.ctrl == 0 or self.mode == "MOVE_J"))

    @property
    def can_takeover(self):
        return not self.takeover_blocker

    @property
    def takeover_blocker(self):
        if self.unloaded_recovery:
            return ""
        if self.health or self.err:
            return f"控制器 {self.health_name}，故障码 0x{self.err:04X}"
        if self.ctrl not in (0, 2):
            return "已在 CAN 控制模式" if self.ctrl == 1 else f"当前控制模式 0x{self.ctrl:02X}"
        if not teaching_has_stopped(self.teach):
            return f"示教尚未结束（0x{self.teach:02X}）"
        if self.motion:
            return ("固件报告目标未到位（0x01）" if self.motion == 1
                    else f"未知到位状态 0x{self.motion:02X}")
        return ""

    @property
    def ready(self):
        return self.ctrl == 1 and self.can_enable and all(self.enabled)


def reading_from(snapshot):
    s, q, pose, enabled = snapshot
    return Reading(int(s.ctrl_mode), int(s.arm_status), s.arm_status.name, int(s.teach_status),
                   int(s.motion_status), s.mode_feedback.name, int(s.err_code),
                   enabled, q, pose, monotonic())


def takeover_pose_blocker(r, limits):
    if len(r.joints) != 6 or not all(isfinite(q) for q in r.joints):
        return "缺少有效的六轴关节反馈"
    outside = []
    for i,q in enumerate(r.joints, 1):
        lo,hi = limits[f"joint{i}"]
        if q < lo-radians(.5) or q > hi+radians(.5):
            outside.append(f"J{i}")
    return f"{'、'.join(outside)} 超出 SDK 原位保持范围" if outside else ""


class Interrupted(Exception):
    stop_handled = False


class Controller(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.requests = queue.Queue(1)
        self.events = queue.SimpleQueue()
        self.stop_requested = threading.Event()
        self.closing = threading.Event()
        self.occupied = threading.Lock()
        self.arm = None
        self.joint_limits = None
        self.reading = None
        self.link = "连接中"
        self.moving = False
        self.clock = FeedbackClock()
        self.gripper = None
        self.next_grip_force_n = 1.0
        self.observations = Observations()
        self.collecting = threading.Event()
        self.pad_exit = threading.Event()
        self.tx_fault_at_start = None
        self.stop_trace_start = None
        self.stop_trace_stamp = None

    def submit(self, action, speed=30, step=5, *, replay=None):
        if not self.occupied.acquire(blocking=False):
            return False
        if action in ("pad", "pad_xyz", "pad_xyz_hold"):
            self.pad_exit.clear()
        self.tx_fault_at_start = control_fault()
        self.requests.put_nowait((action, speed, step, replay))
        return True

    def check_interrupt(self):
        if self.stop_requested.is_set() or self.closing.is_set():
            raise Interrupted()
        if self.tx_fault_at_start is not None and control_fault() != self.tx_fault_at_start:
            raise RuntimeError("本次控制指令已过期，已中止操作。")

    def sample(self, *, moving=False, interruptible=True):
        snapshot = read_snapshot(self.arm, moving=moving, clock=self.clock,
                                 check_interrupt=self.check_interrupt if interruptible else None)
        self.reading = reading_from(snapshot)
        if self.stop_trace_start is not None:
            self.trace_stop_pose()
        if self.collecting.is_set():
            self.observations.update(self.arm, self.gripper, self.reading)
        return snapshot[:3]

    def motion_feedback(self):
        return self.sample(moving=True)

    def select_joint_control(self, *, speed=None):
        """Preload a measured hold and finish configuration with an explicit MOVE_J."""
        _, measured, _ = self.motion_feedback()
        self.check_interrupt()
        automatic = self.arm.get_auto_set_motion_mode_enabled()
        try:
            self.arm.set_auto_set_motion_mode_enabled(False)
            self.moving = True
            self.arm.move_j(list(measured))
            # V183 set_speed_percent emits 0x151 with move_mode=0xFF. Keep the
            # explicit joint-mode frame last, before streaming position targets.
            if speed is not None:
                self.arm.set_speed_percent(speed)
            self.arm.set_motion_mode("j")
            sent_at = time()
            confirmed_at = None
            deadline = monotonic() + .3
            while True:
                status, q, _ = self.motion_feedback()
                self.check_interrupt()
                if max(abs(a-b) for a,b in zip(q, measured)) > radians(1):
                    raise RuntimeError("切换 MOVE_J 时关节发生偏移")
                packet = self.arm.get_arm_status()
                if (int(status.mode_feedback) == 1 and packet is not None
                        and packet.timestamp > sent_at and int(packet.msg.mode_feedback) == 1):
                    if confirmed_at is not None and packet.timestamp > confirmed_at:
                        return
                    confirmed_at = packet.timestamp
                else:
                    confirmed_at = None
                if monotonic() >= deadline:
                    raise RuntimeError(f"切换后未收到连续的新 MOVE_J 反馈，最后模式 0x{int(status.mode_feedback):02X}")
                sleep(.01)
        finally:
            self.arm.set_auto_set_motion_mode_enabled(automatic)

    def tick(self):
        self.sample()
        return self.reading

    def wait_state(self, predicate, timeout):
        until = monotonic() + timeout
        while monotonic() < until:
            if predicate(self.tick()):
                return
            sleep(0.04)
        raise RuntimeError("未收到控制器到位确认")

    def takeover_can(self, initial):
        if initial.ready:
            return
        if not initial.can_takeover:
            raise RuntimeError(initial.takeover_blocker)
        origin = initial.joints
        limits = self.arm.get_config()["joint_limits"]
        blocker = takeover_pose_blocker(initial, limits)
        if blocker:
            raise RuntimeError(blocker)

        def hold_target(joints):
            target = []
            for i,q in enumerate(joints, 1):
                lo,hi = limits[f"joint{i}"]
                value = max(lo, min(q, hi))
                if abs(value-q) > radians(.5):
                    raise RuntimeError(f"J{i} 实测角超出位置控制范围，无法原位接管")
                target.append(value)
            return target

        def confirm(ctrl, previous, *, since, enable=False):
            # Require new status, joints and all six driver packets from this phase.
            # Measured support drift or resumed teaching invalidates the handoff.
            deadline = monotonic() + 2
            next_enable = 0.0
            first = None
            while monotonic() < deadline:
                r = self.tick()
                self.check_interrupt()
                if (r.health or r.err or not teaching_has_stopped(r.teach)
                        or r.ctrl not in (previous, ctrl)):
                    raise RuntimeError("接管中止：控制模式、示教或故障状态已改变")
                if len(r.joints) != 6 or any(not isfinite(q) or abs(q-a) > radians(2)
                                             for q,a in zip(r.joints,origin)):
                    raise RuntimeError("接管中止：关节偏离接管前的实测位置")
                fresh = self.clock.oldest_packet_stamp > since
                matched = fresh and r.ctrl == ctrl and (ctrl != 1 or r.mode == "MOVE_J")
                if matched and enable and not all(r.enabled):
                    if monotonic() >= next_enable and r.motion == 0:
                        self.arm.enable()
                        since = time()
                        next_enable = monotonic() + .12
                    matched = False
                if matched and r.motion == 0:
                    if first is not None and self.clock.status_stamp - first >= .045:
                        return r
                    if first is None:
                        first = self.clock.status_stamp
                else:
                    first = None
                sleep(.01)
            phase = "六轴使能" if enable else {0:"待机", 1:"CAN 控制", 2:"示教已结束"}[ctrl]
            raise RuntimeError(f"接管中止：未收到新的{phase}确认")

        hold_target(origin)  # Reject an unrepresentable hold before changing ownership.
        if initial.unloaded_recovery:
            self.recover_unloaded(initial, hold_target)
            return
        r = confirm(initial.ctrl, initial.ctrl, since=time())
        automatic = self.arm.get_auto_set_motion_mode_enabled()
        try:
            self.arm.set_auto_set_motion_mode_enabled(False)
            if r.ctrl == 2:
                self.events.put(("progress", "示教已结束，正在切换到待机"))
                self.check_interrupt()
                # The pinned SDK exposes standby through its typed 0x151 message.
                self.arm._send_msg(ArmMsgModeCtrl(ctrl_mode=0, move_mode=1, move_spd_rate_ctrl=5))
                r = confirm(0, 2, since=time())
            self.check_interrupt()
            self.arm.move_j(hold_target(r.joints))
            self.check_interrupt()
            self.events.put(("progress", "正在确认 CAN 控制和六轴使能"))
            self.moving = True
            self.arm._send_msg(ArmMsgModeCtrl(ctrl_mode=1, move_mode=1, move_spd_rate_ctrl=5))
            confirm(1, 0, since=time())
            confirm(1, 1, since=time(), enable=True)
            self.moving = False
        finally:
            self.arm.set_auto_set_motion_mode_enabled(automatic)

    def recover_unloaded(self, initial, hold_target):
        """Restage a measured hold with torque off; require a new arrival before enable."""
        def observe(ctrl, duration, *, previous=None, arrived=False, powered=False):
            since = time()
            deadline = monotonic() + 2
            first = last = None
            while monotonic() < deadline:
                r = self.tick()
                self.check_interrupt()
                if (r.health or r.err or not teaching_has_stopped(r.teach)
                        or r.ctrl not in (ctrl, previous) or r.motion not in (0, 1)
                        or len(r.enabled) != 6 or (not powered and any(r.enabled))):
                    raise RuntimeError("卸力接管中止：控制模式、示教、使能或故障状态改变")
                if (len(r.joints) != 6 or len(r.pose) != 6 or
                        any(not isfinite(v) or abs(v-a) > radians(.2) for v,a in zip(r.joints, initial.joints))
                        or any(not isfinite(v) or abs(v-a) > .001 for v,a in zip(r.pose[:3], initial.pose[:3]))):
                    raise RuntimeError("卸力接管中止：实测位置不稳定")
                stamp = self.clock.oldest_packet_stamp
                if (r.ctrl != ctrl or (ctrl == 1 and r.mode != "MOVE_J")
                        or (arrived and r.motion != 0) or (powered and not all(r.enabled))):
                    first = last = None
                elif stamp > since and (last is None or stamp > last):
                    if last is None or stamp-last > .15:
                        first = stamp
                    last = stamp
                    if last-first >= duration:
                        return r
                sleep(.01)
            raise RuntimeError("卸力接管中止：未收到连续的新反馈" +
                               ("确认当前保持目标到位" if arrived else "确认当前位置稳定"))

        if len(initial.pose) != 6 or not all(isfinite(v) for v in initial.pose):
            raise RuntimeError("缺少有效的末端反馈")
        self.events.put(("progress", "六轴卸力，正在核对实测关节和法兰是否停稳"))
        r = observe(initial.ctrl, .6)
        automatic = self.arm.get_auto_set_motion_mode_enabled()
        try:
            self.arm.set_auto_set_motion_mode_enabled(False)
            if initial.ctrl == 0:
                self.check_interrupt()
                self.arm.move_j(hold_target(r.joints))
                self.check_interrupt()
                self.arm._send_msg(ArmMsgModeCtrl(ctrl_mode=1, move_mode=1, move_spd_rate_ctrl=5))
                r = observe(1, .08, previous=0)
            self.check_interrupt()
            self.arm.move_j(hold_target(r.joints))
            self.events.put(("progress", "正在等待固件确认新的原位保持目标，六轴仍卸力"))
            observe(1, .1, arrived=True)
            self.check_interrupt()
            self.moving = True
            self.arm.enable()
            observe(1, .1, arrived=True, powered=True)
            self.moving = False
        finally:
            self.arm.set_auto_set_motion_mode_enabled(automatic)

    def execute(self, action, speed, step, replay=None):
        r = self.tick()
        if action == "takeover":
            return self.takeover_can(r)
        if action == "reset":
            if r.health != 1:
                raise RuntimeError("当前状态无需解除急停")
            self.arm.reset()
            self.wait_state(lambda s: s.health == s.err == 0 and teaching_has_stopped(s.teach)
                            and not any(s.enabled), 4)
            return
        if action == "enable":
            if not r.can_enable:
                raise RuntimeError("控制器未就绪")
            for _ in range(30):
                s = self.tick()
                if not s.can_enable:
                    raise RuntimeError("控制器拒绝使能")
                if all(s.enabled):
                    break
                self.arm.enable()
                sleep(0.04)
            if not all(self.tick().enabled):
                raise RuntimeError("未收到六轴使能确认")
            self.arm.set_motion_mode("j")
            self.wait_state(lambda s: s.ready, 2)
            return
        if not r.ready:
            raise RuntimeError("请先确认处于 CAN 控制、静止、已使能且无故障")
        if action in ("replay", "replay_align"):
            from capture.replay import run_replay
            run_replay(self, replay, align=action == "replay_align")
            return replay.progress
        if action == "pad":
            from capture.teleop import run_pad
            return run_pad(self)
        if action in ("pad_xyz", "pad_xyz_hold"):
            from capture.original_xyz import run_original_xyz
            return run_original_xyz(self, hold_orientation=action=="pad_xyz_hold")
        prepare = action in ("pad_prepare", "pad_prepare_xyz")
        if prepare:
            self.events.put(("progress", "正在检查到工作位的路径"))
            from capture.jog import start_reason, work_pose
            from capture.arm_model import arm_geometry
            target = work_pose(action=="pad_prepare_xyz")
            reason = start_reason(target, True)
            if reason:
                raise RuntimeError(reason)
            geom = arm_geometry()
            current = self.tick()
            width = self.observations.get_observation()["state"][-1]
            reason = geom.check_path(current.joints, target, width)
            if reason:
                raise RuntimeError("到工作位的路径被拦截：" + reason)
            feedback = self.tick()
            if (not feedback.ready or max(abs(a-b) for a,b in zip(feedback.joints,current.joints)) > radians(.3)
                    or abs(self.observations.get_observation()["state"][-1]-width) > .001):
                raise RuntimeError("检查期间实测姿态变化，请重新选择工作位")
            if max(abs(a-b) for a,b in zip(target,feedback.joints)) <= radians(.3):
                return
            steps = [("j", target.tolist(), "5% 移到手柄工作位")]
        elif action == "demo":
            if max(abs(v) for v in r.joints) > radians(1):
                raise RuntimeError("完整示范须从六轴零位开始")
            steps = demo_steps()
        elif action == "home":
            steps = [("j", [0.0] * 6, "六轴回零")]
        elif action in ("up", "down"):
            if step not in (2, 5, 10):
                raise ValueError("不支持的点动距离")
            target = list(r.pose)
            target[2] += (step if action == "up" else -step) / 1000
            steps = [("l", target, f"Z 轴{'上抬' if action == 'up' else '下降'} {step} mm")]
        else:
            raise ValueError("未知指令")
        if speed not in (10, 20, 30):
            raise ValueError("不支持的速度")
        self.arm.set_speed_percent(5 if prepare else speed)
        if prepare and feedback.mode != "MOVE_J":
            self.select_joint_control()
        self.moving = True
        for mode, target, label in steps:
            self.events.put(("progress", label))
            try:
                run_step(self.arm, mode, target, label, read_feedback=self.motion_feedback,
                         position_tolerance=0.0006 if action in ("up", "down") else 0.002,
                         timeout=120 if prepare else 18)
            except Interrupted:
                raise
            except Exception as exc:
                raise RuntimeError(f"{label}中止：{exc}") from exc
            if action == "demo":
                self.events.put(("progress", f"{label}已到位"))
        self.moving = False

    def trace_stop_pose(self):
        elapsed = monotonic() - self.stop_trace_start
        if elapsed > 1.0:
            self.stop_trace_start = None
            return
        try:
            pose = self.arm.get_flange_pose()
            if (pose is not None and -.02 < time() - pose.timestamp < .15
                    and (self.stop_trace_stamp is None or pose.timestamp - self.stop_trace_stamp >= .025)):
                self.stop_trace_stamp = pose.timestamp
                logging.getLogger("piper.console").info("急停轨迹 +%.3fs 实测法兰 Z %.2f mm（反馈年龄 %.0f ms）",
                                                         elapsed, pose.msg[2] * 1000, (time()-pose.timestamp)*1000)
        except Exception:
            logging.getLogger("piper.console").debug("急停轨迹采样失败", exc_info=True)

    def stop_arm(self, cause=None):
        prefix = f"{cause}；" if cause else ""
        if self.arm is None:
            self.events.put(("error", prefix + "无 CAN 连接，软件急停无法送达"))
            return
        self.stop_trace_start = retry_at = monotonic()
        self.stop_trace_stamp = None
        deadline = self.stop_trace_start + 1.5
        requested_at = time()
        error = ""
        while monotonic() < deadline:
            if monotonic() >= retry_at:
                try:
                    self.arm.electronic_emergency_stop()
                except Exception as exc:
                    error = str(exc)
                retry_at = monotonic() + .12
            try:
                state = self.arm.get_arm_status()
                if (state is not None and state.timestamp > requested_at
                        and -.02 < time() - state.timestamp < .2 and int(state.msg.arm_status) == 1):
                    self.events.put(("stop", prefix + "控制器已确认电子急停"))
                    return
                if (WINDOWS and monotonic() - self.stop_trace_start >= .25
                        and (state is None or time() - state.timestamp >= .25)):
                    # Normal CAN retries must end when the physical arm goes silent.
                    # Keep the arm object available until the interrupted action unwinds.
                    self.arm.disconnect()
                    error = "Windows USB-CAN 已关闭，待机械臂重新发送状态"
                    break
            except Exception as exc:
                error = str(exc)
            if self.stop_trace_start is not None:
                self.trace_stop_pose()
            sleep(.035)
        self.events.put(("error", prefix + "未收到本次电子急停确认，请使用现场急停" + (f"（{error}）" if error else "")))

    def run(self):
        next_connect = 0
        try:
            while not self.closing.is_set():
                if self.stop_requested.is_set():
                    self.stop_requested.clear()
                    try:
                        discarded = self.requests.get_nowait()
                    except queue.Empty:
                        pass
                    else:
                        if discarded[3] is not None:
                            discarded[3].progress = "急停已取消待执行回放"
                        self.occupied.release()
                    self.stop_arm()
                    continue
                if self.arm is None:
                    if monotonic() < next_connect:
                        sleep(.06)
                        continue
                    next_connect = monotonic() + 2
                    try:
                        cfg = create_agx_arm_config(robot=ArmModel.PIPER, firmeware_version=PiperFW.V183,
                                                    **connection_options())
                        self.arm = AgxArmFactory.create_arm(cfg)
                        self.joint_limits = self.arm.get_config()["joint_limits"]
                        self.arm.connect()
                        self.gripper = self.arm.init_effector(self.arm.OPTIONS.EFFECTOR.AGX_GRIPPER)
                        sleep(.25)
                    except FileNotFoundError:
                        self.drop_link(f"等待 {LINK_NAME} 接入")
                        continue
                    except Exception as exc:
                        self.drop_link(f"{LINK_NAME} SDK 连接失败：{exc}")
                        continue
                try:
                    self.sample(interruptible=False)
                    self.link = "实时连接"
                except ConnectionError as exc:
                    self.drop_link(str(exc))
                    continue
                except Exception as exc:
                    self.drop_link(f"{LINK_NAME} 反馈读取失败：{exc}")
                    continue
                try:
                    job = self.requests.get(timeout=.012 if self.collecting.is_set() else .065)
                except queue.Empty:
                    continue
                try:
                    pad_job = job[0] in ("pad", "pad_xyz", "pad_xyz_hold")
                    result = self.execute(*job)
                    self.events.put(("pad_done" if pad_job else "done", result or {"takeover":"已接管 CAN 控制，六轴已使能","reset":"控制器已复位卸力","enable":"六轴已使能","pad":"手柄控制已结束","pad_xyz":"手柄控制已结束","pad_xyz_hold":"手柄控制已结束"}.get(job[0], "动作完成，已确认到位")))
                except Interrupted as exc:
                    if job[3] is not None:
                        job[3].progress = "回放已中断"
                    if not exc.stop_handled:
                        self.stop_requested.clear()
                        self.stop_arm()
                except Exception as exc:
                    if job[3] is not None:
                        job[3].progress = str(exc)
                    self.events.put(("pad_error" if pad_job else "error", str(exc)))
                    if self.moving:
                        self.stop_arm(cause=str(exc))
                finally:
                    self.tx_fault_at_start = None
                    self.moving = False
                    self.occupied.release()
        finally:
            if self.moving:
                self.stop_arm()
            self.drop_link("已断开")

    def drop_link(self, reason):
        self.gripper = None
        self.observations.clear()
        self.link = reason
        self.reading = None
        try:
            discarded = self.requests.get_nowait()
        except queue.Empty:
            pass
        else:
            if discarded[3] is not None:
                discarded[3].progress = "连接已断开，待执行回放已取消"
            self.occupied.release()
            self.events.put(("error", "连接已断开，待执行指令已取消"))
        if self.arm is not None:
            try:
                self.arm.disconnect()
            except Exception:
                logging.getLogger("piper.console").exception("关闭已断开的 CAN 接口时出错")
            finally:
                self.arm = None
