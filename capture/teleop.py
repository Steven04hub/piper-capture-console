import json
import logging
import math
from collections import deque
from pathlib import Path
import subprocess
import sys
from time import perf_counter as monotonic, sleep

import numpy as np

from .process_io import readable
from .jog import (Jog, PERIOD, PROFILE,
                  bounds_reason, start_reason)
from .piper_ws.servo_bridge.core import Feedback


OPEN_FORCE_N = 0.5


class Pad:
    def __init__(self):
        self.proc = None
        self._xinput = None
        if sys.platform == "win32":
            from .pad import windows_xinput
            self._xinput = windows_xinput()
        if self._xinput is None:
            helper = Path(__file__).with_name("pad.py")
            self.proc = subprocess.Popen([sys.executable, str(helper)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, bufsize=0,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.first = True

    def poll(self, interrupt):
        if self._xinput is not None:
            interrupt()
            return self._xinput()
        self.proc.stdin.write(b"?\n")
        deadline = monotonic() + (5 if self.first else .12)
        self.first = False
        while monotonic() < deadline:
            interrupt()
            if readable(self.proc.stdout, .015):
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("手柄读取程序已退出")
                return json.loads(line)
        raise RuntimeError("手柄输入超时")

    def close(self):
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(.5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()



def run_pad(worker, cartesian=False, hold_orientation=False):
    if cartesian:
        from .original_xyz import run_original_xyz
        return run_original_xyz(worker, hold_orientation)
    from piper_controls import GRIP_FORCE_LEVELS_N, Interrupted
    _, q, flange = worker.motion_feedback()
    reason = start_reason(q, cartesian)
    if reason:
        raise ValueError(reason)
    jog = Jog(False)
    mode = "关节"
    auto_mode = worker.arm.get_auto_set_motion_mode_enabled()
    pad = Pad()
    identity = None
    primed = arm_active = grip_active = False
    close_force_n = None
    last_buttons = {}
    last_target = None
    last_notice = None
    last_evaluation = None
    last_poll_duration = 0.
    trace = deque(maxlen=20)
    def hold(arm=True, gripper=True, keep_grasp=False, closing_hold=False):
        nonlocal arm_active, grip_active, close_force_n, last_target
        def check_hold_interrupt():
            if closing_hold and worker.closing.is_set() and not worker.stop_requested.is_set():
                return
            worker.check_interrupt()
        if (arm and arm_active) or (gripper and grip_active):
            if closing_hold and worker.closing.is_set() and not worker.stop_requested.is_set():
                status, measured, _ = worker.sample(moving=True, interruptible=False)
            else:
                status, measured, _ = worker.motion_feedback()
            measured = np.asarray(measured, dtype=float)
        if arm and arm_active:
            if int(status.mode_feedback) != 1:
                raise RuntimeError(f"保持失败：运动模式为 0x{int(status.mode_feedback):02X}")
            reason = bounds_reason(measured)
            if reason:
                raise RuntimeError(f"保持失败：{reason}")
            if last_target is None:
                raise RuntimeError("保持失败：缺少上次发送的关节目标")
            error_deg = np.degrees(abs(measured-last_target))
            if np.max(error_deg) > PROFILE["maximum_tracking_error_deg"]:
                idx = int(np.argmax(error_deg))
                raise RuntimeError(f"保持失败：J{idx+1} 实测与上次目标相差 {error_deg[idx]:.3f}°")
            check_hold_interrupt()
            worker.arm.move_j(measured.tolist())
            arm_active = False
            last_target = None
        if gripper and grip_active:
            width = worker.observations.get_observation()["state"][-1]
            if not np.isfinite(width) or not -.001 <= width <= .071:
                raise RuntimeError("夹爪保持所需的宽度反馈无效")
            check_hold_interrupt()
            # The gripper holds its last width command. On a normal close-key
            # release, a new command at the measured opening could unload the grip.
            if not (keep_grasp and close_force_n is not None):
                worker.gripper.move_gripper_m(float(np.clip(width, 0., .07)), force=OPEN_FORCE_N)
            grip_active = False
            close_force_n = None
        if arm:
            jog.reset()
        worker.moving = arm_active or grip_active

    def prime():
        # piper_ws preloads measured joints before selecting MOVE_J. Never switch
        # modes with a stale joint goal, even if the preceding GUI action used MOVE_L.
        nonlocal primed
        _, joints, _ = worker.motion_feedback()
        reason = start_reason(joints, cartesian)
        if reason:
            raise ValueError(reason)
        speed = 70
        worker.select_joint_control(speed=speed)
        primed = True
        jog.reset()
        worker.moving = grip_active

    try:
        worker.arm.set_auto_set_motion_mode_enabled(False)
        while not worker.pad_exit.is_set():
            worker.check_interrupt()
            # Start the input read just before the next evaluation. Its latency
            # need not stretch every control period, nor bunch adjacent updates.
            if last_evaluation is not None:
                sleep(max(0., last_evaluation + PERIOD - min(last_poll_duration, PERIOD / 2) - monotonic()))
                worker.check_interrupt()
                if worker.pad_exit.is_set():
                    break
            tick = monotonic()
            try:
                state = pad.poll(worker.check_interrupt)
                last_poll_duration = monotonic() - tick
            except (OSError, ValueError, RuntimeError) as exc:
                hold()
                raise RuntimeError(f"手柄读取失败，请重新开启：{exc}") from exc
            if not state or (identity is not None and state["id"] != identity):
                hold()
                raise RuntimeError("手柄断开或设备改变，请重新开启")
            buttons = state["buttons"]
            if buttons["start"]:
                raise Interrupted()
            if identity is None:
                identity = state["id"]
                worker.events.put(("progress",f"{state['name']} 已连接（{mode}），松开 LB 并回中"))
                last_buttons = buttons
                last_evaluation = monotonic()
                continue
            for key,event in (("x","record"),("y","success"),("back","failure")):
                if buttons[key] and not last_buttons[key]:
                    worker.events.put(("pad_key",event))
            last_buttons = buttons
            state.update(instance=identity,connected=True,timestamp=tick)
            remaining = last_evaluation + PERIOD - monotonic()
            if remaining > 0:
                sleep(remaining)
                worker.check_interrupt()
            status, _, pose = worker.motion_feedback()
            obs = worker.observations.get_observation()
            q = np.radians(obs["state"][:6])
            width = obs["state"][-1]
            joint_stamp = obs.get("joints_monotonic", obs["feedback_monotonic"])
            fb = Feedback(q, joint_stamp, width, True, True, "pyAgxArm")
            now = monotonic()
            step_dt = now-last_evaluation
            last_evaluation = now
            if now-tick > PROFILE["command_max_age_s"] or (worker.moving and step_dt > PROFILE["command_max_age_s"]):
                hold()
                raise RuntimeError("手柄控制周期超时，已退出手柄控制")
            if primed and int(status.mode_feedback)!=1:
                raise RuntimeError(f"手柄已退出：期望 MOVE_J (0x01)，控制器反馈 0x{int(status.mode_feedback):02X}")
            try:
                target, notice = jog.propose(state,fb,now,min(step_dt,2*PERIOD))
            except ValueError:
                # A numerical/trajectory guard rejection is handled before TX.
                hold()
                raise
            axes=state["axes"]
            grip_axis = max(float(buttons["b"]),axes["right_trigger"]) - max(float(buttons["a"]),axes["left_trigger"])
            closing = jog.policy.active and grip_axis < -.05
            grip_target = None
            if closing and close_force_n is None:
                grip_target = 0.
            elif jog.policy.active and grip_axis > .05:
                speed = PROFILE["gripper_speed_m_s"] * (PROFILE["fine_speed_scale"] if buttons["rb"] else 1.)
                grip_target = float(np.clip(width+grip_axis*speed*min(step_dt,PERIOD),0.,.07))
            if target is not None or grip_target is not None:
                problem = jog.geometry.check_path(q,q if target is None else target,width,grip_target)
                if problem:
                    hold()
                    target = grip_target = None
                    notice = problem + "，可反向退回"
            if worker.pad_exit.is_set():
                break
            if target is None and arm_active:
                hold(gripper=False)
            if not closing and grip_target is None and grip_active:
                hold(arm=False, keep_grasp=True)
            notice = notice or (mode + " 操作中，松开 LB 即保持")
            if notice != last_notice:
                worker.events.put(("progress", notice))
                last_notice = notice
            if target is not None or grip_target is not None:
                worker.check_interrupt()
                if monotonic()-tick > PROFILE["command_max_age_s"] or monotonic()-obs["feedback_monotonic"] > PROFILE["feedback_max_age_s"]:
                    hold()
                    raise RuntimeError("输出前输入或实测反馈已过期")
            if target is not None and (last_target is None or not np.array_equal(target,last_target)):
                if not primed:
                    # Recalculate the next target from feedback after the mode handoff.
                    if np.max(np.abs(target-q)) >= math.radians(.0005):
                        prime()
                    continue
                trace.append((round(tick,3),tuple(state["axes"].values()),q.tolist(),target.tolist()))
                worker.moving = arm_active = True
                worker.arm.move_j(target.tolist())
                last_target = target
            if grip_target is not None:
                worker.check_interrupt()
                if worker.pad_exit.is_set():
                    break
                if grip_axis >= 0:
                    close_force_n = None
                elif close_force_n is None:
                    close_force_n = worker.next_grip_force_n
                    if close_force_n not in GRIP_FORCE_LEVELS_N:
                        raise ValueError("所选闭爪力度无效")
                force_n = OPEN_FORCE_N if close_force_n is None else close_force_n
                worker.moving = grip_active = True
                worker.gripper.move_gripper_m(grip_target, force=force_n)
        hold()
    except Exception as exc:
        # Issue the protective command before writing the traceback or waiting
        # for the input helper to exit. Neither has a bounded latency.
        intentional_stop = isinstance(exc, Interrupted) and (
            worker.stop_requested.is_set() or not worker.closing.is_set())
        if isinstance(exc, Interrupted) and not intentional_stop:
            try:
                hold(closing_hold=True)
            except Exception as hold_exc:
                if worker.moving:
                    worker.stop_arm(cause=str(hold_exc))
                    worker.moving = False
                raise
            exc.stop_handled = True
            return
        if worker.moving or intentional_stop:
            if intentional_stop:
                worker.stop_requested.clear()
                exc.stop_handled = True
            worker.stop_arm(cause=None if intentional_stop else str(exc))
            worker.moving = False
        if trace:
            logging.getLogger("piper.console").exception("手柄诊断 %s (秒, 原始轴, 实测关节rad, 目标rad): %s", mode,list(trace))
        raise
    finally:
        try:
            worker.arm.set_auto_set_motion_mode_enabled(auto_mode)
        finally:
            pad.close()
