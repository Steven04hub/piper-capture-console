"""Replay a reviewed joint plan on the console's single pyAgxArm connection."""
from collections import deque
import hashlib
import json
import math
import threading
from dataclasses import dataclass
from time import perf_counter, sleep

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from piper_ws_original.servo_bridge.core import CommandGuard, Feedback, NAMES
from .jog import PERIOD, PROFILE
from .session import ALIGNMENT_DELAY_S
from .teleop import OPEN_FORCE_N


class Schedule:
    """Monotone joint interpolation at the writer cadence, including quantization."""
    def __init__(self, plan, speed):
        if not 0 < speed <= 1:
            raise ValueError("回放倍率应大于 0 且不超过原速")
        self.requested_speed = speed
        stretch = np.full(len(plan.t), 1./speed)
        # Lengthen only the time intervals surrounding a velocity/acceleration
        # peak. Re-evaluate the quantized, 50 Hz targets after every adjustment.
        for _ in range(18):
            wall = np.r_[0., np.cumsum(np.diff(plan.t)*(stretch[:-1]+stretch[1:])/2)]
            n = max(1, math.ceil(wall[-1]/PERIOD))
            self.at = PchipInterpolator(wall, plan.t)(np.linspace(0., wall[-1], n+1))
            self.at = np.clip(self.at, 0., plan.t[-1])
            self.at[[0,-1]] = plan.t[[0,-1]]
            self.q = np.round(plan.curve(self.at), 3)
            self.v = np.deg2rad(np.diff(self.q, axis=0, prepend=self.q[:1])) / PERIOD
            a = np.diff(self.v, axis=0, append=np.zeros((1, 6))) / PERIOD
            ratio = np.maximum(np.abs(self.v).max(axis=1)/PROFILE["maximum_joint_velocity_rad_s"],
                               np.sqrt(np.abs(a).max(axis=1)/PROFILE["maximum_joint_acceleration_rad_s2"]))
            if ratio.max() <= 1.:
                self.duration = n*PERIOD
                self.speed = plan.t[-1]/self.duration
                dv = np.diff(self.v, axis=0, prepend=np.zeros((1, 6)))
                self.minimum_gap = np.maximum.reduce((
                    np.full(n+1, .9*PERIOD),
                    np.max(np.abs(self.v), axis=1)*PERIOD / PROFILE["maximum_joint_velocity_rad_s"],
                    np.max(np.abs(dv), axis=1) / PROFILE["maximum_joint_acceleration_rad_s2"]))
                return
            over = ratio > 1.
            need = np.zeros(len(plan.t))
            np.maximum.at(need, np.searchsorted(plan.t, self.at[over]), ratio[over]*1.05-1)
            stretch *= 1 + gaussian_filter1d(maximum_filter1d(need, size=7), 1.3)
        raise ValueError("轨迹在当前控制周期内无法满足已有速度与加速度范围")


def replay_profile(limits=None):
    cfg = dict(PROFILE)
    bounds = np.rad2deg(CommandGuard(PROFILE).limits)
    if limits is not None:
        sdk = np.rad2deg([limits[name] for name in NAMES])
        bounds[:,0] = np.maximum(bounds[:,0], sdk[:,0])
        bounds[:,1] = np.minimum(bounds[:,1], sdk[:,1])
    cfg['joint_limits_deg'] = bounds.tolist()
    return cfg


def preflight(schedule, plan, grips, geometry, *, limits=None, interrupt=lambda: None):
    """Use the execution bounds and sampled paths before any device command."""
    cfg = replay_profile(limits)
    bounds = np.asarray(cfg['joint_limits_deg'])
    bad = np.argwhere((schedule.q < bounds[:,0]) | (schedule.q > bounds[:,1]))
    if len(bad):
        i,j = bad[0]
        raise ValueError(f"轨迹 {schedule.at[i]:.2f}s J{j+1} {schedule.q[i,j]:.3f}° 超出回放范围 {bounds[j].tolist()}")
    previous = np.deg2rad(schedule.q[0])
    width = float(plan.width[0])
    cursor = 0
    for at, degrees in zip(schedule.at, schedule.q):
        interrupt()
        target = np.deg2rad(degrees)
        issue = geometry.check_path(previous, target, width)
        if issue:
            raise ValueError(f"轨迹 {at:.2f}s：{issue}")
        while cursor < len(grips) and grips[cursor][0] <= at:
            next_width = grips[cursor][2]
            issue = geometry.check_path(target, target, width, next_width)
            if issue:
                raise ValueError(f"夹爪事件 {grips[cursor][0]:.2f}s：{issue}")
            width = next_width
            cursor += 1
        previous = target
    return cfg


def preparation_key(schedule, plan, grips):
    events = tuple((float(t), str(kind), float(width)) for t, kind, width in grips)
    return (plan.plan_id, float(schedule.requested_speed), events)


@dataclass(frozen=True)
class Prepared:
    key: tuple
    geometry: object  # Created in the background, subsequently owned by CAN.


def prepare(schedule, plan, grips, geometry, execution_geometry, *, interrupt=lambda: None):
    preflight(schedule,plan,grips,geometry,interrupt=interrupt)
    return Prepared(preparation_key(schedule,plan,grips),execution_geometry)


class Replay:
    def __init__(self, plan, session, *, speed, grip_mode, force_n, confirmed_grips=None, schedule=None,
                 prepared=None, execution_geometry=None):
        self.plan, self.session = plan, session
        self.schedule = schedule if schedule is not None else Schedule(plan, speed)
        self.plan_bytes = plan.path.read_bytes()
        if hashlib.sha256(self.plan_bytes).hexdigest() != plan.plan_id:
            raise ValueError("方案文件已更改，请重新生成预览")
        self.grip_mode, self.force_n = grip_mode, float(force_n)
        if grip_mode == 'grasp' and confirmed_grips is None:
            raise ValueError('设定力抓放需要先确认夹爪事件')
        self.grips = list(confirmed_grips) if grip_mode == 'grasp' else plan.gripper_commands(grip_mode)
        self.profile = replay_profile()
        self.prepared = prepared
        self.execution_geometry = execution_geometry
        self.cancel = threading.Event()
        self.history = deque(maxlen=160)
        self.commands = []
        self.finished_at = self.abort_reason = None
        self.stream_started = self.stream_ended = None
        self.progress = "等待控制线程"
        self.path_time = None
        self.destination = None

    def metadata(self):
        return dict(source_episode=self.plan.source.name, source_frames_sha256=self.plan.source_hash,
                    plan_file="replay_plan.json", commands_file="replay_commands.jsonl",
                    plan_sha256=self.plan.plan_id, requested_speed_ratio=self.schedule.requested_speed,
                    mean_speed_ratio=self.schedule.speed,
                    period_s=PERIOD, planned_duration_s=self.schedule.duration,
                    gripper_mode=self.grip_mode, close_force_setting_n=self.force_n,
                    confirmed_gripper_events=self.grips if self.grip_mode == 'grasp' else None)

    def note_sent(self, at, *, joints=None, gripper=None):
        stamp = perf_counter()
        previous = self.commands[-1] if self.commands else {}
        cmd = dict(previous, command_index=len(self.commands), plan_time_s=float(at),
                   sdk_return_monotonic=stamp)
        if joints is not None:
            cmd.update(kind="move_j", joints_deg=joints.tolist(), joint_sdk_return_monotonic=stamp)
        if gripper is not None:
            width, force = gripper
            cmd.update(kind="move_gripper_m", gripper=dict(width_m=width, force_setting_n=force,
                                                           sdk_return_monotonic=stamp))
        self.commands.append(cmd)
        self.history.append((stamp, cmd))

    def write_files(self, dest):
        (dest/"replay_plan.json").write_bytes(self.plan_bytes)
        with (dest/"replay_commands.jsonl").open("x", encoding="utf8") as stream:
            for cmd in self.commands:
                stream.write(json.dumps(cmd, allow_nan=False) + "\n")

    def command_at(self, feedback_stamp):
        for stamp, command in reversed(tuple(self.history)):
            if stamp <= feedback_stamp:
                return command
        return None  # pre-roll, before the first replay command

    def check(self, host):
        host.check_interrupt()
        if self.cancel.is_set():
            raise RuntimeError("操作员已停止回放")
        if self.destination is not None:
            if self.session.stop.is_set() or (not self.session.active and not self.session.pending):
                raise RuntimeError(self.session.error or "同步重录已停止")
            if self.finished_at is None and perf_counter() - self.session.record_tick > self.session.max_age:
                raise RuntimeError("同步录制未及时写入新帧")


def read_feedback(host):
    status, measured, _ = host.motion_feedback()
    if int(status.mode_feedback) != 1:
        raise RuntimeError("回放期间控制器已退出 MOVE_J")
    obs = host.observations.get_observation()
    return status, Feedback(np.asarray(measured), obs["feedback_monotonic"], obs["state"][-1], True, True)


def check_path(geometry, fb, target, width):
    issue = geometry.check_path(fb.q, target, fb.width, width)
    if issue:
        raise ValueError(issue)


def settle(host, job, target, *, timeout, width=None):
    deadline = perf_counter() + timeout
    since = None
    settled_width = None
    while perf_counter() < deadline:
        job.check(host)
        status, fb = read_feedback(host)
        close = np.max(np.abs(fb.q-target)) <= np.deg2rad(.5)
        if width is not None:
            close = close and abs(fb.width-width) <= .002
        if close and not int(status.motion_status):
            now = perf_counter()
            if since is None or abs(fb.width-settled_width) > .0005:
                since, settled_width = now, fb.width
            elif now-since >= .25:
                return
        else:
            since = None
        sleep(.012)
    raise RuntimeError("等待实测到位超时，请查看关节与夹爪反馈")


def align_start(host, job, geometry):
    job.progress = "5% 对齐六轴起点"
    q = np.deg2rad(job.schedule.q[0])
    width = float(job.plan.width[0])
    _, fb = read_feedback(host)
    check_path(geometry, fb, q, fb.width)
    job.check(host)
    host.arm.move_j(q.tolist())
    settle(host, job, q, timeout=120)
    _, fb = read_feedback(host)
    if abs(fb.width-width) > .002:
        job.progress = "对齐起始夹爪开度"
        check_path(geometry, fb, q, width)
        job.check(host)
        host.gripper.move_gripper_m(width, force=job.force_n if width < fb.width else OPEN_FORCE_N)
        settle(host, job, q, timeout=5, width=width)
    job.progress = "已对齐起点，可开始重录"


def start_difference(job, joints, width):
    error = np.abs(np.rad2deg(joints)-job.schedule.q[0])
    if error.max() <= .5 and abs(width-job.plan.width[0]) <= .002:
        return ""
    j = int(np.argmax(error))
    return (f"起点未对齐：J{j+1} 相差 {error[j]:.2f}°，夹爪相差 "
            f"{abs(width-job.plan.width[0])*1000:.1f} mm。可点「5% 对齐起点和开度」。")


def stream_and_record(host, job, geometry):
    plan, schedule = job.plan, job.schedule
    job.progress = "等待双相机与实机关节同步录入"
    # Loading collision geometry or switching modes can leave a hole in the
    # history. Refill the alignment window before the recorder's first frame.
    until = perf_counter() + ALIGNMENT_DELAY_S + PERIOD
    while True:
        job.check(host)
        read_feedback(host)
        if perf_counter() >= until:
            break
        sleep(.008)
    job.destination = job.session.start(plan.task, replay=job)
    while job.session.count < 2:
        job.check(host)
        read_feedback(host)
        sleep(.008)

    guard = CommandGuard(job.profile, clock=perf_counter)
    _, fb = read_feedback(host)
    reason = start_difference(job, fb.q, fb.width)
    if reason:
        raise ValueError(reason)
    next_tick = perf_counter()
    last_q = None
    grip_index = 0
    for i, at in enumerate(schedule.at):
        if i:
            next_tick = max(next_tick+PERIOD, guard.last_received+schedule.minimum_gap[i])
        # CPython's sleep uses a high-resolution Windows timer. Event.wait(20 ms)
        # on this host rounds to ~31 ms. Absolute deadlines also avoid adding
        # feedback/FCL work to every period. Never burst queued points after a lag.
        remaining = next_tick-perf_counter()
        if remaining > 0:
            sleep(remaining)
        job.check(host)
        if perf_counter()-next_tick > PROFILE["command_max_age_s"]:
            raise RuntimeError("回放控制周期超时")
        _, fb = read_feedback(host)
        target = np.deg2rad(schedule.q[i])
        event = job.grips[grip_index] if grip_index < len(job.grips) else None
        if event is not None and event[0] > at:
            event = None
        check_path(geometry, fb, target, event[2] if event else fb.width)
        now = perf_counter()
        guard.validate(NAMES, target, schedule.v[i], feedback=fb,
                       stamp_age_s=0., horizon_s=PERIOD, now=now)
        if i == 0:
            job.stream_started = now
        job.check(host)
        if last_q is None or not np.array_equal(schedule.q[i], last_q):
            host.arm.move_j(target.tolist())
            last_q = schedule.q[i]
            job.note_sent(at, joints=last_q)
        while event is not None:
            job.check(host)
            _, direction, width = event
            check_path(geometry, fb, target, width)
            force = OPEN_FORCE_N if direction == "open" else job.force_n
            host.gripper.move_gripper_m(width, force=force)
            job.note_sent(at, gripper=(width, force))
            grip_index += 1
            _, fb = read_feedback(host)
            event = job.grips[grip_index] if grip_index < len(job.grips) and job.grips[grip_index][0] <= at else None
        if i % 5 == 0:
            job.path_time = float(at)
            job.progress = f"实机回放并重录 · {at:.1f} / {plan.t[-1]:.1f} 轨迹秒"
    job.stream_ended = perf_counter()
    if grip_index != len(job.grips):
        raise RuntimeError("夹爪事件未全部执行")
    job.progress = "等待末点实测到位与末帧入盘"
    settle(host, job, target, timeout=5)
    job.finished_at = perf_counter()
    while job.session.active:
        job.check(host)
        read_feedback(host)
        sleep(.008)
    if job.session.pending != job.destination:
        raise RuntimeError(job.session.error or "重录未正常保存")
    job.progress = f"{job.destination.name} 重录完成，请按实机结果标注"


def run_replay(host, job, *, align=False):
    from piper_controls import GRIP_FORCE_LEVELS_N, Interrupted
    if job.force_n not in GRIP_FORCE_LEVELS_N:
        raise ValueError("请选择采集页支持的闭爪力度")
    plan = job.plan
    if job.session.active or job.session.pending:
        raise ValueError("请先结束并标注当前示教")
    if plan.source.parent != job.session.root.resolve():
        raise ValueError("采集目录已改变，请重新选择示范")
    job.check(host)
    # Constant/linear array work only: never scan the whole mesh path on CAN.
    job.profile = replay_profile(host.joint_limits)
    bounds = np.asarray(job.profile['joint_limits_deg'])
    goals = job.schedule.q[:1] if align else job.schedule.q
    if np.any((goals < bounds[:,0]) | (goals > bounds[:,1])):
        raise ValueError('轨迹超出当前设备的回放限位')
    if not align and (job.prepared is None or job.prepared.key != preparation_key(job.schedule,plan,job.grips)):
        raise ValueError('当前轨迹和夹爪事件尚未完成后台预检')
    geometry = job.prepared.geometry if job.prepared else job.execution_geometry
    if geometry is None:
        raise ValueError('后台碰撞模型尚未加载完成')
    if not align:
        _, joints, _ = host.motion_feedback()
        reason = start_difference(job, joints, host.observations.get_observation()["state"][-1])
        if reason:
            raise ValueError(reason)
        job.session.cameras.read()
    automatic = host.arm.get_auto_set_motion_mode_enabled()
    primed = False
    try:
        host.arm.set_auto_set_motion_mode_enabled(False)
        host.select_joint_control(speed=5 if align else 70)
        primed = True
        job.check(host)
        if align:
            align_start(host, job, geometry)
        else:
            stream_and_record(host, job, geometry)
        host.moving = False
    except Exception as exc:
        job.abort_reason = str(exc) or "回放中断"
        if primed and not isinstance(exc, Interrupted):
            # Stop pursuing the old goal. Preserve the gripper's last command.
            # A failed hold leaves moving=True for the controller's stop path.
            try:
                _, fb = read_feedback(host)
                host.check_interrupt()
                host.arm.move_j(fb.q.tolist())
                host.moving = False
            except Interrupted:
                raise
            except Exception as hold_error:
                raise RuntimeError(f"{job.abort_reason}；实测位置保持失败：{hold_error}") from hold_error
        raise
    finally:
        host.arm.set_auto_set_motion_mode_enabled(automatic)
