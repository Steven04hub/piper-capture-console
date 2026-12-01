"""PiPER S-V1.8-3 示范：从零位做关节往返、水平正方形，再回零。"""

from functools import partial
from math import degrees, pi, radians
from time import perf_counter as monotonic, sleep, time

from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config


from piper_transport import LINK_NAME, connection_options


class FeedbackClock:
    """Track realtime corrections separately from elapsed time between CAN reads."""

    def __init__(self):
        self.last_read = monotonic()
        self.offset = time() - self.last_read
        self.resync_until = self.last_read
        self.status_stamp = self.oldest_packet_stamp = 0.0

    def sample(self, max_age):
        steady = monotonic()
        wall = time()
        offset = wall - steady
        if steady - self.last_read < max_age and abs(offset - self.offset) > 0.1:
            self.resync_until = steady + 0.08
        self.offset = offset
        self.last_read = steady
        return wall, steady < self.resync_until


def teaching_has_stopped(status):
    # 0x2A1 byte 3 can retain END_RECORD after control returns to CAN.
    return int(status) in (0x00, 0x02)


def read_snapshot(arm, *, moving=False, check_interrupt=None, clock=None):
    # Status, joints, pose and motor packets arrive on independent CAN IDs.
    # Only a complete, fresh snapshot can authorize the next command.
    deadline = None
    if clock is None:
        clock = FeedbackClock()
    max_age = 0.2 if moving else 0.3
    while True:
        if check_interrupt:
            check_interrupt()
        status = arm.get_arm_status()
        joints = arm.get_joint_angles()
        flange = arm.get_flange_pose()
        drivers = [arm.get_driver_states(i) for i in range(1, 7)]
        now, resync = clock.sample(max_age)

        def fresh(packet, max_age):
            return packet is not None and -0.02 < now - packet.timestamp < max_age

        missing = [name for name, packet in (("控制器状态", status), ("关节角", joints), ("末端位姿", flange))
                   if not fresh(packet, max_age)]
        if moving and fresh(status, max_age):
            s = status.msg
            if int(s.ctrl_mode) != 1 or int(s.arm_status) or s.err_code or not teaching_has_stopped(s.teach_status):
                raise RuntimeError(f"控制器 {s.arm_status.name}，错误码 0x{int(s.err_code):04X}，"
                                   f"控制模式 {s.ctrl_mode.name}，示教状态 {int(s.teach_status)}")
        pending = []
        for i, packet in enumerate(drivers, 1):
            if not fresh(packet, 0.3):
                pending.append(f"J{i}")
            elif moving and not packet.msg.foc_status.driver_enable_status:
                raise RuntimeError(f"J{i} 驱动未使能")
        if not pending and not missing:
            clock.status_stamp = status.timestamp
            clock.oldest_packet_stamp = min(p.timestamp for p in (status, joints, flange, *drivers))
            enabled = tuple(d.msg.foc_status.driver_enable_status for d in drivers)
            return status.msg, tuple(joints.msg), tuple(flange.msg), enabled
        if deadline is None:
            deadline = monotonic() + 0.15
        elif monotonic() >= deadline:
            if len(missing) == 3 and not resync:
                raise ConnectionError(f"{LINK_NAME} 控制器状态、关节角和末端位姿反馈均已中断")
            if pending:
                missing.append("、".join(pending) + " 驱动低频")
            raise ConnectionError(f"{LINK_NAME} {'、'.join(missing)}反馈中断")
        sleep(0.008)


def feedback(arm, clock=None):
    return read_snapshot(arm, moving=True, clock=clock)[:3]


def angle_error(a, b):
    return abs((a - b + pi) % (2 * pi) - pi)


def run_step(arm, mode, target, label, *, read_feedback=None, position_tolerance=0.002, timeout=18):
    read = read_feedback or partial(feedback, arm, FeedbackClock())
    mode_id = {"j": 1, "p": 0, "l": 2}[mode]
    read()
    arm.set_motion_mode(mode)
    deadline = monotonic() + 1
    while int(read()[0].mode_feedback) != mode_id:
        if monotonic() >= deadline:
            raise RuntimeError(f"{label} 模式切换超时")
        sleep(0.02)

    command = {"j": arm.move_j, "p": arm.move_p, "l": arm.move_l}[mode]
    command(target)
    deadline = monotonic() + timeout
    settled_since = None
    while monotonic() < deadline:
        sleep(0.025)
        s, joints, pose = read()
        if int(s.mode_feedback) != mode_id:
            raise RuntimeError(f"{label} 控制模式已改变")
        if mode == "j":
            close = max(abs(a - b) for a, b in zip(joints, target)) < radians(0.5)
        else:
            close = (max(abs(a - b) for a, b in zip(pose[:3], target[:3])) < position_tolerance
                     and max(angle_error(a, b) for a, b in zip(pose[3:], target[3:])) < radians(1))
        if close and int(s.motion_status) == 0:
            if settled_since is None:
                settled_since = monotonic()
            if monotonic() - settled_since >= 0.25:
                print(label, "J (deg)", [round(degrees(v), 3) for v in joints],
                      "XYZ (mm)", [round(v * 1000, 3) for v in pose[:3]], flush=True)
                return
        else:
            settled_since = None
    raise TimeoutError(f"{label} 未在时限内到位")


DEMO_JOINT_POSE = (0.2, 0.2, -0.2, 0.3, -0.2, 0.5)


def demo_steps():
    zero = [0.0] * 6
    yield "j", list(DEMO_JOINT_POSE), "MoveJ 示范位"
    yield "j", zero, "MoveJ 回零"
    rpy = [radians(-179.9), 0.0, radians(-179.9)]
    corners = [(0.150, -0.050), (0.150, 0.050), (0.250, 0.050),
               (0.250, -0.050), (0.150, -0.050)]
    for i, (x, y) in enumerate(corners):
        label = "MoveP 方形起点" if i == 0 else f"MoveL 第 {i} 条边"
        yield ("p" if i == 0 else "l"), [x, y, 0.150, *rpy], label
    yield "j", zero, "最终回零"


def main():
    cfg = create_agx_arm_config(robot=ArmModel.PIPER, firmeware_version=PiperFW.V183,
                                **connection_options())
    arm = AgxArmFactory.create_arm(cfg)
    arm.connect()
    moving = False
    try:
        sleep(0.4)
        read = partial(feedback, arm, FeedbackClock())
        status, joints, _ = read()
        if int(status.motion_status) or max(abs(v) for v in joints) > radians(1):
            raise RuntimeError("此示范从已使能、静止的六轴零位开始")
        arm.set_speed_percent(30)
        moving = True
        for mode, target, label in demo_steps():
            run_step(arm, mode, target, label, read_feedback=read)
        moving = False
    finally:
        try:
            if moving:
                arm.electronic_emergency_stop()
        finally:
            arm.disconnect()


if __name__ == "__main__":
    main()
