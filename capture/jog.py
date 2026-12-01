"""Adapter for piper_ws motion policies. All SDK targets that leave this module are radians."""
from collections import deque
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .arm_model import arm_geometry
from .piper_ws.e14.gamepad_kinematics import PiperKinematics
from .piper_ws.servo_bridge.cartesian_policy import CartesianPolicy
from .piper_ws.servo_bridge.core import NAMES, Feedback, sdk_units
from .piper_ws.servo_bridge.execution import HoldForTracking, VelocityTarget
from .piper_ws.servo_bridge.joint_policy import JointPolicy
from .session import CONFIG

PROFILE = json.loads((Path(__file__).with_name("piper_ws")/"profile.json").read_text(encoding="utf-8"))
PROFILE["joint_limits_deg"] = CONFIG["robot"]["joint_limits_deg"]
PERIOD = PROFILE["publish_period_s"]
KIN = PiperKinematics(PROFILE["joint_limits_deg"])
# The finger-tip midline is at joint7/joint8's common origin in the 70 mm gripper URDF.
JAW_OFFSET_M = .1358
DESCENT_SPEED = PROFILE["linear_speed_m_s"]
FINE_DESCENT_SPEED = DESCENT_SPEED * PROFILE["fine_speed_scale"]
# Bound downward drift during horizontal motion and when the deadman is released.
PASSIVE_DESCENT_SPEED = .010
DESCENT_LEAD = PROFILE["cartesian_descent_lead_m"]
DESCENT_HORIZON = PROFILE["cartesian_descent_horizon_s"]
# Leave some room for measured encoder ripple at the tracking boundary. The
# last command still has to satisfy the full hard envelope on every update.
DESCENT_TRACKING_RESERVE = .00012
POSITION_UPDATE_MAX_AGE = 2 * PERIOD


class UnexpectedDescent(RuntimeError):
    pass


def tool_heights(q):
    frame = KIN.forward(q)
    return np.array([frame[2, 3], frame[2, 3] + JAW_OFFSET_M * frame[2, 2]])


class HeightReferenceLost(ValueError):
    """The last command also falls below the current measured height envelope."""


def descent_step_scale(min_height, position, delta):
    def allowed(scale):
        # Check the exact joint angles that can reach the SDK, including at
        # encoder rounding boundaries. Cartesian height is nonlinear along q.
        raw = sdk_units(position + scale * delta)
        encoded_q = np.radians(np.asarray(raw) / 1000.)
        return np.all(tool_heights(encoded_q) >= min_height - 1e-9)

    if allowed(1.):
        return 1.
    if not allowed(0.):
        raise HeightReferenceLost("上次目标已低于当前高度保护范围，保持实测位置")
    # Keep the last safe target if there is no room. Only integrate the
    # accepted part of the step, so the arm can catch up without a rewind.
    low, high = 0., 1.
    for _ in range(9):
        mid = (low + high) / 2
        if allowed(mid):
            low = mid
        else:
            high = mid
    return low


def work_pose(cartesian):
    return np.radians(PROFILE["prepare_joints_deg" if cartesian else "joint_prepare_deg"])


def bounds_reason(q):
    if q.shape != (6,) or not np.all(np.isfinite(q)):
        return "缺少有效的六轴实测角"
    outside = np.flatnonzero((q < KIN.low) | (q > KIN.high))
    if outside.size:
        details = "、".join(f"J{i+1} {np.degrees(q[i]):.3f}°" for i in outside)
        return f"实测关节超出模型限位（{details}）"
    return ""


def start_reason(joints, cartesian):
    q = np.asarray(joints)
    invalid = bounds_reason(q)
    if invalid:
        return invalid
    mode = "XYZ" if cartesian else "关节"
    # Same entry checks as piper_ws joint_start_pose.validate_pose for both modes.
    if np.min(np.minimum(q-KIN.low,KIN.high-q)) < np.radians(5):
        return f"{mode}档起点距限位不足 5°，请先移到工作位"
    if cartesian:
        _, jac = KIN.forward(q,jacobian=True)
        condition = np.linalg.cond(jac)
        if not np.isfinite(condition) or condition > 25:
            return f"{mode}档起点靠近奇异位，请先移到工作位"
    return ""


def check_flange(q, pose):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise ValueError("法兰位姿反馈无效")
    expected = KIN.forward(q)
    rotation = Rotation.from_euler("xyz",pose[3:])
    error = (rotation.inv()*Rotation.from_matrix(expected[:3,:3])).magnitude()
    if np.linalg.norm(expected[:3,3]-pose[:3]) > .010 or error > np.radians(5):
        raise ValueError("实测法兰与手柄模型不一致，已停止 XYZ 控制")


class Jog:
    def __init__(self, cartesian, hold_orientation=False):
        self.cartesian = cartesian
        self.down_requested = False
        self.level_height = None
        self.height_history = deque()
        self.sent_descent = np.zeros(2)
        self.last_position_stamp = None
        cfg = dict(PROFILE)
        cfg["jaw_offset_m"] = JAW_OFFSET_M
        if hold_orientation:
            cfg["cartesian_orientation_mode"] = "hold"
        self.policy = (CartesianPolicy(cfg,cfg["cartesian_mapping"]) if cartesian
                       else JointPolicy(cfg,cfg["joint_mapping"]))
        self.execution = VelocityTarget(cfg)
        self.geometry = arm_geometry()

    def reset(self):
        if self.execution.last_time is not None:
            self.execution.reset()
        if self.cartesian:
            self.policy.reset_motion()
        else:
            self.policy.velocity[:] = 0

    def note_sent_target(self, previous_q, target):
        # Extra descent above the passive threshold must be accounted for by
        # actual, successfully sent goals, separately for flange and fingertips.
        if self.down_requested:
            self.sent_descent += np.maximum(0., tool_heights(previous_q) - tool_heights(target))

    def check_descent_feedback(self, stamp, heights):
        # A receive timestamp can repeat over several pad ticks. Check motion
        # over distinct samples so a coalesced USB batch is not treated as high speed.
        if self.height_history and stamp <= self.height_history[-1][0]:
            return
        while self.height_history and stamp - self.height_history[0][0] > .15:
            self.height_history.popleft()
        for previous_stamp, previous, sent in self.height_history:
            dt = stamp - previous_stamp
            issued = np.minimum(self.sent_descent - sent, DESCENT_SPEED * dt)
            allowed = np.maximum(PASSIVE_DESCENT_SPEED * dt, issued)
            if np.any(previous - heights > allowed + .002):
                delta = max(previous - heights) * 1000
                raise UnexpectedDescent(f"实测异常下行 {delta:.1f} mm / {dt*1000:.0f} ms")
        self.height_history.append((stamp, heights, self.sent_descent.copy()))

    def propose(self, pad, feedback: Feedback, now, dt):
        q = feedback.q
        if self.cartesian:
            measured_height = tool_heights(q)
            self.check_descent_feedback(feedback.received, measured_height)
        # Both original policies obtain the orientation from forward kinematics if needed.
        age = now - feedback.received
        new_position = self.last_position_stamp is None or feedback.received > self.last_position_stamp
        velocity = self.policy.step(pad, None, dt, measured_q=q, reference_q=self.execution.position,
                                    reference_may_advance=not self.cartesian or (new_position and 0 <= age <= POSITION_UPDATE_MAX_AGE))
        if self.policy.faulted:
            raise RuntimeError("手柄已断连或身份改变")
        diag = self.policy.diagnostics
        notice = diag.get("message","") if self.policy.pause or diag.get("constrained") or diag.get("limiting_joints") else ""
        if not self.policy.active:
            self.down_requested = False
            self.level_height = None
            gate = self.policy.gate if self.cartesian else self.policy
            self.reset()
            return None, "摇杆已回中，按住 LB 操作" if gate.neutral_seen else "请松开 LB 并让摇杆、扳机回中"
        if self.cartesian:
            axes = pad["axes"]
            vertical = axes["right_y"] * PROFILE["cartesian_mapping"]["input_directions"]["right_y"]
            down = vertical > 0.
            turning = bool(axes["right_x"] or any(pad["hat"]))
            if down:
                self.level_height = None
            elif self.level_height is None:
                self.level_height = measured_height.copy()
            else:
                self.level_height = np.maximum(self.level_height, measured_height)
            if not down and turning:
                self.level_height[1] = measured_height[1]
            released_down = self.down_requested and not down
            self.down_requested = down
            neutral = not turning and not any(axes[k] for k in ("left_x", "left_y", "right_y"))
            if released_down or neutral:
                self.reset()
                return None, "下降输入结束，保持当前实测位置" if released_down else notice
            if not 0 <= age <= PROFILE["feedback_max_age_s"]:
                raise ValueError("位置反馈时间无效或已过期")
            if not new_position or age > POSITION_UPDATE_MAX_AGE:
                # Returning the already validated target suppresses another MoveJ
                # and keeps the integrator from advancing over a feedback gap.
                return self.execution.guard.last_q, "等待新的位置反馈" if age > POSITION_UPDATE_MAX_AGE else notice
            self.last_position_stamp = feedback.received
        if self.policy.pause:
            self.reset()
            return None, notice
        if not np.any(velocity) and np.max(np.abs(self.execution.filtered_velocity)) < .0001:
            self.reset()
            return None, notice
        previous_q = self.execution.guard.last_q
        limit_step = None
        if self.cartesian:
            previous_height = measured_height if previous_q is None else tool_heights(previous_q)
            # piper_ws integrates from the last validated target in either
            # direction. A commanded descent must be able to cross the position
            # controller's small-target plateau even before the encoders move.
            speed = FINE_DESCENT_SPEED if pad["buttons"]["rb"] else DESCENT_SPEED
            lead = max(DESCENT_LEAD, speed * vertical * DESCENT_HORIZON) if down else DESCENT_LEAD
            floor = measured_height - lead
            if self.level_height is not None:
                count = 1 if turning else 2
                floor[:count] = np.maximum(floor[:count], self.level_height[:count] - DESCENT_LEAD)
            # Approach the height boundary at a speed the joints can shed,
            # including diagonal jogs with faster lateral joint motion.
            dt_step = min(dt, PERIOD)
            joint_braking_time = np.max(np.abs(self.execution.velocity)) / PROFILE["maximum_joint_acceleration_rad_s2"]
            if down:
                # Brake as the *reference lead* fills. If the measured arm
                # tracked the last target, absolute joint velocity is not the
                # speed at which the target is approaching the tracking limit.
                occupied = np.clip(np.max(measured_height - previous_height) / lead, 0., 1.)
                settling_time = PROFILE["execution_velocity_time_constant_s"] + 1.5*joint_braking_time
                brake_time = max(PERIOD, settling_time * (.4 + .6*occupied))
            else:
                brake_time = PROFILE["execution_velocity_time_constant_s"] + joint_braking_time
            if not down:
                speed = PASSIVE_DESCENT_SPEED
            tracking_floor = floor + (DESCENT_TRACKING_RESERVE if down else 0.)
            room = np.maximum(0., previous_height - tracking_floor)
            down_step = np.minimum(speed * dt_step, room * min(1., dt_step / brake_time))
            limit_step = partial(descent_step_scale, np.maximum(floor, previous_height - down_step))
        try:
            _, target, _ = self.execution.step(
                NAMES, velocity, feedback=feedback, now=now, stamp_age_s=now-pad["timestamp"],
                horizon_s=PERIOD, limit_step=limit_step)
        except (HeightReferenceLost, HoldForTracking) as exc:
            self.reset()
            return None, str(exc)
        if self.down_requested and previous_q is not None and np.array_equal(target, previous_q):
            notice = notice or "保持已下发的下降目标，等待机械臂跟随"
        return target, notice
