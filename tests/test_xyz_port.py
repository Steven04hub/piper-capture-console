import unittest
from unittest.mock import Mock, patch

import numpy as np

from capture.arm_model import arm_geometry
from capture.original_xyz import XYZSession
from piper_ws_original.servo_bridge.core import Feedback


class Replay:
    def __init__(self, hold=False):
        self.now = 100.
        self.output = Mock()
        self.session = XYZSession(self.output, arm_geometry(), hold, lambda: self.now)
        self.q = self.session.policy.home_q.copy()
        self.kin = self.session.policy.manual.kin
        self.origin = self.kin.forward(self.q)[:3, 3].copy()
        self.tick()

    def feedback(self):
        return Feedback(self.q.copy(), self.now, .035, True, True, "offline")

    def tick(self, axes=None, *, lb=False, fine=False, a=False, track=True, read=None, close_force=1.):
        self.now += .02
        pad = dict(instance="xinput:0", connected=True, timestamp=self.now,
                   buttons=dict(lb=lb, rb=fine, a=a, b=False), hat=(0,0),
                   axes=dict(left_x=0., left_y=0., right_x=0., right_y=0.,
                             left_trigger=0., right_trigger=0.) | (axes or {}))
        self.session.cycle(pad, self.feedback(), .02, read or self.feedback, close_force, lambda: None)
        if track and self.output.joint.called:
            raw, = self.output.joint.call_args.args
            self.q = np.deg2rad(np.array(raw)/1000.)
        return self.kin.forward(self.q)[:3, 3] - self.origin


class PortTests(unittest.TestCase):
    def test_close_sends_zero_width_once_per_press(self):
        arm = Replay()
        for _ in range(3):
            arm.tick({"left_trigger": .6}, lb=True)
        arm.output.gripper.assert_called_once_with(0, 1000)
        arm.tick()
        arm.tick({"left_trigger": .6}, lb=True, close_force=5.)
        self.assertEqual(arm.output.gripper.call_count, 2)
        arm.output.gripper.assert_called_with(0, 5000)

    def test_symmetric_z_in_both_gears_and_orientation_modes(self):
        for hold in (False, True):
            for fine in (False, True):
                speeds = []
                for sign in (-1, 1):
                    arm = Replay(hold)
                    # Test free-space symmetry away from J5's soft limit. The
                    # source's fixed home is near it when orientation is locked.
                    arm.q[4] = np.deg2rad(40.)
                    arm.tick()
                    for i in range(50):
                        position = arm.tick({"right_y": sign*.9}, lb=True, fine=fine)
                        if i == 14:
                            start = position.copy()
                    speeds.append(-sign*(position[2]-start[2])/.7)
                    arm.tick()
                    stopped = arm.output.joint.call_count
                    arm.tick()
                    self.assertEqual(stopped, arm.output.joint.call_count)
                    self.assertFalse(arm.session.writer.moved)
                self.assertGreater(min(speeds), .008)
                self.assertLess(max(speeds)/min(speeds), 1.20)

    def test_original_home_can_descend_continuously_with_orientation_lock(self):
        arm = Replay(hold=True)
        previous = 0.
        for _ in range(45):
            z = arm.tick({"right_y":.9}, lb=True)[2]
            self.assertLess(z, previous)
            previous = z
        self.assertLess(z, -.015)

    def test_reducing_down_input_then_releasing_holds_measured_pose(self):
        arm = Replay()
        for stick in [1.] * 30 + [.90, .73, .47, .41]:
            arm.tick({"right_y":stick, "right_x":-.23}, lb=True)
        measured = np.rint(np.rad2deg(arm.q)*1000).astype(int).tolist()
        arm.tick()
        arm.output.joint.assert_called_with(measured)
        self.assertIsNone(arm.session.execution.position)
        self.assertEqual({c[0] for c in arm.output.method_calls}, {"joint"})

    def test_stuck_plant_cannot_integrate_past_source_joint_tracking_limit(self):
        arm = Replay()
        with self.assertRaisesRegex(ValueError, "tracking-error"):
            for _ in range(400):
                arm.tick({"right_y":1.}, lb=True, track=False)
        for call in arm.output.joint.call_args_list:
            raw, = call.args
            self.assertLessEqual(np.max(abs(np.array(raw)/1000.-np.rad2deg(arm.q))), 4.+1e-8)

    def test_worker_rejects_newly_stale_feedback_before_sdk(self):
        arm = Replay()
        def stale():
            sample = arm.feedback()
            sample.received -= .2
            return sample
        with self.assertRaisesRegex(ValueError, "feedback"):
            arm.tick({"right_y":.9}, lb=True, read=stale)
        arm.output.joint.assert_not_called()

    def test_operator_stop_precedes_gamepad_cleanup(self):
        from piper_controls import Controller, Interrupted
        from capture.original_xyz import run_original_xyz
        from scipy.spatial.transform import Rotation
        host = Controller()
        replay = Replay()
        frame = replay.kin.forward(replay.q)
        pose = np.r_[frame[:3,3], Rotation.from_matrix(frame[:3,:3]).as_euler("xyz")]
        host.motion_feedback = Mock(return_value=(None, replay.q, pose))
        host.arm = Mock()
        order = []
        host.stop_arm = lambda: order.append("stop")
        with patch("capture.original_xyz.Pad") as pad:
            pad.return_value.poll.return_value = dict(id=1, buttons=dict(start=True))
            pad.return_value.close.side_effect = lambda: order.append("closed")
            with self.assertRaises(Interrupted) as stopped:
                run_original_xyz(host, candidate_factory=None)
        self.assertTrue(stopped.exception.stop_handled)
        self.assertEqual(order, ["stop", "closed"])
        host.arm.move_j.assert_not_called()

    def test_native_candidate_reaches_configured_speed_and_defaults_to_local(self):
        import inspect
        from capture.original_xyz import run_original_xyz
        self.assertIsNone(inspect.signature(run_original_xyz).parameters["candidate_factory"].default)
        arm = Replay(hold=False)
        arm.q[4] = np.deg2rad(40.)
        arm.tick()
        for i in range(45):
            pos = arm.tick({"right_y": 1.}, lb=True)
            if i == 14:
                start = pos.copy()
        speed = -(pos[2] - start[2]) / .6
        self.assertGreater(speed, .8 * arm.session.cfg["linear_speed_m_s"])

    def test_collision_guard_holds_and_allows_retreat_without_aborting(self):
        arm = Replay()
        for _ in range(5):
            arm.tick({"right_y": .8}, lb=True)
        self.assertTrue(arm.session.writer.moved)
        with patch.object(arm.session.geometry, "check_path", return_value="自碰撞余量受限：link4 / link6"):
            arm.tick({"right_y": .8}, lb=True)
        self.assertFalse(arm.session.writer.moved)
        self.assertIn("自碰撞余量受限", arm.session.notice)
        # Reversing once path clears resumes smoothly inside the same session.
        z_before = arm.kin.forward(arm.q)[2, 3]
        for _ in range(10):
            arm.tick({"right_y": -.8}, lb=True)
        self.assertGreater(arm.kin.forward(arm.q)[2, 3], z_before + .003)

    def test_worker_marks_moved_before_gripper_failure_and_preserves_estop_flag(self):
        from types import SimpleNamespace
        from scipy.spatial.transform import Rotation
        from piper_controls import Controller
        from capture.original_xyz import XYZOutputFault, run_original_xyz

        # 1) Gripper TX failure after joint TX must still leave worker.moved = True.
        arm = Replay()
        arm.output.gripper.side_effect = RuntimeError("gripper tx lost")
        with self.assertRaisesRegex(RuntimeError, "gripper tx lost"):
            arm.tick({"right_y": .5, "left_trigger": .8}, lb=True)
        self.assertTrue(arm.session.writer.moved)

        # 2) select_joint_control failure raises XYZOutputFault and keeps host.moving = True.
        host = Controller()
        frame = arm.kin.forward(arm.q)
        pose = np.r_[frame[:3, 3], Rotation.from_matrix(frame[:3, :3]).as_euler("xyz")]
        host.motion_feedback = Mock(return_value=(SimpleNamespace(mode_feedback=1), arm.q, pose))
        host.arm = Mock()
        host.arm.get_auto_set_motion_mode_enabled.return_value = True
        host.select_joint_control = Mock(side_effect=RuntimeError("mode ack timeout"))
        neutral = dict(id="xinput:0", name="Xbox", buttons=dict(lb=False, rb=False, a=False, b=False, x=False, y=False, back=False, start=False),
                       hat=(0, 0), axes=dict(left_x=0., left_y=0., right_x=0., right_y=0., left_trigger=0., right_trigger=0.))
        with patch("capture.original_xyz.Pad") as pad:
            pad.return_value.poll.return_value = neutral
            with self.assertRaises(XYZOutputFault):
                run_original_xyz(host)
        self.assertTrue(host.moving)

        # 3) Hold failure after moving raises XYZOutputFault and keeps host.moving = True.
        host2 = Controller()
        now = [100.]
        q_cur = arm.q.copy()
        def fb_fn():
            f = arm.kin.forward(q_cur)
            p = np.r_[f[:3, 3], Rotation.from_matrix(f[:3, :3]).as_euler("xyz")]
            return SimpleNamespace(mode_feedback=1), q_cur.copy(), p
        host2.motion_feedback = fb_fn
        host2.observations = SimpleNamespace(get_observation=lambda: dict(
            state=[*np.degrees(q_cur), .035], feedback_monotonic=now[0], joints_monotonic=now[0]))
        host2.arm = Mock()
        host2.arm.get_auto_set_motion_mode_enabled.return_value = True
        host2.select_joint_control = Mock()
        moves = [0]
        def move_j(target):
            moves[0] += 1
            if moves[0] >= 3:
                raise RuntimeError("can tx failed during hold")
            q_cur[:] = target
        host2.arm.move_j.side_effect = move_j
        active = dict(neutral, buttons=dict(neutral["buttons"], lb=True),
                      axes=dict(neutral["axes"], right_y=.8))
        seq = [neutral, neutral, active, active, None]
        def poll(_):
            now[0] += .02
            return seq.pop(0) if seq else None
        with (patch("capture.original_xyz.Pad") as pad,
              patch("capture.original_xyz.perf_counter", side_effect=lambda: now[0]),
              patch("capture.original_xyz.sleep")):
            pad.return_value.poll.side_effect = poll
            with self.assertRaises(XYZOutputFault):
                run_original_xyz(host2)
        self.assertTrue(host2.moving)
