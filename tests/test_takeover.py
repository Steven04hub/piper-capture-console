"""Exercise the installed PiPER encoder with an in-memory CAN transport."""
from dataclasses import replace
from math import radians
from struct import unpack
from unittest import TestCase, mock

from piper_controls import Controller, Interrupted, Reading, takeover_pose_blocker
from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config


class TakeoverTests(TestCase):
    def setUp(self):
        self.worker = Controller()
        self.now = 100.
        self.frames = []
        self.state = Reading(2, 0, "NORMAL", 2, 0, "MOVE_J", 0, (True,)*6,
                             tuple(map(radians, [4, -.2, .3, -1, 2, 3])), (0.,)*6, self.now)
        arm = self.worker.arm = AgxArmFactory.create_arm(create_agx_arm_config(
            robot=ArmModel.PIPER, firmeware_version=PiperFW.V183,
            interface="socketcan", channel=self._testMethodName))
        transport = mock.Mock()
        transport.send.side_effect = self.send_frame
        self.enterContext(mock.patch.object(arm._ctx, "get_comm", return_value=transport))
        self.enterContext(mock.patch.object(arm, "get_joints_enable_status_list",
                                            side_effect=lambda: list(self.state.enabled)))
        self.enterContext(mock.patch("piper_controls.time", side_effect=lambda: self.now))
        self.enterContext(mock.patch("piper_controls.monotonic", side_effect=lambda: self.now))
        self.enterContext(mock.patch("piper_controls.sleep", side_effect=self.advance))
        self.worker.tick = self.sample
        self.oldest = lambda: self.now

    def advance(self, duration):
        self.now += duration

    def sample(self):
        self.worker.clock.status_stamp = self.now
        self.worker.clock.oldest_packet_stamp = self.oldest()
        return self.state

    def send_frame(self, frame):
        self.frames.append((frame.arbitration_id, bytes(frame.data)))
        if frame.arbitration_id == 0x151:
            self.state = replace(self.state, ctrl=frame.data[0])
        if frame.arbitration_id == 0x471:
            self.state = replace(self.state, enabled=(True,)*6)

    def run_takeover(self):
        self.worker.execute("takeover", 30, 5)

    def test_end_record_holds_measured_angles_before_can(self):
        self.run_takeover()
        self.assertEqual([i for i,_ in self.frames], [0x151, 0x155, 0x156, 0x157, 0x151])
        self.assertEqual(self.frames[0][1][:3], bytes([0,1,5]))
        self.assertEqual(self.frames[-1][1][:3], bytes([1,1,5]))
        axes = [q for _,data in self.frames[1:4] for q in unpack(">ii", data)]
        self.assertEqual(axes, [4000, 0, 0, -1000, 2000, 3000])
        self.assertTrue(self.state.ready)
        self.assertTrue(self.worker.arm.get_auto_set_motion_mode_enabled())
        self.assertFalse(self.worker.moving)
        self.run_takeover()
        self.assertEqual(len(self.frames), 5)

    def test_resume_standby_and_enable_after_can_confirmation(self):
        self.state = replace(self.state, ctrl=0, enabled=(False,)*6)
        self.assertFalse(self.state.can_enable)
        self.assertTrue(self.state.can_takeover)
        self.run_takeover()
        self.assertEqual([i for i,_ in self.frames], [0x155, 0x156, 0x157, 0x151, 0x471])
        self.assertTrue(self.state.ready)

    def test_teaching_handoff_preserves_nonzero_posture(self):
        angles = [35, 80, -70, 25, 35, -45]
        self.state = replace(self.state, joints=tuple(map(radians, angles)))
        self.assertEqual(takeover_pose_blocker(
            self.state, self.worker.arm.get_config()["joint_limits"]), "")
        self.run_takeover()
        axes = [q for ident,data in self.frames if ident in (0x155, 0x156, 0x157)
                for q in unpack(">ii", data)]
        self.assertEqual(axes, [angle*1000 for angle in angles])
        self.assertTrue(self.state.ready)

    def set_unloaded(self, **changes):
        self.state = replace(self.state, ctrl=0, teach=0, motion=1, enabled=(False,)*6,
                             joints=(0.,)*6)
        self.state = replace(self.state, **changes)

    def test_reset_with_unreached_old_target_restages_before_enable(self):
        angles = [35, 80, -70, 25, 35, -45]
        self.set_unloaded(joints=tuple(map(radians, angles)))
        def receive(frame):
            self.send_frame(frame)
            if frame.arbitration_id == 0x157 and self.state.ctrl == 1:
                self.state = replace(self.state, motion=0)
        self.worker.arm._ctx.get_comm().send.side_effect = receive
        self.assertFalse(self.state.can_enable)
        self.run_takeover()
        self.assertEqual([i for i,_ in self.frames],
                         [0x155, 0x156, 0x157, 0x151, 0x155, 0x156, 0x157, 0x471])
        axes = [q for ident,data in self.frames if ident in (0x155, 0x156, 0x157)
                for q in unpack(">ii", data)]
        self.assertEqual(axes, [angle*1000 for angle in angles]*2)
        self.assertTrue(self.state.ready)

    def test_unconfirmed_new_hold_never_enables_and_can_be_retried(self):
        self.set_unloaded()
        with self.assertRaisesRegex(RuntimeError, "当前保持目标"):
            self.run_takeover()
        self.assertTrue(self.state.unloaded_recovery)
        self.assertFalse(self.worker.moving)
        self.frames.clear()
        with self.assertRaisesRegex(RuntimeError, "当前保持目标"):
            self.run_takeover()
        self.assertEqual([i for i,_ in self.frames], [0x155, 0x156, 0x157])

    def test_observed_out_of_range_posture_explained_before_tx(self):
        self.set_unloaded(joints=tuple(map(radians, [-1.32,-1.85,2.26,-6.18,25.63,1.24])))
        reason = takeover_pose_blocker(self.state, self.worker.arm.get_config()["joint_limits"])
        for joint in ("J2", "J3"):
            self.assertIn(joint, reason)
        self.assertNotIn("J5", reason)
        with self.assertRaisesRegex(RuntimeError, "保持范围"):
            self.run_takeover()
        self.assertEqual(self.frames, [])

    def test_unloaded_recovery_requires_distinct_stable_samples(self):
        self.set_unloaded()
        self.oldest = lambda: 100.02
        with self.assertRaisesRegex(RuntimeError, "连续的新反馈"):
            self.run_takeover()
        self.oldest = lambda: self.now
        initial = self.state
        self.worker.tick = lambda: (replace(self.sample(), pose=(0.,0.,-.002,0.,0.,0.))
                                    if self.now > 102.3 else initial)
        with self.assertRaisesRegex(RuntimeError, "实测位置不稳定"):
            self.run_takeover()
        self.assertEqual(self.frames, [])

    def test_no_recovery_from_unknown_motion_teaching_or_partial_power(self):
        for changes in (dict(health=1), dict(err=2), dict(teach=1), dict(ctrl=2),
                        dict(enabled=(True,)+(False,)*5), dict(motion=255)):
            with self.subTest(changes=changes):
                self.set_unloaded(**changes)
                self.assertFalse(self.state.can_takeover)
                with self.assertRaises(RuntimeError):
                    self.run_takeover()
        self.assertEqual(self.frames, [])

    def test_drive_enables_unexpectedly_during_mode_switch(self):
        self.set_unloaded()
        def receive(frame):
            self.send_frame(frame)
            if frame.arbitration_id == 0x151:
                self.state = replace(self.state, enabled=(True,)+(False,)*5)
        self.worker.arm._ctx.get_comm().send.side_effect = receive
        with self.assertRaisesRegex(RuntimeError, "使能或故障状态改变"):
            self.run_takeover()
        self.assertEqual([i for i,_ in self.frames], [0x155, 0x156, 0x157, 0x151])

    def test_blocked_button_explains_without_submitting_and_recovers_on_new_reading(self):
        from piper_gui import Panel
        panel = Panel.__new__(Panel)
        panel.worker = self.worker
        panel.capture_panel = None
        panel.quitting = False
        panel.root = None
        self.worker.joint_limits = self.worker.arm.get_config()["joint_limits"]
        self.set_unloaded(joints=tuple(map(radians, [0, -1.85, 2.26, 0, 25.63, 0])))
        self.worker.reading = self.state
        with (mock.patch("piper_gui.monotonic", side_effect=lambda: self.now),
              mock.patch("piper_gui.messagebox.showinfo") as explain,
              mock.patch.object(panel, "action") as action):
            panel.takeover_clicked()
            self.assertIn("J2", explain.call_args.args[1])
            action.assert_not_called()
            self.worker.reading = replace(self.state,
                joints=tuple(map(radians, [35, 80, -70, 25, 35, -45])))
            self.assertTrue(panel.takeover_available())
            panel.takeover_clicked()
            action.assert_called_once_with("takeover", parent=None)
            self.now += 1
            self.assertFalse(panel.takeover_available())

    def test_ineligible_states_send_nothing(self):
        original = self.state
        for changes in (dict(teach=1), dict(teach=3), dict(health=1), dict(err=1), dict(motion=1),
                        dict(joints=(0.,0.,radians(35),0.,0.,0.)),
                        dict(joints=(0.,radians(-1),0.,0.,0.,0.))):
            with self.subTest(changes=changes):
                self.state = replace(original, **changes)
                with self.assertRaises(RuntimeError):
                    self.run_takeover()
        self.assertEqual(self.frames, [])

    def test_stale_standby_feedback_blocks_can_switch(self):
        self.oldest = lambda: 100. if self.frames else self.now
        with self.assertRaisesRegex(RuntimeError, "待机确认"):
            self.run_takeover()
        self.assertEqual([i for i,_ in self.frames], [0x151])
        self.assertFalse(self.worker.moving)
        self.assertTrue(self.worker.arm.get_auto_set_motion_mode_enabled())

    def test_stale_can_feedback_cannot_claim_success(self):
        self.oldest = lambda: 100. if self.state.ctrl == 1 else self.now
        with self.assertRaisesRegex(RuntimeError, "CAN 控制确认"):
            self.run_takeover()
        self.assertTrue(self.worker.moving)  # Worker handles uncertain control after TX.
        self.assertTrue(self.worker.arm.get_auto_set_motion_mode_enabled())

    def assert_standby_aborted(self, **changes):
        def sample():
            r = self.sample()
            return replace(r, **changes) if self.frames else r
        self.worker.tick = sample
        with self.assertRaises(RuntimeError):
            self.run_takeover()
        self.assertEqual([i for i,_ in self.frames], [0x151])
        self.assertTrue(self.worker.arm.get_auto_set_motion_mode_enabled())

    def test_teaching_resumed_in_standby(self):
        self.assert_standby_aborted(teach=1)

    def test_support_shifted_in_standby(self):
        self.assert_standby_aborted(joints=(0.,)*6)

    def test_stop_during_standby(self):
        def sample():
            if self.frames:
                self.worker.stop_requested.set()
            return self.sample()
        self.worker.tick = sample
        with self.assertRaises(Interrupted):
            self.run_takeover()
        self.assertEqual([i for i,_ in self.frames], [0x151])
        self.assertTrue(self.worker.arm.get_auto_set_motion_mode_enabled())
