from collections import deque
from struct import unpack
from time import perf_counter as monotonic, time
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
from scipy.spatial.transform import Rotation

from capture.arm_model import arm_geometry
from capture.jog import (DESCENT_LEAD, DESCENT_SPEED, DESCENT_TRACKING_RESERVE, FINE_DESCENT_SPEED, KIN, PASSIVE_DESCENT_SPEED,
                         PERIOD, PROFILE, HeightReferenceLost, Jog, UnexpectedDescent, check_flange, descent_step_scale, start_reason,
                         DESCENT_HORIZON, tool_heights, work_pose)
from capture.piper_ws.servo_bridge.core import Feedback, sdk_units
from capture.teleop import run_pad
from demo_pyagxarm import DEMO_JOINT_POSE, read_snapshot
from piper_controls import Controller, Interrupted, reading_from
from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config
from pyAgxArm.protocols.can_protocol.msgs.piper.default.feedback.arm_feedback_status import ArmMsgFeedbackStatus


def sample(lb=False, rb=False, axes=None, **keys):
    values = dict.fromkeys(("left_x","left_y","right_x","right_y","left_trigger","right_trigger"), 0.)
    values.update(axes or {})
    buttons = dict.fromkeys(("lb","rb","a","b","x","y","back","start"), False)
    buttons.update(keys, lb=lb, rb=rb)
    return dict(id=1, instance=1, connected=True, name="Xbox test", axes=values, buttons=buttons, hat=[0,0])


def step(jog, q, state, tick, age=0.):
    now = 100. + tick * PERIOD
    fb = Feedback(q.copy(), now-age, .035, True, True, "test")
    previous = jog.execution.guard.last_q
    target, _ = jog.propose(dict(state, timestamp=now), fb, now, PERIOD)
    if jog.cartesian and target is not None:
        jog.note_sent_target(q if previous is None else previous, target)
    return target


def flange(q):
    frame = KIN.forward(q)
    return np.r_[frame[:3,3], Rotation.from_matrix(frame[:3,:3]).as_euler("xyz")]


class JogTests(TestCase):
    def test_source_work_poses_and_zero(self):
        self.assertTrue(start_reason(np.zeros(6),False))
        self.assertTrue(start_reason(np.zeros(6),True))
        self.assertTrue(start_reason(DEMO_JOINT_POSE,True))
        for pose in (work_pose(True),work_pose(False)):
            self.assertFalse(start_reason(pose,True))
            self.assertFalse(arm_geometry().check_path((0.,)*6,pose,.035))
        q = work_pose(True)
        check_flange(q,flange(q))
        wrong = flange(q)
        wrong[2] -= .02
        with self.assertRaises(ValueError):
            check_flange(q,wrong)

    def test_zero_outward_block_and_inward_retreat(self):
        jog, q = Jog(False), np.zeros(6)
        step(jog,q,sample(),0)
        for i in range(1,10):
            self.assertIsNone(step(jog,q,sample(True,axes={"left_y":-1.}),i))
        for i in range(10,50):
            q = step(jog,q,sample(True,axes={"left_y":1.,"right_y":-1.}),i)
        self.assertGreater(q[1],np.radians(7))
        self.assertLess(q[2],-np.radians(7))
        self.assertIsNone(step(jog,q,sample(),50))

    def test_xyz_axes_and_fine_speed(self):
        for hold in (False,True):
            for index,axis in enumerate(("left_y","left_x","right_y")):
                distances = []
                for fine in (False,True):
                    jog, q = Jog(True,hold), work_pose(True)
                    initial = flange(q)
                    step(jog,q,sample(),0)
                    for i in range(1,46):
                        target = step(jog,q,sample(True,fine,{axis:-.7}),i)
                        if target is not None:
                            self.assertLess(np.max(abs(target-q)),.9*PERIOD)
                            q = target
                    delta = flange(q)[:3]-initial[:3]
                    self.assertGreater(delta[index],.006,(hold,axis,fine,delta))
                    self.assertLess(np.linalg.norm(np.delete(delta,index)),.003)
                    distances.append(delta[index])
                    if hold:
                        change = Rotation.from_euler("xyz",initial[3:]).inv()*Rotation.from_euler("xyz",flange(q)[3:])
                        self.assertLess(change.magnitude(),np.radians(2))
                self.assertLess(distances[1],distances[0]*.8)

    def test_xyz_descent_speed_lead_and_release_for_both_modes(self):
        for hold in (False, True):
            q = work_pose(True)
            jog = Jog(True, hold)
            start = tool_heights(q)
            step(jog, q, sample(), 0)
            for i in range(1, 71):
                target = step(jog, q, sample(True, axes={"right_y": 1.}), i)
                if target is not None:
                    self.assertTrue(np.all(tool_heights(q) - tool_heights(target) <= DESCENT_SPEED*PERIOD + 1e-9))
                    q = target
            self.assertGreater(start[0] - tool_heights(q)[0], .005)
            self.assertIsNone(step(jog, q, sample(True, a=True), 71))
            self.assertIsNone(jog.execution.position)
            for i in range(72, 79):
                self.assertIsNone(step(jog, q, sample(True, a=True), i))

            # A stuck mechanism must retain one bounded target until feedback advances.
            for i in range(79, 159):
                target = step(jog, q, sample(True, axes={"right_y": 1.}), i)
                self.assertIsNotNone(target)
                self.assertTrue(np.all(tool_heights(q)-tool_heights(target) <= DESCENT_SPEED*DESCENT_HORIZON + 1e-9))
                if i == 150:
                    held = target.copy()
            np.testing.assert_array_equal(target, held)
            # Reversing the stick first cancels descent, then starts up from measured q.
            up = sample(True, axes={"right_y": -1.})
            self.assertIsNone(step(jog, q, up, 159))
            for i in range(160, 169):
                target = step(jog, q, up, i)
                self.assertIsNotNone(target)
                self.assertGreaterEqual(tool_heights(target)[0], tool_heights(q)[0] - 1e-8)
                q = target

    def test_descent_with_delayed_tracking_preserves_inflight_goals(self):
        for hold in (False, True):
            for axes in ({"right_y": .92}, {"right_y": 1., "left_y": .7}):
                with self.subTest(hold=hold, axes=axes):
                    jog, q = Jog(True, hold), work_pose(True)
                    start = tool_heights(q)
                    prev = start
                    # Three cycles of delay and a first-order response to the encoded target.
                    queue = deque([q.copy()] * 4, maxlen=4)
                    step(jog, q, sample(), 0)
                    for i in range(1, 116):
                        target = step(jog, q, sample(True, axes=axes), i)
                        self.assertIsNotNone(target, f"in-flight target cancelled at tick {i}")
                        heights = tool_heights(target)
                        self.assertTrue(np.all(prev - heights <= DESCENT_SPEED * PERIOD + 1e-9))
                        lead = max(DESCENT_LEAD, DESCENT_SPEED * DESCENT_HORIZON * axes["right_y"])
                        self.assertTrue(np.all(tool_heights(q) - heights <= lead + 1e-9))
                        queue.append(target.copy())
                        q = q + .08 * (queue[0] - q)
                        prev = heights
                    self.assertTrue(np.all(start - tool_heights(q) > .004))
                    self.assertIsNone(step(jog, q, sample(), 116))
                    self.assertIsNone(jog.execution.position)

    def test_descent_starts_across_small_target_deadband_and_keeps_advancing(self):
        # Reproduce the real trace where a ~0.73 mm target never elicited
        # movement. This is a synthetic deadband, not a firmware specification.
        for fine in (False, True):
            jog, q = Jog(True), work_pose(True)
            start = tool_heights(q)
            speed = FINE_DESCENT_SPEED if fine else DESCENT_SPEED
            step(jog, q, sample(), 0)
            for tick in range(1, 76):
                target = step(jog, q, sample(True, fine, {"right_y": 1.}), tick)
                self.assertIsNotNone(target)
                lead = tool_heights(q) - tool_heights(target)
                self.assertTrue(np.all(lead <= speed * DESCENT_HORIZON + 1e-9))
                if np.max(lead) >= .0014:
                    q = q + .23 * (target - q)
            self.assertGreater(np.min(start - tool_heights(q)), speed*.55)
            self.assertIsNone(step(jog, q, sample(), 76))

    def test_small_encoder_rebound_keeps_descent_continuous_inside_hard_limit(self):
        jog, q = Jog(True), work_pose(True)
        down = sample(True, axes={"right_y": 1.})
        step(jog, q, sample(), 0)
        for tick in range(1, 41):
            parked = step(jog, q, down, tick)
        # Repeat the near-boundary upward encoder ripple seen during a pull.
        # A fixed measured arm cannot accumulate further downward commands.
        up = q + .012 * (q - parked)
        for tick in range(41, 71):
            measured = up if tick % 2 else q
            goal = step(jog, measured, down, tick)
            self.assertIsNotNone(goal)
            np.testing.assert_array_equal(goal, parked)
            self.assertTrue(np.all(tool_heights(measured) - tool_heights(goal) <= DESCENT_SPEED*DESCENT_HORIZON + 1e-9))
        # A larger change really breaches the hard floor: request a measured hold.
        self.assertIsNone(step(jog, q + .4 * (q - parked), down, 71))

    def test_clips_wrist_rotation_at_the_encoded_fingertip_height(self):
        q = work_pose(True)
        delta = np.zeros(6)
        delta[4] = .005
        height = tool_heights(q)
        max_step = PASSIVE_DESCENT_SPEED * PERIOD
        original_drop = height - tool_heights(q + delta)
        self.assertLess(original_drop[0], max_step)
        self.assertGreater(original_drop[1], max_step)
        scale = descent_step_scale(height - max_step, q, delta)
        encoded = np.radians(np.array(sdk_units(q + scale * delta)) / 1000.)
        drop = height - tool_heights(encoded)
        self.assertGreater(drop[1], .9 * max_step)
        self.assertTrue(np.all(drop <= max_step + 1e-9))
        with self.assertRaises(HeightReferenceLost):
            descent_step_scale(height + DESCENT_LEAD, q, delta)

    def test_full_stick_down_gears_and_live_gear_change(self):
        for lock in (False, True):
            jog, q = Jog(True, lock), work_pose(True)
            step(jog, q, sample(), 0)
            for start_tick, fine, speed in ((1, False, DESCENT_SPEED), (51, True, FINE_DESCENT_SPEED),
                                            (101, False, DESCENT_SPEED)):
                initial = tool_heights(q)
                for tick in range(start_tick, start_tick + 50):
                    target = step(jog, q, sample(True, fine, {"right_y": 1.}), tick)
                    if fine and tick == start_tick and target is None:
                        # A high-to-low gear change can require one measured hold
                        # to meet both the tighter step and acceleration limits.
                        self.assertIsNone(jog.execution.position)
                        continue
                    self.assertIsNotNone(target)
                    drop = tool_heights(q) - tool_heights(target)
                    self.assertTrue(np.all(drop <= speed * PERIOD + 1e-9))
                    q = target
                travel = initial - tool_heights(q)
                self.assertTrue(np.all(travel >= .75 * speed * 50 * PERIOD), travel)
            self.assertIsNone(step(jog, q, sample(), 151))

    def test_translation_speeds_match_with_same_stick_in_each_direction(self):
        for fine in (False, True):
            speeds = []
            for axis, coordinate in (("left_y", 0), ("left_x", 1), ("right_y", 2)):
                for sign in (-1., 1.):
                    jog, q = Jog(True), work_pose(True)
                    step(jog, q, sample(), 0)
                    for tick in range(1, 46):
                        q = step(jog, q, sample(True, fine, {axis: sign * .9}), tick)
                        self.assertIsNotNone(q)
                        if tick == 15:
                            initial = flange(q)[coordinate]
                    speeds.append(abs(flange(q)[coordinate] - initial) / (30*PERIOD))
            requested = .9 * (FINE_DESCENT_SPEED if fine else DESCENT_SPEED)
            self.assertTrue(np.allclose(speeds, requested, rtol=.1), speeds)

    def test_faster_descent_requires_sent_targets_for_each_tool_point(self):
        q = work_pose(True)
        heights = tool_heights(q)
        changed = q.copy()
        changed[2] += .012
        # 3.6 mm in 120 ms sits between the passive threshold (3.2 mm with
        # tolerance) and the maximum threshold during a commanded normal descent.
        observed = heights - .0036
        for requested, sent in ((False, True), (True, False), (True, True)):
            jog = Jog(True)
            jog.check_descent_feedback(50., heights)
            jog.down_requested = requested
            if sent:
                jog.note_sent_target(q, changed)
            if requested and sent:
                jog.check_descent_feedback(50.12, observed)
            else:
                with self.assertRaises(UnexpectedDescent):
                    jog.check_descent_feedback(50.12, observed)
        jog = Jog(True)
        jog.check_descent_feedback(50., heights)
        jog.down_requested = True
        changed = q.copy()
        changed[4] += .035
        jog.note_sent_target(q, changed)  # wrist rotation moves the fingertips farther than the flange
        with self.assertRaises(UnexpectedDescent):
            jog.check_descent_feedback(50.12, np.array([observed[0], heights[1]]))

    def test_repeat_feedback_and_late_new_packet_do_not_advance_xyz(self):
        q = work_pose(True)
        jog = Jog(True)
        step(jog, q, sample(), 0)
        command = sample(True, axes={"right_y": .85})
        target = step(jog, q, command, 1)
        self.assertIsNotNone(target)
        expected = jog.execution.position.copy()
        for now, stamp in ((100.04, 100.02), (100.06, 100.02), (100.10, 100.04)):
            feedback = Feedback(q.copy(), stamp, .035, True, True)
            actual, _ = jog.propose(dict(command, timestamp=now), feedback, now, PERIOD)
            np.testing.assert_array_equal(actual, target)
            np.testing.assert_array_equal(jog.execution.position, expected)
        resumed = step(jog, q, command, 6)
        self.assertIsNotNone(resumed)
        self.assertLessEqual(max(tool_heights(target)-tool_heights(resumed)), DESCENT_SPEED*PERIOD + 1e-9)

    def test_fast_measured_descent_trips_even_on_neutral_input(self):
        # Measured endpoints of the 21:08 descent, compressed into an 80 ms feedback gap.
        q0 = np.array([.09765117, 1.92794305, -1.28335805, -.15201818, .73787285, .3024132])
        q1 = np.array([.09765117, 1.93811832, -1.27203087, -.1558579, .71600387, .30866148])
        jog = Jog(True)
        step(jog, q0, sample(), 0)
        with self.assertRaisesRegex(UnexpectedDescent, "实测异常下行"):
            step(jog, q1, sample(), 4)

    def test_stale_and_stuck_feedback(self):
        q, jog = work_pose(False), Jog(False)
        step(jog,q,sample(),0)
        with self.assertRaisesRegex(ValueError,"feedback"):
            step(jog,q,sample(True,axes={"left_x":1.}),1,age=.2)
        with self.assertRaisesRegex(ValueError,"tracking-error"):
            for i in range(2,180):
                target = step(jog,q,sample(True,axes={"left_x":1.}),i)
                if target is not None:
                    self.assertLessEqual(np.max(abs(target-q)),np.radians(PROFILE["maximum_tracking_error_deg"]))

    def test_source_mesh_collision(self):
        q = np.radians([20.448,93.164,-19.413,34.865,67.399,43.568])
        self.assertTrue(arm_geometry().check_path(work_pose(True),q,.035))
        self.assertTrue(arm_geometry().check_path(q,q,.035))

    def test_explicit_prepare_only(self):
        for xyz in (False,True):
            c = Controller()
            c.arm = mock.Mock()
            target = work_pose(xyz)
            c.tick = lambda: SimpleNamespace(ready=True,mode="MOVE_J",joints=(0.,)*6)
            c.observations = mock.Mock()
            c.observations.get_observation.return_value = dict(state=[0.]*6+[.035])
            action = "pad_prepare_xyz" if xyz else "pad_prepare"
            with mock.patch("piper_controls.run_step") as move:
                c.execute(action,30,5)
                c.arm.set_speed_percent.assert_called_once_with(5)
                np.testing.assert_allclose(move.call_args.args[2],target)
                self.assertEqual(move.call_args.args[1],"j")
                self.assertEqual(move.call_args.kwargs["timeout"],120)
                c.tick = lambda: SimpleNamespace(ready=True,joints=target)
                c.execute(action,30,5)
                move.assert_called_once()


class FakeArm:
    def __init__(self,q):
        self.q = q.copy()
        self.calls = []
        self.auto = True
        self.mode = 2
        self.width = .035

    def move_j(self,q):
        self.calls.append(("joint", list(q)))
        self.q = np.array(q, dtype=float)

    def set_speed_percent(self,speed):
        self.calls.append(("speed",speed))
        self.mode = 0xFF

    def get_arm_status(self):
        return SimpleNamespace(timestamp=time(), msg=SimpleNamespace(mode_feedback=self.mode))

    def set_motion_mode(self,mode):
        assert mode == "j"
        self.calls.append(("mode",mode))
        self.mode = 1

    def get_auto_set_motion_mode_enabled(self):
        return self.auto

    def set_auto_set_motion_mode_enabled(self,value):
        self.auto = value

    def move_gripper_m(self,width,force):
        self.calls.append(("gripper",width))
        self.width = width

    def get_observation(self):
        return dict(state=[*np.degrees(self.q),self.width],feedback_monotonic=monotonic())


class TeleopTests(TestCase):
    def test_xyz_output_fault_aborts_current_action(self):
        c = Controller()
        c.tick = mock.Mock(return_value=SimpleNamespace(ready=True))
        from capture.original_xyz import XYZOutputFault
        with mock.patch("capture.original_xyz.run_original_xyz", side_effect=XYZOutputFault("保持失败")):
            with self.assertRaises(XYZOutputFault):
                c.execute("pad_xyz", 30, 5)

    def test_variable_input_latency_does_not_bunch_joint_updates(self):
        c = Controller()
        arm = FakeArm(work_pose(False))
        arm.mode = 1
        c.arm = c.gripper = arm
        c.select_joint_control = mock.Mock()
        c.motion_feedback = lambda: (SimpleNamespace(mode_feedback=1), arm.q, flange(arm.q))
        now = 100.
        def advance(seconds):
            nonlocal now
            now += seconds
        c.observations = SimpleNamespace(get_observation=lambda: dict(
            state=[*np.degrees(arm.q), arm.width], feedback_monotonic=now))
        states = [sample(), sample()] + [sample(True,axes={"left_x": .5}) for _ in range(12)]
        def poll(_):
            if not states:
                c.pad_exit.set()
                return sample()
            # Mirror the observed slow read immediately followed by a fast one.
            advance(.016 if len(states) % 2 else .001)
            return states.pop(0)
        evaluated = []
        propose = Jog.propose
        def observe(jog, state, feedback, when, dt):
            evaluated.append(when)
            return propose(jog, state, feedback, when, dt)
        with (mock.patch("capture.teleop.monotonic", side_effect=lambda: now),
              mock.patch("capture.teleop.sleep", side_effect=advance),
              mock.patch("capture.teleop.Pad") as pad,
              mock.patch.object(Jog, "propose", new=observe)):
            pad.return_value.poll.side_effect = poll
            run_pad(c)
        self.assertGreater(len(evaluated), 10)
        self.assertGreaterEqual(min(np.diff(evaluated)), PERIOD-1e-8)
        self.assertTrue(any(k == "joint" for k, _ in arm.calls))
        self.assertFalse(c.moving)

    def test_end_record_latched_after_can_handoff(self):
        arm = mock.Mock()
        def packet(msg):
            return SimpleNamespace(timestamp=time(), msg=msg)
        arm.get_joint_angles.side_effect = arm.get_flange_pose.side_effect = lambda: packet([0.] * 6)
        arm.get_driver_states.side_effect = lambda i: packet(SimpleNamespace(
            foc_status=SimpleNamespace(driver_enable_status=True)))
        for ctrl, teach, health, ready in ((1,2,0,True),(1,0,0,True),(2,2,0,False),
                                            (1,1,0,False),(1,3,0,False),(1,2,1,False)):
            with self.subTest(ctrl=ctrl, teach=teach, health=health):
                arm.get_arm_status.side_effect = lambda: packet(ArmMsgFeedbackStatus(
                    ctrl_mode=ctrl, arm_status=health, mode_feedback=1, teach_status=teach))
                self.assertEqual(reading_from(read_snapshot(arm)).ready, ready)
                if ready:
                    read_snapshot(arm, moving=True)
                else:
                    with self.assertRaises(RuntimeError):
                        read_snapshot(arm, moving=True)

    def test_input_handoff_deadman_gripper_and_keys(self):
        xyz = False
        c = Controller()
        initial = work_pose(xyz)
        arm = FakeArm(initial)
        c.arm = c.observations = c.gripper = arm
        c.motion_feedback = lambda:(SimpleNamespace(mode_feedback=arm.mode),arm.q,flange(arm.q))
        active = lambda:sample(True,axes={"right_y":-.7})
        states = [active(),active(),sample(),active(),*[active() for _ in range(18)],
                  sample(True,b=True),sample(x=True),sample(),sample(y=True),sample(),sample(back=True),sample()]
        history = []
        def poll(_):
            history.append(len(arm.calls))
            if states:
                return states.pop(0)
            c.pad_exit.set()
            return active()  # A simultaneous GUI stop takes precedence.
        with mock.patch("capture.teleop.Pad") as pad:
            pad.return_value.poll.side_effect = poll
            run_pad(c,cartesian=xyz)
        self.assertTrue(arm.auto)
        self.assertFalse(c.moving)
        self.assertEqual(history[:4],[0]*4)
        self.assertEqual(history[-4:],[len(arm.calls)]*4)
        positions = [q for kind,q in arm.calls if kind=="joint"]
        self.assertGreater(len(positions),10)
        np.testing.assert_allclose(positions[0],initial)
        self.assertFalse(np.allclose(positions[-1],initial))
        np.testing.assert_allclose(positions[-1],positions[-2])
        self.assertEqual([x for x in arm.calls if x[0]=="mode"],[("mode","j")])
        self.assertGreater(arm.width,.035)
        events = []
        while not c.events.empty():
            event,value = c.events.get()
            if event=="pad_key":
                events.append(value)
        self.assertEqual(events,["record","success","failure"])

    def test_grip_force_latches_per_squeeze_and_opening_stops_at_feedback(self):
        c = Controller()
        plant = FakeArm(work_pose(False))
        c.arm = c.observations = plant
        c.motion_feedback = lambda: (plant.get_arm_status().msg, plant.q, flange(plant.q))
        sdk = AgxArmFactory.create_arm(create_agx_arm_config(
            robot=ArmModel.PIPER, firmeware_version=PiperFW.V183,
            interface="socketcan", channel="offline-gripper-test"))
        c.gripper = sdk.init_effector(sdk.OPTIONS.EFFECTOR.AGX_GRIPPER)
        frames = []
        def receive(frame):
            self.assertEqual(frame.arbitration_id, 0x159)
            width_um, force_mn, mode, zero = unpack(">ihBB", bytes(frame.data))
            self.assertEqual((mode, zero), (1, 0))
            frames.append((width_um, force_mn))

        # An object prevents the measured aperture from following the closing target.
        observed_um = round(plant.width * 1e6)
        states = [sample(), sample(), sample(True, a=True), sample(True, a=True), sample(True),
                  sample(), sample(True, axes={"left_trigger": .6}), sample(), sample(True, b=True),
                  sample(True), sample()]
        calls_before_poll = []
        def poll(_):
            calls_before_poll.append(len(frames))
            if len(calls_before_poll) == 4:
                c.next_grip_force_n = 5.0
            if states:
                return states.pop(0)
            c.pad_exit.set()
            return sample()

        with (mock.patch.object(sdk._ctx, "get_comm", return_value=SimpleNamespace(send=receive)),
              mock.patch("capture.teleop.Pad") as pad):
            pad.return_value.poll.side_effect = poll
            run_pad(c)
        self.assertEqual(calls_before_poll, [0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 4, 4])
        self.assertEqual(frames[:2], [(0, 1000), (0, 5000)])
        self.assertEqual([force for _, force in frames[-2:]], [500, 500])
        self.assertGreater(frames[-2][0], observed_um)
        self.assertEqual(frames[-1][0], observed_um)
        self.assertFalse(c.moving)

    def test_disconnect_during_close_uses_measured_width(self):
        c = Controller()
        plant = FakeArm(work_pose(False))
        c.arm = c.observations = plant
        c.gripper = mock.Mock()
        c.motion_feedback = lambda: (plant.get_arm_status().msg, plant.q, flange(plant.q))
        with mock.patch("capture.teleop.Pad") as pad:
            pad.return_value.poll.side_effect = [sample(), sample(), sample(True, a=True), None]
            with self.assertRaisesRegex(RuntimeError, "手柄断开"):
                run_pad(c)
        calls = c.gripper.move_gripper_m.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], mock.call(0., force=1.))
        self.assertEqual(calls[-1], mock.call(plant.width, force=.5))
        self.assertFalse(c.moving)

    def test_v183_encoded_handoff_then_continuous_xyz(self):
        # Exercise the installed encoder and duplicate throttler. Replace only
        # the transport and supply feedback from the encoded target registers.
        c = Controller()
        arm = AgxArmFactory.create_arm(create_agx_arm_config(
            robot=ArmModel.PIPER, firmeware_version=PiperFW.V183,
            interface="socketcan", channel="offline-jog-test"))
        c.arm = arm
        initial = work_pose(True)
        plant = FakeArm(initial)
        plant.mode = 1
        c.observations = c.gripper = plant
        frames = []
        def receive(frame):
            data = bytes(frame.data)
            frames.append((frame.arbitration_id, data))
            if frame.arbitration_id == 0x151:
                plant.mode = data[1]
            elif 0x155 <= frame.arbitration_id <= 0x157:
                i = 2*(frame.arbitration_id-0x155)
                plant.q[i:i+2] = np.radians(np.array(unpack(">ii",data))/1000.)
        c.motion_feedback = lambda:(plant.get_arm_status().msg,plant.q.copy(),flange(plant.q))
        states = [sample(),sample()]+[sample(True,axes={"left_y":-.7}) for _ in range(22)]+[sample()]
        def poll(_):
            if states:
                return states.pop(0)
            c.pad_exit.set()
            return sample()
        with mock.patch.object(arm._ctx,"get_comm",return_value=SimpleNamespace(send=receive)), \
                mock.patch.object(arm,"get_arm_status",side_effect=plant.get_arm_status), \
                mock.patch("capture.original_xyz.Pad") as pad:
            pad.return_value.poll.side_effect = poll
            from capture.original_xyz import run_original_xyz
            run_original_xyz(c,candidate_factory=None)
        modes = [(data[1], data[2]) for can_id,data in frames if can_id == 0x151]
        self.assertEqual(modes,[(0xFF,70),(0x01,70)])
        self.assertEqual([can_id for can_id,_ in frames[:3]],[0x155,0x156,0x157])
        self.assertGreater(flange(plant.q)[0]-flange(initial)[0],.002)
        self.assertEqual(plant.mode,1)
        self.assertTrue(arm.get_auto_set_motion_mode_enabled())

    def test_cached_move_j_cannot_acknowledge_new_mode(self):
        c = Controller()
        arm = FakeArm(np.zeros(6))
        c.arm = arm
        c.motion_feedback = lambda:(SimpleNamespace(mode_feedback=1),arm.q,flange(arm.q))
        cached = SimpleNamespace(timestamp=time()-1,msg=SimpleNamespace(mode_feedback=1))
        with mock.patch.object(arm,"get_arm_status",return_value=cached):
            with self.assertRaisesRegex(RuntimeError,"新 MOVE_J 反馈"):
                c.select_joint_control(speed=70)
        self.assertEqual([k for k,_ in arm.calls],["joint","speed","mode"])

    def test_emergency_stop_retried_until_new_controller_ack(self):
        c = Controller()
        c.arm = mock.Mock()
        clock = [100.]
        def advance(dt):
            clock[0] += dt
        def status():
            # First request is lost. Only a subsequent request generates a fresh ACK.
            confirmed = c.arm.electronic_emergency_stop.call_count >= 2
            return SimpleNamespace(timestamp=clock[0] if confirmed else 99.99,
                                   msg=SimpleNamespace(arm_status=int(confirmed)))
        c.arm.get_arm_status.side_effect = status
        c.arm.get_flange_pose.return_value = None
        with (mock.patch("piper_controls.monotonic", side_effect=lambda: clock[0]),
              mock.patch("piper_controls.time", side_effect=lambda: clock[0]),
              mock.patch("piper_controls.sleep", side_effect=advance)):
            c.stop_arm(cause="指令超时")
        self.assertEqual(c.arm.electronic_emergency_stop.call_count, 2)
        self.assertEqual(c.events.get_nowait()[0], "stop")
        c.arm.reset.assert_not_called()
        c.arm.move_j.assert_not_called()

    def test_active_disconnect_holds_once_without_reset(self):
        c = Controller()
        arm = FakeArm(work_pose(False))
        c.arm = c.gripper = c.observations = arm
        c.motion_feedback = lambda:(SimpleNamespace(mode_feedback=arm.mode),arm.q,flange(arm.q))
        states = [sample(),sample()]+[sample(True,axes={"left_x":.7}) for _ in range(9)]+[None]
        with mock.patch("capture.teleop.Pad") as pad:
            pad.return_value.poll.side_effect = states
            with self.assertRaisesRegex(RuntimeError,"手柄断开"):
                run_pad(c)
        targets = [q for action,q in arm.calls if action=="joint"]
        self.assertGreater(len(targets),4)
        self.assertGreater(np.max(np.abs(np.array(targets[0])-targets[-1])),.0001)
        np.testing.assert_allclose(targets[-1],targets[-2])
        self.assertFalse(c.moving)
        self.assertTrue(arm.auto)

    def test_stop_disconnect_and_xyz_start_rejection(self):
        for state,err in ((sample(start=True),Interrupted),(None,RuntimeError)):
            c = Controller()
            arm = FakeArm(work_pose(False))
            c.arm = c.gripper = c.observations = arm
            c.motion_feedback = lambda:(SimpleNamespace(mode_feedback=1),arm.q,flange(arm.q))
            with mock.patch("capture.teleop.Pad") as pad:
                pad.return_value.poll.side_effect = [sample(),state]
                with self.assertRaises(err):
                    run_pad(c)
                pad.return_value.close.assert_called_once()
            arm.q = np.zeros(6)
            for xyz in (False, True):
                with mock.patch("capture.teleop.Pad") as pad:
                    with self.assertRaisesRegex(ValueError,"工作位"):
                        run_pad(c,cartesian=xyz)
                    pad.assert_not_called()
            self.assertEqual(arm.calls,[])
            self.assertTrue(arm.auto)

    def test_joint_mode_allows_start_at_cartesian_wrist_singularity(self):
        # J5=0 is well inside [-70, 70] deg joint limits but makes the 6-DOF wrist singular.
        q = np.radians([0., 90., -45., 0., 0., 0.])
        self.assertIn("奇异位", start_reason(q, cartesian=True))
        self.assertEqual(start_reason(q, cartesian=False), "")

    def test_window_close_holds_cleanly_without_estop(self):
        c = Controller()
        arm = FakeArm(work_pose(False))
        c.arm = c.gripper = c.observations = arm
        c.stop_arm = mock.Mock()
        def sample_fn(moving=False, interruptible=True):
            if interruptible:
                c.check_interrupt()
            return SimpleNamespace(mode_feedback=arm.mode), arm.q, flange(arm.q)
        c.sample = sample_fn
        c.motion_feedback = lambda: sample_fn(moving=True, interruptible=True)
        ticks = [0]
        def poll(interrupt):
            ticks[0] += 1
            if ticks[0] <= 2:
                return sample()
            if ticks[0] <= 7:
                return sample(True, axes={"left_x": .6})
            c.closing.set()
            interrupt()
            return sample()
        with mock.patch("capture.teleop.Pad") as pad:
            pad.return_value.poll.side_effect = poll
            run_pad(c)
        c.stop_arm.assert_not_called()
        self.assertFalse(c.moving)
        targets = [q for action, q in arm.calls if action == "joint"]
        self.assertGreater(len(targets), 2)
        np.testing.assert_allclose(targets[-1], targets[-2])
