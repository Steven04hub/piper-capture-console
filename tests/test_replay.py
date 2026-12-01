import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from capture.export import load_raw_episode
from capture.jog import PERIOD, PROFILE
from capture.raw import ACTION_NAMES
from capture.replay import Replay, Schedule, run_replay, preflight, replay_profile, prepare
from capture.arm_model import ArmGeometry
from capture.session import CONFIG, Observations, Session
from capture.trajectory import Options, Plan, grasp_events, keep_samples


def make_source(root, count=25):
    source = root / "episode_000000"
    source.mkdir()
    info = dict(format="piper-raw-v1", status="complete", frames=count, expected_frames=count,
                state_names=ACTION_NAMES, joint_unit="degree", gripper_unit="meter_full_opening",
                control_hz=20, max_period_error_ratio=.5, task="Replay fixture")
    (source / "manifest.json").write_text(json.dumps(info))
    with (source / "frames.jsonl").open("w") as f:
        for i in range(count):
            state = [2 + .3*np.sin(i*.3), 80., -64., -4., 62., 2., .06 if i < 8 else .048]
            f.write(json.dumps(dict(frame_index=i, state=state, captured_monotonic=200+i/20,
                                    images={}, human_correction=False)) + "\n")
    return source


class VirtualDevice:
    """Two new RGB streams and encoder feedback. Never opens or imports a CAN backend."""
    def __init__(self, plan):
        self.q = np.deg2rad(plan.q[0])
        self.width = plan.width[0]
        self.observations = Observations()
        self.last = perf_counter()-.25
        self.arm, self.gripper = Mock(), Mock()
        self.arm.move_j.side_effect = self.move
        self.gripper.move_gripper_m.side_effect = self.grip
        self.joint_limits = dict(zip(ACTION_NAMES[:6], np.deg2rad(PROFILE["joint_limits_deg"])))
        self.select_joint_control = Mock()
        self.check_interrupt = Mock()
        self.lose_camera = False

    def move(self, q):
        self.motion_feedback()
        self.q = np.asarray(q)

    def grip(self, width, *, force):
        self.width = max(.048, width)

    def motion_feedback(self):
        now = perf_counter()
        values = (*np.rad2deg(self.q), self.width)
        while self.last+.01 <= now:
            self.last += .01
            self.observations.samples.append((self.last, values))
        self.observations.latest = (self.last, values, .5, self.last)
        return SimpleNamespace(mode_feedback=1, motion_status=0), self.q, None

    def read(self, at=None, previous=None):
        if self.lose_camera and self.gripper.move_gripper_m.called:
            raise RuntimeError("外部相机断流")
        t = perf_counter() if at is None else at
        stamps = {k: (int(t*30)/30-.001*i) for i,k in enumerate(CONFIG["cameras"])}
        images = {k: np.full((v["height"], v["width"], 3), 39+i*60, dtype=np.uint8)
                  for i,(k,v) in enumerate(CONFIG["cameras"].items())}
        return dict(images=images, image_timestamps=stamps)


class ReplayTests(TestCase):
    @classmethod
    def setUpClass(cls):
        # Match the app's long-lived, separate preview and CAN geometry owners.
        cls.preview_geometry = ArmGeometry()
        cls.execution_geometry = ArmGeometry()
    def test_failed_preflight_never_enters_execution_cache(self):
        from capture.replay_panel import ReplayPanel
        from capture.replay import preparation_key, Prepared
        with TemporaryDirectory() as folder:
            p = Plan(make_source(Path(folder)));p.save();s = Schedule(p,1.)
            panel = ReplayPanel.__new__(ReplayPanel)
            panel.plan = p;panel.rate = Mock();panel.rate.get.return_value='1.0'
            panel.grip = Mock();panel.grip.get.return_value='跟随原开度'
            panel.schedule_request=1;panel.schedule_cache={};panel.prepared_cache={};panel.preflight_errors={}
            panel.render_metrics=Mock();panel.metrics=Mock();panel.status=Mock()
            key = preparation_key(s,p,p.gripper_commands('width'))
            panel.store_preparation(1,(p.plan_id,1.),s,'collision',None)
            self.assertIn((p.plan_id,1.),panel.schedule_cache)
            self.assertNotIn(key,panel.prepared_cache)
            self.assertEqual(panel.preflight_errors[key],'collision')
            approved=Prepared(key,Mock())
            panel.store_preparation(0,(p.plan_id,1.),s,'',approved)
            self.assertNotIn(key,panel.prepared_cache)
            panel.store_preparation(1,(p.plan_id,1.),s,'',approved)
            self.assertIs(panel.prepared_cache[key],approved)
            panel.store_preparation(1,(p.plan_id,1.),s,'collision',None)
            self.assertNotIn(key,panel.prepared_cache)

    def test_review_survives_retiming_without_confirming_width_mode(self):
        from capture.gripper_reviews import load_review, save_review
        with TemporaryDirectory() as folder:
            p = Plan(make_source(Path(folder),100),Options(.08,False))
            save_review(p,'width',None)
            self.assertEqual(load_review(p),('width',None))
            events = [(.4,'close',.048),(2.,'open',.06)]
            save_review(p,'grasp',events)
            new = Plan(p.source,Options(.25,True))
            mode,restored = load_review(new)
            self.assertEqual(mode,'grasp')
            self.assertEqual([v[1:] for v in restored],[v[1:] for v in events])
            source_times = np.interp([v[0] for v in restored],new.t,new.source_t[new.indices])
            np.testing.assert_allclose(source_times,[.4,2.])

    def test_corrupt_review_falls_back_and_preparation_key_avoids_hashing(self):
        from capture.gripper_reviews import load_review, path_for
        from capture.replay import preparation_key
        from capture.replay_panel import ReplayPanel
        with TemporaryDirectory() as folder:
            p = Plan(make_source(Path(folder), 30))
            p.save()
            s1 = Schedule(p, 1.)
            s2 = Schedule(p, .5)
            grips = p.gripper_commands('width')
            with patch('capture.replay.hashlib.sha256', side_effect=AssertionError('unexpected sha256')):
                k1 = preparation_key(s1, p, grips)
                k2 = preparation_key(s2, p, grips)
                k3 = preparation_key(s1, p, [*grips, (.5, 'open', .06)])
            self.assertIsInstance(k1, tuple)
            self.assertEqual(len({k1, k2, k3}), 3)
            review_path = path_for(p)
            review_path.parent.mkdir(exist_ok=True)
            for broken in (
                '{bad json',
                '[]',
                json.dumps({'source_hash': p.source_hash}),
                json.dumps({'source_hash': p.source_hash, 'mode': 'unknown', 'events': None}),
                json.dumps({'source_hash': p.source_hash, 'mode': 'grasp', 'events': None}),
                json.dumps({'source_hash': p.source_hash, 'mode': 'grasp', 'events': [[.2, 'close', .2]]}),
                json.dumps({'source_hash': p.source_hash, 'mode': 'grasp', 'events': [[.5, 'close', 0.], [.2, 'open', .05]]}),
            ):
                review_path.write_text(broken, encoding='utf8')
                self.assertEqual(load_review(p), ('width', None))
            panel = ReplayPanel.__new__(ReplayPanel)
            panel.grip = Mock(); panel.grip.get.return_value = '跟随原开度'
            plan_stub = Mock(plan_id='p1')
            plan_stub.gripper_commands.return_value = grips
            self.assertEqual(panel.active_grips(plan_stub), grips)
            self.assertEqual(panel.active_grips(plan_stub), grips)
            plan_stub.gripper_commands.assert_called_once_with('width')

    def test_changed_events_invalidate_prepared_execution(self):
        with TemporaryDirectory() as folder:
            host,job = self.run_case(folder)
            job.grips.append((.6,'open',.07))
            with self.assertRaisesRegex(ValueError,'后台预检'):
                run_replay(host,job)
            host.select_joint_control.assert_not_called()
            host.arm.move_j.assert_not_called()

    def test_banded_fit_matches_quadratic_optimum(self):
        from scipy.optimize import minimize
        from capture.bounded_smoothing import bounded_smooth
        rng = np.random.default_rng(8)
        q = rng.normal(0,.9,(40,6)); fixed = np.zeros(40,bool); fixed[[0,7,-1]] = True
        result = bounded_smooth(q,fixed,625.)
        free = np.flatnonzero(~fixed)
        def objective(flat):
            delta = np.zeros_like(q); delta[free] = flat.reshape(-1,6)
            bend = np.diff(q+delta,n=2,axis=0)
            return np.sum(delta**2)+625*np.sum(bend**2)
        fit = minimize(objective,np.zeros(len(free)*6),method='L-BFGS-B',
                       bounds=[(-.4,.4)]*(len(free)*6),options=dict(maxiter=1000,ftol=1e-10))
        self.assertLessEqual(objective((result-q)[free].ravel()),fit.fun+1e-5)
        np.testing.assert_array_equal(result[fixed],q[fixed])
        self.assertLessEqual(abs(result-q).max(),.400000001)

    def test_feedback_width_tolerance_does_not_change_source(self):
        with TemporaryDirectory() as folder:
            src = make_source(Path(folder))
            path = src/'frames.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0]['state'][6] = -.0001
            rows[-1]['state'][6] = .0701
            path.write_text('\n'.join(map(json.dumps, rows)))
            original = path.read_bytes()
            p = Plan(src)
            np.testing.assert_array_equal(p.width[[0,-1]], [0.,.07])
            self.assertEqual(path.read_bytes(), original)
            np.testing.assert_array_equal(Plan.reopen(p.save(), folder).width, p.width)

    def test_stronger_smoothing_with_spike_and_preserved_anchor(self):
        with TemporaryDirectory() as folder:
            src = make_source(Path(folder), 140)
            path = src/'frames.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for i,row in enumerate(rows):
                row['state'][0] = 2 + .12*(-1)**i + (1.8 if i == 70 else 0)
            rows[30]['human_correction'] = True
            path.write_text('\n'.join(map(json.dumps, rows)))
            scores = []
            for smooth in (.08,.15,.25):
                p = Plan(src,Options(smooth,False))
                scores.append(p.acceleration[1])
                self.assertLessEqual(abs(p.q-p.original[:,:6]).max(), .40000001)
                np.testing.assert_allclose(p.q[30], p.original[30,:6], atol=1e-8)
            self.assertTrue(np.all(np.diff(scores) <= 1e-6), scores)

    def test_preflight_catches_late_limit_and_collision_without_commands(self):
        with TemporaryDirectory() as folder:
            p = Plan(make_source(Path(folder)))
            schedule = Schedule(p,1.)
            geometry = Mock()
            geometry.check_path.return_value = ''
            schedule.q[-1,5] = 125
            with self.assertRaisesRegex(ValueError, 'J6'):
                preflight(schedule,p,[],geometry)
            geometry.check_path.assert_not_called()
            schedule.q[-1,5] = 2
            schedule.q[-1,4] = 69.95
            with self.assertRaisesRegex(ValueError, 'J5'):
                preflight(schedule,p,[],geometry)
            schedule.q[-1,4] = 62
            geometry.check_path.side_effect = ['', '', 'test collision']
            with self.assertRaisesRegex(ValueError, 'test collision'):
                preflight(schedule,p,[],geometry)

    def test_deleted_pause_does_not_mix_separate_motion_segments(self):
        with TemporaryDirectory() as folder:
            src = make_source(Path(folder), 100)
            idx = np.r_[np.arange(30),np.arange(70,100)]
            with patch('capture.trajectory.keep_samples',return_value=idx):
                first = Plan(src,Options(.25))
                path = src/'frames.jsonl'
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                for row in rows[70:]:
                    row['state'][0] += 10
                path.write_text('\n'.join(map(json.dumps,rows)))
                second = Plan(src,Options(.25))
            np.testing.assert_array_equal(first.q[:30],second.q[:30])
            q = first.original[idx,:6]
            v = np.diff(q,axis=0)/np.diff(first.t)[:,None]
            a = np.diff(v,axis=0)/((first.t[2:]-first.t[:-2])/2)[:,None]
            self.assertAlmostEqual(first.acceleration[0],float(np.sqrt(np.mean(a*a))))

    def test_force_events_require_confirmation_and_allow_partial_close(self):
        with TemporaryDirectory() as folder:
            p = Plan(make_source(Path(folder))); p.save()
            with self.assertRaisesRegex(ValueError,'确认'):
                Replay(p,Mock(),speed=1.,grip_mode='grasp',force_n=1.75)
            events = [(0.3,'close',.049)]
            job = Replay(p,Mock(),speed=1.,grip_mode='grasp',force_n=1.75,confirmed_grips=events)
            self.assertEqual(job.grips,events)

    def test_all_due_events_are_consumed_in_order(self):
        with TemporaryDirectory() as folder:
            host,job = self.run_case(folder)
            job.grips = [(0.3,'close',.049),(.301,'open',.06),(.302,'narrow',.048)]
            job.prepared = prepare(job.schedule,job.plan,job.grips,self.preview_geometry,self.execution_geometry)
            # Event ordering is independent of camera JPEG encoding deadlines;
            # the separate recording test exercises actual image persistence.
            class Recorder:
                root = Path(folder)
                cameras = host
                active = False
                pending = None
                count = 2
                max_age = .3
                error = None
                stop = Mock(is_set=Mock(return_value=False))
                @property
                def record_tick(self):
                    return perf_counter()
                def start(self, task, *, replay):
                    self.pending = self.root/'virtual_recording'
                    return self.pending
            job.session = Recorder()
            run_replay(host,job)
            self.assertEqual([c.args[0] for c in host.gripper.move_gripper_m.call_args_list],
                             [.049,.06,.048])

    def test_schedule_failure_keeps_plan_and_retry_uses_background(self):
        import queue
        from capture.replay_panel import ReplayPanel
        panel = ReplayPanel.__new__(ReplayPanel)
        panel.plan = Mock(plan_id='fixture')
        panel.plan.gripper_commands.return_value = []
        panel.rate = Mock(); panel.rate.get.return_value = '1.0'
        panel.grip = Mock(); panel.grip.get.return_value = '跟随原开度'
        panel.pause = Mock(); panel.metrics = Mock()
        panel.schedule_cache = {}; panel.schedule_request = 0
        from concurrent.futures import ThreadPoolExecutor
        panel.preparation_executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(panel.preparation_executor.shutdown)
        panel.preview_geometry = panel.execution_geometry = Mock()
        panel.prepared_cache = {}; panel.preflight_errors = {}
        panel.schedule_results = queue.Queue()
        original = panel.plan
        with patch('capture.replay_panel.Schedule',side_effect=ValueError('retiming failed')):
            panel.show_metrics()
            result = panel.schedule_results.get(timeout=3)
        self.assertIs(panel.plan,original)
        self.assertEqual(result[3],'retiming failed')
        panel.rate.get.return_value = '.5'
        with (patch('capture.replay_panel.Schedule',return_value=Mock()),
              patch('capture.replay_panel.preparation_key',return_value='key'),
              patch('capture.replay_panel.prepare',return_value=Mock())):
            panel.show_metrics()
            result = panel.schedule_results.get(timeout=3)
            result = panel.schedule_results.get(timeout=3)
        self.assertEqual(result[3],'')
        self.assertEqual(result[1],('fixture',.5))

    def test_slow_drift_is_not_a_dwell(self):
        t = np.arange(160)/20
        state = np.zeros((len(t), 7))
        flags = np.zeros(len(t), bool)
        self.assertLess(len(keep_samples(state, flags, t, 20)), len(t))
        state[:, 0] = t*.06
        np.testing.assert_array_equal(keep_samples(state, flags, t, 20), np.arange(len(t)))

    def test_contact_anchors_persistence_and_gripper_hysteresis(self):
        with TemporaryDirectory() as folder:
            p = Plan(make_source(Path(folder), 95), Options(preserve_from_s=2.))
            actual = p.source_t[p.indices] >= 2
            np.testing.assert_allclose(p.q[actual], p.original[p.indices[actual], :6], atol=1e-8)
            np.testing.assert_allclose(np.diff(p.t[actual]), np.diff(p.source_t[p.indices[actual]]))
            saved = p.save()
            q = Plan.reopen(saved, folder)
            np.testing.assert_array_equal(q.q, p.q)
            config = json.loads(saved.read_bytes())
            config["joints_deg"][0][0] += 1.
            saved.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "校验|不同"):
                Plan.reopen(saved, folder)
        events = grasp_events([.07,.06,.0595,.0602,.0604,.065,.068])
        self.assertEqual([e[0] for e in events.values()], ["close","open","open"])

    def test_limits_apply_to_the_quantized_schedule(self):
        with TemporaryDirectory() as folder:
            p = Plan(make_source(Path(folder)))
            s = Schedule(p, .75)
            self.assertTrue(np.all(np.diff(s.at) > 0))
            np.testing.assert_array_equal(s.q[[0,-1]], p.q[[0,-1]].round(3))
            self.assertLessEqual(s.speed, .75)
            self.assertLessEqual(np.abs(s.v).max(), PROFILE["maximum_joint_velocity_rad_s"])
            self.assertLessEqual(np.abs(np.diff(s.v, axis=0)).max()/PERIOD,
                                 PROFILE["maximum_joint_acceleration_rad_s2"])

    def run_case(self, directory):
        root = Path(directory)
        plan = Plan(make_source(root))
        plan.save()
        host = VirtualDevice(plan)
        session = Session(host.observations, host, root)
        job = Replay(plan, session, speed=1., grip_mode="grasp", force_n=1.75,
                     confirmed_grips=plan.gripper_commands('grasp'))
        job.prepared = prepare(job.schedule,plan,job.grips,self.preview_geometry,self.execution_geometry)
        return host, job

    def test_new_camera_frames_commands_and_pending_label(self):
        with TemporaryDirectory() as folder:
            host, job = self.run_case(folder)
            with patch('capture.replay.preflight',side_effect=AssertionError('FCL scan on CAN thread')):
                run_replay(host, job)
            dest = job.destination
            self.assertEqual(dest, job.session.pending)
            data = load_raw_episode(dest, include_unknown=True)
            m, rows = data["manifest"], data["rows"]
            self.assertEqual((m["task_outcome"], m["stop_reason"]), ("unknown", "replay_complete"))
            stream_time = m["operator_session"]["replay"]["setpoint_stream_duration_s"]
            self.assertAlmostEqual(stream_time, job.schedule.duration, delta=.26*job.schedule.duration)
            self.assertEqual(hashlib.sha256((dest/"replay_plan.json").read_bytes()).hexdigest(), job.plan.plan_id)
            commands = [json.loads(line) for line in (dest/"replay_commands.jsonl").read_text().splitlines()]
            self.assertTrue(any(c["kind"] == "move_gripper_m" for c in commands))
            self.assertIsNone(rows[0]["replay_command"])
            for row in rows:
                cmd = row["replay_command"]
                if cmd is not None:
                    self.assertEqual(cmd, commands[cmd["command_index"]])
                    self.assertLessEqual(cmd["sdk_return_monotonic"], row["feedback_monotonic"])
                self.assertEqual(set(row["images"]), {"front", "astra"})
            self.assertEqual(rows[-1]["replay_command"], commands[-1])
            for k in ("feedback_monotonic", *CONFIG["cameras"]):
                v = rows[-1].get(k, rows[-1]["image_timestamps"].get(k))
                self.assertGreaterEqual(v, job.finished_at)
            host.gripper.move_gripper_m.assert_called_once_with(0., force=1.75)

    def test_camera_loss_aborts_and_does_not_make_trainable_episode(self):
        with TemporaryDirectory() as folder:
            host, job = self.run_case(folder)
            host.lose_camera = True
            with self.assertRaisesRegex(RuntimeError, "相机断流"):
                run_replay(host, job)
            job.session.thread.join(2)
            self.assertFalse(job.session.active)
            self.assertIsNone(job.session.pending)
            self.assertEqual(json.loads((job.destination/"manifest.json").read_text())["status"], "failed")
            np.testing.assert_allclose(host.arm.move_j.call_args.args[0], host.q)

    def test_wrong_start_and_explicit_cancel(self):
        with TemporaryDirectory() as folder:
            host, job = self.run_case(folder)
            host.q[0] += .1
            with self.assertRaisesRegex(ValueError, "起点未对齐"):
                run_replay(host, job)
            host.select_joint_control.assert_not_called()
            host.arm.move_j.assert_not_called()
            job.cancel.set()
            with self.assertRaisesRegex(RuntimeError, "停止回放"):
                run_replay(host, job, align=True)
            self.assertIsNone(job.destination)

    def test_align_is_separate_from_recording(self):
        with TemporaryDirectory() as folder:
            host, job = self.run_case(folder)
            host.q[0] += .025
            host.width = .041
            geometry = job.prepared.geometry
            job.prepared = None
            job.execution_geometry = geometry
            with patch('capture.replay.preflight',side_effect=AssertionError('alignment waited for full scan')):
                run_replay(host, job, align=True)
            host.select_joint_control.assert_called_once_with(speed=5)
            np.testing.assert_allclose(host.q, np.deg2rad(job.plan.q[0]), atol=1e-5)
            self.assertAlmostEqual(host.width, job.plan.width[0])
            self.assertIsNone(job.destination)
            self.assertIsNone(job.session.thread)

    def test_stop_during_live_replay_holds_and_ends_recorder(self):
        with TemporaryDirectory() as folder:
            host, job = self.run_case(folder)
            commands = []
            def stop_on_fourth(q):
                host.move(q)
                commands.append(q)
                if len(commands) == 4:
                    job.cancel.set()
            host.arm.move_j.side_effect = stop_on_fourth
            with self.assertRaisesRegex(RuntimeError, "停止回放"):
                run_replay(host, job)
            job.session.thread.join(2)
            self.assertEqual(len(commands), 5)
            np.testing.assert_array_equal(commands[-1], commands[-2])
            self.assertIsNone(job.session.pending)
            self.assertEqual(json.loads((job.destination/"manifest.json").read_text(encoding="utf8"))["status"], "failed")
