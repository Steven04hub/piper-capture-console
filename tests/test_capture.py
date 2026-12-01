import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
from capture.export import build_samples, load_raw_episode
from capture.raw import record_episode
from capture.session import CONFIG, Observations, Session


class SyntheticStream:
    def __init__(self):
        self.t = 100.
        self.image = np.zeros((480,640,3), dtype=np.uint8)
    def sleep(self, dt):
        self.t += dt
    def get_observation(self):
        return dict(state=[self.t, 0, 0, 0, 0, 0, .032], captured_monotonic=self.t, feedback_monotonic=self.t)
    def read(self):
        return {"images": {k:self.image for k in CONFIG["cameras"]},
                "image_timestamps": {k:self.t for k in CONFIG["cameras"]}}


def write_fixture(path, index):
    s = SyntheticStream()
    return record_episode(s, s, Path(path)/f"episode_{index:06d}", "Synthetic insertion",
                          CONFIG,.25,mock=True,outcome="success",clock=lambda:s.t,sleep=s.sleep,
                          sample_metadata=lambda:{"human_correction": s.t > 100.1})


class CaptureTests(TestCase):
    def test_transition_labels_and_recovery(self):
        with TemporaryDirectory() as directory:
            write_fixture(directory,0)
            path = Path(directory)/"episode_000000"
            episodes=load_raw_episode(path)
            samples=list(build_samples(episodes))
            self.assertEqual(len(samples),len(episodes["rows"])-1)
            np.testing.assert_allclose(samples[0]["action"],samples[1]["observation.state"])
            self.assertTrue(episodes["rows"][-1]["human_correction"])
            self.assertEqual(set(episodes["rows"][0]["images"]),{"front","astra"})
            manifest=path/"manifest.json"
            m=json.loads(manifest.read_text())
            m["task_outcome"]="unknown"
            manifest.write_text(json.dumps(m))
            session=Session(None,None,directory)
            session.recover_pending()
            self.assertEqual(session.pending,path)
            session.label("failure")
            with self.assertRaises(ValueError): load_raw_episode(path)
            self.assertIsNone(session.pending)

    def test_gripper_force_feedback_keeps_seven_recorded_state_values(self):
        observations = Observations()
        joint = SimpleNamespace(msg=[0.] * 6, timestamp=time())
        arm = SimpleNamespace(get_joint_angles=lambda: joint)
        grip = SimpleNamespace(msg=SimpleNamespace(mode="width", value=.025, force=1.125),
                               timestamp=joint.timestamp)
        effector = SimpleNamespace(get_gripper_status=lambda: grip)
        status = SimpleNamespace(health=0, err=0)
        for force, expected in ((1.125, 1.125), (None, None), (float("nan"), None)):
            grip.msg.force = force
            observations.update(arm, effector, status)
            current = observations.get_observation()
            self.assertEqual(current["gripper_force_n"], expected)
            self.assertEqual(current["state"], (0.,) * 6 + (.025,))
            self.assertEqual(observations.samples[-1], (current["feedback_monotonic"], current["state"]))

    def test_duplicate_image_refused(self):
        with TemporaryDirectory() as directory:
            write_fixture(directory,0)
            path=Path(directory)/"episode_000000"
            f=path/"frames.jsonl"
            rows=[json.loads(s) for s in f.read_text().splitlines()]
            rows[1]["image_timestamps"]["front"]=rows[0]["image_timestamps"]["front"]
            f.write_text("".join(json.dumps(r)+"\n" for r in rows))
            with self.assertRaisesRegex(ValueError,"Repeated camera"):
                load_raw_episode(path)
