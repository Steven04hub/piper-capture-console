"""Replay one virtual XYZ input through both candidate generators, without CAN."""
from datetime import datetime
import json
import os
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import Mock

import numpy as np

from capture.arm_model import arm_geometry
from capture.jog import work_pose
from capture.moveit_client import MoveItCandidate
from capture.original_xyz import XYZSession
from piper_ws_original.servo_bridge.core import Feedback


def start_pad(sequence, stamp, stick):
    return dict(instance="virtual", connected=True, timestamp=stamp,
                buttons=dict(lb=sequence > 0, rb=False, a=False, b=False, start=False),
                hat=[0, 0], axes=dict(left_x=0., left_y=0., right_x=0., right_y=stick,
                                      left_trigger=0., right_trigger=0.))


def main():
    local = XYZSession(Mock(), arm_geometry())
    q = work_pose(True)
    period = local.period
    latency = local.cfg["command_max_age_s"]
    feedback = Feedback(q, perf_counter(), .04, True, True, "virtual")
    remote = MoveItCandidate(feedback, latency, lambda: None)
    samples = []
    try:
        # Poses are driven by the shared virtual input, independently of either output.
        start = perf_counter()
        for index, stick in enumerate([0.] + [0.8]*22 + [0.]*12 + [-0.8]*22 + [0.]*12):
            sleep(max(0., start + index*period - perf_counter()))
            feedback = Feedback(q.copy(), perf_counter(), .04, True, True, "virtual")
            pad = start_pad(index, feedback.received, stick)
            v = local.policy.step(pad, None, period, measured_q=q, measured_width=feedback.width)
            local_begin = perf_counter()
            lp, lv, ls = local.candidate.sample(q, v, local.geometry.distances(q, feedback.width))
            remote_begin = perf_counter()
            rp, rv, rs = remote.sample(feedback, v)
            end = perf_counter()
            samples.append(dict(index=index, stick=stick, requested=v.tolist(), q=q.tolist(),
                                local=dict(q=lp.tolist(), v=lv.tolist(), status=ls,
                                           ms=(remote_begin-local_begin)*1000),
                                servo=dict(q=rp.tolist(), v=np.asarray(rv).tolist(), status=rs,
                                           ms=(end-remote_begin)*1000, received=end-start)))
            q = q + v*period
    finally:
        remote.close()
    directory = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "PiPER" / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"moveit-servo-virtual-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(dict(period=period, samples=samples), indent=2), encoding="utf-8")
    print(path)
    active = [s for s in samples if abs(s["stick"]) > 0]
    q_error = np.array([np.array(s["servo"]["q"])-s["local"]["q"] for s in active])
    v_error = np.array([np.array(s["servo"]["v"])-s["local"]["v"] for s in active])
    print(f"Samples={len(samples)} active={len(active)} "
          f"joint position RMS={np.rad2deg(np.sqrt(np.mean(q_error**2))):.4f} deg "
          f"velocity RMS={np.rad2deg(np.sqrt(np.mean(v_error**2))):.3f} deg/s")
    for key in ("local", "servo"):
        timings = [s[key]["ms"] for s in samples[1:]]
        print(f"{key} statuses={sorted(set(s[key]['status'] for s in samples))} "
              f"median={np.median(timings):.2f} ms P95={np.quantile(timings, .95):.2f} ms")


if __name__ == "__main__":
    main()
