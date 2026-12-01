"""Episode lifecycle for the desktop console. The arm worker owns all CAN I/O."""
import json
import os
from collections import deque
from math import degrees, isfinite
from pathlib import Path
import queue
import subprocess
import threading
from time import perf_counter as monotonic, time

from .raw import record_episode, write_json

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
ALIGNMENT_DELAY_S = .065
if os.name == "nt":
    for camera in CONFIG["cameras"].values():
        camera["device"] = "video=" + camera["windows_device"]


class Observations:
    def __init__(self):
        self.latest = None
        self.timestamps = {}
        self.samples = deque(maxlen=45)

    def clear(self):
        self.latest = None
        self.timestamps.clear()
        self.samples.clear()

    def update(self, arm, gripper, reading):
        if reading.health or reading.err or gripper is None:
            self.latest = None
            return
        joints, grip = arm.get_joint_angles(), gripper.get_gripper_status()
        if joints is None or grip is None or grip.msg.mode != "width":
            self.latest = None
            return
        now, wall = monotonic(), time()
        for key, packet in (("joints", joints), ("gripper", grip)):
            age = wall - packet.timestamp
            if not -.01 <= age < .2:
                return
            if self.timestamps.get(key, (None,))[0] != packet.timestamp:
                self.timestamps[key] = (packet.timestamp, now - max(0., age))
        values = tuple(degrees(q) for q in joints.msg) + (float(grip.msg.value),)
        if all(isfinite(v) for v in values):
            stamp = min(v[1] for v in self.timestamps.values())
            force_n = getattr(grip.msg, "force", None)
            self.latest = (stamp, values, force_n if force_n is not None and isfinite(force_n) else None,
                           self.timestamps["joints"][1])
            if not self.samples or stamp > self.samples[-1][0]:
                self.samples.append((stamp, values))

    def get_observation(self):
        sample = self.latest
        now = monotonic()
        if sample is None or now - sample[0] > .15:
            raise RuntimeError("缺少新鲜的六轴或夹爪宽度反馈")
        return dict(state=sample[1], feedback_monotonic=sample[0], captured_monotonic=now,
                    gripper_force_n=sample[2], joints_monotonic=sample[3])


class AlignedInputs:
    """Pair independent receive streams around the same point on a 20 Hz timeline."""
    def __init__(self, robot, cameras):
        self.robot, self.cameras = robot, cameras
        self.previous_images = {}
        self.previous_feedback = -1.

    def get_observation(self):
        self.robot.get_observation()
        self.at = monotonic() - ALIGNMENT_DELAY_S
        candidates = [s for s in tuple(self.robot.samples)
                      if s[0] > self.previous_feedback and abs(s[0]-self.at) <= .045]
        if not candidates:
            raise RuntimeError("当前采样时刻缺少新的关节和夹爪反馈")
        stamp, values = min(candidates, key=lambda s: abs(s[0]-self.at))
        self.previous_feedback = stamp
        return dict(state=values, feedback_monotonic=stamp, captured_monotonic=self.at)

    def read(self):
        result = self.cameras.read(self.at, self.previous_images)
        self.previous_images = result["image_timestamps"]
        return result


class Session:
    def __init__(self, robot, cameras, root):
        self.robot, self.cameras, self.root = robot, cameras, Path(root)
        self.thread = None
        self.stop = threading.Event()
        self.result = queue.SimpleQueue()
        self.marks = ()
        self.pending = None
        self.count = 0
        self.error = None
        self.max_age = CONFIG["robot"]["feedback_max_age_ms"]/1000

    @property
    def active(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, task, *, replay=None):
        if self.active or self.pending:
            raise RuntimeError("请先结束并标注上一条示教")
        if not task.strip():
            raise ValueError("请填写任务名称")
        self.robot.get_observation()
        self.cameras.read()
        self.root.mkdir(parents=True, exist_ok=True)
        index = max((int(p.name[8:]) for p in self.root.glob("episode_*")
                     if p.name[8:].isdigit()), default=-1) + 1
        dest = self.root / f"episode_{index:06d}"
        self.count = 0
        self.error = None
        self.record_tick = monotonic()
        self.stop.clear()
        self.marks = ()
        self.thread = threading.Thread(target=self._record, args=(dest, task, replay), daemon=False)
        self.thread.start()
        return dest

    def mark(self, enabled):
        if self.active:
            self.marks += ((monotonic(), bool(enabled)),)

    def _record(self, dest, task, replay=None):
        inputs = AlignedInputs(self.robot, self.cameras)
        meta = {"arm_driver": "pyAgxArm", "timestamp_source": "local_monotonic_receive"}
        duration = 600.
        def advance(index):
            self.count = index
            self.record_tick = monotonic()
            if replay is not None:
                if replay.abort_reason or replay.cancel.is_set() or self.stop.is_set():
                    raise RuntimeError(replay.abort_reason or "回放已中止")
                if (replay.finished_at is not None and index and
                        min(inputs.previous_feedback, *inputs.previous_images.values()) >= replay.finished_at):
                    return False
                if index >= int(duration * CONFIG["robot"]["control_hz"]):
                    raise RuntimeError("重录超时，未等到回放完成")
            return not self.stop.is_set()

        def annotations():
            data = {"human_correction": next((v for t, v in reversed(self.marks) if t <= inputs.at), False)}
            if replay is not None:
                data["replay_command"] = replay.command_at(inputs.previous_feedback)
            return data

        def finalize_replay(output):
            replay.write_files(output)
            meta["replay"].update(setpoint_stream_duration_s=replay.stream_ended-replay.stream_started,
                                  sdk_commands=len(replay.commands))

        try:
            if replay is not None:
                meta["replay"] = replay.metadata()
                duration = max(duration, 2*replay.schedule.duration + 30)
            record_episode(inputs, inputs, dest, task, CONFIG, duration,
                           before_sample=advance, sample_metadata=annotations, metadata=meta,
                           stop_reason="replay_complete" if replay is not None else "operator",
                           finalize_files=finalize_replay if replay is not None else None)
            self.pending = dest
            self.result.put(f"{dest.name} 已保存，请标注成功或失败")
        except Exception as exc:
            self.error = str(exc)
            self.result.put(f"{dest.name} 录制失败：{exc}")

    def label(self, outcome):
        if self.active or not self.pending or outcome not in ("success", "failure", "unknown"):
            raise ValueError("没有待标注的完整示教")
        path = self.pending / "manifest.json"
        info = json.loads(path.read_text(encoding="utf-8"))
        if info["status"] != "complete":
            raise ValueError("录制不完整")
        info["task_outcome"] = outcome
        info["label_reviewed"] = True
        write_json(path, info)
        self.pending = None
        self.recover_pending()

    def recover_pending(self):
        if not self.root.is_dir():
            return
        for path in sorted(self.root.glob("episode_*/manifest.json"), reverse=True):
            try:
                m = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if m.get("status") == "complete" and m.get("task_outcome") == "unknown" and not m.get("label_reviewed"):
                self.pending = path.parent
                return


def export_dataset(root, dest):
    env = HERE / "export_env"
    cmd = ["uv", "run", "--locked", "--project", str(env), "python", str(HERE/"export.py"),
           "--raw-root", str(root), "--output", str(dest), "--repo-id", "local/piper_plug"]
    run = subprocess.run(cmd, cwd=HERE.parent, encoding="utf-8", errors="replace", capture_output=True,
                         env=dict(os.environ, PYTHONUTF8="1"),
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if run.returncode:
        raise RuntimeError((run.stderr or run.stdout).strip().splitlines()[-1])
