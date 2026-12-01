"""Timestamped PiPER demonstrations; read-only unless --interactive is selected.

Actions are not invented here: export_dataset labels observation[t] with the next
observed state, explicitly marked next_state rather than recorded commands.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Callable

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ACTION_NAMES = [f"joint{i}" for i in range(1, 7)] + ["gripper_width"]


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def image_encoding(camera):
    """On-disk RGB encoding; capture/observation cadence is unchanged."""
    fmt=camera.get('image_format','png')
    if fmt=='png':
        return 'png',dict(format='PNG',compress_level=1)
    if fmt not in ('jpeg','jpg'):
        raise ValueError('Camera image_format must be png or jpeg')
    quality=camera.get('jpeg_quality',90)
    subsampling=camera.get('jpeg_subsampling',0)
    if isinstance(quality,bool) or not isinstance(quality,int) or not 50<=quality<=100:
        raise ValueError('Camera jpeg_quality must be an integer in 50..100')
    if isinstance(subsampling,bool) or not isinstance(subsampling,int) or subsampling not in (0,1,2):
        raise ValueError('Camera jpeg_subsampling must be 0, 1 or 2')
    return 'jpg',dict(format='JPEG',quality=quality,subsampling=subsampling)


def collection_settings(config: dict) -> dict:
    robot, collection = config["robot"], config.get("collection", {})
    settings = {
        "control_hz": float(robot["control_hz"]),
        "feedback_max_age_ms": float(robot["feedback_max_age_ms"]),
        "max_sync_skew_ms": float(collection.get("max_sync_skew_ms", 100)),
        "max_period_error_ratio": float(collection.get("max_period_error_ratio", .5)),
    }
    if not all(math.isfinite(v) and v > 0 for v in settings.values()):
        raise ValueError("Collection frequency and timing tolerances must be positive finite numbers")
    if settings["max_period_error_ratio"] >= 1:
        raise ValueError("max_period_error_ratio must be < 1; missing ticks cannot be hidden")
    if not config.get("cameras"):
        raise ValueError("At least one RGB camera is required")
    for name, camera in config["cameras"].items():
        image_encoding(camera)
        if not name or "/" in name or "\\" in name or name in {".", ".."}:
            raise ValueError(f"Invalid camera name: {name!r}")
        if any(not isinstance(camera.get(d), int) or camera[d] <= 0 for d in ("width", "height")):
            raise ValueError(f"Camera {name} needs positive integer width and height")
    if robot.get("joint_unit", "degree") != "degree" or robot.get("gripper_unit", "meter_full_opening") != "meter_full_opening":
        raise ValueError("Required units: joint degree and gripper full opening meter")
    if list(robot.get("state_action_order", ACTION_NAMES)) != ACTION_NAMES:
        raise ValueError("Unsupported state ordering")
    return settings


def validate_sample(observation: dict, camera_frame: dict, config: dict, settings: dict, now: float) -> dict:
    state = np.asarray(observation["state"], dtype=np.float64)
    if state.shape != (7,) or not np.isfinite(state).all():
        raise ValueError("State must be seven finite numbers")
    captured, feedback = (float(observation[k]) for k in ("captured_monotonic", "feedback_monotonic"))
    images = camera_frame["images"]
    image_times = {name: float(t) for name, t in camera_frame["image_timestamps"].items()}
    if set(images) != set(config["cameras"]) or set(image_times) != set(images):
        raise ValueError("Camera keys differ from config")
    times = [captured, feedback, *image_times.values()]
    if not all(math.isfinite(t) and 0 <= now - t < 86400 for t in times):
        raise ValueError("Invalid, future or stale monotonic timestamp")
    if (now - feedback) * 1000 > settings["feedback_max_age_ms"]:
        raise ValueError("Stale robot feedback")
    synchronized = [feedback, *image_times.values()]
    skew = (max(synchronized) - min(synchronized)) * 1000
    if skew > settings["max_sync_skew_ms"]:
        raise ValueError(f"Image/state skew {skew:.1f} ms exceeds tolerance")
    for name, image in images.items():
        camera = config["cameras"][name]
        expected = (camera["height"], camera["width"], 3)
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != expected:
            raise ValueError(f"Camera {name}: expected uint8 RGB {expected}")
        if (now - image_times[name]) * 1000 > float(camera.get("max_age_ms", settings["feedback_max_age_ms"])):
            raise ValueError(f"Stale image from {name}")
    return {"state": state.tolist(), "captured_monotonic": captured, "feedback_monotonic": feedback,
            "image_timestamps": image_times, "collected_monotonic": now, "sync_skew_ms": skew}


def record_episode(robot, cameras, output: str | Path, task: str, config: dict, duration: float,
                   *, mock: bool = False, outcome: str = "unknown", clock: Callable = time.perf_counter,
                   sleep: Callable = time.sleep, before_sample: Callable | None = None,
                   metadata: dict | None = None, sample_metadata: Callable | None = None,
                   stop_reason: str = "operator", finalize_files: Callable | None = None) -> dict:
    """Fail on missed ticks rather than omit frames. Completion is not task success."""
    settings = collection_settings(config)
    if not task.strip() or not math.isfinite(duration) or duration <= 0:
        raise ValueError("A task and positive duration are required")
    if outcome not in {"unknown", "success", "failure"}:
        raise ValueError("Invalid task outcome")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    period = 1 / settings["control_hz"]
    count = max(2, int(math.floor(duration * settings["control_hz"] + 1e-9)) + 1)
    started = clock()
    encodings={name:image_encoding(camera) for name,camera in config['cameras'].items()}
    manifest = {
        "schema_version": 1, "format": "piper-raw-v1", "status": "recording",
        "task": task, "task_outcome": outcome, "mock": mock, "frames": 0,
        "expected_frames": count, "requested_duration_s": duration,
        "created_unix_s": time.time(), "started_monotonic": started,
        "state_names": ACTION_NAMES, "joint_unit": "degree", "gripper_unit": "meter_full_opening",
        "action_mode": "absolute_position", "label_semantics": "next_state",
        "label_note": "Export pairs observation[t] with observed state[t+1]; optional operator commands are audit events, not labels.",
        "cameras": {name: {"width": c["width"], "height": c["height"], "color": "RGB",
                             **{k:c[k] for k in ('device','label','fps','fourcc','image_format','jpeg_quality','jpeg_subsampling') if k in c},
                             "max_age_ms": c.get("max_age_ms", settings["feedback_max_age_ms"])}
                    for name, c in config["cameras"].items()}, **settings,
    }
    if metadata:
        manifest["operator_session"] = metadata
    write_json(output / "manifest.json", manifest)
    previous = None
    previous_feedback = None
    previous_images = None
    try:
        with (output / "frames.jsonl").open("x", encoding="utf-8") as stream:
            for index in range(count):
                deadline = started + index * period
                remaining = deadline - clock()
                if remaining > 0:
                    sleep(remaining)
                if before_sample is not None and before_sample(index) is False:
                    if manifest["frames"] < 2:
                        raise RuntimeError("Recording ended before two samples; episode is not exportable")
                    manifest["stop_reason"] = stop_reason
                    break
                if clock() - deadline > period * settings["max_period_error_ratio"]:
                    raise RuntimeError(f"Missed collection deadline at frame {index}; no ticks skipped")
                observation, camera_frame = robot.get_observation(), cameras.read()
                sample = validate_sample(observation, camera_frame, config, settings, clock())
                if sample_metadata:
                    sample.update(sample_metadata())
                if previous is not None:
                    dt = sample["captured_monotonic"] - previous
                    if dt <= 0 or abs(dt - period) > period * settings["max_period_error_ratio"]:
                        raise RuntimeError(f"Nonuniform sampling at frame {index}: {dt:.6f} s")
                    if sample["feedback_monotonic"] <= previous_feedback:
                        raise RuntimeError(f"Repeated robot feedback at frame {index}")
                    if any(sample["image_timestamps"][name] <= previous_images[name]
                           for name in sample["image_timestamps"]):
                        raise RuntimeError(f"Repeated camera frame at frame {index}")
                previous = sample["captured_monotonic"]
                previous_feedback = sample["feedback_monotonic"]
                previous_images = sample["image_timestamps"]
                paths = {}
                for name, image in camera_frame["images"].items():
                    suffix,options=encodings[name]
                    relative = Path("images") / name / f"{index:06d}.{suffix}"
                    (output / relative).parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(image).save(output / relative, **options)
                    paths[name] = relative.as_posix()
                sample.update(frame_index=index, images=paths)
                stream.write(json.dumps(sample, allow_nan=False) + "\n")
                stream.flush()
                manifest["frames"] = index + 1
        # A deliberate operator stop changes length, never the uniform timestamps.
        if finalize_files is not None:
            finalize_files(output)
        manifest.update(status="complete", expected_frames=manifest["frames"],
                        stop_reason=manifest.get("stop_reason", "duration_limit"), finished_monotonic=clock())
        write_json(output / "manifest.json", manifest)
        return manifest
    except BaseException as exc:
        manifest.update(status="failed", task_outcome="unknown", error=f"{type(exc).__name__}: {exc}",
                        finished_monotonic=clock())
        write_json(output / "manifest.json", manifest)
        raise
