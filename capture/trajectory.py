"""Offline joint-space plans. Source camera frames are used only for review."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from .bounded_smoothing import bounded_smooth

from .jog import JAW_OFFSET_M, KIN
from .raw import ACTION_NAMES


@dataclass(frozen=True)
class Options:
    # Smoothing horizon for the bounded acceleration fit, in seconds.
    smooth_s: float = .15
    shorten_pauses: bool = True
    preserve_from_s: float | None = None


def grasp_events(width):
    """Candidate events for operator review; feedback alone cannot prove intent."""
    events = {}
    reference = low = width[0]
    closed = False
    for i, w in enumerate(width[1:], 1):
        if closed:
            low = min(low, w)
            if w - low < .002:
                continue
            closed = False
        elif reference - w >= .002:
            events[i] = ("close", 0.)
            closed, low = True, w
            continue
        elif w - reference < .0004:
            continue
        events[i] = ("open", float(w))
        reference = w
    return events


def keep_samples(values, protected, times, fps):
    # Bound the entire span of a dwell. Testing adjacent differences alone
    # would mistake a slow, deliberate insertion for a removable pause.
    keep = np.ones(len(values), dtype=bool)
    tolerance = np.array([.12] * 6 + [.0003])
    edge = max(1, round(.25 * fps))
    start = 0
    while start < len(values):
        end = start + 1
        if not protected[start]:
            lo = hi = values[start]
            while end < len(values) and not protected[end]:
                lo = np.minimum(lo, values[end])
                hi = np.maximum(hi, values[end])
                if np.any(hi - lo > tolerance):
                    break
                end += 1
            if times[end-1] - times[start] >= 1.25:
                drift = np.abs(np.median(values[end-edge:end], axis=0) -
                               np.median(values[start:start+edge], axis=0))
                if np.all(drift <= tolerance/4):
                    keep[start+edge:end-edge] = False
        start = end
    return np.flatnonzero(keep)


def jaw_positions(joints_deg):
    result = []
    for q in np.deg2rad(joints_deg):
        frame = KIN.forward(q)
        result.append(1000 * (frame[:3, 3] + JAW_OFFSET_M * frame[:3, 2]))
    return np.asarray(result)


class Plan:
    def __init__(self, source, options=Options(), *, saved=None):
        self.source = Path(source).resolve()
        self.options = options
        m = json.loads((self.source / "manifest.json").read_text(encoding="utf8"))
        if (m.get("format") != "piper-raw-v1" or m.get("status") != "complete"
                or m.get("state_names") != ACTION_NAMES or m.get("joint_unit") != "degree"
                or m.get("gripper_unit") != "meter_full_opening" or m.get("mock", False)):
            raise ValueError("需要完整的 PiPER 实机示范（六轴角度和夹爪开度）")
        self.task = m["task"]
        self.fps = float(m["control_hz"])
        raw = (self.source / "frames.jsonl").read_bytes()
        self.source_hash = hashlib.sha256(raw).hexdigest()
        self.rows = [json.loads(line) for line in raw.splitlines()]
        n = len(self.rows)
        if (n < 2 or n != m["frames"] or n != m["expected_frames"]
                or any(row["frame_index"] != i for i, row in enumerate(self.rows))):
            raise ValueError("源轨迹帧数或帧序不完整")
        self.original = np.array([row["state"] for row in self.rows], dtype=float)
        self.source_t = np.array([row["captured_monotonic"] for row in self.rows], dtype=float)
        self.source_t -= self.source_t[0]
        if (not np.isfinite(self.fps) or self.fps <= 0 or self.original.shape != (n, 7)
                or not np.isfinite(self.original).all() or not np.isfinite(self.source_t).all()
                or np.any(np.abs(np.diff(self.source_t)*self.fps-1) > m["max_period_error_ratio"] + 1e-6)
                or np.any(np.diff(self.source_t) <= 0)):
            raise ValueError("源轨迹时间或实测状态无效")
        if not .03 <= options.smooth_s <= .4:
            raise ValueError("平滑时间应在 0.03–0.40 秒之间")
        protected = np.array([bool(r.get("human_correction")) for r in self.rows])
        width = self.original[:, 6]
        if np.any((width < -.001) | (width > .071)):
            raise ValueError("源轨迹的夹爪开度超出已有反馈容差 −1–71 mm")
        width = np.clip(width, 0., .07)
        self.events = grasp_events(width)
        # Keep gripper transition timing without freezing joint vibration.
        changes = np.union1d(np.flatnonzero(np.abs(np.diff(width, prepend=width[0])) >= .0003),
                             np.array(list(self.events), dtype=int))
        margin = max(1, round(.25*self.fps))
        protected[[0, -1]] = True
        if options.preserve_from_s is not None:
            if not 0 <= options.preserve_from_s <= self.source_t[-1]:
                raise ValueError("保留段起点超出原录制时长")
            protected |= self.source_t >= options.preserve_from_s
        timing_protected = protected.copy()
        for idx in changes:
            timing_protected[max(0, idx-margin):idx+margin+1] = True
        self.timing_protected = timing_protected
        if saved is None:
            self.smooth_knots(protected)
        else:
            self.restore_knots(saved, protected)
        self.width = width[self.indices]
        self.curve = PchipInterpolator(self.t, self.q, axis=0, extrapolate=False)
        self.original_xyz = jaw_positions(self.original[:, :6])
        self.xyz = jaw_positions(self.q)
        self.max_deviation_mm = float(np.linalg.norm(self.xyz-self.original_xyz[self.indices], axis=1).max())
        def acceleration_rms(q, t):
            if len(t) < 3:
                return 0.
            v = np.diff(q, axis=0) / np.diff(t)[:, None]
            dt = ((t[2:] - t[:-2])/2)[:, None]
            return float(np.sqrt(np.mean((np.diff(v, axis=0)/dt)**2)))
        self.acceleration = (acceleration_rms(self.original[self.indices, :6], self.t),
                             acceleration_rms(self.q, self.t))

    def smooth_knots(self, protected):
        options = self.options
        idx = (keep_samples(self.original, self.timing_protected, self.source_t, self.fps)
               if options.shorten_pauses else np.arange(len(self.rows)))
        self.indices = idx
        dt = np.diff(self.source_t[idx])
        dt[np.diff(idx) > 1] = 1/self.fps
        self.t = np.r_[0., np.cumsum(dt)]
        joints = self.original[idx, :6]
        # Solve a convex acceleration-regularized fit with the existing local
        # +/-0.4 degree bounds. A sharp corner cannot attenuate other samples.
        # Removed dwell spans split the fit: no kernel crosses a deleted span.
        result = joints.copy()
        cuts = np.r_[0, np.flatnonzero(np.diff(idx) > 1)+1, len(idx)]
        weight = (options.smooth_s*self.fps)**4
        for begin, end in zip(cuts[:-1], cuts[1:]):
            q = joints[begin:end]
            if len(q) < 3:
                continue
            fixed = protected[idx[begin:end]].copy()
            fixed[[0,-1]] = True
            free = np.flatnonzero(~fixed)
            if not len(free):
                continue
            result[begin:end] = bounded_smooth(q,fixed,weight)
        self.q = np.round(result, 9)

    def restore_knots(self, saved, protected):
        if self.source_hash != saved["frames_sha256"]:
            raise ValueError("源轨迹已变化，请重新预览")
        idx = np.asarray(saved["source_frames"])
        t = np.asarray(saved["time_s"], dtype=float)
        q = np.asarray(saved["joints_deg"], dtype=float)
        if (idx.ndim != 1 or idx.dtype.kind not in "iu" or len(idx) < 2 or idx[0] != 0
                or idx[-1] != len(self.rows)-1 or np.any(idx[1:] <= idx[:-1])
                or not np.isin(np.flatnonzero(protected), idx).all()
                or q.shape != (len(idx),6) or not np.isfinite(q).all()
                or t.shape != idx.shape or not np.isfinite(t).all() or t[0] != 0
                or np.any(np.diff(t) <= 0) or t[-1] > self.source_t[-1]+1e-6):
            raise ValueError("保存方案的节点或时间无效")
        source = self.original[idx]
        if (not np.array_equal(saved["observed_width_m"], np.clip(source[:,6], 0., .07))
                or np.max(np.abs(q-source[:,:6])) > .400001
                or not np.allclose(q[protected[idx]], source[protected[idx],:6], atol=1e-8, rtol=0)):
            raise ValueError("保存方案与源关节点、夹爪开度不一致")
        self.indices, self.t, self.q = idx, t, q

    def target(self, elapsed):
        at = np.clip(elapsed, 0., self.t[-1])
        return self.curve(at), float(np.interp(at, self.t, self.width))

    def gripper_commands(self, mode):
        if mode == "grasp":
            return [(float(self.t[k]), *self.events[i]) for k, i in enumerate(self.indices) if i in self.events]
        if mode != "width":
            raise ValueError("未知夹爪回放模式")
        result = []
        last = self.width[0]
        for t, w in zip(self.t[1:], self.width[1:]):
            if abs(w-last) >= .0004:
                result.append((float(t), "narrow" if w < last else "open", float(w)))
                last = w
        return result

    def save(self):
        payload = dict(format="piper-joint-replay-v1", source=self.source.name,
                       smoothing_algorithm="bounded_acceleration_v2",
                       frames_sha256=self.source_hash, options=asdict(self.options),
                       time_s=self.t.round(8).tolist(), source_frames=self.indices.tolist(),
                       joints_deg=self.q.tolist(), observed_width_m=self.width.tolist(),
                       inferred_grasp_events=self.gripper_commands("grasp"))
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf8")
        self.plan_id = hashlib.sha256(data).hexdigest()
        folder = self.source.parent / "replay_plans"
        folder.mkdir(exist_ok=True)
        self.path = folder / f"{self.source.name}-{self.plan_id[:12]}.json"
        if not self.path.exists():
            # Concurrent previews produce identical contents at this address.
            from tempfile import NamedTemporaryFile
            with NamedTemporaryFile(dir=folder, delete=False) as f:
                f.write(data)
            Path(f.name).replace(self.path)
        elif self.path.read_bytes() != data:
            raise ValueError(f"已有方案内容与校验值不符：{self.path.name}")
        return self.path

    @classmethod
    def reopen(cls, path, root):
        path, root = Path(path), Path(root).resolve()
        data = path.read_bytes()
        saved = json.loads(data)
        source = (root / saved["source"]).resolve()
        if saved.get("format") != "piper-joint-replay-v1" or source.parent != root:
            raise ValueError("方案格式或原始示教目录无效")
        digest = hashlib.sha256(data).hexdigest()
        if path.stem.startswith(source.name+"-") and path.stem != f"{source.name}-{digest[:12]}":
            raise ValueError("保存的轨迹与文件校验值不同")
        if path.name == "replay_plan.json" and (path.parent/"manifest.json").is_file():
            info = json.loads((path.parent/"manifest.json").read_text(encoding="utf8"))
            if info.get("operator_session", {}).get("replay", {}).get("plan_sha256") != digest:
                raise ValueError("重录目录中的轨迹与校验值不同")
        plan = cls(source, Options(**saved["options"]), saved=saved)
        plan.plan_id, plan.path = digest, path.resolve()
        return plan
