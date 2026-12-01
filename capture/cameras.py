"""Two independent MJPEG streams, timestamped on reception in the local monotonic clock domain."""
import io
from collections import deque
import os
from pathlib import Path
import shutil
import subprocess
import threading
from time import perf_counter as monotonic

import numpy as np
from PIL import Image

from .process_io import readable


class Camera:
    def __init__(self, cfg):
        self.cfg = cfg
        self.latest = None
        self.frames = deque(maxlen=16)
        self.error = None
        self.closing = threading.Event()
        self.lock = threading.Lock()
        self.process = None
        self.thread = threading.Thread(target=self._receive, daemon=True)

    def command(self):
        path = self.cfg["device"]
        if os.name != "nt":
            if not Path(path).exists():
                raise RuntimeError(f"等待 Linux 相机设备 {path}")
            exe = shutil.which("ffmpeg")
            if not exe:
                raise RuntimeError("Linux 相机需要 ffmpeg")
            source = ["-probesize", "32", "-analyzeduration", "0", "-fpsprobesize", "0",
                      "-f", "v4l2", "-input_format", "mjpeg"]
        else:
            exe = shutil.which("ffmpeg.exe") or os.environ.get("PIPER_FFMPEG_WINDOWS")
            if not exe:
                raise RuntimeError("Windows 相机需要 ffmpeg.exe")
            source = ["-probesize", "32", "-analyzeduration", "0", "-fpsprobesize", "0",
                      "-f", "dshow", "-vcodec", "mjpeg"]
            path = "video=" + self.cfg["windows_device"]
        return [exe, "-hide_banner", "-loglevel", "error", *source, "-video_size", "640x480",
                "-framerate", "30", "-i", path, "-map", "0:v:0", "-c:v", "copy",
                "-f", "image2pipe", "-flush_packets", "1", "pipe:1"]

    def _receive(self):
        while not self.closing.is_set():
            try:
                self._read_stream()
            except (OSError, RuntimeError) as exc:
                self.error = str(exc)
            finally:
                self._stop_process()
            self.closing.wait(1.)

    def _read_stream(self):
        command = self.command()
        with self.lock:
            if self.closing.is_set():
                return
            proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, bufsize=0,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.process = proc
        buf = bytearray()
        deadline = monotonic() + self.cfg.get("connect_timeout_s", 15.)
        while not self.closing.is_set():
            if monotonic() > deadline:
                raise RuntimeError("相机图像超时，正在重新打开视频设备")
            if not readable(proc.stdout, .2):
                continue
            data = os.read(proc.stdout.fileno(), 65536)
            if not data:
                raise RuntimeError("相机视频流已关闭，正在重新连接")
            buf.extend(data)
            start = buf.find(b"\xff\xd8")
            while start >= 0:
                end = buf.find(b"\xff\xd9", start + 2)
                if end < 0:
                    break
                frame = bytes(buf[start:end+2])
                stamp = monotonic()
                self.latest = (stamp, frame)
                self.frames.append(self.latest)
                self.error = None
                deadline = stamp + 1.
                del buf[:end+2]
                start = buf.find(b"\xff\xd8")
            if len(buf) > 2_000_000:
                raise RuntimeError("无效的 MJPEG 图像流")

    def _stop_process(self):
        with self.lock:
            p = self.process
            if p is None:
                return
            if p.poll() is None:
                try:
                    p.stdin.write(b"q\n")
                    p.stdin.flush()
                    p.wait(.8)
                except (OSError, subprocess.TimeoutExpired):
                    p.kill()
                    p.wait()
            # The reading thread may still be in select/read when close() wakes it.
            if threading.current_thread() is self.thread:
                p.stdin.close()
                p.stdout.close()
                self.process = None

    def close(self):
        self.closing.set()
        self._stop_process()
        self.thread.join(timeout=3)

    def current(self):
        pair = self.latest
        if self.error or not pair or monotonic() - pair[0] > self.cfg["max_age_ms"] / 1000:
            raise RuntimeError(self.error or "等待新画面")
        return pair


class Cameras:
    def __init__(self, config):
        self.views = {key: Camera(cfg) for key, cfg in config.items()}
        for cam in self.views.values():
            cam.thread.start()

    def read(self, at=None, previous=None):
        result = {"image_timestamps": {}, "images": {}}
        for name, cam in self.views.items():
            stamp, data = cam.current()
            if at is not None:
                candidates = [p for p in tuple(cam.frames)
                              if p[0] > previous.get(name, -1) and abs(p[0]-at) <= .045]
                if not candidates:
                    raise RuntimeError(f"{name} 缺少当前采样时刻的新图像")
                stamp, data = min(candidates, key=lambda p: abs(p[0]-at))
            with Image.open(io.BytesIO(data)) as img:
                result["images"][name] = np.asarray(img.convert("RGB"))
            result["image_timestamps"][name] = stamp
        return result

    def close(self):
        for cam in self.views.values():
            cam.close()
