"""Connect the Windows controller to the separate ROS 2 Humble Servo process."""
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
from time import perf_counter

from piper_ws_original.servo_bridge.core import ordered_values


ROOT = Path(__file__).resolve().parents[1]


class MoveItCandidate:
    def __init__(self, feedback, timeout, interrupt):
        self.timeout = timeout
        self.interrupt = interrupt
        self.replies = queue.SimpleQueue()
        command = ["bash", "-c", ". /opt/ros/humble/setup.bash && exec python3 -u -m capture.moveit_worker"]
        if os.name == "nt":
            command = ["wsl.exe", "--distribution", "PiPER-Servo22", "--cd", str(ROOT), "--exec", *command]
        log_dir = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "PiPER" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / "moveit-servo.log"
        with self.log_path.open("ab") as log:
            self.proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=log, encoding="utf-8", bufsize=1,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._read_replies, daemon=True).start()
        try:
            self._request(feedback, [0.] * 6, 30., startup=True)
        except BaseException:
            self.close()
            raise

    def _read_replies(self):
        try:
            for line in self.proc.stdout:
                self.replies.put(json.loads(line))
        except (OSError, ValueError) as exc:
            self.replies.put({"error": str(exc)})
        finally:
            self.replies.put({"error": f"MoveIt Servo 已退出，日志位于 {self.log_path}"})

    def _request(self, feedback, velocity, timeout, *, startup=False):
        payload = dict(q=feedback.q.tolist(), width=feedback.width, velocity=list(velocity), startup=startup)
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
        except OSError as exc:
            raise RuntimeError(f"MoveIt Servo 输入已断开，日志位于 {self.log_path}") from exc
        deadline = perf_counter() + timeout
        while True:
            self.interrupt()
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise RuntimeError(f"MoveIt Servo 候选超时，日志位于 {self.log_path}")
            try:
                reply = self.replies.get(timeout=min(remaining, .01))
            except queue.Empty:
                continue
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply

    def sample(self, feedback, velocity):
        reply = self._request(feedback, velocity, self.timeout)
        status = reply["status"]
        if status not in (0, 1, 6):
            return feedback.q, velocity, status
        names = reply["names"]
        return (ordered_values(names, reply["positions"]),
                ordered_values(names, reply["velocities"]), status)

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        finally:
            self.proc.stdout.close()
