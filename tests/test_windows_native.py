import os
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

from capture.process_io import readable
from piper_controls import Controller


@unittest.skipUnless(os.name == "nt", "requires Windows")
class WindowsNativeTests(unittest.TestCase):
    def test_gamepad_pipe_reports_data_and_eof(self):
        cmd = [sys.executable, "-c", "import sys; sys.stdin.readline(); print('ready', flush=True)"]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              creationflags=subprocess.CREATE_NO_WINDOW) as child:
            self.assertFalse(readable(child.stdout, .025))
            child.stdin.write(b"?\n")
            child.stdin.flush()
            self.assertTrue(readable(child.stdout, 3))
            self.assertEqual(child.stdout.readline().strip(), b"ready")
            child.wait(timeout=3)
            self.assertTrue(readable(child.stdout, .1))
            self.assertEqual(child.stdout.read(), b"")

    def test_lost_status_closes_retransmitting_channel_without_confirming_stop(self):
        controller = Controller()
        controller.arm = mock.Mock()
        controller.arm.get_arm_status.return_value = SimpleNamespace(timestamp=0.)
        controller.trace_stop_pose = mock.Mock()
        controller.stop_arm()
        controller.arm.electronic_emergency_stop.assert_called()
        controller.arm.disconnect.assert_called_once()
        kind, message = controller.events.get_nowait()
        self.assertEqual(kind, "error")
        self.assertIn("未收到本次电子急停确认", message)

    def test_pad_uses_in_process_xinput_without_spawning_subprocess(self):
        from capture.teleop import Pad
        sample_state = {"id": "xinput:0", "name": "Xbox (Windows XInput 1)", "axes": {}, "buttons": {}, "hat": [0, 0]}
        with (mock.patch("capture.pad.windows_xinput", return_value=lambda: sample_state),
              mock.patch("capture.teleop.subprocess.Popen", side_effect=AssertionError("should not spawn"))):
            pad = Pad()
            self.assertEqual(pad.poll(lambda: None), sample_state)
            pad.close()

    def test_cando_dll_loader_does_not_grow_path(self):
        import importlib.util
        from pathlib import Path
        dll_src = Path(__file__).resolve().parents[1] / "drivers" / "python-can-agx-cando" / "agx_cando" / "dll.py"
        spec = importlib.util.spec_from_file_location("_test_agx_cando_dll", dll_src)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fake_dll = Path(__file__).resolve()
        original_path = os.environ.get("PATH", "")
        try:
            with (mock.patch.object(mod, "resolve_cando_dll_path", return_value=fake_dll),
                  mock.patch.object(mod.ctypes, "WinDLL", return_value="ok"),
                  mock.patch.object(mod.os, "add_dll_directory", return_value=object()) as add_dir):
                for _ in range(5):
                    self.assertEqual(mod.load_cando_dll(), "ok")
                path_after = os.environ.get("PATH", "")
                entries = path_after.split(os.pathsep)
                self.assertEqual(entries.count(str(fake_dll.parent)), 1)
                add_dir.assert_called_once_with(str(fake_dll.parent))
        finally:
            os.environ["PATH"] = original_path
