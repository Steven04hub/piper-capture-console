import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import piper_can_link as link


class CanLinkTests(TestCase):
    def test_interface_problem_checks_presence_identity_and_up_flag(self):
        with TemporaryDirectory() as tmp, mock.patch.object(link, "NET", Path(tmp)):
            self.assertIn("等待 Linux SocketCAN", link.interface_problem("can0"))
            iface = Path(tmp) / "can0"
            iface.mkdir()
            (iface / "flags").write_text("0x0\n", encoding="utf-8")
            with mock.patch.object(link, "is_piper", return_value=False):
                self.assertIn("其他设备", link.interface_problem("can0"))
            with mock.patch.object(link, "is_piper", return_value=True):
                self.assertIn("未启用", link.interface_problem("can0"))
                (iface / "flags").write_text("0x1\n", encoding="utf-8")
                self.assertEqual(link.interface_problem("can0"), "")

    def test_link_up_without_feedback_does_not_cycle_interface(self):
        with TemporaryDirectory() as tmp, mock.patch.object(link, "NET", Path(tmp)):
            (link.NET / "can0").mkdir()
            current = [dict(flags=["UP"], linkinfo=dict(info_data=dict(bittiming=dict(bitrate=1_000_000))))]
            with (mock.patch.object(link, "is_piper", return_value=True),
                  mock.patch.object(link.subprocess, "check_output", return_value=json.dumps(current)),
                  mock.patch.object(link.subprocess, "run") as run,
                  mock.patch.object(link, "has_status_frame", return_value=False)):
                self.assertIn("等待机械臂反馈", link.update_link("can0"))
                run.assert_not_called()

    def test_foreign_can0_is_never_configured_or_opened(self):
        with TemporaryDirectory() as tmp, mock.patch.object(link, "NET", Path(tmp)):
            (link.NET / "can0").mkdir()
            with mock.patch.object(link.subprocess, "run") as run:
                self.assertIn("其他设备", link.interface_problem("can0"))
                self.assertIn("其他设备", link.update_link("can0"))
                run.assert_not_called()
