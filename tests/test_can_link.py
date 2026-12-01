import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import piper_can_link as link


class CanLinkTests(TestCase):
    def test_windows_uses_serial_and_current_port(self):
        instance = "USB\\VID_1D50&PID_606F\\TESTSERIAL0001"
        adapter = dict(InstanceId=instance, BusId="4-7", PersistedGuid="bound", ClientIPAddress=None)
        other = dict(adapter, InstanceId=instance + "1", BusId="1-3")
        for devices, attach in (([other], False), ([other, adapter], True),
                                ([dict(adapter, ClientIPAddress="in use")], False),
                                ([dict(adapter, PersistedGuid=None)], False)):
            with (self.subTest(devices=devices),
                  mock.patch.object(link, "INSTANCE", instance),
                  mock.patch.object(link.subprocess, "run") as run):
                run.return_value = SimpleNamespace(stdout=json.dumps(dict(Devices=devices)).encode())
                link.windows_attach()
                self.assertEqual(run.call_count, 2 if attach else 1)
                if attach:
                    self.assertEqual(run.call_args.args[0][-2:], ["--busid", "4-7"])

    def test_link_up_without_feedback_does_not_cycle_usb_or_interface(self):
        with TemporaryDirectory() as tmp, mock.patch.object(link, "NET", Path(tmp)):
            (link.NET/"can0").mkdir()
            current = [dict(flags=["UP"], linkinfo=dict(info_data=dict(bittiming=dict(bitrate=1_000_000))))]
            with (mock.patch.object(link, "is_piper", return_value=True),
                  mock.patch.object(link.subprocess, "check_output", return_value=json.dumps(current)),
                  mock.patch.object(link.subprocess, "run") as run,
                  mock.patch.object(link, "has_status_frame", return_value=False)):
                self.assertIn("等待机械臂反馈", link.update_link())
                run.assert_not_called()

    def test_foreign_can0_is_never_configured_or_opened(self):
        with TemporaryDirectory() as tmp, mock.patch.object(link, "NET", Path(tmp)):
            (link.NET/"can0").mkdir()
            with mock.patch.object(link.subprocess, "run") as run:
                self.assertIn("其他设备", link.interface_problem())
                self.assertEqual(link.interface_problem(), link.update_link())
                run.assert_not_called()
