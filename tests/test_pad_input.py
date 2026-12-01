import ctypes
from types import SimpleNamespace
from unittest import TestCase, mock

from capture.pad import XINPUT_STATE, windows_xinput, xinput_sample


class XboxInputTests(TestCase):
    def test_axis_signs_and_buttons(self):
        packet = XINPUT_STATE.pack(1, 0xF339, 255, 0, -32768, 32767, 32767, -32768)
        state = xinput_sample(2, packet)
        self.assertEqual(state["id"], "xinput:2")
        self.assertEqual(state["axes"], {"left_x":-1., "left_y":-1., "right_x":1., "right_y":1.,
                                        "left_trigger":1., "right_trigger":0.})
        self.assertTrue(all(state["buttons"].values()))
        self.assertEqual(state["hat"], [1,1])

    def test_fresh_packets_and_disconnect_stay_on_selected_slot(self):
        packets = {1:XINPUT_STATE.pack(20, 0, 0, 0, 0, 0, 0, 0)}
        def get_state(slot, buffer):
            if slot not in packets:
                return 1167
            ctypes.memmove(buffer, packets[slot], XINPUT_STATE.size)
            return 0
        api = SimpleNamespace(XInputGetState=get_state)
        with mock.patch.object(ctypes, "WinDLL", return_value=api, create=True):
            read = windows_xinput()
            self.assertFalse(read()["buttons"]["lb"])
            packets[1] = XINPUT_STATE.pack(21, 0x100, 0, 0, 21000, 2000, 0, 0)
            self.assertTrue(read()["buttons"]["lb"])
            self.assertGreater(read()["axes"]["left_x"], .5)
            self.assertEqual(read()["axes"]["left_y"], 0.)
            packets[0] = packets.pop(1)
            self.assertIsNone(read())
            packets.clear()
            self.assertIsNone(windows_xinput())
