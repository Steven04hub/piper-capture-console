from types import SimpleNamespace
from unittest import TestCase

from capture.pad import deadzone, sdl_sample


class LinuxGamepadInputTests(TestCase):
    def test_deadzone_curve_softens_center_and_reaches_full_throw(self):
        self.assertEqual(deadzone(0.0), 0.0)
        self.assertEqual(deadzone(0.10), 0.0)
        self.assertEqual(deadzone(-0.11), 0.0)
        self.assertAlmostEqual(deadzone(1.0), 1.0)
        self.assertAlmostEqual(deadzone(-1.0), -1.0)
        mid = deadzone(21000 / 32767)
        self.assertGreater(mid, 0.5)
        self.assertLess(mid, 0.65)

    def test_sdl_sample_maps_axes_buttons_and_dpad(self):
        pg = SimpleNamespace(
            CONTROLLER_AXIS_LEFTX=0,
            CONTROLLER_AXIS_LEFTY=1,
            CONTROLLER_AXIS_RIGHTX=2,
            CONTROLLER_AXIS_RIGHTY=3,
            CONTROLLER_AXIS_TRIGGERLEFT=4,
            CONTROLLER_AXIS_TRIGGERRIGHT=5,
            CONTROLLER_BUTTON_LEFTSHOULDER=10,
            CONTROLLER_BUTTON_RIGHTSHOULDER=11,
            CONTROLLER_BUTTON_X=12,
            CONTROLLER_BUTTON_Y=13,
            CONTROLLER_BUTTON_BACK=14,
            CONTROLLER_BUTTON_START=15,
            CONTROLLER_BUTTON_A=16,
            CONTROLLER_BUTTON_B=17,
            CONTROLLER_BUTTON_DPAD_UP=20,
            CONTROLLER_BUTTON_DPAD_DOWN=21,
            CONTROLLER_BUTTON_DPAD_LEFT=22,
            CONTROLLER_BUTTON_DPAD_RIGHT=23,
        )
        axes = {0: -32768, 1: -32768, 2: 32767, 3: 32767, 4: 32767, 5: 0}
        buttons = {k: 1 for k in (10, 11, 12, 13, 14, 15, 16, 17, 20, 23)}
        device = SimpleNamespace(
            name="Xbox Controller",
            id=0,
            get_axis=lambda idx: axes.get(idx, 0),
            get_button=lambda idx: buttons.get(idx, 0),
        )
        state = sdl_sample(device, pg)
        self.assertEqual(state["id"], 0)
        self.assertEqual(state["name"], "Xbox Controller")
        self.assertEqual(state["axes"], {
            "left_x": -1.0,
            "left_y": -1.0,
            "right_x": 1.0,
            "right_y": 1.0,
            "left_trigger": 1.0,
            "right_trigger": 0.0,
        })
        self.assertTrue(all(state["buttons"].values()))
        self.assertEqual(state["hat"], [1, 1])
