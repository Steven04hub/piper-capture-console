"""Read gamepad input on Linux through SDL2 (pygame-ce)."""
import json
import math
import os
import sys


# Deadzone rescaling adapted from the downloaded Gamepad_PiPER adapter (GAMEPAD_LICENSE).
def deadzone(value, width=.12):
    value = max(-1., min(1., value))
    scaled = max(0., abs(value) - width) / (1. - width)
    # Gentle blend softens micro-adjustments near center while preserving full speed.
    return math.copysign(scaled * (.7 + .3 * scaled), value)


AXIS_MAP = (
    ("left_x", "LEFTX"),
    ("left_y", "LEFTY"),
    ("right_x", "RIGHTX"),
    ("right_y", "RIGHTY"),
    ("left_trigger", "TRIGGERLEFT"),
    ("right_trigger", "TRIGGERRIGHT"),
)
BUTTON_MAP = (
    ("lb", "LEFTSHOULDER"),
    ("rb", "RIGHTSHOULDER"),
    ("x", "X"),
    ("y", "Y"),
    ("back", "BACK"),
    ("start", "START"),
    ("a", "A"),
    ("b", "B"),
)


def sdl_sample(device, pg):
    def axis(name):
        return deadzone(device.get_axis(getattr(pg, "CONTROLLER_AXIS_" + name)) / 32767)

    def button(name):
        return int(device.get_button(getattr(pg, "CONTROLLER_BUTTON_" + name)))

    return {
        "name": device.name,
        "id": device.id,
        "axes": {k: axis(v) for k, v in AXIS_MAP},
        "hat": [button("DPAD_RIGHT") - button("DPAD_LEFT"), button("DPAD_UP") - button("DPAD_DOWN")],
        "buttons": {k: bool(button(v)) for k, v in BUTTON_MAP},
    }


def main():
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame as pg
    from pygame._sdl2 import controller

    pg.display.init()
    pg.display.set_mode((1, 1))
    controller.init()
    device = None
    for _ in sys.stdin:
        pg.event.pump()
        if device is None or not device.attached():
            device = next((controller.Controller(i) for i in range(controller.get_count())
                           if controller.is_controller(i)), None)
        if not device:
            print("null", flush=True)
            continue
        print(json.dumps(sdl_sample(device, pg), ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
