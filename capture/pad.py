"""Read Xbox input through Windows XInput and other controllers through SDL."""
import ctypes
import json
import math
import os
import struct
import sys

# Deadzone rescaling adapted from the downloaded Gamepad_PiPER adapter (GAMEPAD_LICENSE).
def deadzone(value, width=.12):
    value = max(-1., min(1., value))
    scaled = max(0., abs(value) - width) / (1. - width)
    # Gentle blend softens micro-adjustments near center while preserving full speed.
    return math.copysign(scaled * (.7 + .3 * scaled), value)


XINPUT_STATE = struct.Struct("<IHBBhhhh")
XINPUT_BUTTONS = {"lb":0x0100, "rb":0x0200, "x":0x4000, "y":0x8000,
                  "back":0x0020, "start":0x0010, "a":0x1000, "b":0x2000}


def xinput_sample(slot, raw):
    _, keys, lt, rt, lx, ly, rx, ry = XINPUT_STATE.unpack(raw)
    # SDL and the teleop policies use negative Y for a forward stick.
    return {
        "name": f"Xbox (Windows XInput {slot+1})", "id": f"xinput:{slot}",
        "axes": {"left_x":deadzone(lx / 32767), "left_y":deadzone(-ly / 32767),
                 "right_x":deadzone(rx / 32767), "right_y":deadzone(-ry / 32767),
                 "left_trigger":deadzone(lt / 255), "right_trigger":deadzone(rt / 255)},
        "hat": [int(bool(keys & 8))-int(bool(keys & 4)), int(bool(keys & 1))-int(bool(keys & 2))],
        "buttons": {key:bool(keys & mask) for key,mask in XINPUT_BUTTONS.items()},
    }


def windows_xinput():
    try:
        get_state = ctypes.WinDLL("xinput1_4").XInputGetState
    except (OSError, AttributeError):
        return None
    get_state.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    get_state.restype = ctypes.c_uint32
    raw = ctypes.create_string_buffer(XINPUT_STATE.size)

    def read(slot):
        result = get_state(slot, ctypes.byref(raw))
        if result == 1167:  # ERROR_DEVICE_NOT_CONNECTED
            return None
        if result:
            raise OSError(result, "XInputGetState")
        return xinput_sample(slot, raw.raw)

    for slot in range(4):
        if read(slot) is not None:
            # A disconnected slot reports null rather than handing a live arm to another pad.
            return lambda: read(slot)
    return None


def main():
    if sys.platform == "win32":
        read = windows_xinput()
        if read is not None:
            for _ in sys.stdin:
                print(json.dumps(read()), flush=True)
            return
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
        def axis(name):
            return deadzone(device.get_axis(getattr(pg, "CONTROLLER_AXIS_" + name)) / 32767)
        def button(name):
            return int(device.get_button(getattr(pg, "CONTROLLER_BUTTON_" + name)))
        output = {
            "name": device.name, "id": device.id,
            "axes": {k:axis(v) for k,v in (("left_x","LEFTX"),("left_y","LEFTY"),
                     ("right_x","RIGHTX"),("right_y","RIGHTY"),("left_trigger","TRIGGERLEFT"),
                     ("right_trigger","TRIGGERRIGHT"))},
            "hat": [button("DPAD_RIGHT")-button("DPAD_LEFT"), button("DPAD_UP")-button("DPAD_DOWN")],
            "buttons": {k:bool(button(v)) for k,v in (("lb","LEFTSHOULDER"),("rb","RIGHTSHOULDER"),
                        ("x","X"),("y","Y"),("back","BACK"),("start","START"),("a","A"),("b","B"))},
        }
        print(json.dumps(output, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
