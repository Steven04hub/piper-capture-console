"""Read the two Orbbec depth streams and their factory intrinsics on Windows."""
from contextlib import ExitStack
import ctypes as c
import os
from pathlib import Path

import numpy as np


class DeviceInfo(c.Structure):
    _fields_ = [(name, c.c_char * 256) for name in ("uri", "vendor", "name", "serial")] + [
        ("vid", c.c_uint16), ("pid", c.c_uint16)]


class VideoMode(c.Structure):
    _fields_ = [(name, c.c_int) for name in ("format", "width", "height", "fps")]


class Frame(c.Structure):
    _fields_ = [("size", c.c_int), ("data", c.c_void_p), ("sensor", c.c_int),
                ("timestamp", c.c_uint64), ("index", c.c_int), ("width", c.c_int),
                ("height", c.c_int), ("mode", VideoMode), ("cropped", c.c_int),
                ("crop_x", c.c_int), ("crop_y", c.c_int), ("stride", c.c_int)]


MODELS = {0x0403: ("Astra Pro", 480), 0x0657: ("Dabai DC1", 400)}


def main():
    runtime = Path(__file__).resolve().parents[1] / "drivers" / "OpenNI2"
    with os.add_dll_directory(str(runtime)), ExitStack() as cleanup:
        lib = c.CDLL(str(runtime / "OpenNI2.dll"))
        pointer, integer, handle = c.POINTER, c.c_int, c.c_void_p

        def bind(name, result, *args):
            fn = getattr(lib, "oni" + name)
            fn.argtypes, fn.restype = args, result
            return fn

        error = bind("GetExtendedError", c.c_char_p)

        def check(result):
            if result:
                raise RuntimeError((error() or b"OpenNI error").decode(errors="replace"))

        check(bind("Initialize", integer, integer)(2003))
        cleanup.callback(bind("Shutdown", None))
        devices, count = pointer(DeviceInfo)(), integer()
        check(bind("GetDeviceList", integer, pointer(pointer(DeviceInfo)), pointer(integer))(
            c.byref(devices), c.byref(count)))
        cleanup.callback(bind("ReleaseDeviceList", None, pointer(DeviceInfo)), devices)
        found = set()
        for index in range(count.value):
            info = devices[index]
            if info.vid != 0x2BC5 or info.pid not in MODELS:
                continue
            name, height = MODELS[info.pid]
            with ExitStack() as device_cleanup:
                device, stream = handle(), handle()
                check(bind("DeviceOpen", integer, c.c_char_p, pointer(handle))(info.uri, c.byref(device)))
                device_cleanup.callback(bind("DeviceClose", None, handle), device)
                check(bind("DeviceCreateStream", integer, handle, integer, pointer(handle))(
                    device, 3, c.byref(stream)))
                device_cleanup.callback(bind("StreamDestroy", None, handle), stream)
                mode = VideoMode(100, 640, height, 30)  # DEPTH_1_MM
                check(bind("StreamSetProperty", integer, handle, integer, handle, integer)(
                    stream, 3, c.byref(mode), c.sizeof(mode)))
                check(bind("StreamStart", integer, handle)(stream))
                device_cleanup.callback(bind("StreamStop", None, handle), stream)
                wait = bind("WaitForAnyStream", integer, pointer(handle), integer, pointer(integer), integer)
                read = bind("StreamReadFrame", integer, handle, pointer(pointer(Frame)))
                release = bind("FrameRelease", None, pointer(Frame))
                for _ in range(20):
                    check(wait((handle * 1)(stream), 1, c.byref(integer()), 1500))
                    frame = pointer(Frame)()
                    check(read(stream, c.byref(frame)))
                    try:
                        f = frame.contents
                        pixels = np.frombuffer(c.string_at(f.data, f.size), dtype="<u2")
                        rows = pixels.reshape(f.height, f.stride // 2)[:, :f.width]
                        valid = (rows > 0) & (rows < 65535)
                        if valid.any():
                            print(f"{name}  {f.width}×{f.height}  有效深度像素 {valid.sum()}  "
                                  f"中位深度 {np.median(rows[valid]):.0f} mm")
                            break
                    finally:
                        release(frame)
                else:
                    raise RuntimeError(f"{name} 未收到有效深度")
                params = (c.c_float * 30)()
                size = integer(c.sizeof(params))
                result = bind("DeviceGetProperty", integer, handle, integer, handle, pointer(integer))(
                    device, 14, c.byref(params), c.byref(size))
                for label, values in (("深度", params[:4]), ("RGB", params[4:8])):
                    calibrated = not result and size.value == c.sizeof(params) and np.isfinite(values).all() and min(values[:2]) > 0
                    print(f"  {label} (fx, fy, cx, cy)  {values if calibrated else '设备未返回有效出厂内参'}")
            found.add(info.pid)
        if found != MODELS.keys():
            raise RuntimeError("缺少深度设备 " + ", ".join(MODELS[p][0] for p in MODELS.keys() - found))


if __name__ == "__main__":
    main()
