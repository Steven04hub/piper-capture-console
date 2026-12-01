"""Readiness of a child process pipe on Windows and POSIX."""
import os
import select
from time import perf_counter as monotonic, sleep


if os.name == "nt":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _peek = ctypes.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
    _peek.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                      ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
                      ctypes.POINTER(wintypes.DWORD)]
    _peek.restype = wintypes.BOOL


def readable(stream, timeout):
    if os.name != "nt":
        return bool(select.select([stream], [], [], timeout)[0])
    handle = msvcrt.get_osfhandle(stream.fileno())
    end = monotonic() + timeout
    available = wintypes.DWORD()
    while True:
        if not _peek(handle, None, 0, None, ctypes.byref(available), None):
            error = ctypes.get_last_error()
            if error in (109, 232, 233):
                return True  # The caller's read will report EOF.
            raise ctypes.WinError(error)
        if available.value:
            return True
        left = end - monotonic()
        if left <= 0:
            return False
        sleep(min(.003, left))
