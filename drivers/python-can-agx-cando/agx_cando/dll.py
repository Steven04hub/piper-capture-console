import ctypes
import os
from pathlib import Path
from typing import List


def is_64bit_process():
    return ctypes.sizeof(ctypes.c_void_p) == 8


def arch_dir_name():
    return "x64" if is_64bit_process() else "x32"


def _candidate_dll_paths():
    here = Path(__file__).resolve().parent
    arch_dir = arch_dir_name()

    candidates = [here / "bin" / arch_dir / "cando.dll"]  # type: List[Path]
    return candidates


def resolve_cando_dll_path():
    for candidate in _candidate_dll_paths():
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "cando.dll not found. Expected only under agx_cando/bin/x64 or agx_cando/bin/x32."
    )


_REGISTERED_DLL_DIRS = {}


def load_cando_dll():
    if os.name != "nt":
        raise OSError("agx_cando is supported on Windows only")
    dll_path = resolve_cando_dll_path()
    if dll_path.is_absolute():
        parent = str(dll_path.parent)
        entries = os.environ.get("PATH", "").split(os.pathsep)
        if parent not in entries:
            os.environ["PATH"] = parent + os.pathsep + os.environ.get("PATH", "")
        if parent not in _REGISTERED_DLL_DIRS:
            try:
                _REGISTERED_DLL_DIRS[parent] = os.add_dll_directory(parent)
            except (AttributeError, FileNotFoundError):
                pass
    return ctypes.WinDLL(str(dll_path))


def load_receive_dll():
    if os.name != "nt":
        raise OSError("agx_cando is supported on Windows only")
    dll_path = Path(__file__).resolve().parent / "bin" / arch_dir_name() / "agx_receive.dll"
    if not dll_path.is_file():
        raise FileNotFoundError("Required native receiver missing: %s; rebuild with scripts/build_native.py" % dll_path)
    return ctypes.CDLL(str(dll_path))
