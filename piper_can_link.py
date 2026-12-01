"""Inspect and bring up PiPER's native Linux SocketCAN interface."""
import json
import os
import socket
import struct
import subprocess
from pathlib import Path

CHANNEL = os.environ.get("PIPER_CAN_CHANNEL", "can0").strip() or "can0"
SERIAL = os.environ.get("PIPER_CAN_SERIAL", "").strip()
ALLOW_ANY = os.environ.get("PIPER_CAN_ANY", "").strip().lower() in ("1", "true", "yes")
NET = Path("/sys/class/net")
BITRATE = 1_000_000


def control_fault():
    return ""


def is_piper(interface):
    if ALLOW_ANY:
        return True
    try:
        usb = (interface / "device").resolve().parent
        vendor = (usb / "idVendor").read_text(encoding="utf-8").strip().lower()
        product = (usb / "idProduct").read_text(encoding="utf-8").strip().lower()
        if (vendor, product) != ("1d50", "606f"):
            return False
        if SERIAL:
            return (usb / "serial").read_text(encoding="utf-8").strip() == SERIAL
        return True
    except OSError:
        return False


def interface_problem(channel=None):
    """Validate SocketCAN interface identity and link state before opening a control socket."""
    name = channel or CHANNEL
    interface = NET / name
    if not interface.exists():
        return f"等待 Linux SocketCAN 接口 {name}（请运行 ./scripts/setup_can.sh {name}）"
    if not is_piper(interface):
        hint = f"（已指定 PIPER_CAN_SERIAL={SERIAL}）" if SERIAL else "（非 1d50:606f 适配器时可设置 PIPER_CAN_ANY=1）"
        return f"{name} 被其他设备占用或未匹配目标适配器{hint}"
    try:
        flags = int((interface / "flags").read_text(encoding="utf-8").strip(), 16)
    except (OSError, ValueError):
        return f"无法读取 {name} 接口状态"
    if not flags & 1:
        return f"{name} 未启用，请运行 sudo ip link set {name} up type can bitrate {BITRATE}"
    return ""


def has_status_frame(channel=None):
    name = channel or CHANNEL
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        mask = socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG | socket.CAN_SFF_MASK
        bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, struct.pack("=II", 0x2A1, mask))
        bus.settimeout(.4)
        bus.bind((name,))
        try:
            frame = bus.recv(16)
            return len(frame) == 16 and frame[4] == 8
        except TimeoutError:
            return False


def update_link(channel=None):
    name = channel or CHANNEL
    target = NET / name
    if target.exists() and not is_piper(target):
        return f"{name} 被其他设备占用"
    if not target.exists():
        other = next((p for p in sorted(NET.glob("can*")) if is_piper(p)), None)
        if other is None:
            return f"未检测到 PiPER USB-CAN 适配器（期望 {name}）"
        subprocess.run(["/usr/sbin/ip", "link", "set", "dev", other.name, "down"], check=True)
        subprocess.run(["/usr/sbin/ip", "link", "set", "dev", other.name, "name", name], check=True)
    link = json.loads(subprocess.check_output(
        ["/usr/sbin/ip", "-j", "-details", "link", "show", name]))[0]
    timing = link.get("linkinfo", {}).get("info_data", {}).get("bittiming", {})
    up = "UP" in link.get("flags", ())
    if not up or timing.get("bitrate") != BITRATE:
        if up:
            subprocess.run(["/usr/sbin/ip", "link", "set", "dev", name, "down"], check=True)
        subprocess.run(["/usr/sbin/ip", "link", "set", "dev", name,
                        "up", "type", "can", "bitrate", str(BITRATE)], check=True)
    if has_status_frame(name):
        return f"{name} 已收到机械臂状态帧"
    return f"{name} 已连接，等待机械臂反馈"


if __name__ == "__main__":
    print(update_link())
