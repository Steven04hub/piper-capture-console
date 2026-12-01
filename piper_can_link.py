"""Keep this PiPER's SocketCAN interface available while its WSL distro is running."""
import json
import os
import socket
import struct
import subprocess
from pathlib import Path
from time import sleep

SERIAL = os.environ.get("PIPER_CAN_SERIAL", "").strip()
INSTANCE_PREFIX = "USB\\VID_1D50&PID_606F\\"
INSTANCE = (INSTANCE_PREFIX + SERIAL) if SERIAL else ""
USBIPD = "/mnt/c/Program Files/usbipd-win/usbipd.exe"
NET = Path("/sys/class/net")
STATUS = Path("/run/piper-can-link/status")
BITRATE = 1_000_000


def control_fault():
    try:
        return STATUS.with_name("tx-fault").read_text().strip()
    except FileNotFoundError:
        return ""


def is_piper(interface):
    try:
        alias = (interface/"ifalias").read_text().strip()
        if alias == ("piper-cando:" + SERIAL) if SERIAL else alias.startswith("piper-cando:"):
            return (interface/"ifindex").read_text() == STATUS.with_name("native-ifindex").read_text()
    except FileNotFoundError:
        pass
    usb = (interface / "device").resolve().parent
    try:
        serial_ok = True if not SERIAL else (usb / "serial").read_text().strip() == SERIAL
        return ((usb / "idVendor").read_text().strip() == "1d50"
                and (usb / "idProduct").read_text().strip() == "606f"
                and serial_ok)
    except FileNotFoundError:
        return False


def interface_problem():
    """Check the identity again in the console before opening a command-capable socket."""
    interface = NET / "can0"
    if not interface.exists():
        try:
            stage = STATUS.read_text().strip()
        except OSError:
            stage = ""
        return stage if stage.startswith(("等待 Windows", "等待 USB", "正在转发", "USB 转发", "适配器已")) else "等待 PiPER 的 can0"
    if not is_piper(interface):
        return "can0 被其他设备占用"
    if not int((interface / "flags").read_text().strip(), 16) & 1:
        return "can0 正在配置"
    return ""


def usbipd(*args):
    # systemd's management calls use this distro's long-lived interop socket.
    env = dict(os.environ, WSL_INTEROP="/run/WSL/1_interop")
    return subprocess.run([USBIPD, *args], env=env, capture_output=True,
                          check=True, timeout=15).stdout


def windows_attach():
    devices = json.loads(usbipd("state"))["Devices"]
    if INSTANCE:
        device = next((d for d in devices if d["InstanceId"].upper() == INSTANCE), None)
    else:
        matches = [d for d in devices if d["InstanceId"].upper().startswith(INSTANCE_PREFIX)]
        device = matches[0] if len(matches) == 1 else None
    if not device or not device.get("BusId"):
        return "等待 USB-CAN 插入 Windows"
    if not device.get("PersistedGuid"):
        return "USB 转发需要先在 Windows 共享适配器"
    if device.get("ClientIPAddress"):
        return "适配器已转发，等待 Linux CAN 接口"
    usbipd("attach", "--wsl", "PiPER-Ubuntu24", "--busid", device["BusId"])
    return "正在转发 USB-CAN 到 WSL"


def has_status_frame():
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        mask = socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG | socket.CAN_SFF_MASK
        bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, struct.pack("=II", 0x2A1, mask))
        bus.settimeout(.4)
        bus.bind(("can0",))
        try:
            frame = bus.recv(16)
            return len(frame) == 16 and frame[4] == 8
        except TimeoutError:
            return False


def update_link():
    target = NET / "can0"
    if target.exists() and not is_piper(target):
        return "can0 被其他设备占用"
    if not target.exists():
        other = next((p for p in NET.glob("can*") if is_piper(p)), None)
        if other is None:
            return windows_attach()
        # Rename only the identified adapter, and only when can0 is free.
        subprocess.run(["/usr/sbin/ip", "link", "set", "dev", other.name, "down"], check=True)
        subprocess.run(["/usr/sbin/ip", "link", "set", "dev", other.name, "name", "can0"], check=True)
    link = json.loads(subprocess.check_output(
        ["/usr/sbin/ip", "-j", "-details", "link", "show", "can0"]))[0]
    timing = link["linkinfo"]["info_data"].get("bittiming", {})
    up = "UP" in link["flags"]
    if not up or timing.get("bitrate") != BITRATE:
        if up:
            subprocess.run(["/usr/sbin/ip", "link", "set", "dev", "can0", "down"], check=True)
        subprocess.run(["/usr/sbin/ip", "link", "set", "dev", "can0",
                        "up", "type", "can", "bitrate", str(BITRATE)], check=True)
    if has_status_frame():
        return "can0 已收到机械臂状态帧"
    return "can0 已连接，等待机械臂反馈"


def main():
    previous = None
    while True:
        detail = ""
        try:
            stage = update_link()
        except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as exc:
            stage = "USB 转发或 can0 配置待重试"
            detail = str(exc)
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                detail += " " + exc.stderr.decode(errors="replace").strip()
        if (stage, detail) != previous:
            print(stage, detail, flush=True)
            tmp = STATUS.with_suffix(".tmp")
            tmp.write_text(stage + "\n")
            tmp.replace(STATUS)
            previous = stage, detail
        # Bring up CAN as soon as USB re-enumerates. Waiting a full retry period
        # here leaves the controller without a CAN acknowledgement partner.
        if stage in ("正在转发 USB-CAN 到 WSL", "适配器已转发，等待 Linux CAN 接口"):
            for _ in range(30):
                sleep(.1)
                if any(is_piper(p) for p in NET.glob("can*")):
                    break
        else:
            sleep(3)


if __name__ == "__main__":
    main()
