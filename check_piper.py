"""从 Windows USB-CAN 通道 0 或 Linux can0 读取 PiPER 状态和六轴角度。"""

import struct
import sys
from time import monotonic

import can


def main() -> int:
    status_id = 0x2A1
    joint_ids = (0x2A5, 0x2A6, 0x2A7)  # J1/J2、J3/J4、J5/J6
    expected = {status_id, *joint_ids}
    frames = {}
    windows = sys.platform == "win32"
    with can.Bus(
        interface="agx_cando" if windows else "socketcan",
        channel=0 if windows else "can0",
        bitrate=1_000_000,
        local_loopback=False,
        receive_own_messages=False,
        ignore_config=True,
    ) as bus:
        deadline = monotonic() + 3
        while (remaining := deadline - monotonic()) > 0 and frames.keys() != expected:
            msg = bus.recv(timeout=remaining)
            if msg is None:
                break
            if msg.is_extended_id or msg.is_error_frame or msg.is_remote_frame or not msg.is_rx:
                continue
            if msg.arbitration_id in expected and len(msg.data) == 8:
                frames[msg.arbitration_id] = msg.data

    missing = expected - frames.keys()
    if missing:
        print("已打开 CAN 通道，3 秒内仍缺少反馈帧", *(hex(i) for i in sorted(missing)))
        return 1

    angles = [value / 1000 for i in joint_ids for value in struct.unpack(">ii", frames[i])]
    print("已收到 PiPER 状态和六轴反馈。J1 至 J6（度）")
    print("  ".join(f"{angle:.3f}" for angle in angles))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (can.CanError, OSError) as exc:
        sys.exit(f"CAN 连接失败：{exc}")
