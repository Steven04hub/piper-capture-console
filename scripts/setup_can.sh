#!/usr/bin/env bash
set -euo pipefail

CHAN="${1:-${PIPER_CAN_CHANNEL:-can0}}"
BITRATE="${2:-1000000}"

if ! ip link show "$CHAN" >/dev/null 2>&1; then
    echo "错误：未找到 SocketCAN 接口 $CHAN，请确认 USB-CAN 已插入且 gs_usb 驱动已加载。" >&2
    exit 1
fi

sudo ip link set "$CHAN" down 2>/dev/null || true
sudo ip link set "$CHAN" up type can bitrate "$BITRATE"
ip -details link show "$CHAN"
