"""Choose the native pyAgxArm transport for this PiPER."""
import os

from piper_can_link import SERIAL


WINDOWS = os.name == "nt"
LINK_NAME = "Windows USB-CAN" if WINDOWS else "can0"


def connection_options():
    if not WINDOWS:
        from piper_can_link import interface_problem
        problem = interface_problem()
        if problem:
            raise ConnectionError(problem)
        return {"interface": "socketcan", "channel": "can0"}

    import can
    import usb1
    # The official Windows plugin numbers adapters by enumeration order.
    # Verify the serial and a single SDK channel before opening a control socket.
    with usb1.USBContext() as context:
        devices = [d for d in context.getDeviceList(skip_on_error=True)
                   if (d.getVendorID(), d.getProductID()) == (0x1D50, 0x606F)]
        if not devices:
            raise ConnectionError("等待 Windows 接入 PiPER USB-CAN")
        if SERIAL:
            devices = [d for d in devices if d.getSerialNumber() == SERIAL]
        if len(devices) != 1:
            raise ConnectionError("无法唯一识别这台 PiPER 的 USB-CAN（多设备时请设置环境变量 PIPER_CAN_SERIAL）")
    channels = can.detect_available_configs(interfaces=["agx_cando"])
    if len(channels) != 1:
        raise ConnectionError("Windows 未找到唯一的 agx_cando 通道")
    return {"interface": "agx_cando", "channel": str(channels[0]["channel"])}


def control_fault():
    if WINDOWS:
        return ""
    from piper_can_link import control_fault as linux_control_fault
    return linux_control_fault()
