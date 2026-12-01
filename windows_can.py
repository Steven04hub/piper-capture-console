"""Private stdio transport for the PiPER WSL SocketCAN service."""
import os
import struct
import sys
import threading
import time
from collections import deque
from contextlib import closing, contextmanager

import can

SERIAL = os.environ.get("PIPER_CAN_SERIAL", "").strip()
DEVICE = ("USB\\VID_1D50&PID_606F\\" + SERIAL) if SERIAL else "USB\\VID_1D50&PID_606F"
MAX_RX_AGE = .035
MAX_TX_AGE = .075
LIMIT_REQUESTS = tuple(bytes([joint, 1, 0, 0, 0, 0, 0, 0]) for joint in range(1, 7))


# Classic gs_usb records with the adapter's hardware clock enabled.
USB_FRAME = struct.Struct("<IIBBBB8sI")
USB_TX = struct.Struct("<IIBBBB8s")
HW_TIMESTAMP = 1 << 4


def capture_time(tick, anchor, now):
    # Clock wraps every 2^32 microseconds. The anchor is refreshed on USB.
    sampled_tick, sampled_host = anchor
    if now - sampled_host > 3.:
        return None
    elapsed = ((tick - sampled_tick + 2**31) % 2**32 - 2**31) / 1_000_000
    captured = sampled_host + elapsed
    return min(captured, now) if -.008 <= now - captured <= MAX_RX_AGE else None


class UsbCan:
    def __init__(self, context, handle, api):
        self.context = context
        self.handle = handle
        self.api = api
        self.transfers = []
        self.consumer = None
        self.failed = None
        self.anchor = None
        self.closing = False
        self.echo = 0

    def mode(self, value, flags=0):
        self.handle.controlWrite(0x41, 2, 0, 0, struct.pack("<II", value, flags), timeout=200)

    def sync_clock(self):
        start = time.perf_counter()
        tick, = struct.unpack("<I", self.handle.controlRead(0xC1, 6, 0, 0, 4, timeout=150))
        end = time.perf_counter()
        if end - start <= .012:
            self.anchor = (tick, (start + end) * .5)

    def start(self):
        # HOST_FORMAT, MODE_RESET, BT_CONST, BITTIMING, and MODE_START are
        # adapter operations. They never change the robot's mode or enable it.
        self.handle.controlWrite(0x41, 0, 0, 0, struct.pack("<I", 0xbeef), timeout=200)
        self.mode(0)
        limits = self.handle.controlRead(0xc1, 4, 0, 0, 40, timeout=200)
        feature, clock_hz, *_ = struct.unpack("<10I", limits)
        if not feature & HW_TIMESTAMP or clock_hz != 48_000_000:
            raise OSError("unexpected PiPER adapter clock or capabilities")
        self.handle.controlWrite(0x41, 1, 0, 0, struct.pack("<5I", 1, 12, 2, 1, 3), timeout=200)
        for _ in range(12):
            transfer = self.handle.getTransfer()
            transfer.setBulk(0x81, 32, callback=self.on_transfer)
            self.transfers.append(transfer)
            transfer.submit()
        self.mode(1, HW_TIMESTAMP)  # Normal classic CAN at 1 Mbit/s, hardware retries.
        self.sync_clock()

    def on_transfer(self, transfer):
        if self.closing:
            return
        try:
            if transfer.getStatus() != self.api.TRANSFER_COMPLETED:
                raise OSError(f"PiPER USB IN transfer failed ({transfer.getStatus()})")
            # Ignore incomplete USB transfers and TX echoes, which carry an
            # echo ID. Only complete physical RX records enter Linux can0.
            if self.consumer and self.anchor and transfer.getActualLength() == USB_FRAME.size:
                echo, ident, size, channel, flags, _, data, tick = USB_FRAME.unpack_from(transfer.getBuffer())
                if echo == 0xffffffff and ident <= 0x7ff and size <= 8 and not channel and not flags:
                    now = time.perf_counter()
                    stamp = capture_time(tick, self.anchor, now)
                    if stamp is not None:
                        self.consumer(ident, data[:size], stamp)
            transfer.submit()
        except Exception as exc:
            self.failed = exc

    def receive(self, consumer, stop):
        self.consumer = consumer
        next_sync = time.perf_counter() + (1. if self.anchor else 0.)
        try:
            while not stop.is_set():
                if self.failed is not None:
                    raise OSError("native USB reception stopped") from self.failed
                if time.perf_counter() >= next_sync:
                    self.sync_clock()
                    next_sync = time.perf_counter() + 1.
                self.context.handleEventsTimeout(.006)
        finally:
            self.consumer = None

    def send(self, msg, timeout):
        frame = USB_TX.pack(self.echo, msg.arbitration_id, msg.dlc, 0, 0, 0, bytes(msg.data))
        self.echo = (self.echo + 1) % 16
        if self.handle.bulkWrite(0x02, frame, timeout=max(1, round(1000 * timeout))) != len(frame):
            raise OSError("short write to PiPER USB-CAN")

    def close(self):
        self.closing = True
        try:
            self.mode(0)
        except self.api.USBError:
            pass
        for transfer in self.transfers:
            if transfer.isSubmitted():
                try:
                    transfer.cancel()
                except self.api.USBErrorNotFound:
                    pass
        while any(t.isSubmitted() for t in self.transfers):
            self.context.handleEventsTimeout(.02)


@contextmanager
def open_adapter():
    import usb1

    with usb1.USBContext() as context:
        matches = [device for device in context.getDeviceList(skip_on_error=True)
                   if (device.getVendorID(), device.getProductID()) == (0x1d50, 0x606f)
                   and (not SERIAL or device.getSerialNumber() == SERIAL)]
        if len(matches) == 1:
            device = matches[0]
            with closing(device.open()) as handle:
                handle.claimInterface(0)
                bus = UsbCan(context, handle, usb1)
                try:
                    bus.start()
                    yield bus
                finally:
                    try:
                        bus.close()
                    finally:
                        handle.releaseInterface(0)
                return
        raise OSError("PiPER USB-CAN is not available on Windows")


def encode_frame(ident, data):
    return f"t{ident:03X}{len(data):X}{data.hex()}".encode("ascii")


def decode_frame(token):
    if len(token) < 5 or token[:1] != b"t":
        raise ValueError("expected a standard CAN data frame")
    ident, size = int(token[1:4], 16), int(token[4:5], 16)
    if ident > 0x7ff or size > 8 or len(token) != 5 + 2*size:
        raise ValueError("invalid CAN identifier or DLC")
    return can.Message(arbitration_id=ident, is_extended_id=False, is_rx=False,
                       data=bytes.fromhex(token[5:].decode("ascii")), check=True)


class Receiver:
    def __init__(self, bus):
        self.bus = bus
        self.lock = threading.Lock()
        self.frames = deque(maxlen=1024)
        self.status_at = 0.0
        self.stop = threading.Event()
        self.error = None

    def accept(self, ident, data, stamp):
        token = encode_frame(ident, data)
        with self.lock:
            if ident == 0x2a1 and len(data) == 8:
                self.status_at = stamp
            self.frames.append((stamp, token))

    def read(self):
        try:
            self.bus.receive(self.accept, self.stop)
        except Exception as exc:
            self.error = exc

    def batch(self):
        since = time.perf_counter() - MAX_RX_AGE
        with self.lock:
            result = [row for stamp, row in self.frames if stamp >= since]
            self.frames.clear()
        return result


def exchange(bus, receiver, source, sink):
    # One request in flight. Each response grants precisely one subsequent
    # request; an old pipe write cannot become a new physical movement.
    seq = 0
    sink.write(b"READY " + DEVICE.encode("ascii") + b"\n")
    sink.flush()
    issued = time.perf_counter()
    opened = issued
    last_tx = None
    while line := source.readline(4096):
        fields = line.split()
        if not line.endswith(b"\n") or not fields or int(fields[0]) != seq:
            raise ValueError("CAN transport sequence mismatch")
        if receiver.error is not None:
            raise OSError("CAN receiver stopped") from receiver.error
        dropped_control = False
        if fields[1:]:
            batch = [decode_frame(token) for token in fields[1:]]
            for index, msg in enumerate(batch):
                # A timely stop request may still be attempted during RX loss.
                estop = msg.arbitration_id == 0x150 and msg.data == bytes([1,0,0,0,0,0,0,0])
                now = time.perf_counter()
                if now - issued > MAX_TX_AGE or (not estop and now - receiver.status_at > .15):
                    # An expired diagnostic poll doesn't invalidate the physical
                    # interface. Surface any lost control group to its operator.
                    dropped_control = any(not (
                        m.arbitration_id == 0x472 and m.data in LIMIT_REQUESTS
                    ) for m in batch[index:])
                    break
                bus.send(msg, timeout=.02)
                last_tx = time.perf_counter()
        if last_tx is not None and receiver.status_at - last_tx > .2:
            last_tx = None
        # Closing the channel cancels pending hardware retransmissions if
        # physical feedback disappears immediately after a command.
        if last_tx is not None and time.perf_counter() - max(receiver.status_at, last_tx) > .25:
            raise TimeoutError("physical arm feedback lost after TX; closing CAN")
        if time.perf_counter() - (receiver.status_at or opened) > (3 if receiver.status_at else 12):
            raise TimeoutError("no physical arm status; reopening native CAN")
        seq += 1
        fields = [str(seq).encode("ascii")]
        if dropped_control:
            fields.append(b"!TX_EXPIRED")
        response = b" ".join([*fields, *receiver.batch()]) + b"\n"
        issued = time.perf_counter()
        sink.write(response)
        sink.flush()


def main():
    with open_adapter() as bus:
        receiver = Receiver(bus)
        thread = threading.Thread(target=receiver.read, daemon=True)
        thread.start()
        try:
            exchange(bus, receiver, sys.stdin.buffer, sys.stdout.buffer)
        finally:
            receiver.stop.set()
            thread.join(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(exc, file=sys.stderr, flush=True)
        sys.exit(1)
