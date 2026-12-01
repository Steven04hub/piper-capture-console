import math
import time

import numpy as np
from piper_ws_original.servo_bridge.core import CommandGuard, NAMES, load_config, sdk_units, vector

class Worker:
    """Pure command/lease checks shared by the real worker and fake-SDK tests."""
    def __init__(self, cfg, writer, *, clock=time.monotonic, audit=None):
        self.cfg, self.writer, self.clock = cfg, writer, clock
        self.audit = audit
        self.guard = CommandGuard(cfg, clock=clock)
        self.last_packet = None
        self.moved = False

    def packet(self, packet, feedback):
        now = self.clock()
        if packet.get('version') != 1:
            raise ValueError('Unknown protocol version')
        timestamp = packet.get('monotonic')
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
            raise ValueError('Invalid command monotonic timestamp')
        if not 0 <= now - timestamp <= self.cfg['command_max_age_s']:
            raise ValueError('Command lease is stale or future')
        if self.last_packet is not None and timestamp <= self.last_packet:
            raise ValueError('Duplicate/out-of-order command')
        if packet.get('stop_requested') is True:
            self.hold(feedback)
            raise RuntimeError(f"Relay requested stop: {packet.get('reason', 'unspecified')}")
        status_stamp = packet.get('status_monotonic')
        if (isinstance(status_stamp, bool) or not isinstance(status_stamp, (int, float)) or
                not math.isfinite(status_stamp) or not 0 <= now - status_stamp <= self.cfg['command_max_age_s']):
            raise ValueError('Servo status is missing, stale or future')
        if not feedback.ready:
            raise ValueError('Requires already enabled, healthy CAN/MOVE_J; no mode or enable is sent')
        # Teleoperation may request measured-position HOLD at a geometric boundary.
        # This accepts no supplied target or gripper command, never relabels
        # a halt as healthy, and cannot resume motion before real status clears.
        if (packet.get('servo_status') in (2, 5) and packet.get('geometry_hold') is True
                and packet.get('deadman') is False):
            if any(key in packet for key in ('joint_names', 'positions', 'velocities', 'gripper')):
                raise ValueError('Geometry hold must not contain motion or gripper targets')
            self.hold(feedback)
            self.last_packet = timestamp
            return False
        if packet.get('servo_status') not in (0, 1, 6):
            raise ValueError('Servo warning/halt/collision state forbids transmission')
        if packet.get('deadman') is not True:
            hold_gripper = packet.get('hold_gripper', False)
            if not isinstance(hold_gripper, bool):
                raise ValueError('Invalid gripper hold flag')
            gripper = (self._gripper_command({'gripper': {'width_m': feedback.width}})
                       if hold_gripper and self.moved else None)
            self.hold(feedback)
            if gripper is not None:
                self.writer.gripper(*gripper)
            self.last_packet = timestamp
            return False
        raw = self.guard.validate(packet['joint_names'], packet['positions'], packet['velocities'],
                                  feedback=feedback, stamp_age_s=now - timestamp,
                                  horizon_s=packet['horizon_s'], now=now)
        gripper = self._gripper_command(packet)
        self.writer.joint(raw)
        self.moved = True
        if gripper is not None:
            if self.audit:
                self.audit(dict(event='gripper_transmit_requested', monotonic=self.clock(),
                                width_sdk=gripper[0], effort_sdk=gripper[1]))
            self.writer.gripper(*gripper)
            if self.audit:
                self.audit(dict(event='gripper_transmitted', monotonic=self.clock(),
                                width_sdk=gripper[0], effort_sdk=gripper[1]))
        self.last_packet = timestamp
        return True

    def _gripper_command(self, packet):
        command = packet.get('gripper')
        if command is None:
            return None
        if not isinstance(command, dict):
            raise ValueError('Invalid gripper command')
        width = command.get('width_m')
        effort = command.get('effort', self.cfg.get('gripper_effort', 500))
        low, high = self.cfg.get('gripper_limits_m', [0., .07])
        if (isinstance(width, bool) or not isinstance(width, (int, float)) or
                not math.isfinite(width) or not low - 1e-6 <= width <= high + 1e-6):
            raise ValueError('Gripper width outside configured limits')
        if isinstance(effort, bool) or not isinstance(effort, int) or not 1 <= effort <= 5000:
            raise ValueError('Gripper effort must be integer SDK units 1..5000')
        raw = round(width * 1_000_000)
        if not low - 1e-6 <= raw / 1_000_000 <= high + 1e-6:
            raise ValueError('Rounded gripper command outside configured limits')
        return raw, effort

    def hold(self, feedback):
        """One measured-position JointCtrl, only after this worker moved.

        There is no torque-disable/emergency-stop/reset fallback. If feedback
        is stale, unhealthy or outside limits, latch closed and require human
        intervention. Stop behaviour still needs physical commissioning.
        """
        if not self.moved:
            return
        now = self.clock()
        q = vector(feedback.q)
        quantized = np.radians(np.asarray(sdk_units(q)) / 1000.)
        bounds = self.guard.limits
        if (not feedback.ready or not feedback.healthy or
                not 0 <= now - feedback.received <= self.cfg['feedback_max_age_s'] or
                np.any(q < bounds[:, 0]) or np.any(q > bounds[:, 1]) or
                np.any(quantized < bounds[:, 0]) or np.any(quantized > bounds[:, 1]) or
                self.guard.last_q is None or np.max(np.abs(q - self.guard.last_q)) > math.radians(self.cfg['maximum_tracking_error_deg'])):
            self.moved = False
            raise RuntimeError('Cannot verify measured-position hold; output latched closed; use commissioned hardware stop')
        self.writer.joint(sdk_units(q))
        self.moved = False
        self.guard.last_q = None
        self.guard.last_received = None
        self.guard.last_velocity[:] = 0


