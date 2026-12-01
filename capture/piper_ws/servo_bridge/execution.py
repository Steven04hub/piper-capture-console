"""Bounded velocity-to-position adapter for the PiPER position SDK.

Humble Servo recomputes its one-step positions from measured state. A position
SDK is not a velocity controller: repeatedly forwarding that same tiny offset
can stall. This optional adapter integrates Servo velocities into a continuous
position reference. Fresh measured feedback still bounds reference lead via
CommandGuard; a stuck robot faults instead of winding up. No hardware imports.
"""
import math
import numpy as np
from capture.piper_ws.servo_bridge.core import CommandGuard, NAMES, ordered_values


class HoldForTracking(ValueError):
    """No scaled step fits both the tracking and joint braking envelopes."""

class VelocityTarget:
    def __init__(self, cfg):
        self.cfg = cfg
        self.guard = CommandGuard(cfg)
        self.position = None
        self.velocity = np.zeros(6)
        self.filtered_velocity = np.zeros(6)
        self.last_time = None

    def reset(self):
        self.__init__(self.cfg)

    def validate_candidate(self, names, positions, velocities, feedback):
        q = ordered_values(names, positions)
        v = ordered_values(names, velocities)
        if np.any(q < self.guard.limits[:,0]) or np.any(q > self.guard.limits[:,1]):
            raise ValueError('Servo candidate joint position limit exceeded')
        if np.max(abs(q-feedback.q)) > math.radians(self.cfg['maximum_tracking_error_deg']):
            raise ValueError('Servo candidate measured tracking-error limit exceeded')
        if np.max(abs(v)) > self.cfg['maximum_joint_velocity_rad_s'] + 1e-8:
            raise ValueError('Servo candidate velocity limit exceeded')

    def step(self, names, velocities, *, feedback, now, stamp_age_s, horizon_s, limit_step=None):
        desired = ordered_values(names, velocities)
        # Reject malformed/overspeed demand rather than hiding it by clipping.
        if np.max(np.abs(desired)) > self.cfg['maximum_joint_velocity_rad_s'] + 1e-8:
            raise ValueError('Servo velocity demand exceeds limit')
        period = self.cfg['publish_period_s']
        if self.last_time is not None and not .5*period <= now-self.last_time <= self.cfg['command_max_age_s']:
            raise ValueError(f'Execution cadence stale or too fast: interval={now-self.last_time:.6f}s; '
                             f'allowed=[{.5*period:.6f}, {self.cfg["command_max_age_s"]:.6f}]s')
        dt = period if self.last_time is None else min(now-self.last_time, period)
        # Filter feedback/smoothing-induced candidate velocity ripple before
        # ramp limiting. Deadman release resets this memory; no buffered motion.
        tau = self.cfg.get('execution_velocity_time_constant_s', .15)
        if not isinstance(tau, (int,float)) or not math.isfinite(tau) or tau <= 0:
            raise ValueError('Execution velocity time constant must be positive')
        alpha = -math.expm1(-dt/tau)
        filtered = self.filtered_velocity + alpha*(desired-self.filtered_velocity)
        # Reserve timing margin for the independent worker receipt-time check.
        velocity = self.velocity + np.clip(filtered-self.velocity,
            -0.8*self.cfg['maximum_joint_acceleration_rad_s2']*dt,
             0.8*self.cfg['maximum_joint_acceleration_rad_s2']*dt)
        position = feedback.q.copy() if self.position is None else self.position
        delta = velocity * dt
        if limit_step is not None:
            scale = limit_step(position, delta)
            if not 0. <= scale <= 1.:
                raise ValueError('Invalid step scale')
            if scale < 1.:
                velocity = velocity * scale
                if np.max(np.abs(velocity-self.velocity)) > self.cfg['maximum_joint_acceleration_rad_s2']*dt + 1e-8:
                    # Never transmit an invalid step. The caller replaces the
                    # outstanding target with a measured hold before restarting.
                    raise HoldForTracking("跟随余量不足，保持实测位置")
                filtered = velocity.copy()
                delta = delta * scale
        target = position + delta
        raw = self.guard.validate(list(NAMES), target, velocity, feedback=feedback,
            stamp_age_s=stamp_age_s, horizon_s=horizon_s, now=now)
        # Commit only after all guards passed, retaining sub-quantization residue.
        self.position = target.copy()
        self.velocity = velocity.copy()
        self.filtered_velocity = filtered.copy()
        self.last_time = now
        return raw, self.guard.last_q.copy(), velocity.copy()
