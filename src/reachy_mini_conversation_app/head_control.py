"""Time-based PI tracking with bounded angular speed and acceleration."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TrackingSettings:
    """Tracking gains and limits in radians and seconds."""

    # Smooth but assertive: top-clipped faces need ~25° look-up; a 0.35 rad
    # pitch cap left them glued to y=0. Keep search mild to avoid thrash.
    kp: float = 1.8
    ki: float = 0.0
    filter_tau: float = 0.16
    max_speed: float = 0.55
    max_acceleration: float = 1.1
    deadzone: float = 0.02
    integral_limit: float = 0.1
    stale_after: float = 0.6
    yaw_limit: float = 0.85
    pitch_limit: float = 0.55
    settle_time: float = 0.35
    search_angle: float = 0.18
    search_timeout: float = 6.0

    def __post_init__(self) -> None:
        """Reject settings that cannot produce a finite bounded trajectory."""
        values = vars(self)
        if any(not math.isfinite(value) or value < 0 for value in values.values()):
            raise ValueError("Tracking settings must be finite and nonnegative")
        if min(self.max_speed, self.max_acceleration, self.stale_after, self.yaw_limit, self.pitch_limit) <= 0:
            raise ValueError("Tracking speed, acceleration, timeout, and angle limits must be positive")


class TrackingAxis:
    """Generate a smooth angular position from an absolute target angle."""

    def __init__(self, settings: TrackingSettings, limit: float) -> None:
        """Configure an axis with a symmetric angular travel limit."""
        self.settings = settings
        self.limit = limit
        self.position = 0.0
        self.velocity = 0.0
        self._error = 0.0
        self._integral = 0.0

    def reset(self, position: float, velocity: float = 0.0) -> None:
        """Start from the current pose without making a position jump."""
        self.position = position
        self.velocity = velocity
        self.clear_error()

    def clear_error(self) -> None:
        """Forget the old person's error while preserving motion continuity."""
        self._error = 0.0
        self._integral = 0.0

    def step(self, target: float | None, dt: float) -> float:
        """Advance the commanded angle, decelerating to rest on stale input."""
        if not math.isfinite(dt) or dt <= 0:
            return self.position
        settings = self.settings
        # A delayed loop must not integrate a large unseen movement in one command.
        if dt > settings.stale_after:
            target = None
        dt = min(dt, 0.05)
        integral = self._integral
        if target is None or not math.isfinite(target):
            self.clear_error()
            desired = 0.0
        else:
            bounded_target = max(-self.limit, min(self.limit, target))
            error = bounded_target - self.position
            error = math.copysign(max(0.0, abs(error) - settings.deadzone), error)
            alpha = 1.0 if settings.filter_tau == 0 else -math.expm1(-dt / settings.filter_tau)
            self._error += alpha * (error - self._error)
            integral = max(-settings.integral_limit, min(settings.integral_limit, integral + error * dt))
            if error == 0 or target != bounded_target:
                integral = 0.0
                self._integral = 0.0
            desired = settings.kp * self._error + settings.ki * integral

        speed = max(-settings.max_speed, min(settings.max_speed, desired))
        acceleration_step = settings.max_acceleration * dt
        distance = self.limit - self.position if speed >= 0 else self.limit + self.position
        braking_speed = math.sqrt(acceleration_step**2 + 2 * settings.max_acceleration * max(0.0, distance))
        braking_speed = max(0.0, braking_speed - acceleration_step)
        speed = math.copysign(min(abs(speed), braking_speed), speed)
        velocity = max(self.velocity - acceleration_step, min(self.velocity + acceleration_step, speed))
        # Freeze accumulation whenever the actuator cannot deliver the requested speed.
        if target is not None and math.isfinite(target) and abs(velocity - desired) < 1e-10:
            self._integral = integral
        position = self.position + velocity * dt
        # Allow an initial pose outside the tracking range to return gradually.
        lower = min(-self.limit, self.position)
        upper = max(self.limit, self.position)
        bounded_position = max(lower, min(upper, position))
        if position != bounded_position:
            velocity = 0.0
            self._integral = 0.0
        self.position = bounded_position
        self.velocity = velocity
        return self.position
