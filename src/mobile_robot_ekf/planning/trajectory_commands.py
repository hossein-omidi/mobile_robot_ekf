r"""Open-loop command sequences ``[v_cmd, omega_cmd]`` over time.

These drive the simulator directly (no controller in the loop) and are handy
for EKF-only denoising studies and for the end-to-end test. Each helper returns
a :class:`CommandSequence` with a time vector ``t`` (shape ``(N,)``) and a
command array ``cmd`` (shape ``(N, 2)``) where ``cmd[:, 0]`` is the commanded
forward speed and ``cmd[:, 1]`` the commanded yaw rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np

from ..utils.validation import ensure_positive


@dataclass
class CommandSequence:
    """Time-stamped open-loop commands for the simulator."""

    t: np.ndarray  # (N,)
    cmd: np.ndarray  # (N, 2) -> [v_cmd, omega_cmd]

    def __len__(self) -> int:
        return int(self.t.shape[0])


def _time_vector(duration: float, dt: float) -> np.ndarray:
    ensure_positive("duration", duration)
    ensure_positive("dt", dt)
    n = int(round(duration / dt))
    return np.arange(n, dtype=float) * dt


def straight_line_commands(
    duration: float = 10.0, dt: float = 0.02, speed: float = 1.0
) -> CommandSequence:
    """Constant forward speed, zero yaw rate."""
    t = _time_vector(duration, dt)
    cmd = np.zeros((t.size, 2), dtype=float)
    cmd[:, 0] = speed
    return CommandSequence(t=t, cmd=cmd)


def circle_commands(
    duration: float = 20.0, dt: float = 0.02, speed: float = 1.0, radius: float = 3.0
) -> CommandSequence:
    """Constant speed and constant yaw rate ``omega = speed / radius``."""
    t = _time_vector(duration, dt)
    cmd = np.zeros((t.size, 2), dtype=float)
    cmd[:, 0] = speed
    cmd[:, 1] = speed / radius
    return CommandSequence(t=t, cmd=cmd)


def s_curve_commands(
    duration: float = 20.0,
    dt: float = 0.02,
    speed: float = 1.0,
    omega_amp: float = 0.5,
    period: float = 10.0,
) -> CommandSequence:
    """Constant speed with sinusoidal yaw rate (an S-shaped path)."""
    t = _time_vector(duration, dt)
    cmd = np.zeros((t.size, 2), dtype=float)
    cmd[:, 0] = speed
    cmd[:, 1] = omega_amp * np.sin(2.0 * np.pi * t / period)
    return CommandSequence(t=t, cmd=cmd)


def figure_eight_commands(
    duration: float = 40.0,
    dt: float = 0.02,
    speed: float = 1.0,
    omega_amp: float = 0.6,
    period: float = 40.0,
) -> CommandSequence:
    """Figure-eight-like path: constant speed, yaw rate ``~ cos(2*pi*t/period)``.

    A cosine (rather than sine) yaw rate makes the heading sweep symmetrically
    to the left then right, producing two opposed loops.
    """
    t = _time_vector(duration, dt)
    cmd = np.zeros((t.size, 2), dtype=float)
    cmd[:, 0] = speed
    cmd[:, 1] = omega_amp * np.cos(2.0 * np.pi * t / period)
    return CommandSequence(t=t, cmd=cmd)


def piecewise_commands(
    dt: float = 0.02,
    accel_time: float = 4.0,
    cruise_time: float = 4.0,
    turn_time: float = 6.0,
    decel_time: float = 4.0,
    cruise_speed: float = 1.5,
    turn_omega: float = 0.5,
) -> CommandSequence:
    """Accelerate -> cruise straight -> turn -> decelerate to stop.

    Forward speed ramps up, holds, holds through a constant-rate turn, then
    ramps back to zero. Yaw rate is non-zero only during the turn phase.
    """
    ensure_positive("dt", dt)
    segments = []

    def ramp(t0: float, t1: float, v0: float, v1: float, omega: float):
        n = int(round((t1 - t0) / dt))
        for k in range(n):
            frac = (k + 1) / max(n, 1)
            segments.append((v0 + frac * (v1 - v0), omega))

    t_cursor = 0.0
    ramp(t_cursor, t_cursor + accel_time, 0.0, cruise_speed, 0.0)
    t_cursor += accel_time
    ramp(t_cursor, t_cursor + cruise_time, cruise_speed, cruise_speed, 0.0)
    t_cursor += cruise_time
    ramp(t_cursor, t_cursor + turn_time, cruise_speed, cruise_speed, turn_omega)
    t_cursor += turn_time
    ramp(t_cursor, t_cursor + decel_time, cruise_speed, 0.0, 0.0)

    cmd = np.array(segments, dtype=float) if segments else np.zeros((0, 2))
    t = np.arange(cmd.shape[0], dtype=float) * dt
    return CommandSequence(t=t, cmd=cmd)


_FACTORIES: Dict[str, Callable[..., CommandSequence]] = {
    "straight": straight_line_commands,
    "circle": circle_commands,
    "s_curve": s_curve_commands,
    "figure_eight": figure_eight_commands,
    "piecewise": piecewise_commands,
}


def make_command_sequence(name: str, **kwargs) -> CommandSequence:
    """Factory for open-loop command sequences by ``name``."""
    key = name.lower()
    if key not in _FACTORIES:
        raise ValueError(
            f"Unknown command sequence '{name}'. Available: {sorted(_FACTORIES)}"
        )
    return _FACTORIES[key](**kwargs)
