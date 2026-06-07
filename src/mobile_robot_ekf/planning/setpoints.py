r"""Time-parameterised reference trajectories (set-point generation).

Each generator maps a time ``t`` to a full reference :class:`Setpoint` that the
trajectory-tracking controller consumes. Positions and their first/second time
derivatives are known analytically, so the reference heading, speed and yaw
rate are exact (no numerical differentiation):

    theta_ref = atan2(y', x')
    v_ref     = sqrt(x'^2 + y'^2)
    omega_ref = (x' y'' - y' x'') / (x'^2 + y'^2)     (signed path curvature * speed)

Supported scenarios: ``straight``, ``circle``, ``eight``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Type

import numpy as np

_EPS = 1e-9


@dataclass(frozen=True)
class Setpoint:
    """A single reference sample."""

    t: float
    x: float
    y: float
    theta: float  # reference heading [rad]
    v: float  # reference forward speed [m/s]
    omega: float  # reference yaw rate [rad/s]
    xdot: float
    ydot: float

    def as_pose(self) -> np.ndarray:
        """Reference pose ``[x, y, theta]``."""
        return np.array([self.x, self.y, self.theta], dtype=float)


def _kinematics_from_derivatives(
    t: float,
    x: float,
    y: float,
    xd: float,
    yd: float,
    xdd: float,
    ydd: float,
) -> Setpoint:
    speed_sq = xd * xd + yd * yd
    v = math.sqrt(speed_sq)
    if speed_sq < _EPS:
        theta = 0.0
        omega = 0.0
    else:
        theta = math.atan2(yd, xd)
        omega = (xd * ydd - yd * xdd) / speed_sq
    return Setpoint(t=t, x=x, y=y, theta=theta, v=v, omega=omega, xdot=xd, ydot=yd)


class SetpointGenerator(ABC):
    """Abstract reference generator."""

    @abstractmethod
    def sample(self, t: float) -> Setpoint:
        """Return the reference :class:`Setpoint` at time ``t``."""

    def initial_pose(self) -> np.ndarray:
        """Reference pose at ``t = 0`` (handy to initialise the simulator)."""
        return self.sample(0.0).as_pose()


class StraightLineSetpoint(SetpointGenerator):
    """Constant-speed straight line from ``(x0, y0)`` along ``heading``."""

    def __init__(
        self,
        speed: float = 1.0,
        heading: float = 0.0,
        x0: float = 0.0,
        y0: float = 0.0,
    ) -> None:
        self.speed = float(speed)
        self.heading = float(heading)
        self.x0 = float(x0)
        self.y0 = float(y0)

    def sample(self, t: float) -> Setpoint:
        ch, sh = math.cos(self.heading), math.sin(self.heading)
        x = self.x0 + self.speed * t * ch
        y = self.y0 + self.speed * t * sh
        xd, yd = self.speed * ch, self.speed * sh
        return _kinematics_from_derivatives(t, x, y, xd, yd, 0.0, 0.0)


class CircleSetpoint(SetpointGenerator):
    """Circle of given ``radius`` traversed at constant ``speed``."""

    def __init__(
        self,
        radius: float = 3.0,
        speed: float = 1.0,
        cx: float = 0.0,
        cy: float = 0.0,
    ) -> None:
        self.radius = float(radius)
        self.speed = float(speed)
        self.cx = float(cx)
        self.cy = float(cy)
        self.w = self.speed / self.radius  # angular rate

    def sample(self, t: float) -> Setpoint:
        w, R = self.w, self.radius
        # Start at the rightmost point moving counter-clockwise.
        x = self.cx + R * math.cos(w * t)
        y = self.cy + R * math.sin(w * t)
        xd = -R * w * math.sin(w * t)
        yd = R * w * math.cos(w * t)
        xdd = -R * w * w * math.cos(w * t)
        ydd = -R * w * w * math.sin(w * t)
        return _kinematics_from_derivatives(t, x, y, xd, yd, xdd, ydd)


class FigureEightSetpoint(SetpointGenerator):
    r"""Figure-eight (lemniscate of Gerono).

    ``x = A sin(w t)``, ``y = A sin(w t) cos(w t) = (A/2) sin(2 w t)``.
    ``size`` is the half-width ``A``; ``period`` is the time for one full eight.
    """

    def __init__(self, size: float = 3.0, period: float = 40.0) -> None:
        self.A = float(size)
        self.w = 2.0 * math.pi / float(period)

    def sample(self, t: float) -> Setpoint:
        A, w = self.A, self.w
        s, c = math.sin(w * t), math.cos(w * t)
        x = A * s
        y = A * s * c
        xd = A * w * c
        yd = A * w * (c * c - s * s)
        xdd = -A * w * w * s
        ydd = A * w * w * (-4.0 * s * c)
        return _kinematics_from_derivatives(t, x, y, xd, yd, xdd, ydd)


SCENARIOS: Dict[str, Type[SetpointGenerator]] = {
    "straight": StraightLineSetpoint,
    "circle": CircleSetpoint,
    "eight": FigureEightSetpoint,
}


def make_setpoint_generator(name: str, **kwargs) -> SetpointGenerator:
    """Factory: build a generator by scenario ``name`` with keyword params."""
    key = name.lower()
    if key not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario '{name}'. Available: {sorted(SCENARIOS)}"
        )
    return SCENARIOS[key](**kwargs)
