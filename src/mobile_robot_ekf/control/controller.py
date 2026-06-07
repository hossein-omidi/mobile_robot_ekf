r"""Kinematic trajectory-tracking controller for the unicycle robot.

This implements the classic Kanayama et al. (1990) tracking control law. The
controller closes the loop using the *feedback state* provided to it -- which
in this project is either the EKF estimate or the raw noisy measurement -- so
the same controller is reused for the fair with/without-EKF comparison.

Pose error expressed in the robot frame::

    e_x     =  cos(psi) (x_ref - x) + sin(psi) (y_ref - y)
    e_y     = -sin(psi) (x_ref - x) + cos(psi) (y_ref - y)
    e_theta =  wrap(theta_ref - psi)

Control law (``v_ref``, ``omega_ref`` are the reference feed-forward terms)::

    v_cmd     = v_ref cos(e_theta) + k_x e_x
    omega_cmd = omega_ref + v_ref (k_y e_y + k_theta sin(e_theta))
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..utils.angles import angle_diff
from ..utils.validation import check_finite, check_shape
from ..planning.setpoints import Setpoint

# Feedback-state indices ([X, Y, U, V, psi]).
_FX, _FY, _FU, _FV, _FPSI = 0, 1, 2, 3, 4


@dataclass
class ControllerParams:
    """Tracking gains and command saturation limits."""

    k_x: float = 1.5
    k_y: float = 6.0
    k_theta: float = 4.0
    v_max: float = 2.0
    omega_max: float = 3.0


class TrajectoryTrackingController:
    """Kanayama tracking controller producing ``[v_cmd, omega_cmd]``."""

    def __init__(self, params: ControllerParams | None = None) -> None:
        self.params = params or ControllerParams()

    def compute(self, feedback_state: np.ndarray, setpoint: Setpoint) -> np.ndarray:
        """Compute the command from the feedback state and the reference.

        Parameters
        ----------
        feedback_state:
            ``[X, Y, U, V, psi]`` -- EKF estimate or raw noisy measurement.
        setpoint:
            Reference :class:`Setpoint` at the current time.
        """
        fb = check_finite(
            "feedback_state", check_shape("feedback_state", feedback_state, (5,))
        )
        x, y, psi = fb[_FX], fb[_FY], fb[_FPSI]

        dx = setpoint.x - x
        dy = setpoint.y - y
        cos_psi, sin_psi = np.cos(psi), np.sin(psi)

        e_x = cos_psi * dx + sin_psi * dy
        e_y = -sin_psi * dx + cos_psi * dy
        e_theta = angle_diff(setpoint.theta, psi)

        v_cmd = setpoint.v * np.cos(e_theta) + self.params.k_x * e_x
        omega_cmd = setpoint.omega + setpoint.v * (
            self.params.k_y * e_y + self.params.k_theta * np.sin(e_theta)
        )

        v_cmd = float(np.clip(v_cmd, -self.params.v_max, self.params.v_max))
        omega_cmd = float(
            np.clip(omega_cmd, -self.params.omega_max, self.params.omega_max)
        )
        return np.array([v_cmd, omega_cmd], dtype=float)
