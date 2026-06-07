r"""Sensor / measurement generation.

Given the simulator outputs the sensor model produces:

* noisy global-state measurements ``Z = truth_state_ekf + v``,
  ``v ~ N(0, R)`` with ``R = diag([sX^2, sY^2, sU^2, sV^2, spsi^2])``;
  the measured yaw is wrapped to ``[-pi, pi)``.

* noisy EKF inputs ``u_noisy = u_ekf + w``, ``w ~ N(0, Q_u)`` with
  ``Q_u = diag([sax^2, say^2, sr^2])``.

Bias / drift hooks exist but default to zero and are disabled, so the first
version is pure additive white Gaussian noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..utils.angles import wrap_to_pi
from ..utils.validation import check_finite, check_shape

_PSI_IDX = 4


@dataclass
class SensorParams:
    """Noise parameters for measurements and EKF inputs."""

    # Measurement noise standard deviations (state order: X, Y, U, V, psi).
    sigma_X: float = 0.05
    sigma_Y: float = 0.05
    sigma_U: float = 0.05
    sigma_V: float = 0.05
    sigma_psi: float = np.deg2rad(2.0)

    # Input noise standard deviations (a_x, a_y, r).
    sigma_ax: float = 0.05
    sigma_ay: float = 0.05
    sigma_r: float = np.deg2rad(1.0)

    # Future-proofing: bias / drift, DISABLED by default.
    enable_bias: bool = False
    meas_bias: np.ndarray = field(default_factory=lambda: np.zeros(5))
    input_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))

    seed: Optional[int] = 1

    def R(self) -> np.ndarray:
        """Measurement covariance ``R`` (5x5 diagonal)."""
        return np.diag(
            np.array(
                [
                    self.sigma_X**2,
                    self.sigma_Y**2,
                    self.sigma_U**2,
                    self.sigma_V**2,
                    self.sigma_psi**2,
                ],
                dtype=float,
            )
        )

    def Q_u(self) -> np.ndarray:
        """Input noise covariance ``Q_u`` (3x3 diagonal)."""
        return np.diag(
            np.array(
                [self.sigma_ax**2, self.sigma_ay**2, self.sigma_r**2],
                dtype=float,
            )
        )


class SensorModel:
    """Stateful sensor model (owns its RNG for reproducibility)."""

    def __init__(self, params: Optional[SensorParams] = None) -> None:
        self.params = params or SensorParams()
        self._rng = np.random.default_rng(self.params.seed)
        self._R = self.params.R()
        self._Q_u = self.params.Q_u()
        self._meas_std = np.sqrt(np.diag(self._R))
        self._input_std = np.sqrt(np.diag(self._Q_u))

    @property
    def R(self) -> np.ndarray:
        return self._R.copy()

    @property
    def Q_u(self) -> np.ndarray:
        return self._Q_u.copy()

    def measure(self, truth_state_ekf: np.ndarray) -> np.ndarray:
        """Return a noisy global-state measurement ``Z`` (yaw wrapped)."""
        truth = check_finite(
            "truth_state_ekf", check_shape("truth_state_ekf", truth_state_ekf, (5,))
        )
        noise = self._rng.normal(0.0, self._meas_std)
        z = truth + noise
        if self.params.enable_bias:
            z = z + np.asarray(self.params.meas_bias, dtype=float)
        z[_PSI_IDX] = wrap_to_pi(z[_PSI_IDX])
        return z

    def measure_input(self, u_ekf: np.ndarray) -> np.ndarray:
        """Return a noisy EKF input ``u_noisy = u_ekf + w``."""
        u = check_finite("u_ekf", check_shape("u_ekf", u_ekf, (3,)))
        noise = self._rng.normal(0.0, self._input_std)
        u_noisy = u + noise
        if self.params.enable_bias:
            u_noisy = u_noisy + np.asarray(self.params.input_bias, dtype=float)
        return u_noisy
