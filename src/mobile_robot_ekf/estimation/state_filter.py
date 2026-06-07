r"""FilterPy-backed state estimators (EKF and UKF) with a uniform project interface.

The process / measurement models live in :mod:`process_model` and match the
verified 5-state global-frame denoiser formulation.  FilterPy 1.4.4 is used for
the Kalman recursion; see https://filterpy.readthedocs.io/en/latest/kalman/ExtendedKalmanFilter.html
and https://filterpy.readthedocs.io/en/latest/kalman/UnscentedKalmanFilter.html .

Public surface (unchanged for the closed loop)::

    filt = create_state_filter("ekf", dt)   # or "ukf"
    filt.initialize(x0, P0)
    x_hat = filt.step(u, z, Q, R)
"""

from __future__ import annotations

from typing import Literal, Union

import numpy as np
from filterpy.kalman import ExtendedKalmanFilter, MerweScaledSigmaPoints, UnscentedKalmanFilter

from ..utils.angles import angle_diff, wrap_to_pi
from ..utils.validation import check_finite, check_shape, check_symmetric
from .process_model import (
    IDX_PSI,
    INPUT_DIM,
    MEAS_DIM,
    STATE_DIM,
    measurement_h,
    process_f,
    process_jacobian,
)

FilterMode = Literal["ekf", "ukf"]


def _as_state_vector(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=float).reshape(STATE_DIM)


def _measurement_innovation(z: np.ndarray, hx: np.ndarray) -> np.ndarray:
    """Innovation ``z - h(x)`` with wrapped yaw (1-D, for UKF)."""
    y = np.asarray(z, dtype=float).reshape(MEAS_DIM) - np.asarray(hx, dtype=float).reshape(
        MEAS_DIM
    )
    y[IDX_PSI] = angle_diff(z[IDX_PSI], hx[IDX_PSI])
    return y


def _measurement_innovation_col(z: np.ndarray, hx: np.ndarray) -> np.ndarray:
    """Column innovation for FilterPy EKF (avoids NumPy broadcast bugs)."""
    return _measurement_innovation(z, hx).reshape(MEAS_DIM, 1)


def _state_residual(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """State difference with wrapped yaw (for UKF sigma-point means)."""
    y = np.asarray(a, dtype=float).reshape(STATE_DIM) - np.asarray(b, dtype=float).reshape(
        STATE_DIM
    )
    y[IDX_PSI] = angle_diff(a[IDX_PSI], b[IDX_PSI])
    return y


def _sigma_points_mean(sigmas: np.ndarray, Wm: np.ndarray) -> np.ndarray:
    """Weighted state mean with circular average on yaw."""
    return _sigma_points_mean_state(sigmas, Wm)


def _sigma_points_mean_state(sigmas: np.ndarray, Wm: np.ndarray) -> np.ndarray:
    x = np.dot(Wm, sigmas)
    sin_psi = np.dot(Wm, np.sin(sigmas[:, IDX_PSI]))
    cos_psi = np.dot(Wm, np.cos(sigmas[:, IDX_PSI]))
    x[IDX_PSI] = np.arctan2(sin_psi, cos_psi)
    return x


def _sigma_points_mean_measurement(sigmas: np.ndarray, Wm: np.ndarray) -> np.ndarray:
    z = np.dot(Wm, sigmas)
    sin_psi = np.dot(Wm, np.sin(sigmas[:, IDX_PSI]))
    cos_psi = np.dot(Wm, np.cos(sigmas[:, IDX_PSI]))
    z[IDX_PSI] = np.arctan2(sin_psi, cos_psi)
    return z


def _Hx(x: np.ndarray) -> np.ndarray:
    return measurement_h(_as_state_vector(x))


def _H_jacobian(_x: np.ndarray) -> np.ndarray:
    return np.eye(MEAS_DIM, dtype=float)


class FilterPyStateFilter:
    """Common interface for FilterPy EKF / UKF wrappers."""

    def __init__(self, dt: float) -> None:
        self.dt = float(dt)
        self._initialized = False
        self._u = np.zeros(INPUT_DIM, dtype=float)

    @property
    def x_hat(self) -> np.ndarray:
        raise NotImplementedError

    def initialize(self, x0: np.ndarray, P0: np.ndarray) -> None:
        x0 = _as_state_vector(check_finite("x0", check_shape("x0", x0, (STATE_DIM,))))
        P0 = check_symmetric("P0", check_shape("P0", P0, (STATE_DIM, STATE_DIM)))
        check_finite("P0", P0)
        x0[IDX_PSI] = wrap_to_pi(x0[IDX_PSI])
        self._set_state(x0, 0.5 * (P0 + P0.T))
        self._initialized = True

    def step(
        self,
        u: np.ndarray,
        z: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
    ) -> np.ndarray:
        self._require_init()
        u = check_finite("u", check_shape("u", u, (INPUT_DIM,)))
        z = check_finite("z", check_shape("z", z, (MEAS_DIM,)))
        Q = check_symmetric("Q", check_shape("Q", Q, (STATE_DIM, STATE_DIM)))
        R = check_symmetric("R", check_shape("R", R, (MEAS_DIM, MEAS_DIM)))
        check_finite("Q", Q)
        check_finite("R", R)
        self._u = u.copy()
        self._predict(Q)
        self._update(z, R)
        x = self.x_hat
        x[IDX_PSI] = wrap_to_pi(x[IDX_PSI])
        self._set_state(x, self._get_P())
        return self.x_hat.copy()

    def _require_init(self) -> None:
        if not self._initialized:
            raise RuntimeError("State filter initialize(x0, P0) must be called first.")

    def _predict(self, Q: np.ndarray) -> None:
        raise NotImplementedError

    def _update(self, z: np.ndarray, R: np.ndarray) -> None:
        raise NotImplementedError

    def _set_state(self, x: np.ndarray, P: np.ndarray) -> None:
        raise NotImplementedError

    def _get_P(self) -> np.ndarray:
        raise NotImplementedError


class FilterPyEKF(FilterPyStateFilter):
    """Extended Kalman filter via FilterPy (predict with project model, Joseph update)."""

    def __init__(self, dt: float) -> None:
        super().__init__(dt)
        self._ekf = ExtendedKalmanFilter(dim_x=STATE_DIM, dim_z=MEAS_DIM)

    @property
    def x_hat(self) -> np.ndarray:
        return _as_state_vector(self._ekf.x)

    def _set_state(self, x: np.ndarray, P: np.ndarray) -> None:
        self._ekf.x = _as_state_vector(x).reshape(STATE_DIM, 1)
        self._ekf.P = 0.5 * (P + P.T)

    def _get_P(self) -> np.ndarray:
        return 0.5 * (self._ekf.P + self._ekf.P.T)

    def _predict(self, Q: np.ndarray) -> None:
        x = self.x_hat
        F = process_jacobian(x, self._u, self.dt)
        x_pred = process_f(x, self._u, self.dt)
        P_pred = F @ self._get_P() @ F.T + Q
        self._ekf.x = _as_state_vector(x_pred).reshape(STATE_DIM, 1)
        self._ekf.P = 0.5 * (P_pred + P_pred.T)
        self._ekf.Q = Q
        self._ekf.x_prior = self._ekf.x.copy()
        self._ekf.P_prior = self._ekf.P.copy()

    def _update(self, z: np.ndarray, R: np.ndarray) -> None:
        self._ekf.update(
            z,
            _H_jacobian,
            _Hx,
            R=R,
            residual=_measurement_innovation_col,
        )
        # FilterPy stores x as (n, 1); guard against broadcast corruption.
        self._ekf.x = _as_state_vector(self._ekf.x).reshape(STATE_DIM, 1)
        self._ekf.P = 0.5 * (self._ekf.P + self._ekf.P.T)


class FilterPyUKF(FilterPyStateFilter):
    """Unscented Kalman filter via FilterPy with yaw-aware sigma-point means."""

    def __init__(self, dt: float) -> None:
        super().__init__(dt)
        points = MerweScaledSigmaPoints(n=STATE_DIM, alpha=0.1, beta=2.0, kappa=0.0)
        self._ukf = UnscentedKalmanFilter(
            dim_x=STATE_DIM,
            dim_z=MEAS_DIM,
            dt=dt,
            fx=self._fx,
            hx=_Hx,
            points=points,
            x_mean_fn=_sigma_points_mean_state,
            z_mean_fn=_sigma_points_mean_measurement,
            residual_x=_state_residual,
            residual_z=_measurement_innovation,
        )

    def _fx(self, x: np.ndarray, dt: float) -> np.ndarray:
        return process_f(_as_state_vector(x), self._u, dt)

    @property
    def x_hat(self) -> np.ndarray:
        return _as_state_vector(self._ukf.x)

    def _set_state(self, x: np.ndarray, P: np.ndarray) -> None:
        self._ukf.x = _as_state_vector(x)
        self._ukf.P = 0.5 * (P + P.T)

    def _get_P(self) -> np.ndarray:
        return 0.5 * (self._ukf.P + self._ukf.P.T)

    def _predict(self, Q: np.ndarray) -> None:
        self._ukf.Q = Q
        self._ukf.predict(dt=self.dt)

    def _update(self, z: np.ndarray, R: np.ndarray) -> None:
        self._ukf.update(z, R=R)
        self._ukf.x = _as_state_vector(self._ukf.x)
        self._ukf.P = 0.5 * (self._ukf.P + self._ukf.P.T)


def create_state_filter(mode: Union[FilterMode, str], dt: float) -> FilterPyStateFilter:
    """Build a FilterPy EKF or UKF wrapper."""
    key = str(mode).lower()
    if key == "ekf":
        return FilterPyEKF(dt=dt)
    if key == "ukf":
        return FilterPyUKF(dt=dt)
    raise ValueError(f"Unknown filter mode '{mode}'. Choose 'ekf' or 'ukf'.")
