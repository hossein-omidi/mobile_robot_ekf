r"""Single Extended Kalman Filter used strictly as a global-state denoiser.

Design notes
------------
* The measurement model is ``h(x) = x`` with ``H = I_5``; the code is still
  written in the *general* ``H`` form so the structure stays extensible.
* The Kalman gain is obtained with a numerically stable linear solve, never an
  explicit matrix inverse.
* The covariance update uses the symmetric Joseph form.
* Yaw is wrapped to ``[-pi, pi)`` after prediction and update, and the yaw
  innovation is wrapped as well.
* ``P`` is re-symmetrized after every update.
"""

from __future__ import annotations

import numpy as np

from ..utils.angles import wrap_to_pi, angle_diff
from ..utils.validation import (
    check_finite,
    check_shape,
    check_symmetric,
    ensure_positive,
)
from .process_model import (
    STATE_DIM,
    INPUT_DIM,
    MEAS_DIM,
    IDX_PSI,
    process_f,
    process_jacobian,
    measurement_h,
    measurement_jacobian,
)


class ExtendedKalmanFilter:
    """EKF over the global state ``[X, Y, U, V, psi]``.

    Parameters
    ----------
    dt:
        Positive sampling time in seconds, shared by ``predict`` / ``step``.
    """

    def __init__(self, dt: float) -> None:
        self.dt: float = ensure_positive("dt", dt)
        self.n: int = STATE_DIM
        self.m: int = MEAS_DIM
        self._H: np.ndarray = measurement_jacobian()  # constant I_5
        self.x_hat: np.ndarray = np.zeros(STATE_DIM, dtype=float)
        self.P: np.ndarray = np.eye(STATE_DIM, dtype=float)
        self._initialized: bool = False

    # ------------------------------------------------------------------ #
    # Initialisation
    # ------------------------------------------------------------------ #
    def initialize(self, x0: np.ndarray, P0: np.ndarray) -> None:
        """Set the initial posterior estimate and covariance."""
        x0 = check_finite("x0", check_shape("x0", x0, (STATE_DIM,)))
        P0 = check_symmetric("P0", check_shape("P0", P0, (STATE_DIM, STATE_DIM)))
        check_finite("P0", P0)
        self.x_hat = x0.astype(float).copy()
        self.x_hat[IDX_PSI] = wrap_to_pi(self.x_hat[IDX_PSI])
        self.P = 0.5 * (P0 + P0.T)
        self._initialized = True

    # ------------------------------------------------------------------ #
    # Predict
    # ------------------------------------------------------------------ #
    def predict(self, u: np.ndarray, Q: np.ndarray) -> None:
        """Time update using the EKF input ``u = [a_x, a_y, r]``.

        Propagates the mean through ``f`` and the covariance through
        ``P = A P A^T + Q``.
        """
        self._require_init()
        u = check_finite("u", check_shape("u", u, (INPUT_DIM,)))
        Q = check_symmetric("Q", check_shape("Q", Q, (STATE_DIM, STATE_DIM)))
        check_finite("Q", Q)

        A = process_jacobian(self.x_hat, u, self.dt)
        x_pred = process_f(self.x_hat, u, self.dt)  # already wraps psi
        P_pred = A @ self.P @ A.T + Q

        self.x_hat = check_finite("x_pred", x_pred)
        self.P = 0.5 * (P_pred + P_pred.T)

    # ------------------------------------------------------------------ #
    # Update
    # ------------------------------------------------------------------ #
    def update(self, z: np.ndarray, R: np.ndarray) -> None:
        """Measurement update with ``z = [X, Y, U, V, psi] + noise``.

        Uses a stable linear solve for the gain and the Joseph covariance
        form. The yaw innovation is wrapped to ``[-pi, pi)``.
        """
        self._require_init()
        z = check_finite("z", check_shape("z", z, (MEAS_DIM,)))
        R = check_symmetric("R", check_shape("R", R, (MEAS_DIM, MEAS_DIM)))
        check_finite("R", R)

        H = self._H
        P_pred = self.P

        # Innovation y = z - h(x_hat); wrap the yaw component only.
        y = z - measurement_h(self.x_hat)
        y[IDX_PSI] = angle_diff(z[IDX_PSI], self.x_hat[IDX_PSI])

        # Innovation covariance S = H P H^T + R  (= P + R for H = I).
        S = H @ P_pred @ H.T + R
        S = 0.5 * (S + S.T)

        # Kalman gain via stable solve (no explicit inverse):
        #   K = P_pred H^T S^{-1}
        #   K^T = S^{-1} (H P_pred^T)  ->  solve(S, H @ P_pred^T)
        rhs = H @ P_pred.T
        K_T = np.linalg.solve(S, rhs)
        K = K_T.T

        # State update.
        x_upd = self.x_hat + K @ y
        x_upd[IDX_PSI] = wrap_to_pi(x_upd[IDX_PSI])

        # Joseph-form covariance update (symmetric, positive-semidefinite safe).
        I_KH = np.eye(STATE_DIM) - K @ H
        P_upd = I_KH @ P_pred @ I_KH.T + K @ R @ K.T

        self.x_hat = check_finite("x_upd", x_upd)
        self.P = 0.5 * (P_upd + P_upd.T)

    # ------------------------------------------------------------------ #
    # Combined step
    # ------------------------------------------------------------------ #
    def step(
        self,
        u: np.ndarray,
        z: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
    ) -> np.ndarray:
        """Convenience ``predict`` then ``update``; returns ``x_hat`` copy."""
        self.predict(u, Q)
        self.update(z, R)
        return self.x_hat.copy()

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _require_init(self) -> None:
        if not self._initialized:
            raise RuntimeError(
                "ExtendedKalmanFilter.initialize(x0, P0) must be called first."
            )
