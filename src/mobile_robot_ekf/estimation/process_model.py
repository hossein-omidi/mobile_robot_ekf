r"""EKF process and measurement models.

State (global frame)::

    x = [X, Y, U, V, psi]^T

    X, Y   : global position           [m]
    U, V   : global linear velocity    [m/s]
    psi    : yaw                        [rad]

Input (body frame)::

    u = [a_x, a_y, r]^T

    a_x : body longitudinal acceleration  [m/s^2]
    a_y : body lateral acceleration       [m/s^2]
    r   : yaw rate                        [rad/s]

Continuous-time kinematic model (deliberately *not* the differential-drive
model -- the EKF only knows about generic point-mass kinematics)::

    dX/dt   = U
    dY/dt   = V
    dU/dt   = a_x cos(psi) - a_y sin(psi)
    dV/dt   = a_x sin(psi) + a_y cos(psi)
    dpsi/dt = r

Measurement model::

    z = h(x) = x      ->     H = I_5

so the filter behaves as a denoiser/smoother of noisy global-state samples.
"""

from __future__ import annotations

import numpy as np

from ..utils.angles import wrap_to_pi
from ..utils.validation import check_finite, check_shape, ensure_positive, check_symmetric

STATE_DIM: int = 5
INPUT_DIM: int = 3
MEAS_DIM: int = 5

# State index constants (readability over magic numbers).
IDX_X, IDX_Y, IDX_U, IDX_V, IDX_PSI = 0, 1, 2, 3, 4


def _body_accel_to_global(a_x: float, a_y: float, psi: float) -> tuple[float, float]:
    """Rotate body acceleration ``[a_x, a_y]`` into the global frame.

    Returns ``(A_X, A_Y)`` where ``A_X = a_x cos(psi) - a_y sin(psi)`` and
    ``A_Y = a_x sin(psi) + a_y cos(psi)``.
    """
    cos_psi = np.cos(psi)
    sin_psi = np.sin(psi)
    a_glob_x = a_x * cos_psi - a_y * sin_psi
    a_glob_y = a_x * sin_psi + a_y * cos_psi
    return a_glob_x, a_glob_y


def process_f(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    r"""Discrete-time process function ``f(x_k, u_k)``.

    Constant-acceleration integration over one step::

        X_next   = X + dt U + 0.5 dt^2 A_X
        Y_next   = Y + dt V + 0.5 dt^2 A_Y
        U_next   = U + dt A_X
        V_next   = V + dt A_Y
        psi_next = wrap(psi + dt r)
    """
    x = check_finite("x", check_shape("x", x, (STATE_DIM,)))
    u = check_finite("u", check_shape("u", u, (INPUT_DIM,)))
    dt = ensure_positive("dt", dt)

    X, Y, U, V, psi = x
    a_x, a_y, r = u

    a_glob_x, a_glob_y = _body_accel_to_global(a_x, a_y, psi)

    x_next = np.array(
        [
            X + dt * U + 0.5 * dt * dt * a_glob_x,
            Y + dt * V + 0.5 * dt * dt * a_glob_y,
            U + dt * a_glob_x,
            V + dt * a_glob_y,
            wrap_to_pi(psi + dt * r),
        ],
        dtype=float,
    )
    return x_next


def process_jacobian(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    r"""Analytic process Jacobian ``A_k = df/dx`` evaluated at ``(x, u)``.

    With ``A_X = a_x cos(psi) - a_y sin(psi)`` and
    ``A_Y = a_x sin(psi) + a_y cos(psi)`` we have
    ``dA_X/dpsi = -A_Y`` and ``dA_Y/dpsi = A_X``, giving::

        A_k = [[1, 0, dt,  0, -0.5 dt^2 A_Y],
               [0, 1,  0, dt,  0.5 dt^2 A_X],
               [0, 0,  1,  0,      -dt A_Y],
               [0, 0,  0,  1,       dt A_X],
               [0, 0,  0,  0,            1]]
    """
    x = check_finite("x", check_shape("x", x, (STATE_DIM,)))
    u = check_finite("u", check_shape("u", u, (INPUT_DIM,)))
    dt = ensure_positive("dt", dt)

    psi = x[IDX_PSI]
    a_x, a_y, _r = u
    a_glob_x, a_glob_y = _body_accel_to_global(a_x, a_y, psi)

    A = np.eye(STATE_DIM, dtype=float)
    A[IDX_X, IDX_U] = dt
    A[IDX_Y, IDX_V] = dt
    A[IDX_X, IDX_PSI] = -0.5 * dt * dt * a_glob_y
    A[IDX_Y, IDX_PSI] = 0.5 * dt * dt * a_glob_x
    A[IDX_U, IDX_PSI] = -dt * a_glob_y
    A[IDX_V, IDX_PSI] = dt * a_glob_x
    return A


def measurement_h(x: np.ndarray) -> np.ndarray:
    """Measurement function ``h(x) = x`` (the filter is a pure denoiser)."""
    x = check_finite("x", check_shape("x", x, (STATE_DIM,)))
    return x.copy()


def measurement_jacobian() -> np.ndarray:
    """Measurement Jacobian ``H = I_5``."""
    return np.eye(MEAS_DIM, dtype=float)


def input_noise_jacobian(psi: float, dt: float) -> np.ndarray:
    r"""Input-noise Jacobian ``L_k = \partial f / \partial u`` (5×3).

    Evaluated at yaw ``psi`` with sample time ``dt``:

    .. math::

        L = \begin{bmatrix}
            \tfrac12 T_s^2 \cos\psi & -\tfrac12 T_s^2 \sin\psi & 0 \\
            \tfrac12 T_s^2 \sin\psi &  \tfrac12 T_s^2 \cos\psi & 0 \\
            T_s \cos\psi & -T_s \sin\psi & 0 \\
            T_s \sin\psi &  T_s \cos\psi & 0 \\
            0 & 0 & T_s
        \end{bmatrix}
    """
    dt = ensure_positive("dt", dt)
    cos_psi = np.cos(psi)
    sin_psi = np.sin(psi)
    half_ts2 = 0.5 * dt * dt
    return np.array(
        [
            [half_ts2 * cos_psi, -half_ts2 * sin_psi, 0.0],
            [half_ts2 * sin_psi, half_ts2 * cos_psi, 0.0],
            [dt * cos_psi, -dt * sin_psi, 0.0],
            [dt * sin_psi, dt * cos_psi, 0.0],
            [0.0, 0.0, dt],
        ],
        dtype=float,
    )


def process_noise_covariance(
    x: np.ndarray,
    dt: float,
    q_model_diag: np.ndarray,
    Q_u: np.ndarray,
) -> np.ndarray:
    r"""Process covariance ``Q = L Q_u L^T + \mathrm{diag}(q_{model})``.

    Parameters
    ----------
    x:
        Posterior state used to evaluate ``L`` (typically ``\hat x_{k-1|k-1}``).
    dt:
        Sample interval ``T_s``.
    q_model_diag:
        Diagonal entries of ``Q_{model}`` (5,).
    Q_u:
        Input noise covariance (3×3), typically ``\mathrm{diag}(\sigma_{a_x}^2, ...)``.
    """
    x = check_finite("x", check_shape("x", x, (STATE_DIM,)))
    q_model_diag = np.asarray(q_model_diag, dtype=float).reshape(STATE_DIM)
    Q_u = check_symmetric("Q_u", check_shape("Q_u", Q_u, (INPUT_DIM, INPUT_DIM)))
    L = input_noise_jacobian(x[IDX_PSI], dt)
    Q = L @ Q_u @ L.T + np.diag(q_model_diag)
    return 0.5 * (Q + Q.T)
