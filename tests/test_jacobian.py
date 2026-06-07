"""Analytic process Jacobian vs central finite differences."""

from __future__ import annotations

import numpy as np
import pytest

from mobile_robot_ekf.estimation.process_model import (
    process_f,
    process_jacobian,
    STATE_DIM,
)
from mobile_robot_ekf.utils.angles import wrap_to_pi


def _numerical_jacobian(x, u, dt, eps=1e-6):
    n = STATE_DIM
    J = np.zeros((n, n))
    for j in range(n):
        dx = np.zeros(n)
        dx[j] = eps
        f_plus = process_f(x + dx, u, dt)
        f_minus = process_f(x - dx, u, dt)
        diff = f_plus - f_minus
        # The yaw output is wrapped; use the wrapped difference for that row.
        diff[4] = wrap_to_pi(f_plus[4]) - wrap_to_pi(f_minus[4])
        diff[4] = wrap_to_pi(diff[4])
        J[:, j] = diff / (2.0 * eps)
    return J


@pytest.mark.parametrize(
    "x, u",
    [
        (np.array([1.0, -2.0, 0.5, 0.3, 0.3]), np.array([0.4, -0.2, 0.1])),
        (np.array([0.0, 0.0, 1.0, 0.0, -1.0]), np.array([1.0, 0.5, -0.3])),
        (np.array([5.0, 3.0, -0.7, 0.9, 2.0]), np.array([-0.5, 0.8, 0.05])),
    ],
)
def test_analytic_matches_numerical(x, u):
    dt = 0.02
    A_analytic = process_jacobian(x, u, dt)
    A_numeric = _numerical_jacobian(x, u, dt)
    assert np.allclose(A_analytic, A_numeric, atol=1e-5, rtol=1e-5)


def test_jacobian_structure():
    dt = 0.05
    x = np.array([1.0, 1.0, 0.2, -0.1, 0.4])
    u = np.array([0.3, 0.2, 0.1])
    A = process_jacobian(x, u, dt)
    assert A.shape == (5, 5)
    # Fixed structural entries.
    assert A[0, 0] == 1.0 and A[1, 1] == 1.0 and A[4, 4] == 1.0
    assert A[0, 2] == dt and A[1, 3] == dt
    # Bottom row only has the unit yaw term.
    assert np.allclose(A[4, :], np.array([0, 0, 0, 0, 1.0]))
