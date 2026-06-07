"""Covariance stays symmetric and (numerically) positive semidefinite."""

from __future__ import annotations

import numpy as np

from mobile_robot_ekf.estimation.extended_kalman_filter import ExtendedKalmanFilter


def test_covariance_symmetry_and_psd_after_many_updates():
    ekf = ExtendedKalmanFilter(dt=0.02)
    ekf.initialize(np.zeros(5), 0.1 * np.eye(5))
    Q = 1e-4 * np.eye(5)
    R = 0.05 * np.eye(5)
    rng = np.random.default_rng(123)

    for _ in range(500):
        u = rng.normal(0.0, 0.5, size=3)
        z = rng.normal(0.0, 0.5, size=5)
        ekf.step(u, z, Q, R)

        # Symmetry.
        assert np.max(np.abs(ekf.P - ekf.P.T)) < 1e-10

        # Positive semidefinite up to tiny numerical tolerance.
        eigvals = np.linalg.eigvalsh(ekf.P)
        assert np.min(eigvals) > -1e-10
