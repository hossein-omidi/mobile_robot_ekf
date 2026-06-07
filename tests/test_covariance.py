"""Covariance stays symmetric and (numerically) positive semidefinite."""

from __future__ import annotations

import numpy as np
import pytest

from mobile_robot_ekf.estimation.state_filter import create_state_filter


@pytest.mark.parametrize("mode", ["ekf", "ukf"])
def test_covariance_symmetry_and_psd_after_many_updates(mode):
    filt = create_state_filter(mode, dt=0.02)
    filt.initialize(np.zeros(5), 0.1 * np.eye(5))
    Q = 0.005 * np.eye(5)
    R = 0.05 * np.eye(5)
    rng = np.random.default_rng(123)

    for _ in range(200):
        u = rng.normal(0.0, 0.5, size=3)
        z = rng.normal(0.0, 0.5, size=5)
        filt.step(u, z, Q, R)
        P = filt._get_P()  # type: ignore[attr-defined]
        assert np.max(np.abs(P - P.T)) < 1e-9
        assert np.min(np.linalg.eigvalsh(P)) > -1e-9
