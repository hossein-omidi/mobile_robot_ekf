"""FilterPy EKF / UKF predict-update behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from mobile_robot_ekf.estimation.state_filter import create_state_filter


def _make_filter(mode: str = "ekf"):
    filt = create_state_filter(mode, dt=0.02)
    filt.initialize(np.zeros(5), 0.1 * np.eye(5))
    return filt


@pytest.mark.parametrize("mode", ["ekf", "ukf"])
def test_requires_initialization(mode):
    filt = create_state_filter(mode, dt=0.02)
    with pytest.raises(RuntimeError):
        filt.step(np.zeros(3), np.zeros(5), 0.005 * np.eye(5), 0.05 * np.eye(5))


@pytest.mark.parametrize("mode", ["ekf", "ukf"])
def test_predict_grows_then_update_shrinks_covariance(mode):
    filt = _make_filter(mode)
    Q = 0.005 * np.eye(5)
    R = 0.05 * np.eye(5)

    trace_before = np.trace(filt._get_P())  # type: ignore[attr-defined]
    filt.step(np.array([0.2, 0.0, 0.05]), np.array([0.0, 0.0, 0.2, 0.0, 0.05]), Q, R)
    trace_after = np.trace(filt._get_P())  # type: ignore[attr-defined]
    assert trace_after < trace_before + np.trace(Q)


@pytest.mark.parametrize("mode", ["ekf", "ukf"])
def test_perfect_measurement_pulls_estimate(mode):
    filt = _make_filter(mode)
    Q = 0.005 * np.eye(5)
    R = 1e-6 * np.eye(5)
    z = np.array([1.0, 2.0, 0.3, -0.1, 0.5])
    filt.step(np.zeros(3), z, Q, R)
    assert np.allclose(filt.x_hat, z, atol=5e-2)


@pytest.mark.parametrize("mode", ["ekf", "ukf"])
def test_outputs_finite_and_shapes(mode):
    filt = _make_filter(mode)
    x = filt.step(
        np.array([0.1, 0.1, 0.1]),
        np.array([0.1, 0.1, 0.1, 0.1, 0.1]),
        0.005 * np.eye(5),
        0.05 * np.eye(5),
    )
    assert x.shape == (5,)
    assert np.all(np.isfinite(x))


@pytest.mark.parametrize("mode", ["ekf", "ukf"])
def test_yaw_stays_wrapped(mode):
    filt = create_state_filter(mode, dt=0.1)
    filt.initialize(np.array([0, 0, 0, 0, 3.0]), 0.1 * np.eye(5))
    Q = 0.005 * np.eye(5)
    R = 0.05 * np.eye(5)
    for _ in range(50):
        filt.step(np.array([0.0, 0.0, 1.0]), np.array([0, 0, 0, 0, 3.0]), Q, R)
        assert -np.pi <= filt.x_hat[4] < np.pi
