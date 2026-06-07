"""Basic EKF predict / update behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from mobile_robot_ekf.estimation.extended_kalman_filter import ExtendedKalmanFilter


def _make_filter():
    ekf = ExtendedKalmanFilter(dt=0.02)
    ekf.initialize(np.zeros(5), 0.1 * np.eye(5))
    return ekf


def test_requires_initialization():
    ekf = ExtendedKalmanFilter(dt=0.02)
    with pytest.raises(RuntimeError):
        ekf.predict(np.zeros(3), 0.005 * np.eye(5))


def test_predict_grows_then_update_shrinks_covariance():
    ekf = _make_filter()
    Q = 1e-4 * np.eye(5)
    R = 0.05 * np.eye(5)

    trace_init = np.trace(ekf.P)
    ekf.predict(np.array([0.2, 0.0, 0.05]), Q)
    trace_pred = np.trace(ekf.P)
    assert trace_pred >= trace_init  # prediction adds uncertainty

    ekf.update(np.array([0.0, 0.0, 0.2, 0.0, 0.05]), R)
    trace_upd = np.trace(ekf.P)
    assert trace_upd <= trace_pred  # measurement removes uncertainty


def test_perfect_measurement_pulls_estimate():
    ekf = _make_filter()
    Q = 1e-4 * np.eye(5)
    R = 1e-6 * np.eye(5)  # extremely trustworthy sensor
    z = np.array([1.0, 2.0, 0.3, -0.1, 0.5])
    ekf.step(np.zeros(3), z, Q, R)
    assert np.allclose(ekf.x_hat, z, atol=1e-2)


def test_outputs_finite_and_shapes():
    ekf = _make_filter()
    x = ekf.step(np.array([0.1, 0.1, 0.1]), np.array([0.1, 0.1, 0.1, 0.1, 0.1]),
                 0.005 * np.eye(5), 0.05 * np.eye(5))
    assert x.shape == (5,)
    assert np.all(np.isfinite(x))
    assert ekf.P.shape == (5, 5)
    assert np.all(np.isfinite(ekf.P))


def test_yaw_stays_wrapped():
    ekf = ExtendedKalmanFilter(dt=0.1)
    ekf.initialize(np.array([0, 0, 0, 0, 3.0]), 0.1 * np.eye(5))
    Q = 1e-4 * np.eye(5)
    R = 0.05 * np.eye(5)
    for _ in range(50):
        ekf.step(np.array([0.0, 0.0, 1.0]), np.array([0, 0, 0, 0, 3.0]), Q, R)
        assert -np.pi <= ekf.x_hat[4] < np.pi
