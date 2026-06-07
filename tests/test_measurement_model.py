"""Measurement model: h(x) = x, H = I_5, and wrapped yaw innovation."""

from __future__ import annotations

import numpy as np

from mobile_robot_ekf.estimation.process_model import (
    measurement_h,
    measurement_jacobian,
)
from mobile_robot_ekf.utils.angles import angle_diff


def test_h_is_identity():
    x = np.array([1.2, -3.4, 0.5, -0.6, 0.7])
    assert np.allclose(measurement_h(x), x)


def test_H_is_identity_5():
    H = measurement_jacobian()
    assert H.shape == (5, 5)
    assert np.allclose(H, np.eye(5))


def test_yaw_innovation_wraps():
    # Measured yaw just below +pi, predicted just above -pi: true diff is small.
    psi_meas = np.pi - 0.05
    psi_pred = -np.pi + 0.05
    innov = angle_diff(psi_meas, psi_pred)
    assert abs(innov - (-0.1)) < 1e-9
    assert -np.pi <= innov < np.pi
