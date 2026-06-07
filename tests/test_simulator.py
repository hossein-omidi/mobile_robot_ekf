"""Physical differential-drive simulator: kinematics, dynamics, interface."""

from __future__ import annotations

import numpy as np
import pytest

from mobile_robot_ekf.simulation.diff_drive_simulator import (
    DiffDriveSimulator,
    SimulatorParams,
)


def test_default_geometry():
    p = SimulatorParams()
    assert p.track_width == pytest.approx(0.1285)
    assert p.wheel_radius == pytest.approx(0.0335)
    assert p.wheel_radius * 2.0 == pytest.approx(0.067)


def test_wheel_kinematics_roundtrip():
    sim = DiffDriveSimulator()
    v, omega = 1.0, 0.5
    omega_l, omega_r = sim._body_to_wheel_speeds(v, omega)
    v2, omega2 = sim._wheel_speeds_to_body(omega_l, omega_r)
    assert v2 == pytest.approx(v)
    assert omega2 == pytest.approx(omega)


def test_equal_wheel_speeds_give_zero_yaw_rate():
    sim = DiffDriveSimulator()
    omega = 20.0
    v, yaw_rate = sim._wheel_speeds_to_body(omega, omega)
    assert yaw_rate == pytest.approx(0.0)
    assert v == pytest.approx(sim.params.wheel_radius * omega)


def test_truth_state_matches_kinematics():
    sim = DiffDriveSimulator()
    sim.state = np.array([1.0, -2.0, 0.3, 15.0, 18.0], dtype=float)
    truth = sim.truth_state_ekf()
    v, _ = sim._wheel_speeds_to_body(sim.state[3], sim.state[4])
    assert truth[0] == pytest.approx(1.0)
    assert truth[1] == pytest.approx(-2.0)
    assert truth[2] == pytest.approx(v * np.cos(0.3))
    assert truth[3] == pytest.approx(v * np.sin(0.3))
    assert truth[4] == pytest.approx(0.3)


def test_initial_internal_state_conversion():
    sim = DiffDriveSimulator(
        initial_internal_state=np.array([0.0, 0.0, 0.0, 0.5, 0.2])
    )
    view = sim._dynamic_state_to_internal_view(sim.state)
    assert view[3] == pytest.approx(0.5)
    assert view[4] == pytest.approx(0.2)


def test_step_returns_valid_interface():
    sim = DiffDriveSimulator(SimulatorParams(dt=0.02, seed=1))
    sim.state = np.zeros(5)
    res = sim.step(np.array([0.5, 0.1]))
    assert res.truth_state_ekf.shape == (5,)
    assert res.u_ekf.shape == (3,)
    assert res.internal_state.shape == (5,)
    assert np.all(np.isfinite(res.truth_state_ekf))
    assert np.all(np.isfinite(res.u_ekf))


def test_friction_brings_robot_to_rest():
    sim = DiffDriveSimulator(SimulatorParams(dt=0.02, seed=0))
    sim.state = np.array([0.0, 0.0, 0.0, 30.0, 30.0], dtype=float)
    for _ in range(1200):
        sim.step(np.zeros(2))
    view = sim._dynamic_state_to_internal_view(sim.state)
    assert abs(view[3]) < 0.05
    assert abs(view[4]) < 0.08


def test_motor_dynamics_lag_command():
    """Wheel speeds should not jump instantly to the commanded value."""
    sim = DiffDriveSimulator(SimulatorParams(dt=0.02, seed=0))
    res = sim.step(np.array([1.0, 0.0]))
    v0 = res.internal_state[3]
    assert abs(v0) < 1.0


def test_u_ekf_centripetal_at_turn():
    sim = DiffDriveSimulator()
    sim.state = np.array([0.0, 0.0, 0.0, 25.0, 35.0], dtype=float)
    u = sim._compute_u_ekf(sim.state, 25.0, 35.0)
    v, omega = sim._wheel_speeds_to_body(25.0, 35.0)
    assert u[2] == pytest.approx(omega)
    assert u[1] == pytest.approx(v * omega, rel=1e-6)
