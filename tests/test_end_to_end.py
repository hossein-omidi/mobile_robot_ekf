"""End-to-end denoising: EKF estimate RMSE must beat raw measurement RMSE."""

from __future__ import annotations

import numpy as np

from mobile_robot_ekf.simulation.diff_drive_simulator import (
    DiffDriveSimulator,
    SimulatorParams,
)
from mobile_robot_ekf.simulation.sensors import SensorModel, SensorParams
from mobile_robot_ekf.estimation.extended_kalman_filter import ExtendedKalmanFilter
from mobile_robot_ekf.estimation.process_model import process_noise_covariance
from mobile_robot_ekf.planning.trajectory_commands import circle_commands
from mobile_robot_ekf.experiment.metrics import state_rmse
from mobile_robot_ekf.config.config import default_config
from mobile_robot_ekf.config.registry import get_config
from mobile_robot_ekf.experiment.closed_loop import run_experiment


def test_open_loop_ekf_denoises():
    dt = 0.02
    sim = DiffDriveSimulator(SimulatorParams(dt=dt, seed=0))
    sensors = SensorModel(SensorParams(seed=2))
    cmds = circle_commands(duration=20.0, dt=dt, speed=1.0, radius=3.0)

    ekf = ExtendedKalmanFilter(dt=dt)
    q_model = 1e-4 * np.ones(5)
    R = sensors.R

    truth0 = sim.truth_state_ekf()
    z0 = sensors.measure(truth0)
    ekf.initialize(z0, 0.1 * np.eye(5))

    truth_log, meas_log, est_log = [], [], []
    for k in range(len(cmds)):
        res = sim.step(cmds.cmd[k])
        z = sensors.measure(res.truth_state_ekf)
        u_noisy = sensors.measure_input(res.u_ekf)
        Q = process_noise_covariance(ekf.x_hat, dt, q_model, sensors.Q_u)
        ekf.step(u_noisy, z, Q, R)

        truth_log.append(res.truth_state_ekf)
        meas_log.append(z)
        est_log.append(ekf.x_hat.copy())

    truth = np.array(truth_log)
    meas = np.array(meas_log)
    est = np.array(est_log)

    meas_rmse = state_rmse(meas, truth)
    ekf_rmse = state_rmse(est, truth)

    assert ekf_rmse["position"] < meas_rmse["position"]


def test_closed_loop_experiment_runs_and_improves():
    cfg = get_config("circle_noisy")
    cfg.duration = 15.0
    cfg.__post_init__()

    with_ekf, without_ekf, metrics = run_experiment(cfg)

    # Denoising works.
    assert metrics.ekf_rmse["position"] < metrics.measurement_rmse["position"]
    # Logs are well-formed and finite.
    assert with_ekf.truth.shape == (cfg.n_steps, 5)
    assert np.all(np.isfinite(with_ekf.est))
    assert np.all(np.isfinite(without_ekf.truth))


def test_default_config_is_clean():
    cfg = default_config()
    assert cfg.simulator.enable_disturbance is False
    assert cfg.sensors.enable_bias is False
    assert np.allclose(cfg.ekf.Q_model(), np.diag([1e-4, 1e-4, 1e-3, 1e-3, 1e-4]))
