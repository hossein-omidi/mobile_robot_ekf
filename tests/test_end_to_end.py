"""End-to-end denoising: FilterPy estimate RMSE must beat raw measurement RMSE."""

from __future__ import annotations

import numpy as np
import pytest

from mobile_robot_ekf.simulation.diff_drive_simulator import (
    DiffDriveSimulator,
    SimulatorParams,
)
from mobile_robot_ekf.simulation.sensors import SensorModel, SensorParams
from mobile_robot_ekf.estimation.state_filter import create_state_filter
from mobile_robot_ekf.planning.trajectory_commands import circle_commands
from mobile_robot_ekf.experiment.metrics import state_rmse
from mobile_robot_ekf.config.config import default_config
from mobile_robot_ekf.config.registry import get_config
from mobile_robot_ekf.experiment.closed_loop import run_experiment


@pytest.mark.parametrize("mode", ["ekf", "ukf"])
def test_open_loop_filter_denoises(mode):
    dt = 0.02
    sim = DiffDriveSimulator(SimulatorParams(dt=dt, seed=0))
    sensors = SensorModel(SensorParams(seed=2))
    cmds = circle_commands(duration=20.0, dt=dt, speed=1.0, radius=3.0)

    filt = create_state_filter(mode, dt=dt)
    Q = 0.005 * np.eye(5)
    R = sensors.R

    truth0 = sim.truth_state_ekf()
    z0 = sensors.measure(truth0)
    filt.initialize(z0, 0.1 * np.eye(5))

    truth_log, meas_log, est_log = [], [], []
    for k in range(len(cmds)):
        res = sim.step(cmds.cmd[k])
        z = sensors.measure(res.truth_state_ekf)
        u_noisy = sensors.measure_input(res.u_ekf)
        filt.step(u_noisy, z, Q, R)

        truth_log.append(res.truth_state_ekf)
        meas_log.append(z)
        est_log.append(filt.x_hat.copy())

    truth = np.array(truth_log)
    meas = np.array(meas_log)
    est = np.array(est_log)

    meas_rmse = state_rmse(meas, truth)
    est_rmse = state_rmse(est, truth)

    assert est_rmse["position"] < meas_rmse["position"]


def test_closed_loop_experiment_runs_and_improves():
    cfg = get_config("circle_noisy")
    cfg.duration = 15.0
    cfg.filter_mode = "ekf"
    cfg.__post_init__()

    with_filter, without_filter, metrics = run_experiment(cfg)

    assert metrics.ekf_rmse["position"] < metrics.measurement_rmse["position"]
    assert with_filter.truth.shape == (cfg.n_steps, 5)
    assert np.all(np.isfinite(with_filter.est))
    assert np.all(np.isfinite(without_filter.truth))


def test_default_config_is_clean():
    cfg = default_config()
    assert cfg.simulator.enable_disturbance is False
    assert cfg.sensors.enable_bias is False
    assert np.allclose(cfg.ekf.Q(), 0.005 * np.eye(5))
    assert cfg.filter_mode == "ekf"
