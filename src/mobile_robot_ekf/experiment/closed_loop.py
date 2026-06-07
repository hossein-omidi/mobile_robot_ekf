r"""Closed-loop simulation runner.

The same loop is used twice for a fair comparison, differing only in the
feedback signal handed to the controller:

* ``use_filter=True``  -> controller feedback = FilterPy estimate (EKF or UKF)
* ``use_filter=False`` -> controller feedback = raw measurement (noisy)

Per time step ``t``:

1. sample reference set-point ``sp(t)``;
2. controller maps (feedback state at ``t``, ``sp(t)``) -> command ``[v, w]``;
3. simulator advances one ``dt`` -> truth at ``t+dt`` and filter input ``u``;
4. sensor produces noisy measurement ``z`` and noisy input ``u_noisy``;
5. state filter denoises (if enabled) -> estimate used as next-step feedback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..config.config import ExperimentConfig
from ..control.controller import TrajectoryTrackingController
from ..estimation.state_filter import FilterPyStateFilter, create_state_filter
from ..planning.setpoints import make_setpoint_generator
from ..simulation.diff_drive_simulator import DiffDriveSimulator
from ..simulation.sensors import SensorModel
from .metrics import ExperimentMetrics, position_tracking_rmse, state_rmse


@dataclass
class ClosedLoopLog:
    """Time-aligned logs from one closed-loop run (all at the same sample t)."""

    use_filter: bool
    filter_mode: Optional[str]
    t: np.ndarray  # (N,)
    truth: np.ndarray  # (N, 5)  state at time t
    meas: np.ndarray  # (N, 5)  measurement formed at time t
    est: np.ndarray  # (N, 5)  feedback estimate at time t
    ref_xy: np.ndarray  # (N, 2) reference position at time t
    ref_pose: np.ndarray  # (N, 3) reference [x, y, theta]
    cmd: np.ndarray  # (N, 2) [v_cmd, omega_cmd]
    u_ekf: np.ndarray  # (N, 3) true filter input over [t, t+dt]
    u_noisy: np.ndarray  # (N, 3) noisy filter input

    # Backward-compatible alias used by plotting helpers.
    @property
    def use_ekf(self) -> bool:
        return self.use_filter

    @property
    def actual_xy(self) -> np.ndarray:
        return self.truth[:, :2]


def _build_components(config: ExperimentConfig):
    sp_gen = make_setpoint_generator(config.scenario.name, **config.scenario.params)
    sp0 = sp_gen.sample(0.0)

    internal0 = np.array([sp0.x, sp0.y, sp0.theta, sp0.v, sp0.omega], dtype=float)
    sim = DiffDriveSimulator(params=config.simulator, initial_internal_state=internal0)
    sensors = SensorModel(params=config.sensors)
    controller = TrajectoryTrackingController(params=config.controller)
    return sp_gen, sim, sensors, controller


def run_closed_loop(
    config: ExperimentConfig,
    use_filter: bool,
    filter_mode: Optional[str] = None,
) -> ClosedLoopLog:
    """Run one closed-loop experiment and return the time-aligned logs."""
    sp_gen, sim, sensors, controller = _build_components(config)
    dt = config.dt
    n = config.n_steps
    mode = filter_mode or config.filter_mode

    Q = config.ekf.Q()
    R = sensors.R

    truth_now = sim.truth_state_ekf()
    meas_now = sensors.measure(truth_now)

    state_filter: Optional[FilterPyStateFilter] = None
    if use_filter:
        state_filter = create_state_filter(mode, dt=dt)
        state_filter.initialize(meas_now, config.ekf.P0())
        est_now = state_filter.x_hat.copy()
    else:
        est_now = meas_now.copy()

    t_log = np.zeros(n)
    truth_log = np.zeros((n, 5))
    meas_log = np.zeros((n, 5))
    est_log = np.zeros((n, 5))
    ref_xy_log = np.zeros((n, 2))
    ref_pose_log = np.zeros((n, 3))
    cmd_log = np.zeros((n, 2))
    u_ekf_log = np.zeros((n, 3))
    u_noisy_log = np.zeros((n, 3))

    for k in range(n):
        t = k * dt
        sp = sp_gen.sample(t)

        cmd = controller.compute(est_now, sp)

        t_log[k] = t
        truth_log[k] = truth_now
        meas_log[k] = meas_now
        est_log[k] = est_now
        ref_xy_log[k] = (sp.x, sp.y)
        ref_pose_log[k] = sp.as_pose()
        cmd_log[k] = cmd

        res = sim.step(cmd)
        truth_next = res.truth_state_ekf
        u_ekf_log[k] = res.u_ekf

        z_next = sensors.measure(truth_next)
        u_noisy = sensors.measure_input(res.u_ekf)
        u_noisy_log[k] = u_noisy

        if use_filter and state_filter is not None:
            state_filter.step(u_noisy, z_next, Q, R)
            est_next = state_filter.x_hat.copy()
        else:
            est_next = z_next.copy()

        truth_now, meas_now, est_now = truth_next, z_next, est_next

    return ClosedLoopLog(
        use_filter=use_filter,
        filter_mode=mode if use_filter else None,
        t=t_log,
        truth=truth_log,
        meas=meas_log,
        est=est_log,
        ref_xy=ref_xy_log,
        ref_pose=ref_pose_log,
        cmd=cmd_log,
        u_ekf=u_ekf_log,
        u_noisy=u_noisy_log,
    )


def run_experiment(config: ExperimentConfig):
    """Run both feedback modes and compute comparison metrics.

    Both modes use the same master ``config.seed`` so sensor and simulator
    noise draws are paired; only the closed-loop feedback signal differs.

    Returns
    -------
    (with_filter_log, without_filter_log, metrics)
    """
    with_filter = run_closed_loop(config, use_filter=True, filter_mode=config.filter_mode)
    without_filter = run_closed_loop(config, use_filter=False)

    metrics = ExperimentMetrics(
        measurement_rmse=state_rmse(with_filter.meas, with_filter.truth),
        ekf_rmse=state_rmse(with_filter.est, with_filter.truth),
        tracking_rmse_with_ekf=position_tracking_rmse(
            with_filter.actual_xy, with_filter.ref_xy
        ),
        tracking_rmse_without_ekf=position_tracking_rmse(
            without_filter.actual_xy, without_filter.ref_xy
        ),
        filter_mode=config.filter_mode,
    )
    return with_filter, without_filter, metrics
