"""Stochastic reproducibility and Monte Carlo aggregation."""

from __future__ import annotations

import numpy as np

from mobile_robot_ekf.config.registry import get_config
from mobile_robot_ekf.experiment.closed_loop import run_experiment
from mobile_robot_ekf.experiment.monte_carlo import run_monte_carlo


def test_same_seed_is_reproducible():
    cfg = get_config("circle")
    cfg.duration = 5.0
    cfg.seed = 42
    cfg.__post_init__()

    _, _, m1 = run_experiment(cfg)
    _, _, m2 = run_experiment(cfg)

    assert m1.tracking_rmse_with_ekf == m2.tracking_rmse_with_ekf
    assert m1.tracking_rmse_without_ekf == m2.tracking_rmse_without_ekf
    assert m1.ekf_rmse["position"] == m2.ekf_rmse["position"]


def test_different_seeds_change_outcome():
    cfg = get_config("circle")
    cfg.duration = 5.0

    cfg.seed = 1
    cfg.__post_init__()
    _, _, m1 = run_experiment(cfg)

    cfg.seed = 99
    cfg.__post_init__()
    _, _, m2 = run_experiment(cfg)

    assert m1.tracking_rmse_with_ekf != m2.tracking_rmse_with_ekf


def test_with_seed_helper():
    cfg = get_config("circle")
    cfg.seed = 10
    cfg.__post_init__()
    c2 = cfg.with_seed(20)
    assert c2.seed == 20
    assert c2.simulator.seed == 20
    assert c2.sensors.seed == 21


def test_monte_carlo_summary_shape():
    cfg = get_config("circle")
    cfg.duration = 4.0
    cfg.seed = 7
    cfg.__post_init__()

    mc = run_monte_carlo(cfg, n_trials=5, seed_base=100)
    assert mc.n_trials == 5
    assert mc.truth_xy_with_ekf.shape == (5, cfg.n_steps, 2)
    assert mc.tracking_rmse_with_ekf.shape == (5,)

    summ = mc.summary()
    assert summ["n_trials"] == 5
    assert summ["tracking_rmse_with_ekf_std"] >= 0.0
