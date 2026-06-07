r"""Monte Carlo evaluation of closed-loop performance (with vs without EKF).

Each trial uses a distinct master seed ``seed_base + trial_index``.  Within a
trial, *both* feedback modes (with / without EKF) share that seed so sensor and
simulator noise realisations are paired fairly — only the feedback path differs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from ..config.config import ExperimentConfig
from .closed_loop import run_experiment
from .metrics import position_tracking_rmse, position_tracking_errors


@dataclass
class MonteCarloResult:
    """Aggregated statistics over many stochastic closed-loop trials."""

    n_trials: int
    seed_base: int
    t: np.ndarray  # (N,)
    ref_xy: np.ndarray  # (N, 2) — identical across trials
    # True robot XY paths per trial: (n_trials, N, 2).
    truth_xy_with_ekf: np.ndarray
    truth_xy_without_ekf: np.ndarray
    # Per-step tracking error ||truth_xy - ref_xy||: (n_trials, N).
    tracking_err_with_ekf: np.ndarray
    tracking_err_without_ekf: np.ndarray
    # Scalar tracking RMSE per trial: (n_trials,).
    tracking_rmse_with_ekf: np.ndarray = field(default_factory=lambda: np.array([]))
    tracking_rmse_without_ekf: np.ndarray = field(default_factory=lambda: np.array([]))

    def summary(self) -> Dict[str, object]:
        """Mean ± std of tracking RMSE and improvement ratio across trials."""
        imp = self.tracking_rmse_without_ekf / np.maximum(
            self.tracking_rmse_with_ekf, 1e-12
        )
        return {
            "n_trials": self.n_trials,
            "seed_base": self.seed_base,
            "tracking_rmse_with_ekf_mean": float(np.mean(self.tracking_rmse_with_ekf)),
            "tracking_rmse_with_ekf_std": float(np.std(self.tracking_rmse_with_ekf)),
            "tracking_rmse_without_ekf_mean": float(
                np.mean(self.tracking_rmse_without_ekf)
            ),
            "tracking_rmse_without_ekf_std": float(
                np.std(self.tracking_rmse_without_ekf)
            ),
            "improvement_ratio_mean": float(np.mean(imp)),
            "improvement_ratio_std": float(np.std(imp)),
        }


def run_monte_carlo(
    config: ExperimentConfig,
    n_trials: int,
    seed_base: int | None = None,
) -> MonteCarloResult:
    """Run ``n_trials`` paired with/without-EKF experiments.

    Parameters
    ----------
    config:
        Base experiment configuration (duration, noise levels, etc.).
    n_trials:
        Number of independent stochastic trials (must be >= 1).
    seed_base:
        Master seed for trial ``i`` is ``seed_base + i``.  Defaults to
        ``config.seed``.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")

    base = config.seed if seed_base is None else seed_base

    truth_with: List[np.ndarray] = []
    truth_without: List[np.ndarray] = []
    err_with: List[np.ndarray] = []
    err_without: List[np.ndarray] = []
    rmse_with: List[float] = []
    rmse_without: List[float] = []

    t_ref: np.ndarray | None = None
    ref_xy_ref: np.ndarray | None = None

    for i in range(n_trials):
        trial_cfg = config.with_seed(base + i)
        with_ekf, without_ekf, metrics = run_experiment(trial_cfg)

        if t_ref is None:
            t_ref = with_ekf.t.copy()
            ref_xy_ref = with_ekf.ref_xy.copy()

        truth_with.append(with_ekf.actual_xy)
        truth_without.append(without_ekf.actual_xy)
        err_with.append(position_tracking_errors(with_ekf.actual_xy, with_ekf.ref_xy))
        err_without.append(
            position_tracking_errors(without_ekf.actual_xy, without_ekf.ref_xy)
        )
        rmse_with.append(metrics.tracking_rmse_with_ekf)
        rmse_without.append(metrics.tracking_rmse_without_ekf)

    assert t_ref is not None and ref_xy_ref is not None

    return MonteCarloResult(
        n_trials=n_trials,
        seed_base=base,
        t=t_ref,
        ref_xy=ref_xy_ref,
        truth_xy_with_ekf=np.stack(truth_with, axis=0),
        truth_xy_without_ekf=np.stack(truth_without, axis=0),
        tracking_err_with_ekf=np.stack(err_with, axis=0),
        tracking_err_without_ekf=np.stack(err_without, axis=0),
        tracking_rmse_with_ekf=np.array(rmse_with, dtype=float),
        tracking_rmse_without_ekf=np.array(rmse_without, dtype=float),
    )
