r"""Error metrics for denoising quality and tracking performance.

All yaw errors are computed with wrapped angle differences so that a
``+pi / -pi`` ambiguity never inflates the statistics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from ..utils.angles import angle_diff

_PSI = 4
_STATE_LABELS = ("X", "Y", "U", "V", "psi")


def rmse(errors: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Root-mean-square of ``errors`` (optionally along ``axis``)."""
    errors = np.asarray(errors, dtype=float)
    return np.sqrt(np.mean(np.square(errors), axis=axis))


def wrapped_yaw_errors(est_psi: np.ndarray, truth_psi: np.ndarray) -> np.ndarray:
    """Wrapped yaw error ``est - truth`` in ``[-pi, pi)``."""
    return angle_diff(est_psi, truth_psi)


def state_rmse(est: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    """Per-state, position and total RMSE between ``est`` and ``truth``.

    ``est`` and ``truth`` are ``(N, 5)`` arrays in state order
    ``[X, Y, U, V, psi]``. The yaw component uses wrapped errors.
    """
    est = np.asarray(est, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if est.shape != truth.shape or est.ndim != 2 or est.shape[1] != 5:
        raise ValueError("est and truth must both be (N, 5) and equal-shaped")

    err = est - truth
    err[:, _PSI] = wrapped_yaw_errors(est[:, _PSI], truth[:, _PSI])

    out: Dict[str, float] = {}
    for i, label in enumerate(_STATE_LABELS):
        out[label] = float(rmse(err[:, i]))
    # Position (X, Y) and full-state aggregate RMSE.
    out["position"] = float(np.sqrt(np.mean(np.sum(err[:, :2] ** 2, axis=1))))
    out["total"] = float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))
    return out


def position_tracking_errors(actual_xy: np.ndarray, ref_xy: np.ndarray) -> np.ndarray:
    """Euclidean tracking error ||actual - ref|| at each sample (N,)."""
    actual_xy = np.asarray(actual_xy, dtype=float)
    ref_xy = np.asarray(ref_xy, dtype=float)
    d = actual_xy - ref_xy
    return np.sqrt(np.sum(d ** 2, axis=1))


def position_tracking_rmse(actual_xy: np.ndarray, ref_xy: np.ndarray) -> float:
    """RMSE of the Euclidean tracking error between actual and reference XY."""
    return float(np.sqrt(np.mean(np.square(position_tracking_errors(actual_xy, ref_xy)))))


@dataclass
class ExperimentMetrics:
    """Aggregated metrics for one experiment (both modes)."""

    # Denoising (estimate-vs-truth) and measurement (raw-vs-truth) RMSE.
    measurement_rmse: Dict[str, float] = field(default_factory=dict)
    ekf_rmse: Dict[str, float] = field(default_factory=dict)

    # Closed-loop tracking position RMSE for each feedback mode.
    tracking_rmse_with_ekf: float = 0.0
    tracking_rmse_without_ekf: float = 0.0
    filter_mode: str = "ekf"

    def improvement_ratio(self) -> float:
        """How much EKF feedback reduces tracking RMSE (>1 means improvement)."""
        if self.tracking_rmse_with_ekf <= 0.0:
            return float("inf")
        return self.tracking_rmse_without_ekf / self.tracking_rmse_with_ekf

    def to_dict(self) -> Dict[str, object]:
        return {
            "measurement_rmse": self.measurement_rmse,
            "ekf_rmse": self.ekf_rmse,
            "tracking_rmse_with_ekf": self.tracking_rmse_with_ekf,
            "tracking_rmse_without_ekf": self.tracking_rmse_without_ekf,
            "tracking_improvement_ratio": self.improvement_ratio(),
            "filter_mode": self.filter_mode,
        }
