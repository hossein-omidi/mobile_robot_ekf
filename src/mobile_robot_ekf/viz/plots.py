r"""Matplotlib plotting for closed-loop and Monte Carlo comparison.

Visual convention
-----------------
**Closed-loop XY figures** show only the *true* robot trajectory (simulator
output) for the two feedback scenarios, measured against the reference setpoint.

**Estimation figures** (denoising) show truth vs sensor measurements vs EKF.

**Monte Carlo figures** show mean ± 1 std bands across stochastic trials.
"""

from __future__ import annotations

import os
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..experiment.closed_loop import ClosedLoopLog  # noqa: E402
from ..experiment.metrics import (
    position_tracking_rmse,
    wrapped_yaw_errors,
)  # noqa: E402
from ..experiment.monte_carlo import MonteCarloResult  # noqa: E402

_STATE_LABELS = ("X [m]", "Y [m]", "U [m/s]", "V [m/s]", "psi [rad]")

_COLOR_TRUTH = "tab:green"
_COLOR_MEAS = "tab:orange"
_COLOR_EKF = "tab:blue"
_COLOR_REF = "black"
_COLOR_NO_EKF = "tab:red"


def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def _subsample_indices(n: int, max_points: int = 220) -> np.ndarray:
    if n <= max_points:
        return np.arange(n, dtype=int)
    return np.unique(np.linspace(0, n - 1, max_points, dtype=int))


def plot_xy_comparison(
    with_ekf: ClosedLoopLog,
    without_ekf: ClosedLoopLog,
    out_path: str,
    title: str = "Closed-loop tracking: true robot path",
) -> str:
    """True robot XY for both feedback modes vs reference (tracking RMSE vs setpoint)."""
    _ensure_dir(out_path)
    rmse_with = position_tracking_rmse(with_ekf.actual_xy, with_ekf.ref_xy)
    rmse_without = position_tracking_rmse(without_ekf.actual_xy, without_ekf.ref_xy)

    fig, ax = plt.subplots(figsize=(8.0, 7.5))
    ax.plot(
        with_ekf.ref_xy[:, 0],
        with_ekf.ref_xy[:, 1],
        color=_COLOR_REF,
        ls="--",
        lw=2.0,
        label="Reference setpoint",
    )
    ax.plot(
        without_ekf.truth[:, 0],
        without_ekf.truth[:, 1],
        color=_COLOR_NO_EKF,
        lw=1.8,
        label=f"True path — noisy feedback (RMSE={rmse_without:.3f} m)",
    )
    ax.plot(
        with_ekf.truth[:, 0],
        with_ekf.truth[:, 1],
        color=_COLOR_EKF,
        lw=1.8,
        label=f"True path — EKF feedback (RMSE={rmse_with:.3f} m)",
    )
    ax.plot(
        with_ekf.ref_xy[0, 0],
        with_ekf.ref_xy[0, 1],
        "o",
        color=_COLOR_TRUTH,
        ms=7,
        label="Start",
    )
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title(title)
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_xy_denoising(with_ekf: ClosedLoopLog, out_path: str) -> str:
    """Open-loop estimation view: truth, sensor samples, EKF (not control performance)."""
    _ensure_dir(out_path)
    fig, ax = plt.subplots(figsize=(8.0, 7.5))
    idx = _subsample_indices(len(with_ekf.t))

    ax.plot(
        with_ekf.ref_xy[:, 0],
        with_ekf.ref_xy[:, 1],
        color=_COLOR_REF,
        ls="--",
        lw=2.0,
        label="Reference",
        alpha=0.6,
    )
    ax.plot(
        with_ekf.truth[:, 0],
        with_ekf.truth[:, 1],
        color=_COLOR_TRUTH,
        lw=2.0,
        label="Simulator truth",
    )
    ax.scatter(
        with_ekf.meas[idx, 0],
        with_ekf.meas[idx, 1],
        s=18,
        c=_COLOR_MEAS,
        alpha=0.6,
        edgecolors="0.3",
        linewidths=0.2,
        label="Sensor measurement",
        zorder=4,
    )
    ax.plot(
        with_ekf.est[:, 0],
        with_ekf.est[:, 1],
        color=_COLOR_EKF,
        lw=1.6,
        label="EKF estimate",
    )
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("State estimation in XY (truth / measurement / EKF)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_tracking_error(
    with_ekf: ClosedLoopLog,
    without_ekf: ClosedLoopLog,
    out_path: str,
) -> str:
    """Instantaneous tracking error ||true_xy - ref_xy|| vs time."""
    _ensure_dir(out_path)
    err_with = np.linalg.norm(with_ekf.actual_xy - with_ekf.ref_xy, axis=1)
    err_without = np.linalg.norm(without_ekf.actual_xy - without_ekf.ref_xy, axis=1)

    fig, ax = plt.subplots(figsize=(9.0, 4.5))
    ax.plot(
        without_ekf.t,
        err_without,
        color=_COLOR_NO_EKF,
        lw=1.2,
        label="Noisy feedback (true path error)",
    )
    ax.plot(
        with_ekf.t,
        err_with,
        color=_COLOR_EKF,
        lw=1.2,
        label="EKF feedback (true path error)",
    )
    ax.set_xlabel("time [s]")
    ax.set_ylabel("tracking error vs setpoint [m]")
    ax.set_title("Closed-loop tracking error (simulator truth vs reference)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_estimation_error(with_ekf: ClosedLoopLog, out_path: str) -> str:
    """Estimation quality: |measurement - truth| vs |EKF - truth|."""
    _ensure_dir(out_path)
    t = with_ekf.t
    pos_meas = np.linalg.norm(with_ekf.meas[:, :2] - with_ekf.truth[:, :2], axis=1)
    pos_ekf = np.linalg.norm(with_ekf.est[:, :2] - with_ekf.truth[:, :2], axis=1)
    yaw_meas = np.abs(wrapped_yaw_errors(with_ekf.meas[:, 4], with_ekf.truth[:, 4]))
    yaw_ekf = np.abs(wrapped_yaw_errors(with_ekf.est[:, 4], with_ekf.truth[:, 4]))

    fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.5), sharex=True)
    axes[0].plot(t, pos_meas, color=_COLOR_MEAS, lw=0.9, alpha=0.85, label="|measurement - truth|")
    axes[0].plot(t, pos_ekf, color=_COLOR_EKF, lw=1.1, label="|EKF - truth|")
    axes[0].set_ylabel("position error [m]")
    axes[0].set_title("Estimation error vs simulator truth")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(t, yaw_meas, color=_COLOR_MEAS, lw=0.9, alpha=0.85, label="|measurement - truth|")
    axes[1].plot(t, yaw_ekf, color=_COLOR_EKF, lw=1.1, label="|EKF - truth|")
    axes[1].set_ylabel("yaw error [rad]")
    axes[1].set_xlabel("time [s]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_denoising(with_ekf: ClosedLoopLog, out_path: str) -> str:
    """Per-state truth (line), measurement (dots), EKF estimate (line)."""
    _ensure_dir(out_path)
    t = with_ekf.t
    idx = _subsample_indices(len(t), max_points=180)
    fig, axes = plt.subplots(5, 1, figsize=(9.5, 11.0), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(t, with_ekf.truth[:, i], color=_COLOR_TRUTH, lw=1.6, label="Simulator truth")
        ax.scatter(
            t[idx],
            with_ekf.meas[idx, i],
            s=12,
            c=_COLOR_MEAS,
            alpha=0.55,
            edgecolors="none",
            label="Sensor measurement",
            zorder=3,
        )
        ax.plot(t, with_ekf.est[:, i], color=_COLOR_EKF, lw=1.2, label="EKF estimate")
        ax.set_ylabel(_STATE_LABELS[i])
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc="upper right", ncol=3, fontsize=8)
    axes[-1].set_xlabel("time [s]")
    fig.suptitle("State estimation: truth, noisy measurement, and EKF output")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_states(with_ekf: ClosedLoopLog, out_path: str) -> str:
    """Reference vs true state (EKF feedback run) with sensor samples on X/Y."""
    _ensure_dir(out_path)
    t = with_ekf.t
    idx = _subsample_indices(len(t), max_points=160)
    fig, axes = plt.subplots(3, 1, figsize=(9.0, 8.5), sharex=True)

    axes[0].plot(t, with_ekf.ref_pose[:, 0], color=_COLOR_REF, ls="--", label="X ref")
    axes[0].plot(t, with_ekf.truth[:, 0], color=_COLOR_TRUTH, label="X truth")
    axes[0].scatter(t[idx], with_ekf.meas[idx, 0], s=10, c=_COLOR_MEAS, alpha=0.5, label="X meas")
    axes[0].set_ylabel("X [m]")

    axes[1].plot(t, with_ekf.ref_pose[:, 1], color=_COLOR_REF, ls="--", label="Y ref")
    axes[1].plot(t, with_ekf.truth[:, 1], color=_COLOR_TRUTH, label="Y truth")
    axes[1].scatter(t[idx], with_ekf.meas[idx, 1], s=10, c=_COLOR_MEAS, alpha=0.5, label="Y meas")
    axes[1].set_ylabel("Y [m]")

    yaw_err = wrapped_yaw_errors(with_ekf.truth[:, 4], with_ekf.ref_pose[:, 2])
    axes[2].plot(t, yaw_err, color="tab:purple", label="yaw tracking err")
    axes[2].set_ylabel("yaw err [rad]")
    axes[2].set_xlabel("time [s]")

    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    fig.suptitle("Reference vs simulator truth (EKF feedback run)")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_mean_std_band(
    ax: plt.Axes,
    t: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    color: str,
    label_mean: str,
) -> None:
    """Fill mean ± 1 std and draw mean line."""
    ax.fill_between(
        t,
        mean - std,
        mean + std,
        color=color,
        alpha=0.22,
        linewidth=0,
        label=f"{label_mean} ± 1σ",
    )
    ax.plot(t, mean, color=color, lw=1.6, label=f"{label_mean} (mean)")


def plot_monte_carlo_tracking_error(mc: MonteCarloResult, out_path: str) -> str:
    """Mean ± std tracking error vs setpoint over Monte Carlo trials."""
    _ensure_dir(out_path)
    mean_w = mc.tracking_err_with_ekf.mean(axis=0)
    std_w = mc.tracking_err_with_ekf.std(axis=0)
    mean_wo = mc.tracking_err_without_ekf.mean(axis=0)
    std_wo = mc.tracking_err_without_ekf.std(axis=0)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    _plot_mean_std_band(
        ax, mc.t, mean_wo, std_wo, _COLOR_NO_EKF, "Noisy feedback"
    )
    _plot_mean_std_band(ax, mc.t, mean_w, std_w, _COLOR_EKF, "EKF feedback")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("tracking error vs setpoint [m]")
    ax.set_title(
        f"Monte Carlo tracking error (N={mc.n_trials}, seeds {mc.seed_base}…)"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_monte_carlo_xy(mc: MonteCarloResult, out_path: str) -> str:
    """Mean true robot paths ± axis-aligned std envelopes vs reference."""
    _ensure_dir(out_path)
    mean_w = mc.truth_xy_with_ekf.mean(axis=0)
    std_w = mc.truth_xy_with_ekf.std(axis=0)
    mean_wo = mc.truth_xy_without_ekf.mean(axis=0)
    std_wo = mc.truth_xy_without_ekf.std(axis=0)

    summ = mc.summary()
    rmse_w = summ["tracking_rmse_with_ekf_mean"]
    rmse_w_std = summ["tracking_rmse_with_ekf_std"]
    rmse_wo = summ["tracking_rmse_without_ekf_mean"]
    rmse_wo_std = summ["tracking_rmse_without_ekf_std"]

    fig, ax = plt.subplots(figsize=(8.5, 7.5))

    # Faint individual trials.
    n_show = min(mc.n_trials, 25)
    for i in range(n_show):
        ax.plot(
            mc.truth_xy_without_ekf[i, :, 0],
            mc.truth_xy_without_ekf[i, :, 1],
            color=_COLOR_NO_EKF,
            lw=0.4,
            alpha=0.12,
        )
        ax.plot(
            mc.truth_xy_with_ekf[i, :, 0],
            mc.truth_xy_with_ekf[i, :, 1],
            color=_COLOR_EKF,
            lw=0.4,
            alpha=0.12,
        )

    ax.plot(
        mc.ref_xy[:, 0],
        mc.ref_xy[:, 1],
        color=_COLOR_REF,
        ls="--",
        lw=2.0,
        label="Reference setpoint",
    )

    ax.plot(
        mean_wo[:, 0],
        mean_wo[:, 1],
        color=_COLOR_NO_EKF,
        lw=2.0,
        label=(
            f"Mean true path — noisy feedback "
            f"(RMSE {rmse_wo:.3f}±{rmse_wo_std:.3f} m)"
        ),
    )
    ax.fill(
        np.concatenate([mean_wo[:, 0] + std_wo[:, 0], (mean_wo[::-1, 0] - std_wo[::-1, 0])]),
        np.concatenate([mean_wo[:, 1] + std_wo[:, 1], (mean_wo[::-1, 1] - std_wo[::-1, 1])]),
        color=_COLOR_NO_EKF,
        alpha=0.15,
        linewidth=0,
    )

    ax.plot(
        mean_w[:, 0],
        mean_w[:, 1],
        color=_COLOR_EKF,
        lw=2.0,
        label=(
            f"Mean true path — EKF feedback "
            f"(RMSE {rmse_w:.3f}±{rmse_w_std:.3f} m)"
        ),
    )
    ax.fill(
        np.concatenate([mean_w[:, 0] + std_w[:, 0], (mean_w[::-1, 0] - std_w[::-1, 0])]),
        np.concatenate([mean_w[:, 1] + std_w[:, 1], (mean_w[::-1, 1] - std_w[::-1, 1])]),
        color=_COLOR_EKF,
        alpha=0.15,
        linewidth=0,
    )

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title(f"Monte Carlo true robot paths (N={mc.n_trials} trials)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_monte_carlo_rmse_bar(mc: MonteCarloResult, out_path: str) -> str:
    """Bar chart of tracking RMSE mean ± std across trials."""
    _ensure_dir(out_path)
    summ = mc.summary()
    labels = ["Noisy\nfeedback", "EKF\nfeedback"]
    means = [
        summ["tracking_rmse_without_ekf_mean"],
        summ["tracking_rmse_with_ekf_mean"],
    ]
    stds = [
        summ["tracking_rmse_without_ekf_std"],
        summ["tracking_rmse_with_ekf_std"],
    ]
    colors = [_COLOR_NO_EKF, _COLOR_EKF]

    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=6, color=colors, alpha=0.85, edgecolor="0.2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("tracking RMSE vs setpoint [m]")
    ax.set_title(f"Monte Carlo tracking RMSE (N={mc.n_trials})")
    ax.grid(True, axis="y", alpha=0.3)
    imp = summ["improvement_ratio_mean"]
    ax.text(
        0.5,
        0.95,
        f"mean improvement ×{imp:.2f}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_all_plots(
    with_ekf: ClosedLoopLog,
    without_ekf: ClosedLoopLog,
    out_dir: str,
    scenario_title: str = "",
    mc: Optional[MonteCarloResult] = None,
) -> List[str]:
    """Render and save the full plot set into ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    title = (
        f"Closed-loop true paths vs setpoint"
        f"{(' — ' + scenario_title) if scenario_title else ''}"
    )
    paths = [
        plot_xy_comparison(
            with_ekf, without_ekf, os.path.join(out_dir, "xy_comparison.png"), title
        ),
        plot_xy_denoising(with_ekf, os.path.join(out_dir, "xy_denoising.png")),
        plot_tracking_error(
            with_ekf, without_ekf, os.path.join(out_dir, "tracking_error.png")
        ),
        plot_estimation_error(with_ekf, os.path.join(out_dir, "estimation_error.png")),
        plot_denoising(with_ekf, os.path.join(out_dir, "ekf_denoising.png")),
        plot_states(with_ekf, os.path.join(out_dir, "reference_vs_truth.png")),
    ]
    if mc is not None:
        paths.extend(
            [
                plot_monte_carlo_xy(mc, os.path.join(out_dir, "monte_carlo_xy.png")),
                plot_monte_carlo_tracking_error(
                    mc, os.path.join(out_dir, "monte_carlo_tracking_error.png")
                ),
                plot_monte_carlo_rmse_bar(
                    mc, os.path.join(out_dir, "monte_carlo_rmse_bar.png")
                ),
            ]
        )
    return paths
