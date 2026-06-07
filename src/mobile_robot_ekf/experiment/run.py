r"""Command-line entry point for one closed-loop experiment.

Examples
--------
List the built-in registered configurations::

    python -m mobile_robot_ekf.experiment.run --list

Run a registered configuration (isolated output in ``results/<name>``)::

    python -m mobile_robot_ekf.experiment.run --config circle

Build an ad-hoc configuration from a scenario with overrides::

    python -m mobile_robot_ekf.experiment.run --scenario eight --duration 40 --seed 3

Run several configurations in parallel, each in its own terminal -- their
outputs never collide because every run writes to ``results/<name>``::

    python -m mobile_robot_ekf.experiment.run --config straight   # terminal 1
    python -m mobile_robot_ekf.experiment.run --config circle     # terminal 2
    python -m mobile_robot_ekf.experiment.run --config eight      # terminal 3
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Optional

import numpy as np

from ..config.config import ExperimentConfig, ScenarioConfig
from ..config.registry import get_config, list_configs
from .closed_loop import run_experiment


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Differential-drive EKF denoiser closed-loop experiment."
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--config", type=str, help="Name of a registered configuration.")
    src.add_argument(
        "--scenario",
        type=str,
        choices=["straight", "circle", "eight"],
        help="Build an ad-hoc config from this scenario.",
    )
    p.add_argument("--list", action="store_true", help="List registered configs and exit.")
    p.add_argument("--name", type=str, default=None, help="Override the run name.")
    p.add_argument("--duration", type=float, default=None, help="Simulation duration [s].")
    p.add_argument("--dt", type=float, default=None, help="Sampling time [s].")
    p.add_argument("--seed", type=int, default=None, help="Master RNG seed.")
    p.add_argument(
        "--output-root", type=str, default=None, help="Base output directory."
    )
    p.add_argument(
        "--enable-disturbance",
        action="store_true",
        help="Enable simulator process disturbances (off by default).",
    )
    p.add_argument("--no-plots", action="store_true", help="Skip figure generation.")
    p.add_argument(
        "--filter-mode",
        type=str,
        choices=["ekf", "ukf"],
        default=None,
        help="FilterPy estimator in the loop: ekf (default) or ukf.",
    )
    p.add_argument(
        "--mc-trials",
        type=int,
        default=30,
        help="Monte Carlo trials for mean±std plots (0 to disable). Default: 30.",
    )
    return p


def _resolve_config(args: argparse.Namespace) -> ExperimentConfig:
    if args.config:
        cfg = get_config(args.config)
    elif args.scenario:
        cfg = ExperimentConfig(
            name=args.scenario, scenario=ScenarioConfig(args.scenario, {})
        )
    else:
        cfg = get_config("ekf_demo")  # showcase preset (clear EKF benefit)

    if args.name:
        cfg.name = args.name
    if args.duration is not None:
        cfg.duration = args.duration
    if args.dt is not None:
        cfg.dt = args.dt
    if args.seed is not None:
        cfg.seed = args.seed
    if args.output_root is not None:
        cfg.output_root = args.output_root
    if args.enable_disturbance:
        cfg.simulator.enable_disturbance = True
        if cfg.simulator.sigma_tau_dist == 0.0:
            cfg.simulator.sigma_tau_dist = 0.05

    if args.filter_mode is not None:
        cfg.filter_mode = args.filter_mode

    # Re-run synchronisation now that overrides are applied.
    cfg.__post_init__()
    return cfg


def _print_summary(cfg: ExperimentConfig, metrics) -> None:
    md = metrics.to_dict()
    print(f"\n=== Experiment '{cfg.name}' ({cfg.scenario.name}) ===")
    print(f"  steps={cfg.n_steps}, dt={cfg.dt}, duration={cfg.duration}s")
    print(f"  filter_mode={md.get('filter_mode', cfg.filter_mode)} (FilterPy)")
    print("  -- denoising (RMSE vs truth) --")
    for key in ("position", "psi", "total"):
        m = md["measurement_rmse"][key]
        e = md["ekf_rmse"][key]
        print(f"    {key:9s}: measurement={m:.4f}  EKF={e:.4f}")
    print("  -- closed-loop tracking position RMSE --")
    print(f"    without EKF : {md['tracking_rmse_without_ekf']:.4f} m")
    print(f"    with EKF    : {md['tracking_rmse_with_ekf']:.4f} m")
    print(f"    improvement : x{md['tracking_improvement_ratio']:.2f}")


def main(argv: Optional[list] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.list:
        print("Registered configurations:")
        for name in list_configs():
            print(f"  - {name}")
        return 0

    cfg = _resolve_config(args)
    out_dir = os.path.join(cfg.output_root, cfg.name)
    os.makedirs(out_dir, exist_ok=True)

    with_ekf, without_ekf, metrics = run_experiment(cfg)

    mc_result = None
    if args.mc_trials > 0:
        from .monte_carlo import run_monte_carlo

        mc_result = run_monte_carlo(cfg, n_trials=args.mc_trials, seed_base=cfg.seed)

    # Persist config + metrics for reproducibility.
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics.to_dict(), f, indent=2)
    if mc_result is not None:
        with open(os.path.join(out_dir, "mc_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(mc_result.summary(), f, indent=2)

    # Save raw logs for offline analysis.
    np.savez_compressed(
        os.path.join(out_dir, "logs.npz"),
        t=with_ekf.t,
        truth_ekf=with_ekf.truth,
        meas_ekf=with_ekf.meas,
        est_ekf=with_ekf.est,
        ref_xy=with_ekf.ref_xy,
        truth_noisy=without_ekf.truth,
        meas_noisy=without_ekf.meas,
        cmd_ekf=with_ekf.cmd,
    )

    if not args.no_plots:
        from ..viz.plots import save_all_plots

        save_all_plots(
            with_ekf,
            without_ekf,
            out_dir,
            scenario_title=cfg.scenario.name,
            mc=mc_result,
        )

    _print_summary(cfg, metrics)
    if mc_result is not None:
        ms = mc_result.summary()
        print("  -- Monte Carlo tracking RMSE (mean ± std) --")
        print(
            f"    without EKF : {ms['tracking_rmse_without_ekf_mean']:.4f}"
            f" ± {ms['tracking_rmse_without_ekf_std']:.4f} m"
        )
        print(
            f"    with EKF    : {ms['tracking_rmse_with_ekf_mean']:.4f}"
            f" ± {ms['tracking_rmse_with_ekf_std']:.4f} m"
        )
        print(f"    improvement : ×{ms['improvement_ratio_mean']:.2f} (mean)")
    print(f"\nResults written to: {os.path.abspath(out_dir)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
