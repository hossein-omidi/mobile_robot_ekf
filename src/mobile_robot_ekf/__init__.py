"""2D differential-drive mobile robot EKF denoiser package.

The package is intentionally split into independent, single-responsibility
sub-packages so that each block of the control loop can be developed, tested
and replaced without touching the others:

    simulation/  -> realistic differential-drive ground-truth plant + sensors
    estimation/  -> single Extended Kalman Filter used purely as a denoiser
    planning/    -> set-point (reference trajectory) generation + command seqs
    control/     -> trajectory tracking controller (closes the loop)
    config/      -> typed configuration dataclasses + a run registry
    experiment/  -> closed-loop runner, metrics and CLI entry point
    viz/         -> plotting utilities for fair with/without-EKF comparison
    utils/       -> small numerical helpers (angle wrapping, validation)
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "0.1.0"
