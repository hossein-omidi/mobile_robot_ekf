r"""Typed configuration dataclasses for a single closed-loop experiment.

The configuration is intentionally flat and explicit so that changing one
parameter (and observing its effect) is trivial. ``dt`` is owned by the
:class:`ExperimentConfig` and propagated to the simulator and the EKF so they
always stay synchronised.

EKF tuning defaults follow the reference paper (adapted to the 5-state model):

    P0 = 0.1 * diag(0.1, 0.1, 0.1, 0.1, 0.1)      ->  diag entries = 0.01
    Q  = 0.005 * I_5
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict
from typing import Any, Dict

import numpy as np

from ..simulation.diff_drive_simulator import SimulatorParams
from ..simulation.sensors import SensorParams
from ..control.controller import ControllerParams

STATE_DIM = 5


@dataclass
class EKFParams:
    """EKF process covariance ``Q`` and initial covariance ``P0``.

    Both are built from simple diagonal specifications (constant 5x5 diagonal
    ``Q``, as requested).
    """

    q_diag: np.ndarray = field(
        default_factory=lambda: 0.005 * np.ones(STATE_DIM, dtype=float)
    )
    p0_diag: np.ndarray = field(
        default_factory=lambda: 0.1 * (0.1 * np.ones(STATE_DIM, dtype=float))
    )

    def Q(self) -> np.ndarray:
        return np.diag(np.asarray(self.q_diag, dtype=float))

    def P0(self) -> np.ndarray:
        return np.diag(np.asarray(self.p0_diag, dtype=float))


@dataclass
class ScenarioConfig:
    """Reference trajectory selection and its parameters."""

    name: str = "circle"  # one of planning.setpoints.SCENARIOS
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    """Everything needed to run one isolated closed-loop experiment."""

    name: str = "default"
    dt: float = 0.02
    duration: float = 30.0
    seed: int = 0

    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    simulator: SimulatorParams = field(default_factory=SimulatorParams)
    sensors: SensorParams = field(default_factory=SensorParams)
    controller: ControllerParams = field(default_factory=ControllerParams)
    ekf: EKFParams = field(default_factory=EKFParams)

    # Filter in the loop: "ekf" or "ukf" (FilterPy). Ignored when use_filter=False.
    filter_mode: str = "ekf"

    # Output directory base; results are written to ``<output_root>/<name>``.
    output_root: str = "results"

    def __post_init__(self) -> None:
        # Keep dt synchronised across plant and filter, and seed stochastic
        # modules deterministically from the master seed:
        #   simulator disturbances  -> seed
        #   sensor measurement/input noise -> seed + 1
        # FilterPy filters are deterministic given their inputs.
        self.simulator.dt = self.dt
        self.simulator.seed = self.seed
        self.sensors.seed = self.seed + 1
        # Align command saturation between controller and plant.
        self.controller.v_max = self.simulator.v_max
        self.controller.omega_max = self.simulator.omega_max
        mode = str(self.filter_mode).lower()
        if mode not in ("ekf", "ukf"):
            raise ValueError(f"filter_mode must be 'ekf' or 'ukf', got '{self.filter_mode}'")
        self.filter_mode = mode

    def with_seed(self, seed: int) -> ExperimentConfig:
        """Return a deep copy with a new master seed (re-runs __post_init__)."""
        cfg = copy.deepcopy(self)
        cfg.seed = int(seed)
        cfg.__post_init__()
        return cfg

    @property
    def n_steps(self) -> int:
        return int(round(self.duration / self.dt))

    def to_dict(self) -> Dict[str, Any]:
        """JSON-friendly snapshot (numpy arrays -> lists)."""

        def _convert(obj: Any) -> Any:
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        raw = asdict(self)

        def _walk(d: Any) -> Any:
            if isinstance(d, dict):
                return {k: _walk(v) for k, v in d.items()}
            if isinstance(d, (list, tuple)):
                return [_walk(v) for v in d]
            return _convert(d)

        return _walk(raw)


def default_config(name: str = "default") -> ExperimentConfig:
    """A simple, working default configuration (disturbances disabled)."""
    return ExperimentConfig(name=name)
