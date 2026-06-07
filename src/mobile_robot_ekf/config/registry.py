r"""A small registry of named experiment configurations.

This enables running several configurations in parallel (each in its own
terminal) with isolated outputs: every registered config has a unique ``name``
and the runner writes to ``<output_root>/<name>``. Register your own configs
with :func:`register` (decorator) or :func:`register_config` (imperative).
"""

from __future__ import annotations

from typing import Callable, Dict, List

from .config import ExperimentConfig, ScenarioConfig, EKFParams
import numpy as np

ConfigFactory = Callable[[], ExperimentConfig]

# name -> factory (factories return a *fresh* config each call).
REGISTRY: Dict[str, ConfigFactory] = {}


def register(name: str) -> Callable[[ConfigFactory], ConfigFactory]:
    """Decorator to register a config factory under ``name``."""

    def _wrap(factory: ConfigFactory) -> ConfigFactory:
        register_config(name, factory)
        return factory

    return _wrap


def register_config(name: str, factory: ConfigFactory) -> None:
    """Imperatively register (or overwrite) a config factory."""
    REGISTRY[name] = factory


def get_config(name: str) -> ExperimentConfig:
    """Instantiate a registered configuration by ``name``."""
    if name not in REGISTRY:
        raise KeyError(
            f"Unknown config '{name}'. Registered: {sorted(REGISTRY)}"
        )
    return REGISTRY[name]()


def list_configs() -> List[str]:
    """Sorted list of registered configuration names."""
    return sorted(REGISTRY)


# --------------------------------------------------------------------------- #
# Built-in presets
# --------------------------------------------------------------------------- #
def build_default_registry() -> None:
    """Register the built-in straight / circle / eight presets (idempotent)."""

    @register("straight")
    def _straight() -> ExperimentConfig:
        return ExperimentConfig(
            name="straight",
            duration=20.0,
            scenario=ScenarioConfig("straight", {"speed": 1.0, "heading": 0.0}),
        )

    @register("circle")
    def _circle() -> ExperimentConfig:
        return ExperimentConfig(
            name="circle",
            duration=30.0,
            scenario=ScenarioConfig("circle", {"radius": 3.0, "speed": 1.0}),
        )

    @register("eight")
    def _eight() -> ExperimentConfig:
        return ExperimentConfig(
            name="eight",
            duration=40.0,
            scenario=ScenarioConfig("eight", {"size": 3.0, "period": 40.0}),
        )

    @register("circle_noisy")
    def _circle_noisy() -> ExperimentConfig:
        cfg = ExperimentConfig(
            name="circle_noisy",
            duration=30.0,
            scenario=ScenarioConfig("circle", {"radius": 3.0, "speed": 1.0}),
        )
        # Heavier sensor noise to showcase the EKF benefit.
        cfg.sensors.sigma_X = 0.15
        cfg.sensors.sigma_Y = 0.15
        cfg.sensors.sigma_U = 0.15
        cfg.sensors.sigma_V = 0.15
        cfg.sensors.sigma_psi = np.deg2rad(5.0)
        return cfg

    @register("ekf_demo")
    def _ekf_demo() -> ExperimentConfig:
        """Showcase preset: harder path, elevated noise, EKF tuned for smoothing.

        Recommended for paper figures and ``python -m ...experiment.run --config ekf_demo``.
        """
        cfg = ExperimentConfig(
            name="ekf_demo",
            duration=40.0,
            scenario=ScenarioConfig(
                "eight",
                {"size": 2.3, "period": 20.0},  # tight figure-eight, frequent turns
            ),
        )
        # Elevated but realistic measurement noise (~12 cm position, 4 deg yaw).
        cfg.sensors.sigma_X = 0.12
        cfg.sensors.sigma_Y = 0.12
        cfg.sensors.sigma_U = 0.10
        cfg.sensors.sigma_V = 0.10
        cfg.sensors.sigma_psi = np.deg2rad(4.0)
        cfg.sensors.sigma_ax = 0.04
        cfg.sensors.sigma_ay = 0.04
        cfg.sensors.sigma_r = np.deg2rad(1.5)
        # Trust kinematic model on pose/yaw; allow more process noise on velocity.
        cfg.ekf.q_diag = np.array([0.001, 0.001, 0.005, 0.005, 0.001], dtype=float)
        return cfg
    @register("eight_1kg_unstable")
    def _eight_1kg_unstable() -> ExperimentConfig:
        """Custom unstable 1 kg robot on figure-eight trajectory."""

        cfg = ExperimentConfig(
            name="eight_1kg_unstable",
            dt=0.02,
            duration=40.0,
            seed=0,
            scenario=ScenarioConfig(
                "eight",
                {
                    "size": 2.3,
                    "period": 20.0,
                },
            ),
        )

        # ----------------------------- #
        # Simulator / robot parameters
        # ----------------------------- #
        cfg.simulator.dt = 0.02
        cfg.simulator.track_width = 0.1285
        cfg.simulator.wheel_radius = 0.0335

        # Make robot much lighter than default
        cfg.simulator.mass = 1.0

        # Reduce equivalent rotational inertia
        cfg.simulator.J_eq = 0.0004

        # Physically reasonable friction/damping for a 1 kg small mobile robot
        cfg.simulator.viscous_damping = 0.012
        cfg.simulator.coulomb_friction = 0.006
        cfg.simulator.rolling_resistance_coeff = 0.012
        cfg.simulator.friction_smooth_vel = 0.05

        # More aggressive actuation
        cfg.simulator.motor_gain = 3.5
        cfg.simulator.tau_max = 1.8

        # Allow faster motion
        cfg.simulator.v_max = 3.0
        cfg.simulator.omega_max = 5.0

        # Add disturbance torque
        cfg.simulator.enable_disturbance = False
        cfg.simulator.sigma_tau_dist = 0.08
        cfg.simulator.seed = 0

        # ----------------------------- #
        # Sensor noise
        # ----------------------------- #
        cfg.sensors.sigma_X = 0.12
        cfg.sensors.sigma_Y = 0.12
        cfg.sensors.sigma_U = 0.10
        cfg.sensors.sigma_V = 0.10
        cfg.sensors.sigma_psi = np.deg2rad(4.0)

        cfg.sensors.sigma_ax = 0.04
        cfg.sensors.sigma_ay = 0.04
        cfg.sensors.sigma_r = np.deg2rad(1.5)

        cfg.sensors.enable_bias = False
        cfg.sensors.meas_bias = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        cfg.sensors.input_bias = np.array([0.0, 0.0, 0.0])
        cfg.sensors.seed = 1

        # ----------------------------- #
        # Controller parameters
        # ----------------------------- #
        cfg.controller.k_x = 2.5
        cfg.controller.k_y = 10.0
        cfg.controller.k_theta = 7.0
        cfg.controller.v_max = 3.0
        cfg.controller.omega_max = 5.0

        # ----------------------------- #
        # EKF tuning
        # ----------------------------- #
        cfg.ekf.q_diag = np.array(
            [0.005, 0.005, 0.03, 0.03, 0.005],
            dtype=float,
        )

        cfg.ekf.p0_diag = np.array(
            [0.05, 0.05, 0.05, 0.05, 0.05],
            dtype=float,
        )

        cfg.output_root = "results"

        return cfg

# Populate the registry on import so the CLI immediately sees the presets.
build_default_registry()
