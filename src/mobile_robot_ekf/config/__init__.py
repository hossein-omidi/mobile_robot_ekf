"""Typed configuration and a run registry for parallel, isolated experiments."""

from __future__ import annotations

from .config import (
    EKFParams,
    ScenarioConfig,
    ExperimentConfig,
    default_config,
)
from .registry import (
    register,
    register_config,
    get_config,
    list_configs,
    build_default_registry,
    REGISTRY,
)

__all__ = [
    "EKFParams",
    "ScenarioConfig",
    "ExperimentConfig",
    "default_config",
    "register",
    "register_config",
    "get_config",
    "list_configs",
    "build_default_registry",
    "REGISTRY",
]
