"""Differential-drive plant (wheel dynamics) and sensor model.

The simulator integrates a physical two-wheel drive model (inertia, friction,
motor torque limits).  Sensor noise is applied only in :mod:`sensors`, keeping
the EKF and controller interfaces unchanged.
"""

from __future__ import annotations

from .diff_drive_simulator import DiffDriveSimulator, SimulatorParams, SimStepResult
from .sensors import SensorModel, SensorParams

__all__ = [
    "DiffDriveSimulator",
    "SimulatorParams",
    "SimStepResult",
    "SensorModel",
    "SensorParams",
]
