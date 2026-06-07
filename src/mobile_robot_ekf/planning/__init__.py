"""Reference generation: closed-loop set-points and open-loop command sequences."""

from __future__ import annotations

from .setpoints import (
    Setpoint,
    SetpointGenerator,
    StraightLineSetpoint,
    CircleSetpoint,
    FigureEightSetpoint,
    make_setpoint_generator,
    SCENARIOS,
)
from .trajectory_commands import (
    CommandSequence,
    straight_line_commands,
    circle_commands,
    s_curve_commands,
    figure_eight_commands,
    piecewise_commands,
    make_command_sequence,
)

__all__ = [
    "Setpoint",
    "SetpointGenerator",
    "StraightLineSetpoint",
    "CircleSetpoint",
    "FigureEightSetpoint",
    "make_setpoint_generator",
    "SCENARIOS",
    "CommandSequence",
    "straight_line_commands",
    "circle_commands",
    "s_curve_commands",
    "figure_eight_commands",
    "piecewise_commands",
    "make_command_sequence",
]
