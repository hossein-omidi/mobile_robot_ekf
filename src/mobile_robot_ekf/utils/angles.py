"""Angle helpers.

All yaw quantities in the project are kept in the half-open interval
``[-pi, pi)`` so that innovations and errors never jump by ``2*pi``.
"""

from __future__ import annotations

from typing import Union

import numpy as np

ArrayLike = Union[float, np.ndarray]


def wrap_to_pi(angle: ArrayLike) -> ArrayLike:
    """Wrap angle(s) to the half-open interval ``[-pi, pi)``.

    Works element-wise on scalars and arrays. The mapping is
    ``(angle + pi) mod 2*pi - pi`` which is continuous and stable.
    """
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def angle_diff(a: ArrayLike, b: ArrayLike) -> ArrayLike:
    """Smallest signed difference ``a - b`` wrapped to ``[-pi, pi)``.

    Use this for yaw innovations and yaw tracking errors.
    """
    return wrap_to_pi(np.asarray(a) - np.asarray(b))
