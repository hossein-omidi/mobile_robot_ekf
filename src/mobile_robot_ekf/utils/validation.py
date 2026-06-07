"""Lightweight runtime validation helpers.

These raise informative ``ValueError`` exceptions so that shape / finiteness
bugs surface immediately instead of silently corrupting the filter state.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def check_finite(name: str, arr: np.ndarray) -> np.ndarray:
    """Ensure every element of ``arr`` is finite (no NaN / inf)."""
    arr = np.asarray(arr, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values:\n{arr}")
    return arr


def check_shape(name: str, arr: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Ensure ``arr`` has exactly ``shape``."""
    arr = np.asarray(arr, dtype=float)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    return arr


def check_symmetric(name: str, mat: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Ensure ``mat`` is square and (approximately) symmetric."""
    mat = np.asarray(mat, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"{name} must be a square matrix, got {mat.shape}")
    asym = np.max(np.abs(mat - mat.T)) if mat.size else 0.0
    if asym > tol:
        raise ValueError(f"{name} is not symmetric (max |M - M^T| = {asym:.3e})")
    return mat


def ensure_positive(name: str, value: float) -> float:
    """Ensure a scalar is strictly positive (used for ``dt``)."""
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite scalar, got {value}")
    return value
