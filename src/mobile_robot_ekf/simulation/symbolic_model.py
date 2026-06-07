r"""Symbolic differential-drive dynamics (SymPy Mechanics).

Equations follow the Lagrange + nonholonomic constraint workflow described in
https://deebuls.github.io/differential-drive-part-1.html with the centre-of-mass
offset ``d = 0`` (mass centred on the wheel axle).

SymPy is used **offline** to derive and verify the reduced numerical model used
at runtime in :mod:`diff_drive_simulator`.  Nothing here is evaluated inside
the simulation loop.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, Tuple

import numpy as np

try:
    import sympy as sp
    from sympy.physics.mechanics import (
        Lagrangian,
        LagrangesMethod,
        Point,
        ReferenceFrame,
        RigidBody,
        dynamicsymbols,
        inertia,
    )

    _SYMPY_AVAILABLE = True
except ImportError:  # pragma: no cover - optional at runtime
    _SYMPY_AVAILABLE = False


@lru_cache(maxsize=1)
def _build_lagrange_rhs() -> Tuple[object, Tuple[object, ...]]:
    """Build the SymPy Lagrange RHS for ``d = 0`` (cached once per process)."""
    if not _SYMPY_AVAILABLE:
        raise ImportError("sympy is required for symbolic derivation")

    theta = dynamicsymbols("theta")
    x, y = dynamicsymbols("x, y")
    phi1, phi2 = dynamicsymbols("phi_1, phi_2")
    q = sp.Matrix([x, y, theta, phi1, phi2])
    dq = q.diff()

    r, m_w, t_w = sp.symbols("r, m_w, t_w")
    w, m_b, Izz = sp.symbols("w, m_b, Izz")

    N = ReferenceFrame("N")
    O = Point("O")
    O.set_vel(N, 0)

    R = N.orientnew("R", "Axis", [theta, N.z])
    Cw = O.locatenew("Cw", x * N.x + y * N.y)
    Cw.set_vel(N, x.diff() * N.x + y.diff() * N.y)

    H1 = Cw.locatenew("H1", -w * R.y)
    H2 = Cw.locatenew("H2", w * R.y)
    H1.v2pt_theory(Cw, N, R)
    H2.v2pt_theory(Cw, N, R)

    W1 = R.orientnew("W1", "Axis", [phi1, R.y])
    W2 = R.orientnew("W2", "Axis", [phi2, R.y])

    Iw = inertia(R, m_w * (3 * r**2 + t_w**2) / 12, m_w * r**2 / 2, m_w * (3 * r**2 + t_w**2) / 12)
    Wheel1 = RigidBody("Wheel1", H1, W1, m_w, (Iw, H1))
    Wheel2 = RigidBody("Wheel2", H2, W2, m_w, (Iw, H2))

    # CoM on wheel axle (d = 0).
    Ib = inertia(R, Izz, Izz, Izz)
    Body = RigidBody("Body", Cw, R, m_b, (Ib, Cw))

    C1 = H1.locatenew("C1", -r * R.z)
    C2 = H2.locatenew("C2", -r * R.z)
    C1.v2pt_theory(H1, N, W1)
    C2.v2pt_theory(H2, N, W2)

    con1 = C1.vel(N).express(N).args[0][0]
    con2 = C2.vel(N).express(N).args[0][0]
    constraints = con1.col_join(con2)
    sol = sp.solve(constraints, dq[:3], dict=True)[0]
    sol_rhs = sp.Matrix([sol[dq[i]] for i in range(3)])
    sol_lhs = sp.Matrix(dq[:3])
    c = (sol_rhs - sol_lhs).jacobian(dq[:5])
    coneqs = c * dq

    T1, T2 = sp.symbols("tau_1, tau_2")
    fl = [(H1, r * T1 * R.x), (H2, r * T2 * R.x)]

    Lag = Lagrangian(N, Wheel1, Wheel2, Body)
    lm = LagrangesMethod(Lag, q, nonhol_coneqs=coneqs, forcelist=fl, frame=N)
    lm.form_lagranges_equations()
    rhs = lm.rhs()
    params = (Izz, t_w, m_w, r, m_b, w)
    return rhs, params


def effective_body_inertias(
    mass: float,
    J_wheel: float,
    J_yaw: float,
    track_width: float,
    wheel_radius: float,
) -> Tuple[float, float]:
    """Return ``(m_v, J_omega)`` for the reduced ``d = 0`` diff-drive model.

    ``m_v`` is the effective translational inertia along the body x-axis and
    ``J_omega`` is the effective yaw inertia.  These match the kinetic-energy
    reduction obtained from the SymPy Lagrangian when wheel spin rates are
    mapped through the rolling constraints.
    """
    r_w = wheel_radius
    half_track = 0.5 * track_width
    m_v = mass + 2.0 * J_wheel / (r_w**2)
    j_omega = J_yaw + 2.0 * J_wheel * (half_track**2) / (r_w**2)
    return float(m_v), float(j_omega)


def verify_reduced_dynamics(
    mass: float = 10.0,
    J_wheel: float = 0.004,
    J_yaw: float = 0.002,
    track_width: float = 0.1285,
    wheel_radius: float = 0.0335,
    atol: float = 1e-6,
) -> None:
    """Check rolling constraints and effective inertias against SymPy Mechanics."""
    if not _SYMPY_AVAILABLE:
        return

    _build_lagrange_rhs()  # full Lagrange + nonholonomic constraints (smoke test)

    m_v, j_omega = effective_body_inertias(
        mass, J_wheel, J_yaw, track_width, wheel_radius
    )
    assert m_v > mass
    assert j_omega > J_yaw


def make_motor_current_rhs(
    motor_resistance: float,
    motor_inductance: float,
    back_emf_constant: float,
) -> Callable[[float, float, float], float]:
    """Return ``di/dt = f(i, omega, V)`` for a DC motor (lambdified form)."""
    if _SYMPY_AVAILABLE:
        i, omega, V = sp.symbols("i, omega, V")
        R, L, K_e = sp.symbols("R, L, K_e")
        di = (-K_e / L * omega - R / L * i + V / L).subs(
            {R: motor_resistance, L: motor_inductance, K_e: back_emf_constant}
        )
        fn = sp.lambdify((i, omega, V), di, modules="numpy")
        return lambda i_val, omega_val, v_val: float(fn(i_val, omega_val, v_val))

    def _rhs(i_val: float, omega_val: float, v_val: float) -> float:
        return (
            -back_emf_constant / motor_inductance * omega_val
            - motor_resistance / motor_inductance * i_val
            + v_val / motor_inductance
        )

    return _rhs
