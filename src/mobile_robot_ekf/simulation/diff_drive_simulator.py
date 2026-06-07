r"""Differential-drive mobile robot ground-truth simulator.

This module integrates a *physical* two-wheel drive model with wheel rotational
inertia, viscous and Coulomb friction, rolling resistance, motor torque
saturation, and optional additive torque disturbances.  Sensor noise lives in
:mod:`sensors` only; the simulator outputs clean truth states.

Robot geometry (defaults)
-------------------------
* Track width ``b = 0.1285`` m (centre-to-centre distance between wheel contact
  points).
* Wheel diameter ``d = 0.067`` m  →  radius ``r_w = 0.0335`` m.

Internal dynamic state
----------------------
.. math::

    \mathbf{s} = [x,\ y,\ \psi,\ \omega_L,\ \omega_R]^T

where :math:`\omega_L,\ \omega_R` are the left/right wheel angular velocities
[rad/s] about their spin axes.

Kinematic mapping (ideal rolling, no slip)
------------------------------------------
.. math::

    v     &= \frac{r_w}{2}(\omega_L + \omega_R) \\
    \omega &= \frac{r_w}{b}(\omega_R - \omega_L)

.. math::

    \dot x     &= v\cos\psi \\
    \dot y     &= v\sin\psi \\
    \dot\psi   &= \omega

Wheel rotational dynamics
-------------------------
Each wheel :math:`i\in\{L,R\}` follows

.. math::

    J_{eq}\,\dot\omega_i = \tau_i - \tau_{\mathrm{fric},i}

with equivalent reflected inertia :math:`J_{eq}` [kg·m²], motor torque
:math:`\tau_i` [N·m], and friction torque

.. math::

    \tau_{\mathrm{fric},i}
    = B_v\,\omega_i
    + \tau_c\,\tanh\!\left(\frac{\omega_i}{\omega_\varepsilon}\right)
    + \tau_{rr}

where :math:`B_v` is viscous damping, :math:`\tau_c` Coulomb friction,
:math:`\omega_\varepsilon` a smoothing velocity, and rolling resistance

.. math::

    \tau_{rr} = C_{rr}\,\frac{mg}{2}\,r_w .

High-level velocity commands :math:`[v_{cmd},\ \omega_{cmd}]` from the
trajectory controller are mapped to desired wheel speeds

.. math::

    v_{L,cmd} &= v_{cmd} - \frac{b}{2}\,\omega_{cmd} \\
    v_{R,cmd} &= v_{cmd} + \frac{b}{2}\,\omega_{cmd} \\
    \omega_{i,cmd} &= v_{i,cmd} / r_w

and realised through a proportional motor model

.. math::

    \tau_i = \mathrm{sat}_{\pm\tau_{\max}}\!\bigl(K_p(\omega_{i,cmd}-\omega_i)\bigr).

Optional disturbances add :math:`\tau_{dist,i}\sim\mathcal{N}(0,\sigma_\tau^2)`
to each wheel torque when enabled.

Integration uses classical RK4 with zero-order hold on commands and
disturbances over one sample interval.

Pipeline interface (unchanged)
------------------------------
The EKF and controller never see the wheel state directly.  Exposed quantities:

``truth_state_ekf = [X, Y, U, V, \psi]``  (global frame)

    U = v\cos\psi,\quad V = v\sin\psi

``u_ekf = [a_x, a_y, r]``  (body frame, interval start, ZOH)

    a_x = \dot v,\quad a_y = v\,\omega,\quad r = \omega

with :math:`\dot v = \frac{r_w}{2}(\dot\omega_L + \dot\omega_R)` evaluated from
the wheel dynamics at the *start* of the step (disturbances excluded from
``u_ekf`` so they represent unmodelled process effects on the truth).

``internal_state = [x, y, \psi, v, \omega]`` — compact unicycle-equivalent view.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..utils.angles import wrap_to_pi
from ..utils.validation import check_finite, check_shape, ensure_positive

# Internal dynamic-state indices: [x, y, psi, omega_L, omega_R].
_S_X, _S_Y, _S_PSI, _S_OML, _S_OMR = 0, 1, 2, 3, 4

# Default robot geometry [m].
_DEFAULT_TRACK_WIDTH = 0.1285
_DEFAULT_WHEEL_RADIUS = 0.0335  # diameter 0.067 m
_GRAVITY = 9.80665


@dataclass
class SimulatorParams:
    """Physical and control parameters of the differential-drive plant."""

    dt: float = 0.02  # sample interval [s]

    # --- Geometry (fixed robot) ------------------------------------------- #
    track_width: float = _DEFAULT_TRACK_WIDTH  # b [m], wheel centre distance
    wheel_radius: float = _DEFAULT_WHEEL_RADIUS  # r_w [m]

    # --- Mass properties -------------------------------------------------- #
    mass: float = 10.0  # total robot mass m [kg]
    J_eq: float = 0.004  # equivalent wheel+motor inertia per side [kg·m²]

    # --- Friction ----------------------------------------------------------- #
    viscous_damping: float = 0.025  # B_v [N·m·s/rad]
    coulomb_friction: float = 0.06  # tau_c [N·m]
    rolling_resistance_coeff: float = 0.012  # C_rr [-]
    friction_smooth_vel: float = 0.05  # omega_eps [rad/s] for tanh smoothing

    # --- Motor / velocity servo --------------------------------------------- #
    motor_gain: float = 2.8  # K_p [N·m·s/rad], proportional torque gain
    tau_max: float = 1.8  # motor torque saturation [N·m]

    # --- Command / motion limits -------------------------------------------- #
    v_max: float = 2.0  # |v_cmd| saturation [m/s]
    omega_max: float = 3.0  # |omega_cmd| saturation [rad/s]

    # --- Optional process disturbances (DISABLED by default) ---------------- #
    enable_disturbance: bool = False
    sigma_tau_dist: float = 0.0  # std of additive wheel torque disturbance [N·m]

    seed: Optional[int] = 0


@dataclass
class SimStepResult:
    """Output of one simulator step."""

    truth_state_ekf: np.ndarray  # [X, Y, U, V, psi]
    u_ekf: np.ndarray  # [a_x, a_y, r]
    internal_state: np.ndarray  # [x, y, psi, v, omega]


class DiffDriveSimulator:
    """Differential-drive plant producing EKF-ready truth and inputs."""

    def __init__(
        self,
        params: Optional[SimulatorParams] = None,
        initial_internal_state: Optional[np.ndarray] = None,
    ) -> None:
        self.params = params or SimulatorParams()
        p = self.params
        ensure_positive("dt", p.dt)
        ensure_positive("track_width", p.track_width)
        ensure_positive("wheel_radius", p.wheel_radius)
        ensure_positive("mass", p.mass)
        ensure_positive("J_eq", p.J_eq)
        ensure_positive("motor_gain", p.motor_gain)
        ensure_positive("tau_max", p.tau_max)
        ensure_positive("friction_smooth_vel", p.friction_smooth_vel)

        self._rng = np.random.default_rng(p.seed)
        self._tau_rr = p.rolling_resistance_coeff * 0.5 * p.mass * _GRAVITY * p.wheel_radius

        if initial_internal_state is None:
            self.state = np.zeros(5, dtype=float)
        else:
            self.state = self._internal_view_to_dynamic_state(initial_internal_state)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    @property
    def dt(self) -> float:
        return self.params.dt

    @property
    def track_width(self) -> float:
        return self.params.track_width

    @property
    def wheel_radius(self) -> float:
        return self.params.wheel_radius

    def truth_state_ekf(self) -> np.ndarray:
        """Current global EKF truth state ``[X, Y, U, V, psi]``."""
        x, y, psi, omega_l, omega_r = self.state
        v, _omega = self._wheel_speeds_to_body(omega_l, omega_r)
        return np.array([x, y, v * np.cos(psi), v * np.sin(psi), psi], dtype=float)

    def step(self, command: np.ndarray) -> SimStepResult:
        """Advance the plant by ``dt`` under ``command = [v_cmd, omega_cmd]``."""
        command = check_finite("command", check_shape("command", command, (2,)))
        v_cmd, omega_cmd = self._clip_unicycle_command(command[0], command[1])
        omega_l_cmd, omega_r_cmd = self._unicycle_command_to_wheel_setpoints(
            v_cmd, omega_cmd
        )

        tau_dist_l, tau_dist_r = self._sample_disturbance()

        # EKF input at interval start (ZOH); disturbances excluded from u_ekf.
        u_ekf = self._compute_u_ekf(
            self.state, omega_l_cmd, omega_r_cmd, tau_dist_l=0.0, tau_dist_r=0.0
        )

        self.state = self._rk4(
            self.state,
            omega_l_cmd,
            omega_r_cmd,
            tau_dist_l,
            tau_dist_r,
        )
        self.state[_S_PSI] = wrap_to_pi(self.state[_S_PSI])
        self._apply_wheel_speed_limits()

        return SimStepResult(
            truth_state_ekf=self.truth_state_ekf(),
            u_ekf=u_ekf,
            internal_state=self._dynamic_state_to_internal_view(self.state),
        )

    # ------------------------------------------------------------------ #
    # Kinematic / command helpers
    # ------------------------------------------------------------------ #
    def _wheel_speeds_to_body(
        self, omega_l: float, omega_r: float
    ) -> tuple[float, float]:
        """Map wheel angular rates to body longitudinal speed and yaw rate."""
        r_w = self.params.wheel_radius
        b = self.params.track_width
        v = 0.5 * r_w * (omega_l + omega_r)
        omega = (r_w / b) * (omega_r - omega_l)
        return float(v), float(omega)

    def _body_to_wheel_speeds(self, v: float, omega: float) -> tuple[float, float]:
        """Inverse of :meth:`_wheel_speeds_to_body`."""
        r_w = self.params.wheel_radius
        b = self.params.track_width
        v_l = v - 0.5 * b * omega
        v_r = v + 0.5 * b * omega
        return float(v_l / r_w), float(v_r / r_w)

    def _clip_unicycle_command(
        self, v_cmd: float, omega_cmd: float
    ) -> tuple[float, float]:
        p = self.params
        v_cmd = float(np.clip(v_cmd, -p.v_max, p.v_max))
        omega_cmd = float(np.clip(omega_cmd, -p.omega_max, p.omega_max))
        return v_cmd, omega_cmd

    def _unicycle_command_to_wheel_setpoints(
        self, v_cmd: float, omega_cmd: float
    ) -> tuple[float, float]:
        """Map ``[v_cmd, omega_cmd]`` to desired left/right wheel angular rates."""
        omega_l, omega_r = self._body_to_wheel_speeds(v_cmd, omega_cmd)
        return omega_l, omega_r

    def _internal_view_to_dynamic_state(self, internal: np.ndarray) -> np.ndarray:
        """Convert ``[x, y, psi, v, omega]`` to wheel-dynamic state."""
        internal = check_finite(
            "initial_internal_state",
            check_shape("initial_internal_state", internal, (5,)),
        ).astype(float)
        x, y, psi, v, omega = internal
        omega_l, omega_r = self._body_to_wheel_speeds(float(v), float(omega))
        return np.array([x, y, wrap_to_pi(psi), omega_l, omega_r], dtype=float)

    def _dynamic_state_to_internal_view(self, state: np.ndarray) -> np.ndarray:
        """Convert wheel-dynamic state to ``[x, y, psi, v, omega]``."""
        x, y, psi, omega_l, omega_r = state
        v, omega = self._wheel_speeds_to_body(omega_l, omega_r)
        return np.array([x, y, psi, v, omega], dtype=float)

    # ------------------------------------------------------------------ #
    # Dynamics
    # ------------------------------------------------------------------ #
    def _friction_torque(self, omega: float) -> float:
        p = self.params
        viscous = p.viscous_damping * omega
        coulomb = p.coulomb_friction * np.tanh(omega / p.friction_smooth_vel)
        return float(viscous + coulomb + self._tau_rr)

    def _motor_torque(
        self, omega: float, omega_cmd: float, tau_dist: float = 0.0
    ) -> float:
        p = self.params
        tau = p.motor_gain * (omega_cmd - omega) + tau_dist
        return float(np.clip(tau, -p.tau_max, p.tau_max))

    def _wheel_accelerations(
        self,
        omega_l: float,
        omega_r: float,
        omega_l_cmd: float,
        omega_r_cmd: float,
        tau_dist_l: float = 0.0,
        tau_dist_r: float = 0.0,
    ) -> tuple[float, float, float, float, float]:
        """Return ``(v, omega, v_dot, omega_dot_L, omega_dot_R)``."""
        p = self.params
        v, omega = self._wheel_speeds_to_body(omega_l, omega_r)

        tau_l = self._motor_torque(omega_l, omega_l_cmd, tau_dist_l)
        tau_r = self._motor_torque(omega_r, omega_r_cmd, tau_dist_r)
        tau_f_l = self._friction_torque(omega_l)
        tau_f_r = self._friction_torque(omega_r)

        omega_dot_l = (tau_l - tau_f_l) / p.J_eq
        omega_dot_r = (tau_r - tau_f_r) / p.J_eq
        v_dot = 0.5 * p.wheel_radius * (omega_dot_l + omega_dot_r)
        return v, omega, float(v_dot), float(omega_dot_l), float(omega_dot_r)

    def _compute_u_ekf(
        self,
        state: np.ndarray,
        omega_l_cmd: float,
        omega_r_cmd: float,
        tau_dist_l: float = 0.0,
        tau_dist_r: float = 0.0,
    ) -> np.ndarray:
        """Body-frame IMU-equivalent input for the EKF (interval start)."""
        omega_l, omega_r = state[_S_OML], state[_S_OMR]
        v, omega, v_dot, _, _ = self._wheel_accelerations(
            omega_l, omega_r, omega_l_cmd, omega_r_cmd, tau_dist_l, tau_dist_r
        )
        a_x = v_dot
        a_y = v * omega
        return np.array([a_x, a_y, omega], dtype=float)

    def _deriv(
        self,
        state: np.ndarray,
        omega_l_cmd: float,
        omega_r_cmd: float,
        tau_dist_l: float,
        tau_dist_r: float,
    ) -> np.ndarray:
        x, y, psi, omega_l, omega_r = state
        v, omega, _, omega_dot_l, omega_dot_r = self._wheel_accelerations(
            omega_l, omega_r, omega_l_cmd, omega_r_cmd, tau_dist_l, tau_dist_r
        )
        return np.array(
            [
                v * np.cos(psi),
                v * np.sin(psi),
                omega,
                omega_dot_l,
                omega_dot_r,
            ],
            dtype=float,
        )

    def _rk4(
        self,
        state: np.ndarray,
        omega_l_cmd: float,
        omega_r_cmd: float,
        tau_dist_l: float,
        tau_dist_r: float,
    ) -> np.ndarray:
        dt = self.params.dt
        k1 = self._deriv(state, omega_l_cmd, omega_r_cmd, tau_dist_l, tau_dist_r)
        k2 = self._deriv(
            state + 0.5 * dt * k1,
            omega_l_cmd,
            omega_r_cmd,
            tau_dist_l,
            tau_dist_r,
        )
        k3 = self._deriv(
            state + 0.5 * dt * k2,
            omega_l_cmd,
            omega_r_cmd,
            tau_dist_l,
            tau_dist_r,
        )
        k4 = self._deriv(
            state + dt * k3,
            omega_l_cmd,
            omega_r_cmd,
            tau_dist_l,
            tau_dist_r,
        )
        return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def _apply_wheel_speed_limits(self) -> None:
        """Enforce motion limits via equivalent wheel angular velocity bounds."""
        p = self.params
        r_w = p.wheel_radius
        b = p.track_width
        # Conservative bounds from v_max and omega_max over all combined motions.
        v_wheel_max = p.v_max + 0.5 * b * p.omega_max
        omega_lim = v_wheel_max / r_w
        self.state[_S_OML] = float(np.clip(self.state[_S_OML], -omega_lim, omega_lim))
        self.state[_S_OMR] = float(np.clip(self.state[_S_OMR], -omega_lim, omega_lim))

    # ------------------------------------------------------------------ #
    # Disturbances
    # ------------------------------------------------------------------ #
    def _sample_disturbance(self) -> tuple[float, float]:
        if not self.params.enable_disturbance:
            return 0.0, 0.0
        sigma = self.params.sigma_tau_dist
        d_l = self._rng.normal(0.0, sigma)
        d_r = self._rng.normal(0.0, sigma)
        return float(d_l), float(d_r)
