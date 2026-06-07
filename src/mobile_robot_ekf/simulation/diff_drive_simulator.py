r"""Differential-drive mobile robot ground-truth simulator.

Physically meaningful planar differential-drive dynamics derived from a SymPy
Lagrange model (see :mod:`symbolic_model` and
https://deebuls.github.io/differential-drive-part-1.html) with centre-of-mass on
the wheel axle (``d = 0``).

Internal dynamic state
----------------------
.. math::

    \mathbf{s} = [x,\ y,\ \psi,\ \omega_L,\ \omega_R,\ i_L,\ i_R]^T

Mechanical layer (no slip, ``d = 0``)
---------------------------------------
Rolling constraints give body speed and yaw rate

.. math::

    v     &= \frac{r_w}{2}(\omega_L + \omega_R) \\
    \omega &= \frac{r_w}{b}(\omega_R - \omega_L)

Effective inertias (verified symbolically):

.. math::

    m_v     &= m + \frac{2 J_w}{r_w^2} \\
    J_\omega &= J_z + \frac{2 J_w (b/2)^2}{r_w^2}

.. math::

    m_v \dot v     &= \frac{\tau_L + \tau_R}{r_w} - F_v \\
    J_\omega \dot\omega &= \frac{b}{2 r_w}(\tau_R - \tau_L) - M_\omega

Wheel spin rates follow from differentiating the kinematic map:

.. math::

    \dot\omega_L &= \frac{\dot v - (b/2)\dot\omega}{r_w}, &
    \dot\omega_R &= \frac{\dot v + (b/2)\dot\omega}{r_w}

DC motor / wheel actuator layer
--------------------------------
Each side follows

.. math::

    L \dot i &= V - R i - K_e \omega \\
    \tau     &= \mathrm{sat}_{\pm\tau_{\max}}(K_t i)

with optional voltage and current saturation.

High-level controller commands ``[v_{cmd}, \omega_{cmd}]`` are converted to
left/right wheel-speed setpoints and then to motor voltages through a
physically motivated speed loop (feed-forward back-EMF plus proportional
voltage on wheel-speed error).

Pipeline interface (unchanged)
------------------------------
``truth_state_ekf = [X, Y, U, V, \psi]``  (global frame)

``u_ekf = [a_x, a_y, r]``  (body frame, interval start, ZOH)

``internal_state = [x, y, \psi, v, \omega]`` — compact unicycle-equivalent view.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..utils.angles import wrap_to_pi
from ..utils.validation import check_finite, check_shape, ensure_positive
from .symbolic_model import effective_body_inertias, make_motor_current_rhs

# Internal dynamic-state indices: [x, y, psi, omega_L, omega_R, i_L, i_R].
_S_X, _S_Y, _S_PSI, _S_OML, _S_OMR, _S_IL, _S_IR = 0, 1, 2, 3, 4, 5, 6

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
    J_eq: float = 0.004  # wheel spin inertia J_w per wheel [kg·m²]
    J_yaw: float = 0.002  # body yaw inertia J_z [kg·m²]

    # --- Friction ----------------------------------------------------------- #
    viscous_damping: float = 0.025  # B_v [N·m·s/rad]
    coulomb_friction: float = 0.06  # tau_c [N·m]
    rolling_resistance_coeff: float = 0.012  # C_rr [-]
    friction_smooth_vel: float = 0.05  # omega_eps [rad/s] for tanh smoothing

    # --- DC motor + speed loop (legacy names kept for config compatibility) #
    motor_gain: float = 2.8  # K_v [V·s/rad], wheel-speed to voltage gain
    tau_max: float = 1.8  # motor torque saturation [N·m]
    motor_resistance: float = 2.0  # R [ohm]
    motor_inductance: float = 0.02  # L [H]
    motor_torque_constant: float = 0.05  # K_t [N·m/A]
    motor_back_emf_constant: float = 0.05  # K_e [V·s/rad]
    voltage_max: float = 12.0  # |V| saturation [V]
    current_max: float = 0.0  # |i| saturation [A]; 0 -> tau_max / K_t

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
        ensure_positive("J_yaw", p.J_yaw)
        ensure_positive("motor_gain", p.motor_gain)
        ensure_positive("tau_max", p.tau_max)
        ensure_positive("motor_resistance", p.motor_resistance)
        ensure_positive("motor_inductance", p.motor_inductance)
        ensure_positive("motor_torque_constant", p.motor_torque_constant)
        ensure_positive("motor_back_emf_constant", p.motor_back_emf_constant)
        ensure_positive("voltage_max", p.voltage_max)
        ensure_positive("friction_smooth_vel", p.friction_smooth_vel)

        self._rng = np.random.default_rng(p.seed)
        self._tau_rr = p.rolling_resistance_coeff * 0.5 * p.mass * _GRAVITY * p.wheel_radius
        self._m_v, self._j_omega = effective_body_inertias(
            p.mass, p.J_eq, p.J_yaw, p.track_width, p.wheel_radius
        )
        self._i_max = (
            p.current_max
            if p.current_max > 0.0
            else p.tau_max / p.motor_torque_constant
        )
        self._motor_di_dt = make_motor_current_rhs(
            p.motor_resistance, p.motor_inductance, p.motor_back_emf_constant
        )
        self._max_di_dt = 5.0 * self._i_max / p.dt

        if initial_internal_state is None:
            self.state = np.zeros(7, dtype=float)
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
        x, y, psi, omega_l, omega_r = self.state[:5]
        v, _omega = self._wheel_speeds_to_body(omega_l, omega_r)
        return np.array([x, y, v * np.cos(psi), v * np.sin(psi), psi], dtype=float)

    def step(self, command: np.ndarray) -> SimStepResult:
        """Advance the plant by ``dt`` under ``command = [v_cmd, omega_cmd]``."""
        command = check_finite("command", check_shape("command", command, (2,)))
        v_cmd, omega_cmd = self._clip_unicycle_command(command[0], command[1])
        omega_l_cmd, omega_r_cmd = self._unicycle_command_to_wheel_setpoints(
            v_cmd, omega_cmd
        )
        v_l, v_r = self._wheel_speeds_to_voltages(
            self.state[_S_OML],
            self.state[_S_OMR],
            omega_l_cmd,
            omega_r_cmd,
        )

        tau_dist_l, tau_dist_r = self._sample_disturbance()

        # EKF input at interval start (ZOH); disturbances excluded from u_ekf.
        u_ekf = self._compute_u_ekf(
            self.state,
            v_l,
            v_r,
            tau_dist_l=0.0,
            tau_dist_r=0.0,
        )

        self.state = self._rk4(self.state, v_l, v_r, tau_dist_l, tau_dist_r)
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
        return self._body_to_wheel_speeds(v_cmd, omega_cmd)

    def _wheel_speeds_to_voltages(
        self,
        omega_l: float,
        omega_r: float,
        omega_l_cmd: float,
        omega_r_cmd: float,
    ) -> tuple[float, float]:
        """Convert wheel-speed tracking error to saturated motor voltages."""
        p = self.params
        v_l = p.motor_gain * (omega_l_cmd - omega_l) + p.motor_back_emf_constant * omega_l_cmd
        v_r = p.motor_gain * (omega_r_cmd - omega_r) + p.motor_back_emf_constant * omega_r_cmd
        v_max = p.voltage_max
        return float(np.clip(v_l, -v_max, v_max)), float(np.clip(v_r, -v_max, v_max))

    def _internal_view_to_dynamic_state(self, internal: np.ndarray) -> np.ndarray:
        """Convert ``[x, y, psi, v, omega]`` to the full dynamic state."""
        internal = check_finite(
            "initial_internal_state",
            check_shape("initial_internal_state", internal, (5,)),
        ).astype(float)
        x, y, psi, v, omega = internal
        omega_l, omega_r = self._body_to_wheel_speeds(float(v), float(omega))
        p = self.params
        i_l = p.motor_back_emf_constant * omega_l / p.motor_resistance
        i_r = p.motor_back_emf_constant * omega_r / p.motor_resistance
        return np.array(
            [x, y, wrap_to_pi(psi), omega_l, omega_r, i_l, i_r],
            dtype=float,
        )

    def _dynamic_state_to_internal_view(self, state: np.ndarray) -> np.ndarray:
        """Convert dynamic state to ``[x, y, psi, v, omega]``."""
        x, y, psi, omega_l, omega_r = state[:5]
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
        self,
        current: float,
        tau_dist: float = 0.0,
    ) -> float:
        p = self.params
        i_sat = float(np.clip(current, -self._i_max, self._i_max))
        tau = p.motor_torque_constant * i_sat + tau_dist
        return float(np.clip(tau, -p.tau_max, p.tau_max))

    def _wheel_accelerations(
        self,
        omega_l: float,
        omega_r: float,
        i_l: float,
        i_r: float,
        v_l: float,
        v_r: float,
        tau_dist_l: float = 0.0,
        tau_dist_r: float = 0.0,
    ) -> tuple[float, float, float, float, float]:
        """Return ``(v, omega, v_dot, omega_dot_L, omega_dot_R)``."""
        tau_l = self._motor_torque(i_l, tau_dist_l) - self._friction_torque(omega_l)
        tau_r = self._motor_torque(i_r, tau_dist_r) - self._friction_torque(omega_r)

        v, omega = self._wheel_speeds_to_body(omega_l, omega_r)
        v_dot = (tau_l + tau_r) / self.params.wheel_radius / self._m_v
        omega_dot = (
            (tau_r - tau_l) * 0.5 * self.params.track_width / self.params.wheel_radius
        ) / self._j_omega

        r_w = self.params.wheel_radius
        b = self.params.track_width
        omega_dot_l = (v_dot - 0.5 * b * omega_dot) / r_w
        omega_dot_r = (v_dot + 0.5 * b * omega_dot) / r_w
        return v, omega, float(v_dot), float(omega_dot_l), float(omega_dot_r)

    def _compute_u_ekf(
        self,
        state: np.ndarray,
        v_l: float,
        v_r: float,
        tau_dist_l: float = 0.0,
        tau_dist_r: float = 0.0,
    ) -> np.ndarray:
        """Body-frame IMU-equivalent input for the EKF (interval start)."""
        omega_l, omega_r = state[_S_OML], state[_S_OMR]
        i_l, i_r = state[_S_IL], state[_S_IR]
        v, omega, v_dot, _, _ = self._wheel_accelerations(
            omega_l, omega_r, i_l, i_r, v_l, v_r, tau_dist_l, tau_dist_r
        )
        a_x = v_dot
        a_y = v * omega
        return np.array([a_x, a_y, omega], dtype=float)

    def _deriv(
        self,
        state: np.ndarray,
        v_l: float,
        v_r: float,
        tau_dist_l: float,
        tau_dist_r: float,
    ) -> np.ndarray:
        x, y, psi, omega_l, omega_r, i_l, i_r = state
        v, omega, _, omega_dot_l, omega_dot_r = self._wheel_accelerations(
            omega_l, omega_r, i_l, i_r, v_l, v_r, tau_dist_l, tau_dist_r
        )
        i_l_dot = float(
            np.clip(
                self._motor_di_dt(i_l, omega_l, v_l),
                -self._max_di_dt,
                self._max_di_dt,
            )
        )
        i_r_dot = float(
            np.clip(
                self._motor_di_dt(i_r, omega_r, v_r),
                -self._max_di_dt,
                self._max_di_dt,
            )
        )
        return np.array(
            [
                v * np.cos(psi),
                v * np.sin(psi),
                omega,
                omega_dot_l,
                omega_dot_r,
                i_l_dot,
                i_r_dot,
            ],
            dtype=float,
        )

    def _rk4(
        self,
        state: np.ndarray,
        v_l: float,
        v_r: float,
        tau_dist_l: float,
        tau_dist_r: float,
    ) -> np.ndarray:
        dt = self.params.dt
        k1 = self._deriv(state, v_l, v_r, tau_dist_l, tau_dist_r)
        k2 = self._deriv(
            state + 0.5 * dt * k1, v_l, v_r, tau_dist_l, tau_dist_r
        )
        k3 = self._deriv(
            state + 0.5 * dt * k2, v_l, v_r, tau_dist_l, tau_dist_r
        )
        k4 = self._deriv(state + dt * k3, v_l, v_r, tau_dist_l, tau_dist_r)
        return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def _apply_wheel_speed_limits(self) -> None:
        """Enforce motion limits via equivalent wheel angular velocity bounds."""
        p = self.params
        r_w = p.wheel_radius
        b = p.track_width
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
