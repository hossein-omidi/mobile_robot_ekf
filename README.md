# mobile_robot_ekf

A research-quality, modular Python project that simulates a planar
**differential-drive mobile robot** and **denoises** its global-frame state with
**FilterPy** ([EKF](https://filterpy.readthedocs.io/en/latest/kalman/ExtendedKalmanFilter.html) or
[UKF](https://filterpy.readthedocs.io/en/latest/kalman/UnscentedKalmanFilter.html)),
then closes a **trajectory-tracking control loop** around either the filtered
estimate or the raw noisy measurement so the two cases can be compared fairly.

The state filter is used **only as a denoiser** of noisy global-state measurements:

- it does **not** use wheel-encoder measurements in the update,
- it does **not** use the differential-drive model in its process model.

The differential-drive **wheel-dynamics** model lives entirely in the
simulator (track width 12.85 cm, wheel diameter 6.7 cm, inertia, friction,
motor torque limits) and is used only to generate ground truth and EKF inputs.
Sensor noise is applied separately in `simulation/sensors.py`.

---

## State estimation (FilterPy)

The analytic process / measurement models live in `estimation/process_model.py`.
The Kalman recursion is delegated to **FilterPy 1.4.4** via
`estimation/state_filter.py`, which exposes a uniform interface:

```python
filt = create_state_filter("ekf", dt)   # or "ukf"
filt.initialize(x0, P0)
x_hat = filt.step(u, z, Q, R)
```

Choose the estimator at run time:

```bash
python -m mobile_robot_ekf.experiment.run --config ekf_demo --filter-mode ekf
python -m mobile_robot_ekf.experiment.run --config ekf_demo --filter-mode ukf
```

### Model (unchanged)

State (global frame):

```
x = [X, Y, U, V, psi]^T          position [m], global velocity [m/s], yaw [rad]
```

Input (body frame), e.g. from an IMU:

```
u = [a_x, a_y, r]^T              long./lat. acceleration [m/s^2], yaw rate [rad/s]
```

Measurement (direct, additive Gaussian noise):

```
z = h(x) + v = x + v             ->     H = I_5
```

Discrete-time process model (constant-acceleration integration):

```
A_X = a_x cos(psi) - a_y sin(psi)
A_Y = a_x sin(psi) + a_y cos(psi)

X_next   = X + dt U + 0.5 dt^2 A_X
Y_next   = Y + dt V + 0.5 dt^2 A_Y
U_next   = U + dt A_X
V_next   = V + dt A_Y
psi_next = wrap(psi + dt r)
```

FilterPy's EKF update uses the Joseph-form covariance update; yaw is wrapped in
innovations and after each step. Default tuning: `Q = 0.005 * I_5`,
`P0 = 0.01 * I_5`.

---

## Simulator (differential-drive dynamics)

Ground truth is integrated from a **two-wheel drive** model with state
``[x, y, psi, omega_L, omega_R]``.  Default geometry: track width **12.85 cm**,
wheel diameter **6.7 cm**.  Each wheel follows

```
J_eq * d(omega_i)/dt = tau_motor,i - tau_fric,i - tau_rr
```

with viscous + Coulomb friction, rolling resistance ``tau_rr = C_rr (mg/2) r_w``,
proportional motor torque ``tau = K_p (omega_cmd - omega)`` (saturated), and
optional additive torque disturbances.  Pose kinematics use the no-slip rolling
map ``v = r_w(omega_L+omega_R)/2``, ``omega = r_w(omega_R-omega_L)/b``.

The simulator exposes the same EKF-facing outputs as before:
``truth_state_ekf = [X,Y,U,V,psi]``, ``u_ekf = [a_x,a_y,r]`` (body frame).
Noisy measurements are generated only in ``sensors.py``.

---

```
src/mobile_robot_ekf/
  utils/        wrap_to_pi, validation helpers
  estimation/   process_model.py (f, Jacobian, h) + state_filter.py (FilterPy EKF/UKF)
  simulation/   diff_drive_simulator.py (RK4 wheel-dynamics plant) + sensors.py
  planning/     setpoints.py (line/circle/eight refs) + trajectory_commands.py
  control/      controller.py (Kanayama trajectory tracking)
  config/       config.py (typed dataclasses) + registry.py (named runs)
  experiment/   closed_loop.py (runner) + metrics.py + run.py (CLI)
  viz/          plots.py (XY comparison, tracking error, denoising)
tests/          pytest suite (jacobian, measurement, predict/update, covariance, e2e)
```

The blocks are independent and connected only through plain arrays / small
dataclasses, so any block can be replaced without touching the others.

---

## Install

```bash
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS/Linux:         source .venv/bin/activate

pip install -r requirements.txt
# includes filterpy==1.4.4
# optional editable install (enables the `mre-run` command):
pip install -e .
```

## Run an experiment

Each run writes an **isolated** results folder `results/<name>/` containing
`config.json`, `metrics.json`, `logs.npz` and the figures.

```bash
# list registered configurations
python -m mobile_robot_ekf.experiment.run --list

# run the showcase preset (recommended for paper figures)
python -m mobile_robot_ekf.experiment.run --config ekf_demo

# run a registered configuration
python -m mobile_robot_ekf.experiment.run --config circle

# ad-hoc scenario with overrides
python -m mobile_robot_ekf.experiment.run --scenario eight --duration 40 --seed 3

# enable (optional) simulator process disturbances
python -m mobile_robot_ekf.experiment.run --config circle --enable-disturbance
```

### Parallel, isolated runs

Because every run writes to `results/<name>/`, you can launch several configs in
parallel terminals without collisions:

```bash
python -m mobile_robot_ekf.experiment.run --config straight   # terminal 1
python -m mobile_robot_ekf.experiment.run --config circle     # terminal 2
python -m mobile_robot_ekf.experiment.run --config eight      # terminal 3
```

Register your own configs in `config/registry.py` with the `@register("name")`
decorator (or `register_config(name, factory)` at runtime).

## Outputs

### Closed-loop control performance (`xy_comparison.png`)

Shows **only the true robot path** (simulator output) for the two feedback modes:

1. **Red** — controller uses noisy sensor output (EKF absent)
2. **Blue** — controller uses EKF estimate (EKF in the loop)

Reference setpoint is dashed black. Legend reports **tracking RMSE vs setpoint**.

Estimation quality (truth / measurement / EKF) is in separate figures:
`xy_denoising.png`, `ekf_denoising.png`, `estimation_error.png`.

### Monte Carlo (default 30 trials, `--mc-trials N`)

Trial `i` uses seed `master_seed + i`. Both feedback modes in a trial share the
same noise draws (paired comparison).

- `monte_carlo_xy.png` — mean true paths ± std envelope (+ faint trial paths)
- `monte_carlo_tracking_error.png` — mean ± 1σ tracking error vs time
- `monte_carlo_rmse_bar.png` — tracking RMSE mean ± std bar chart
- `mc_metrics.json` — aggregated statistics

Use `--mc-trials 0` to skip Monte Carlo.

### Other outputs

- `tracking_error.png` — single-run tracking error vs setpoint vs time
- `reference_vs_truth.png` — reference vs simulator truth
- `metrics.json` — single-run RMSE summary

Run **`ekf_demo`** for a preset with clear EKF benefit (tight figure-eight,
elevated noise, tuned `Q`).

## Tests

```bash
pytest
```

Covered: analytic Jacobian; EKF predict/update; end-to-end denoising; wheel
dynamics simulator; stochastic seed reproducibility and Monte Carlo aggregation.
