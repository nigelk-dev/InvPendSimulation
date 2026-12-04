# InvPendSimulation

Simulation of the MAXPOS 50/5 linear inverted pendulum rig: the NMPC's own Python model and a
MuJoCo model, both built from one parameter file, behind a plant interface that the real
drive also implements, plus a Gymnasium environment.

## Setup (Ubuntu, standard venv)

```bash
sudo apt install python3-venv python3-pip
```

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

`requirements.txt` installs this repo in editable mode with its dependencies (numpy, scipy,
PyYAML, mujoco, gymnasium, pytest). acados/casadi are only needed for the NMPC itself
(`cartpole_nmpc.py --sim`); install them separately.

```bash
pytest
```

```bash
python cartpole_nmpc.py --check
```

```bash
python examples/lqr_balance.py --plant mujoco --mode velocity --delay 2
```

## Layout

| File | What it is |
|---|---|
| `params.yaml` | **All** physical, drive, encoder, timing and simulation parameters. Read by both `cartpole_nmpc.py` and `invpend_sim`. Set `INVPEND_PARAMS=/path/to/other.yaml` to swap it. |
| `cartpole_nmpc.py` | NMPC, equations of motion (`f_cont`), LQR, MAXPOS scaling. `RigParams` has no defaults any more; it is loaded from `params.yaml`. |
| `invpend_sim/plant.py` | `Plant` interface, `Measurement`, and `SimPlant` (the parts both simulators share). |
| `invpend_sim/python_plant.py` | Plant integrating `cartpole_nmpc.f4` with RK4, with rigid end stops. |
| `invpend_sim/mujoco_model.py` | MJCF generated from `params.yaml` (`python -m invpend_sim.mujoco_model > rig.xml` to view it). |
| `invpend_sim/mujoco_plant.py` | Plant backed by MuJoCo. |
| `invpend_sim/maxpos_plant.py` | Plant backed by the real drive over EtherCAT (you supply the `io` wrapper). |
| `invpend_sim/drive.py` | Drive model: torque (CST) / velocity (CSV) mode, PI velocity loop, current-loop lag, quick stop. |
| `invpend_sim/env.py` | Gymnasium env, registered as `InvPend-v0`. |
| `examples/lqr_balance.py` | A controller that only uses the plant interface. |
| `tests/` | `test_python_vs_mujoco.py` is the model comparison; `test_plant.py`, `test_env.py` cover the rest. |

## The plant interface

```python
from invpend_sim import make_plant
plant = make_plant("mujoco")          # or "python", or "maxpos" with io=...
m = plant.reset([0.0, 0.15, 0.0, 0.0])
while not m.fault:
    m = plant.step(controller(m.state))   # torque [N m] or cart velocity [m/s], per plant.mode
```

`Measurement` carries the SI state, time, torque actual, watchdog fault flag and the raw PDO
integers. Every backend produces those integers first and converts them with the same
`MaxposScaling`, so the controller's view is identical: `tests/test_plant.py` drives
`MaxposPlant` through a fake EtherCAT master backed by the simulator and checks the
measurements match the direct simulator bit for bit.

## What is modelled

- **Drive modes** (`drive.mode`): `torque` (CST, command quantised to per-mille of rated torque,
  clipped to `tau_max`) or `velocity` (CSV, command in integer rpm, clipped to `v_max`, PI loop
  on the drive's differenced encoder at `velocity_loop.period`, anti-windup). Both go through a
  first-order current-loop lag.
- **Friction**: viscous + Coulomb on the cart, viscous + Coulomb at the pivot. The Coulomb terms
  are tanh-smoothed, exactly as in `f_cont`. `sim.mujoco_friction: native` switches MuJoCo to its
  constraint-based `frictionloss` (real stiction) instead.
- **Timing**: control period `control.period` (1 ms), physics step `sim.physics_dt` (0.1 ms).
  `control.delay_cycles` (e.g. 1, 1.5, 2) is the time from sampling the encoders to the command
  acting on the motor.
- **Encoders**: cart 5000 counts/turn x4 quadrature on the motor shaft (4.7 um per count),
  AMT132Q at `pend_ppr` x4 on the pendulum. Velocities are differenced counts over
  `control.velocity_window` cycles, reported as integer `vel_units`, like 0x606C / 0x60E5.
  Note: at 1 kHz with a 1-cycle window the pendulum velocity resolution is 0.77 rad/s, so
  controllers should filter it or the window should be widened.
- **Track limits**: `x_hard` software watchdog (quick stop: the drive brakes to zero velocity
  and ignores commands until `reset()`), and mechanical end stops at `x_stop` (rigid impact
  with restitution `e_stop` in Python, joint limit in MuJoCo).

## How close Python and MuJoCo are

- Mass matrix and accelerations: equal to 1e-12 at random states.
- Without Coulomb friction: trajectories equal to ~1e-14 over 4 s.
- With smooth Coulomb friction: ~1e-4 rad over 4 s. MuJoCo holds the applied Coulomb force
  over each physics step while `f_cont` evaluates it at every RK4 stage; the gap shrinks
  linearly with `sim.physics_dt`.
- End stops: within ~2 mm (MuJoCo's limit is a stiff soft constraint).

## Gymnasium

```python
import gymnasium as gym, invpend_sim
env = gym.make("InvPend-v0", backend="mujoco", task="swingup", mode="torque", delay_cycles=1.5)
```

The observation is `[x, sin th, cos th, xd, thd]` from the quantised measurement plus the last
`ceil(delay_cycles)` actions. `render_mode="rgb_array"` needs OpenGL (a desktop, or
`MUJOCO_GL=egl` with EGL drivers on a headless machine).
