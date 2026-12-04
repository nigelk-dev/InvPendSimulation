"""
cartpole_nmpc.py - NMPC (acados) for the MAXPOS 50/5 linear inverted pendulum rig.

All physical parameters live in params.yaml (shared with the MuJoCo simulation in
invpend_sim). Set INVPEND_PARAMS or pass --params to use another file.

Contents
  1. RigParams       - physical parameters, loaded from params.yaml
  2. f_cont()        - equations of motion, written once and used by NumPy *and* CasADi
  3. MaxposScaling   - EtherCAT PDO counts <-> SI state, and SI torque -> 0x6071 per-mille
  4. build_solver()  - acados OCP: swing-up + balance, track and torque constraints
  5. NmpcController  - one call per EtherCAT cycle (CST mode)
  6. --check         - NumPy/SciPy self-test of the model and scaling (no acados needed)
     --sim           - closed-loop swing-up simulation (needs acados + casadi)

--------------------------------------------------------------------------------------
EQUATIONS OF MOTION
--------------------------------------------------------------------------------------
Coordinates: x  = cart position [m], +ve in the motor's +ve torque direction
             th = pendulum angle [rad], th = 0 UPRIGHT, th = pi hanging,
                  +ve so that the COM is at (x + l sin th, l cos th)

Parameters:  M  = effective cart mass = m_cart + J_drive / r^2
                  (J_drive = rotor + pulley inertia, reflected through the belt radius r)
             m, l = pendulum mass, pivot-to-COM distance
             Jp = J_com + m l^2   (pendulum inertia about the pivot)
             F  = tau / r         (motor torque -> belt force)

Lagrangian:  T = 1/2 (M+m) xd^2 + m l cos(th) xd thd + 1/2 Jp thd^2
             V = m g l cos(th)

  (M+m) xdd + m l cos(th) thdd = tau/r - b_c xd - F_c tanh(xd/v_eps) + m l sin(th) thd^2   =: F
  m l cos(th) xdd + Jp thdd    = m g l sin(th) - b_p thd - T_c tanh(thd/w_eps)            =: G

  D    = (M+m) Jp - (m l cos th)^2
  xdd  = ( Jp F      - m l cos(th) G ) / D
  thdd = ( (M+m) G   - m l cos(th) F ) / D

Upright linearisation (free cart, no damping): unstable pole
  lambda^2 = (M+m) m g l / ((M+m) Jp - m^2 l^2)

NMPC state is augmented with the motor torque so the optimiser controls its *rate*:
  z = [x, th, xd, thd, tau],   u = d(tau)/dt
That gives a slew-rate limit and penalty, so the drive gets smooth CST set-points
rather than bang-bang chatter.

Cost (NONLINEAR_LS, wrap-free in th):
  y = [x, sin th, 1 - cos th, xd, thd, tau, u],  yref = 0
  sin^2 + (1-cos)^2 = 2(1 - cos th), so the cost is smooth and periodic: no angle
  wrapping is needed, and swing-up and balance use the same cost.

--------------------------------------------------------------------------------------
MAXPOS OBJECTS USED (Firmware Spec rel8961)
--------------------------------------------------------------------------------------
  RxPDO (PC -> drive): 0x6040 Controlword, 0x6071 Target Torque (INT16, per-mille of 0x6076)
  TxPDO (drive -> PC): 0x6041 Statusword, 0x6064 cart pos [inc], 0x606C cart vel [vel units],
                       0x60E4:02 pendulum pos [inc], 0x60E5:02 pendulum vel [vel units],
                       0x3020:04 Encoder 2 index position [inc], 0x6077 torque actual (optional)
  SDO at start-up:     0x6076 Motor Rated Torque [uNm] (= nominal current x torque constant)
  Mode:                0x6060 = 10 (CST)
  Velocity units:      0x60A9 defaults to rpm. One CST table lists 0x60E5 as inc/s, so check
                       vel_units against a differenced position before trusting it (--check
                       shows how).
"""
from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np

DEFAULT_PARAMS = Path(__file__).resolve().with_name("params.yaml")


def params_path(path=None) -> Path:
    """Explicit path, else $INVPEND_PARAMS, else params.yaml next to this file."""
    return Path(path or os.environ.get("INVPEND_PARAMS") or DEFAULT_PARAMS)


def load_yaml(path=None) -> dict:
    import yaml
    with open(params_path(path)) as f:
        return yaml.safe_load(f)


# ======================================================================================
# 1. Parameters
# ======================================================================================
# Which params.yaml sections RigParams reads; every key in them must be a field (or listed
# in _OTHER_KEYS, i.e. owned by the simulation) and every field must be present.
_RIG_SECTIONS = ("mechanics", "friction", "limits", "drive")
_OTHER_KEYS = {"mode", "current_loop_tau", "v_max", "velocity_loop"}


@dataclass(frozen=True)
class RigParams:
    """Physical parameters. No defaults on purpose: the numbers live in params.yaml only.
    Use RigParams.from_yaml(**overrides) or dataclasses.replace(p, ...) for variants."""
    # mechanics
    m_cart: float      # kg      cart + carriage + moving belt
    J_drive: float     # kg m^2  rotor + pulley about motor shaft
    r_pulley: float    # m       effective pulley radius (x = r * motor angle)
    m_pend: float      # kg
    l_com: float       # m       pivot -> COM
    J_com: float       # kg m^2  about COM
    g: float
    # friction
    b_cart: float      # N s/m      viscous cart friction
    F_coul: float      # N          Coulomb cart friction (smoothed with tanh)
    v_eps: float       # m/s        Coulomb smoothing width
    b_pend: float      # N m s/rad  viscous pivot friction
    T_pend_coul: float  # N m       Coulomb pivot friction (smoothed with tanh)
    w_eps: float       # rad/s      pivot Coulomb smoothing width
    # limits
    x_max: float       # m   soft track limit either side of centre (NMPC)
    x_hard: float      # m   watchdog trip -> quick stop
    x_stop: float      # m   mechanical end stop
    e_stop: float      # -   end-stop restitution
    tau_rated: float   # N m overwritten from 0x6076 at start-up
    tau_max_rated: float   # torque limit as a multiple of rated
    tau_rate_rated: float  # torque slew limit, multiples of tau_max per second

    @classmethod
    def from_dict(cls, cfg: dict, **overrides) -> "RigParams":
        names = {f.name for f in fields(cls)}
        vals = {}
        for sec in _RIG_SECTIONS:
            for k, v in (cfg.get(sec) or {}).items():
                if k in names:
                    vals[k] = float(v)
                elif k not in _OTHER_KEYS:
                    raise KeyError(f"params.yaml: unknown key {sec}.{k}")
        vals.update(overrides)
        missing = names - vals.keys()
        if missing:
            raise KeyError(f"params.yaml: missing {sorted(missing)}")
        return cls(**vals)

    @classmethod
    def from_yaml(cls, path=None, **overrides) -> "RigParams":
        return cls.from_dict(load_yaml(path), **overrides)

    @property
    def M_eff(self) -> float:
        return self.m_cart + self.J_drive / self.r_pulley ** 2

    @property
    def J_piv(self) -> float:
        return self.J_com + self.m_pend * self.l_com ** 2

    @property
    def tau_max(self) -> float:
        return self.tau_max_rated * self.tau_rated

    @property
    def tau_rate_max(self) -> float:
        return self.tau_rate_rated * self.tau_max


# ======================================================================================
# 2. Dynamics - single source of truth for NumPy and CasADi
# ======================================================================================
def gen_forces(th, xd, thd, tau, p: RigParams, sin=np.sin, tanh=np.tanh):
    """Right-hand sides F (cart) and G (pendulum) of the equations of motion above."""
    ml = p.m_pend * p.l_com
    s = sin(th)
    F = tau / p.r_pulley - p.b_cart * xd - p.F_coul * tanh(xd / p.v_eps) + ml * s * thd ** 2
    G = ml * p.g * s - p.b_pend * thd - p.T_pend_coul * tanh(thd / p.w_eps)
    return F, G


def f_cont(z, u, p: RigParams, sin=np.sin, cos=np.cos, tanh=np.tanh):
    """Continuous-time dynamics of the augmented state z = [x, th, xd, thd, tau], u = dtau/dt.
    Returns a list so the caller can wrap it with np.array or casadi.vertcat."""
    x, th, xd, thd, tau = z[0], z[1], z[2], z[3], z[4]
    Mt = p.M_eff + p.m_pend
    ml = p.m_pend * p.l_com
    c = cos(th)
    F, G = gen_forces(th, xd, thd, tau, p, sin, tanh)
    D = Mt * p.J_piv - (ml * c) ** 2
    xdd = (p.J_piv * F - ml * c * G) / D
    thdd = (Mt * G - ml * c * F) / D
    return [xd, thd, xdd, thdd, u]


def f4(s4, tau, p: RigParams) -> np.ndarray:
    """Plant dynamics with torque as a direct input (state [x, th, xd, thd])."""
    d = f_cont(np.r_[s4, tau], 0.0, p)
    return np.array(d[:4], dtype=float)


def rk4(f, s, dt, *args):
    k1 = f(s, *args)
    k2 = f(s + 0.5 * dt * k1, *args)
    k3 = f(s + 0.5 * dt * k2, *args)
    k4 = f(s + dt * k3, *args)
    return s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def energy(s4, p: RigParams) -> float:
    x, th, xd, thd = s4
    Mt = p.M_eff + p.m_pend
    ml = p.m_pend * p.l_com
    return 0.5 * Mt * xd ** 2 + ml * math.cos(th) * xd * thd + 0.5 * p.J_piv * thd ** 2 \
        + ml * p.g * math.cos(th)


def linearise_upright(p: RigParams, eps: float = 1e-6):
    """Finite-difference A, B about the upright equilibrium (input = tau)."""
    s0 = np.zeros(4)
    A = np.zeros((4, 4))
    for i in range(4):
        d = np.zeros(4); d[i] = eps
        A[:, i] = (f4(s0 + d, 0.0, p) - f4(s0 - d, 0.0, p)) / (2 * eps)
    B = ((f4(s0, eps, p) - f4(s0, -eps, p)) / (2 * eps)).reshape(4, 1)
    return A, B


def lqr_gain(p: RigParams, Q=None, R=None):
    """Continuous LQR for balance - baseline and catch-zone fallback. u = -K s."""
    from scipy.linalg import solve_continuous_are
    A, B = linearise_upright(p)
    Q = np.diag([50.0, 100.0, 1.0, 1.0]) if Q is None else Q
    R = np.array([[1.0 / p.tau_max ** 2]]) if R is None else R
    P = solve_continuous_are(A, B, Q, R)
    return np.linalg.solve(R, B.T @ P)


# ======================================================================================
# 3. MAXPOS scaling
# ======================================================================================
@dataclass
class MaxposScaling:
    r_pulley: float
    tau_rated_Nm: float                 # 0x6076 [uNm] * 1e-6
    enc1_cpt: int = 5000                # AEDL 5810 counts per turn (check 0x3010:01)
    enc2_ppr: int = 2048                # AMT132Q-V programmed PPR - must equal 0x3020:01 (FILL)
    quad: int = 4                       # MAXPOS counts quadrature edges
    cart_sign: int = +1                 # flip if +torque moves the cart towards -x
    pend_sign: int = +1                 # flip so +th matches the model convention
    cart_inc_centre: int = 0            # cart count at track centre (after homing)
    pend_inc_hanging: int = 0           # pendulum count when hanging at rest
    index_to_hanging: int = 0           # (hanging count - index count), calibrated once
    vel_units: str = "rpm"              # "rpm" (0x60A9 default) or "inc_s"
    tau_max_Nm: float = math.inf

    @classmethod
    def from_yaml(cls, p: RigParams, path=None, cfg: dict | None = None, **overrides):
        """Encoder settings from params.yaml; calibration offsets/signs stay at their defaults
        unless overridden."""
        e = (cfg if cfg is not None else load_yaml(path))["encoders"]
        kw = dict(r_pulley=p.r_pulley, tau_rated_Nm=p.tau_rated, tau_max_Nm=p.tau_max,
                  enc1_cpt=int(e["cart_cpt"]), enc2_ppr=int(e["pend_ppr"]), quad=int(e["quad"]),
                  vel_units=str(e["vel_units"]))
        kw.update(overrides)
        return cls(**kw)

    @property
    def cart_inc_per_rev(self) -> int:
        return self.quad * self.enc1_cpt

    @property
    def pend_inc_per_rev(self) -> int:
        return self.quad * self.enc2_ppr

    # --- positions --------------------------------------------------------------------
    def cart_pos(self, inc: int) -> float:
        return self.cart_sign * (inc - self.cart_inc_centre) / self.cart_inc_per_rev \
            * 2 * math.pi * self.r_pulley

    def pend_angle(self, inc: int) -> float:
        """Continuous (multi-turn) angle, th = 0 upright. Deliberately NOT wrapped: the
        cost is periodic and a continuous angle keeps the warm start consistent."""
        return math.pi + self.pend_sign * 2 * math.pi \
            * (inc - self.pend_inc_hanging) / self.pend_inc_per_rev

    # --- velocities -------------------------------------------------------------------
    def _rev_per_s(self, v: float, inc_per_rev: int) -> float:
        if self.vel_units == "rpm":
            return v / 60.0
        if self.vel_units == "inc_s":
            return v / inc_per_rev
        raise ValueError(self.vel_units)

    def cart_vel(self, v: float) -> float:
        return self.cart_sign * self._rev_per_s(v, self.cart_inc_per_rev) \
            * 2 * math.pi * self.r_pulley

    def pend_vel(self, v: float) -> float:
        return self.pend_sign * self._rev_per_s(v, self.pend_inc_per_rev) * 2 * math.pi

    # --- index re-referencing (0x3020:04) ---------------------------------------------
    def on_pend_index(self, index_inc: int) -> None:
        """Call whenever 0x3020:04 changes: re-anchors the hanging reference to the
        hardware-latched index so missed counts can't accumulate."""
        self.pend_inc_hanging = index_inc + self.index_to_hanging

    # --- full state -------------------------------------------------------------------
    def state(self, pos1, vel1, pos2, vel2) -> np.ndarray:
        return np.array([self.cart_pos(pos1), self.pend_angle(pos2),
                         self.cart_vel(vel1), self.pend_vel(vel2)])

    # --- torque command -----------------------------------------------------------------
    def target_torque(self, tau_Nm: float) -> int:
        """SI motor torque -> 0x6071 Target Torque (INT16, per-mille of Motor Rated Torque)."""
        tau = max(-self.tau_max_Nm, min(self.tau_max_Nm, tau_Nm))
        pm = int(round(1000.0 * self.cart_sign * tau / self.tau_rated_Nm))
        return max(-32768, min(32767, pm))

    def torque_from_target(self, pm: int) -> float:
        """Inverse of target_torque (what the drive actually applies, before its limits)."""
        return self.cart_sign * pm * self.tau_rated_Nm / 1000.0

    # --- velocity command (CSV mode, 0x60FF Target Velocity, INT32 in vel_units) -------
    def target_velocity(self, v_cart: float) -> int:
        """Cart velocity [m/s] -> 0x60FF in the motor's velocity units."""
        rev_s = self.cart_sign * v_cart / (2 * math.pi * self.r_pulley)
        if self.vel_units == "rpm":
            return int(round(60.0 * rev_s))
        if self.vel_units == "inc_s":
            return int(round(rev_s * self.cart_inc_per_rev))
        raise ValueError(self.vel_units)

    def velocity_from_target(self, v: int) -> float:
        return self.cart_vel(v)

    # --- inverses used by the simulator to synthesise PDO values ------------------------
    def cart_inc(self, x: float) -> float:
        """Cart position [m] -> fractional count (the encoder floors this)."""
        return self.cart_inc_centre + self.cart_sign * x / (2 * math.pi * self.r_pulley) \
            * self.cart_inc_per_rev

    def pend_inc(self, th: float) -> float:
        return self.pend_inc_hanging + self.pend_sign * (th - math.pi) / (2 * math.pi) \
            * self.pend_inc_per_rev

    def vel_report(self, inc_per_s: float, inc_per_rev: int) -> float:
        """Count rate -> value reported in 0x606C / 0x60E5 (not yet rounded)."""
        if self.vel_units == "rpm":
            return 60.0 * inc_per_s / inc_per_rev
        if self.vel_units == "inc_s":
            return inc_per_s
        raise ValueError(self.vel_units)


# ======================================================================================
# 4. acados OCP
# ======================================================================================
# Non-uniform grid: fine near t = 0 (matches the 5 ms control period), coarse further out
# so the horizon covers about one swing (hanging period ~0.9 s for the default pendulum).
DEFAULT_STEPS = np.r_[np.full(8, 0.005), np.full(36, 0.035)]   # 1.30 s, N = 44


def build_solver(p: RigParams, steps=DEFAULT_STEPS, name="cartpole", build=True):
    import casadi as ca
    from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver

    z = ca.SX.sym("z", 5)
    u = ca.SX.sym("u", 1)
    zdot = ca.SX.sym("zdot", 5)
    f = ca.vertcat(*f_cont(z, u[0], p, ca.sin, ca.cos, ca.tanh))

    model = AcadosModel()
    model.name = name
    model.x, model.u, model.xdot = z, u, zdot
    model.f_expl_expr = f
    model.f_impl_expr = zdot - f

    th = z[1]
    model.cost_y_expr = ca.vertcat(z[0], ca.sin(th), 1 - ca.cos(th), z[2], z[3], z[4], u)
    model.cost_y_expr_e = ca.vertcat(z[0], ca.sin(th), 1 - ca.cos(th), z[2], z[3])

    ocp = AcadosOcp()
    ocp.model = model

    # Weights = relative importance / scale^2 (scales make the starting tune unit-free)
    scale = np.array([p.x_max, 1.0, 1.0, 1.0, 10.0, p.tau_max, p.tau_rate_max])
    w = np.array([2.0, 20.0, 20.0, 0.5, 0.1, 0.5, 0.05])
    ocp.cost.cost_type = "NONLINEAR_LS"
    ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.cost.W = np.diag(w / scale ** 2)
    ocp.cost.W_e = 5.0 * np.diag(w[:5] / scale[:5] ** 2)
    ocp.cost.yref = np.zeros(7)
    ocp.cost.yref_e = np.zeros(5)

    # Initial state (overwritten every tick)
    ocp.constraints.x0 = np.array([0.0, math.pi, 0.0, 0.0, 0.0])

    # Stage bounds: cart position (soft), torque (hard); torque rate on u (hard)
    ocp.constraints.idxbx = np.array([0, 4])
    ocp.constraints.lbx = np.array([-p.x_max, -p.tau_max])
    ocp.constraints.ubx = np.array([p.x_max, p.tau_max])
    ocp.constraints.idxsbx = np.array([0])          # index into idxbx -> x is soft
    ocp.cost.zl = ocp.cost.zu = np.array([1e3])     # L1 slack weight (exact penalty)
    ocp.cost.Zl = ocp.cost.Zu = np.array([1e4])     # L2 slack weight

    ocp.constraints.idxbu = np.array([0])
    ocp.constraints.lbu = np.array([-p.tau_rate_max])
    ocp.constraints.ubu = np.array([p.tau_rate_max])

    # Terminal: keep the cart inside the soft limit too
    ocp.constraints.idxbx_e = np.array([0])
    ocp.constraints.lbx_e = np.array([-p.x_max])
    ocp.constraints.ubx_e = np.array([p.x_max])
    ocp.constraints.idxsbx_e = np.array([0])
    ocp.cost.zl_e = ocp.cost.zu_e = np.array([1e3])
    ocp.cost.Zl_e = ocp.cost.Zu_e = np.array([1e4])

    so = ocp.solver_options
    so.N_horizon = len(steps)
    so.tf = float(np.sum(steps))
    so.time_steps = np.asarray(steps, dtype=float)
    so.integrator_type = "ERK"
    so.sim_method_num_stages = 4
    so.sim_method_num_steps = np.where(np.asarray(steps) > 0.01, 3, 1).astype(int)
    so.nlp_solver_type = "SQP_RTI"          # one SQP iteration per tick, warm-started
    so.hessian_approx = "GAUSS_NEWTON"
    so.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    so.qp_solver_cond_N = 10
    so.levenberg_marquardt = 1e-4
    # acados scales stage costs by the step length by default, so the
    # non-uniform grid doesn't over-weight the fine early steps.

    return AcadosOcpSolver(ocp, json_file=f"{name}_ocp.json", build=build, generate=build)


# ======================================================================================
# 5. Controller - call step() once per EtherCAT cycle
# ======================================================================================
class NmpcController:
    def __init__(self, p: RigParams, steps=DEFAULT_STEPS, solver=None):
        self.p = p
        self.steps = np.asarray(steps)
        self.solver = solver if solver is not None else build_solver(p, steps)
        self.N = len(steps)
        self.tau = 0.0
        self._init = False

    def step(self, s4: np.ndarray):
        """s4 = [x, th, xd, thd] in SI. Returns (tau_next [N m], status, solve_ms)."""
        z0 = np.r_[s4, self.tau]
        if not self._init:
            for k in range(self.N + 1):
                self.solver.set(k, "x", z0)
            self._init = True
        self.solver.set(0, "lbx", z0)
        self.solver.set(0, "ubx", z0)
        t0 = time.perf_counter()
        status = self.solver.solve()
        ms = 1e3 * (time.perf_counter() - t0)
        if status != 0:
            # 0 = success. Anything else: hold zero torque this tick; the watchdog decides
            # whether to stop.
            self.tau = 0.0
            return 0.0, status, ms
        # Torque at the end of the first interval = the set-point for the next cycle
        self.tau = float(np.clip(self.solver.get(1, "x")[4], -self.p.tau_max, self.p.tau_max))
        return self.tau, status, ms


def control_loop(io, ctrl: NmpcController, sc: MaxposScaling, p: RigParams, period=0.005):
    """Sketch of the real-time loop. `io` wraps your EtherCAT master (pysoem / SOEM / IgH):
         io.read()  -> dict with keys pos1, vel1, pos2, vel2, idx2, statusword
         io.write_torque(int16)     ;   io.quick_stop()
       The drive should already be in Operation Enabled with 0x6060 = 10 (CST).
       In production, run this in a PREEMPT_RT thread synchronised to the EtherCAT cycle,
       not with time.sleep."""
    last_idx = None
    while True:
        d = io.read()
        if d["idx2"] != last_idx:
            sc.on_pend_index(d["idx2"]); last_idx = d["idx2"]
        s4 = sc.state(d["pos1"], d["vel1"], d["pos2"], d["vel2"])
        if abs(s4[0]) > p.x_hard:
            io.write_torque(0); io.quick_stop()
            raise RuntimeError(f"cart outside hard limit: x = {s4[0]:.3f} m")
        tau, status, ms = ctrl.step(s4)
        if ms > 0.8 * period * 1e3:
            print(f"warning: solve {ms:.2f} ms is close to the {period*1e3:.0f} ms period")
        io.write_torque(sc.target_torque(tau))
        time.sleep(period)


# ======================================================================================
# 6. Self-tests and simulation
# ======================================================================================
def run_checks(params=None):
    p = RigParams.from_yaml(params)
    ok = True

    def report(name, passed, detail):
        nonlocal ok
        ok &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    # (a) Energy conservation with friction and damping off, zero torque
    q = replace(p, b_cart=0.0, F_coul=0.0, b_pend=0.0, T_pend_coul=0.0)
    s = np.array([0.0, 2.5, 0.3, -1.0])
    E0 = energy(s, q)
    dt, T = 1e-4, 5.0
    Emax = 0.0
    for _ in range(int(T / dt)):
        s = rk4(f4, s, dt, 0.0, q)
        Emax = max(Emax, abs(energy(s, q) - E0))
    report("energy conserved (validates the Lagrangian derivation)",
           Emax / abs(E0) < 1e-8, f"max |dE|/E0 = {Emax/abs(E0):.2e} over {T:.0f} s")

    # (b) Unstable pole vs analytic expression
    A, B = linearise_upright(q)
    lam_num = max(np.linalg.eigvals(A).real)
    Mt = q.M_eff + q.m_pend
    lam_an = math.sqrt(Mt * q.m_pend * q.g * q.l_com / (Mt * q.J_piv - (q.m_pend * q.l_com) ** 2))
    report("unstable pole matches analytic", abs(lam_num - lam_an) < 1e-5,
           f"{lam_num:.5f} vs {lam_an:.5f} rad/s (time constant {1e3/lam_an:.0f} ms)")

    # (c) LQR balance from 0.2 rad on the nonlinear model with friction, 5 ms ZOH
    K = lqr_gain(p)
    s = np.array([0.05, 0.2, 0.0, 0.0])
    dt_c, peak_tau, peak_x = 0.005, 0.0, 0.0
    for _ in range(int(4.0 / dt_c)):
        tau = float(np.clip(-(K @ s)[0], -p.tau_max, p.tau_max))
        peak_tau, peak_x = max(peak_tau, abs(tau)), max(peak_x, abs(s[0]))
        for _ in range(10):
            s = rk4(f4, s, dt_c / 10, tau, p)
    settled = abs(s[1]) < 0.01 and abs(s[0]) < 0.02
    report("LQR balances nonlinear model (5 ms, saturated)", settled and peak_x < p.x_max,
           f"final th = {s[1]:+.4f} rad, x = {s[0]:+.4f} m; peak |x| = {peak_x:.3f} m, "
           f"peak |tau| = {peak_tau:.3f} N m (limit {p.tau_max:.3f})")
    print(f"       K = {np.array2string(K.ravel(), precision=3)}  (state [x, th, xd, thd])")

    # (d) Scaling round trips
    sc = MaxposScaling.from_yaml(p, params, vel_units="rpm")
    rev_x = 2 * math.pi * p.r_pulley
    c1 = abs(sc.cart_pos(sc.cart_inc_per_rev) - rev_x) < 1e-12
    c2 = abs(sc.pend_angle(sc.pend_inc_per_rev // 2) - 2 * math.pi) < 1e-12   # half turn from hanging
    c3 = abs(sc.pend_angle(0) - math.pi) < 1e-12
    c4 = abs(sc.cart_vel(60.0) - rev_x) < 1e-12                                # 60 rpm = 1 rev/s
    sc_i = MaxposScaling.from_yaml(p, params, vel_units="inc_s")
    c5 = abs(sc_i.pend_vel(sc_i.pend_inc_per_rev) - 2 * math.pi) < 1e-12
    c6 = sc.target_torque(p.tau_rated) == 1000 and sc.target_torque(10.0) == round(1000 * p.tau_max_rated)
    report("encoder / torque scaling", all([c1, c2, c3, c4, c5, c6]),
           f"cart {sc.cart_inc_per_rev} inc/rev = {rev_x*1e3:.2f} mm "
           f"({rev_x/sc.cart_inc_per_rev*1e6:.2f} um/inc); pendulum {sc.pend_inc_per_rev} inc/rev "
           f"({360/sc.pend_inc_per_rev:.4f} deg/inc); rated torque -> 1000 per-mille")

    print("\nVelocity-unit check on the rig: log pos2 and vel2 while swinging by hand, and compare\n"
          "np.gradient(pend_angle)/dt with pend_vel(vel2) under 'rpm' and 'inc_s'. Keep the one that matches.")
    return ok


def run_sim(T=6.0, period=0.005, params=None):
    p = RigParams.from_yaml(params)
    ctrl = NmpcController(p)
    s = np.array([0.0, math.pi - 0.05, 0.0, 0.0])
    log, times = [], []
    for k in range(int(T / period)):
        tau, status, ms = ctrl.step(s)
        times.append(ms)
        for _ in range(10):
            s = rk4(f4, s, period / 10, tau, p)
        log.append((k * period, *s, tau, status))
    log = np.array(log)
    th_wrapped = (log[:, 2] + math.pi) % (2 * math.pi) - math.pi
    up = np.where(np.abs(th_wrapped) < 0.05)[0]
    print(f"solve time: median {np.median(times):.3f} ms, max {np.max(times):.3f} ms")
    print(f"peak |x| = {np.max(np.abs(log[:,1])):.3f} m (soft limit {p.x_max})")
    print("upright (|th| < 0.05 rad) first reached at "
          + (f"{log[up[0],0]:.2f} s" if len(up) else "never - retune weights / horizon"))
    np.savetxt("sim_log.csv", log, delimiter=",",
               header="t,x,th,xd,thd,tau,status", comments="")
    print("wrote sim_log.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="model and scaling self-test (NumPy/SciPy only)")
    ap.add_argument("--sim", action="store_true", help="closed-loop swing-up sim (needs acados)")
    ap.add_argument("--params", default=None, help="parameter file (default: params.yaml)")
    a = ap.parse_args()
    if a.sim:
        run_sim(params=a.params)
    else:
        raise SystemExit(0 if run_checks(a.params) else 1)
