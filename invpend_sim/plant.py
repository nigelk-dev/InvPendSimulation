"""Thin plant interface shared by the Python model, MuJoCo and the real MAXPOS drive.

A controller sees only this:

    m = plant.reset()                 # Measurement at t = 0
    while True:
        u = controller(m.state)       # SI: [x, th, xd, thd]
        m = plant.step(u)             # send u, wait one control period, read the encoders

plant.mode is "torque" (u = motor torque [N m]) or "velocity" (u = cart velocity [m/s]);
plant.period is the control period [s]. Measurements come from the same PDO values and the
same MaxposScaling conversion on every backend, so a controller cannot tell them apart.

Timing (all backends): a Measurement returned at t_k was sampled at t_k. The command sent in
the step() that follows acts on the motor from t_k + delay_cycles * period (rounded to a
physics step in simulation). On the rig the delay is whatever EtherCAT and the drive give
you - measure it and put it in params.yaml.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass

import numpy as np

from cartpole_nmpc import RigParams
from .config import TORQUE, VELOCITY, SimConfig, load_config
from .drive import DriveModel


@dataclass(frozen=True)
class Measurement:
    t: float          # s since reset
    x: float          # m       cart position (from the cart encoder)
    th: float         # rad     pendulum angle, 0 upright, continuous (not wrapped)
    xd: float         # m/s     reported cart velocity (0x606C)
    thd: float        # rad/s   reported pendulum velocity (0x60E5)
    tau: float        # N m     torque actual (0x6077), nan if not mapped
    fault: bool       # watchdog tripped (|x| > x_hard): drive is in quick stop
    pos1: int         # raw PDO values
    vel1: int
    pos2: int
    vel2: int

    @property
    def state(self) -> np.ndarray:
        return np.array([self.x, self.th, self.xd, self.thd])


class Plant(ABC):
    mode: str
    period: float
    rig: RigParams

    @abstractmethod
    def reset(self, state=None) -> Measurement:
        """Start (or restart) and return the first measurement. `state` = [x, th, xd, thd]
        sets the initial condition in simulation; the real rig refuses it."""

    @abstractmethod
    def step(self, command: float) -> Measurement:
        """Send one command, advance one control period, return the new measurement."""

    def close(self) -> None:
        pass

    @property
    def command_limit(self) -> float:
        return self.rig.tau_max if self.mode == TORQUE else self.v_max

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class SimPlant(Plant):
    """Everything both simulators share: command PDO quantisation, the delay line, the drive
    model, encoder quantisation, velocity reporting and the watchdog. Subclasses supply the
    mechanics through _set_state / _get_state / _substep."""

    def __init__(self, cfg: SimConfig | None = None, *, params=None, mode: str | None = None,
                 delay_cycles: float | None = None):
        self.cfg = cfg if cfg is not None else load_config(params)
        self.rig = self.cfg.rig
        self.mode = mode or self.cfg.drive.mode
        if self.mode not in (TORQUE, VELOCITY):
            raise ValueError(self.mode)
        self.period = self.cfg.period
        self.h = self.cfg.physics_dt
        self.n_sub = self.cfg.substeps
        self.delay_cycles = self.cfg.delay_cycles if delay_cycles is None else float(delay_cycles)
        self.delay_sub = int(round(self.delay_cycles * self.n_sub))
        self.v_max = self.cfg.drive.v_max
        self.sc = self.cfg.scaling()
        self.drive = DriveModel(self.cfg, self.sc)
        self.enc_offset = (0.5, 0.5)     # count phase of (cart, pendulum); floor(c + 0.5) = round
        self._started = False

    # --- mechanics, provided by subclasses ----------------------------------------------
    @abstractmethod
    def _set_state(self, s4: np.ndarray) -> None: ...

    @abstractmethod
    def _get_state(self) -> np.ndarray: ...

    @abstractmethod
    def _substep(self, tau: float) -> None:
        """Advance the mechanics by physics_dt with the motor torque held at tau."""

    # --- diagnostics (simulation only; not part of the Plant interface) -------------------
    def true_state(self) -> np.ndarray:
        return self._get_state().copy()

    @property
    def t(self) -> float:
        return self._k * self.period

    # --- Plant ----------------------------------------------------------------------------
    def reset(self, state=None) -> Measurement:
        s = np.array([0.0, math.pi, 0.0, 0.0] if state is None else state, dtype=float)
        self._set_state(s)
        self.drive.reset(s[0], s[2])
        self._queue: deque = deque()
        self._active = 0.0
        self._k_sub = 0
        self._k = 0
        self._fault = False
        w = self.cfg.velocity_window
        # encoder history consistent with the initial velocity
        self._hist = deque(maxlen=w + 1)
        for j in range(w, -1, -1):
            self._hist.append(self._counts(s - np.array([s[2], s[3], 0, 0]) * j * self.period))
        self._started = True
        return self._measure(s)

    def step(self, command: float) -> Measurement:
        if not self._started:
            raise RuntimeError("call reset() first")
        cmd = self._quantise_command(float(command))
        self._queue.append((self._k_sub + self.delay_sub, cmd))
        for _ in range(self.n_sub):
            while self._queue and self._queue[0][0] <= self._k_sub:
                self._active = self._queue.popleft()[1]
            s = self._get_state()
            mode, u = (VELOCITY, 0.0) if self._fault else (self.mode, self._active)
            tau = self.drive.update(mode, u, s[0], s[2])
            self._substep(tau)
            self._k_sub += 1
        self._k += 1
        s = self._get_state()
        self._hist.append(self._counts(s))
        return self._measure(s)

    # --- PDO synthesis ----------------------------------------------------------------
    def _quantise_command(self, cmd: float) -> float:
        if not math.isfinite(cmd):
            raise ValueError(f"non-finite command {cmd}")
        if self.mode == TORQUE:
            if self.cfg.ideal_sensors:
                return min(self.rig.tau_max, max(-self.rig.tau_max, cmd))
            return self.sc.torque_from_target(self.sc.target_torque(cmd))
        cmd = min(self.v_max, max(-self.v_max, cmd))
        if self.cfg.ideal_sensors:
            return cmd
        return self.sc.velocity_from_target(self.sc.target_velocity(cmd))

    def _counts(self, s: np.ndarray):
        c1, c2 = self.sc.cart_inc(s[0]), self.sc.pend_inc(s[1])
        if self.cfg.ideal_sensors:
            return c1, c2
        return math.floor(c1 + self.enc_offset[0]), math.floor(c2 + self.enc_offset[1])

    def _measure(self, s: np.ndarray) -> Measurement:
        (c1, c2), (o1, o2) = self._hist[-1], self._hist[0]
        T = (len(self._hist) - 1) * self.period
        sc = self.sc
        tau = self.drive.tau
        if self.cfg.ideal_sensors:
            x, th, xd, thd = s
            v1 = sc.vel_report(sc.cart_sign * s[2] / (2 * math.pi * sc.r_pulley)
                               * sc.cart_inc_per_rev, sc.cart_inc_per_rev)
            v2 = sc.vel_report(sc.pend_sign * s[3] / (2 * math.pi) * sc.pend_inc_per_rev,
                               sc.pend_inc_per_rev)
        else:
            v1 = round(sc.vel_report((c1 - o1) / T, sc.cart_inc_per_rev))
            v2 = round(sc.vel_report((c2 - o2) / T, sc.pend_inc_per_rev))
            x, th, xd, thd = sc.state(c1, v1, c2, v2)
            tau = sc.torque_from_target(sc.target_torque(tau))     # 0x6077 is per-mille too
        if abs(x) > self.rig.x_hard:
            self._fault = True
        return Measurement(t=self.t, x=float(x), th=float(th), xd=float(xd), thd=float(thd),
                           tau=float(tau), fault=self._fault, pos1=int(round(c1)),
                           vel1=int(round(v1)), pos2=int(round(c2)), vel2=int(round(v2)))
