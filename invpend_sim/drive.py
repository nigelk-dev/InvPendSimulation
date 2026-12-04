"""MAXPOS drive model: command in, motor torque out, advanced once per physics step.

torque mode   (CST)  tau_ref = clip(command, +-tau_max)
velocity mode (CSV)  tau_ref = PI velocity loop on the drive's own differenced cart encoder,
                     run every velocity_loop.period, with conditional-integration anti-windup
both                 the closed current loop is a first-order lag, current_loop_tau

A quick stop is velocity mode with a zero target; the plants use it when the watchdog trips.
"""
from __future__ import annotations

import math

from cartpole_nmpc import MaxposScaling
from .config import TORQUE, VELOCITY, SimConfig, _ratio


class DriveModel:
    def __init__(self, cfg: SimConfig, sc: MaxposScaling):
        self.p = cfg.rig
        self.sc = sc
        self.ideal = cfg.ideal_sensors
        h = cfg.physics_dt
        vl = cfg.drive.velocity_loop
        self.Tv = vl.period
        self.n_vel = _ratio(vl.period, h, "drive.velocity_loop.period", "sim.physics_dt")
        self.kp, self.ki = vl.kp, vl.ki
        self.a_filt = 1.0 - math.exp(-vl.period / vl.filter_tau) if vl.filter_tau > 0 else 1.0
        tc = cfg.drive.current_loop_tau
        self.a_cur = 1.0 - math.exp(-h / tc) if tc > 0 else 1.0
        self.m_per_inc = 2 * math.pi * self.p.r_pulley / sc.cart_inc_per_rev
        self.reset(0.0, 0.0)

    def _count(self, x: float) -> float:
        c = self.sc.cart_inc(x) * self.sc.cart_sign
        return c if self.ideal else math.floor(c)

    def reset(self, x0: float, xd0: float) -> None:
        self.tau = 0.0          # actual motor torque (current-loop output)
        self.tau_vel = 0.0      # velocity-loop torque reference (held between loop ticks)
        self.integ = 0.0
        self.v_filt = xd0
        self.last_count = self._count(x0 - xd0 * self.Tv)
        self.k = 0
        self.mode = None

    def update(self, mode: str, cmd: float, x: float, xd: float) -> float:
        """One physics step. cmd is a motor torque [N m] in torque mode or a cart velocity
        [m/s] in velocity mode; x, xd are the true cart position / velocity. Returns the
        torque to apply over this step."""
        tau_max = self.p.tau_max
        if mode != self.mode:
            self.integ = 0.0
            self.mode = mode
        if mode == TORQUE:
            tau_ref = min(tau_max, max(-tau_max, cmd))
        elif mode == VELOCITY:
            if self.k % self.n_vel == 0:
                c = self._count(x)
                v_raw = xd if self.ideal else (c - self.last_count) * self.m_per_inc / self.Tv
                self.last_count = c
                self.v_filt += self.a_filt * (v_raw - self.v_filt)
                e = cmd - self.v_filt
                r = self.p.r_pulley
                trial = r * (self.kp * e + self.ki * (self.integ + e * self.Tv))
                if abs(trial) < tau_max:
                    self.integ += e * self.Tv
                self.tau_vel = min(tau_max, max(-tau_max, r * (self.kp * e + self.ki * self.integ)))
            tau_ref = self.tau_vel
        else:
            raise ValueError(mode)
        if mode != VELOCITY:
            # keep the encoder history current so a later switch to velocity mode is bumpless
            if self.k % self.n_vel == 0:
                self.last_count = self._count(x)
                self.v_filt = xd
        self.k += 1
        self.tau += self.a_cur * (tau_ref - self.tau)
        return self.tau
