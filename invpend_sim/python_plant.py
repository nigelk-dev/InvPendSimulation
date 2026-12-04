"""Plant backed by the equations of motion in cartpole_nmpc.py (the NMPC's own model).

Integration: classical RK4 at sim.physics_dt on cartpole_nmpc.f4, torque held per step.
End stops: an inelastic (restitution e_stop) impact when the cart reaches +-x_stop, then the
cart stays locked while the net force pushes it into the stop; during the lock only the
pendulum moves, with the cart as a fixed pivot.
"""
from __future__ import annotations

import math

import numpy as np

from cartpole_nmpc import f4, gen_forces, rk4
from .plant import SimPlant


class PythonPlant(SimPlant):
    def _set_state(self, s4):
        p = self.rig
        self.s = np.array(s4, dtype=float)
        if abs(self.s[0]) > p.x_stop:
            raise ValueError(f"initial x = {self.s[0]} is beyond the end stop {p.x_stop}")

    def _get_state(self):
        return self.s

    def _pend_locked(self, s2, tau):
        th, thd = s2
        _, G = gen_forces(th, 0.0, thd, tau, self.rig)
        return np.array([thd, G / self.rig.J_piv])

    def _substep(self, tau):
        p, h, s = self.rig, self.h, self.s
        side = math.copysign(1.0, s[0])
        at_stop = abs(s[0]) >= p.x_stop - 1e-12 and abs(s[2]) < 1e-9
        if at_stop and side * f4(s, tau, p)[2] > 0.0:
            s2 = rk4(self._pend_locked, s[[1, 3]], h, tau)
            self.s = np.array([side * p.x_stop, s2[0], 0.0, s2[1]])
            return
        s = rk4(f4, s, h, tau, p)
        if abs(s[0]) > p.x_stop and s[0] * s[2] > 0.0:
            # impulse along x that changes xd by dxd also changes thd by -(m l cos th / Jp) dxd
            dxd = -(1.0 + p.e_stop) * s[2]
            s[3] += -(p.m_pend * p.l_com * math.cos(s[1]) / p.J_piv) * dxd
            s[2] += dxd
            s[0] = math.copysign(p.x_stop, s[0])
        self.s = s
