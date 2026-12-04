"""Balance with LQR through the Plant interface - the controller never knows which backend.

    python examples/lqr_balance.py --plant python
    python examples/lqr_balance.py --plant mujoco --mode velocity --delay 2

Torque mode uses the torque LQR from cartpole_nmpc. Velocity mode designs the LQR with cart
acceleration as the input and integrates it into a velocity set-point, which is how a
balance controller is usually wrapped around a drive's velocity loop.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
from scipy.linalg import solve_continuous_are

from cartpole_nmpc import RigParams, lqr_gain
from invpend_sim import TORQUE, make_plant


def accel_lqr(p: RigParams, Q=None, R=None):
    """LQR with cart acceleration a as the input: thdd = (m g l sin th - m l cos th a) / Jp."""
    ml, J = p.m_pend * p.l_com, p.J_piv
    A = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, ml * p.g / J, 0, -p.b_pend / J]])
    B = np.array([[0], [0], [1], [-ml / J]])
    Q = np.diag([50.0, 100.0, 1.0, 1.0]) if Q is None else Q
    R = np.array([[0.02]]) if R is None else R
    P = solve_continuous_are(A, B, Q, R)
    return np.linalg.solve(R, B.T @ P)


class LqrBalance:
    def __init__(self, rig: RigParams, mode: str, period: float, vel_filter_tau: float = 0.01):
        self.mode, self.T, self.rig = mode, period, rig
        self.K = lqr_gain(rig) if mode == TORQUE else accel_lqr(rig)
        self.a_f = 1.0 - math.exp(-period / vel_filter_tau) if vel_filter_tau > 0 else 1.0
        self.v_ref = 0.0
        self.s_f = None

    def __call__(self, s: np.ndarray) -> float:
        s = s.copy()
        s[1] = math.remainder(s[1], 2 * math.pi)          # balance about the nearest upright
        if self.s_f is None:
            self.s_f = s.copy()
        self.s_f[:2] = s[:2]
        self.s_f[2:] += self.a_f * (s[2:] - self.s_f[2:])  # quantised velocities: low-pass them
        u = -float((self.K @ self.s_f)[0])
        if self.mode == TORQUE:
            return u
        self.v_ref = float(np.clip(self.v_ref + u * self.T, -1.5, 1.5))
        return self.v_ref


def run(plant, T=5.0, s0=(0.02, 0.15, 0.0, 0.0), **kw):
    ctrl = LqrBalance(plant.rig, plant.mode, plant.period, **kw)
    m = plant.reset(list(s0))
    log = []
    for _ in range(int(round(T / plant.period))):
        u = ctrl(m.state)
        log.append((m.t, *m.state, u, m.tau, m.fault))
        m = plant.step(u)
        if m.fault:
            break
    return np.array(log), m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", default="mujoco", choices=["python", "mujoco"])
    ap.add_argument("--mode", default=None, choices=["torque", "velocity"])
    ap.add_argument("--delay", type=float, default=None, help="delay in control cycles")
    a = ap.parse_args()
    plant = make_plant(a.plant, mode=a.mode, delay_cycles=a.delay)
    log, m = run(plant)
    print(f"{a.plant} / {plant.mode} mode / delay {plant.delay_cycles} cycles: "
          f"final x = {m.x:+.4f} m, th = {math.remainder(m.th, 2*math.pi):+.4f} rad, "
          f"peak |u| = {np.max(np.abs(log[:, 5])):.3f}, fault = {m.fault}")
