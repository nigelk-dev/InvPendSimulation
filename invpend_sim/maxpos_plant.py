"""Plant backed by the real MAXPOS 50/5 drive over EtherCAT.

You supply `io`, a thin wrapper around your EtherCAT master (pysoem / SOEM / IgH) with:

    io.set_mode(mode: int)        0x6060 Modes of Operation: 10 = CST, 9 = CSV
    io.enable()                   CiA 402 state machine -> Operation Enabled
    io.wait_cycle()               block until the next cycle's PDO exchange has completed
    io.read() -> dict             latest inputs: pos1 (0x6064), vel1 (0x606C),
                                  pos2 (0x60E4:02), vel2 (0x60E5:02), idx2 (0x3020:04),
                                  statusword (0x6041), optional torque_actual (0x6077, per-mille)
    io.write_torque(pm: int)      0x6071 Target Torque, INT16 per-mille of 0x6076
    io.write_velocity(v: int)     0x60FF Target Velocity, INT32 in vel_units
    io.quick_stop()               Controlword quick stop
    io.disable()                  back to Switch On Disabled

Calibrate the MaxposScaling offsets and signs (cart_inc_centre, pend_inc_hanging,
index_to_hanging, cart_sign, pend_sign) on the rig and pass them as `scaling_overrides`;
pass the 0x6076 reading as `tau_rated_Nm`. In production run step() from a PREEMPT_RT
thread; wait_cycle() is what paces the loop.
"""
from __future__ import annotations

import math

from dataclasses import replace as _replace
from .config import TORQUE, VELOCITY, SimConfig, load_config
from .plant import Measurement, Plant

MODE_OF_OPERATION = {TORQUE: 10, VELOCITY: 9}


class MaxposPlant(Plant):
    def __init__(self, io, cfg: SimConfig | None = None, *, params=None, mode: str | None = None,
                 tau_rated_Nm: float | None = None, scaling_overrides: dict | None = None):
        self.io = io
        self.cfg = cfg if cfg is not None else load_config(params)
        self.rig = self.cfg.rig
        if tau_rated_Nm is not None:
            self.rig = _replace(self.rig, tau_rated=float(tau_rated_Nm))
        self.mode = mode or self.cfg.drive.mode
        if self.mode not in MODE_OF_OPERATION:
            raise ValueError(self.mode)
        self.period = self.cfg.period
        self.v_max = self.cfg.drive.v_max
        from cartpole_nmpc import MaxposScaling
        self.sc = MaxposScaling.from_yaml(self.rig, cfg=self.cfg.raw, **(scaling_overrides or {}))
        self._k = 0
        self._fault = False
        self._last_idx = None

    def reset(self, state=None) -> Measurement:
        if state is not None:
            raise ValueError("the real rig cannot be reset to a given state")
        self.io.set_mode(MODE_OF_OPERATION[self.mode])
        self.io.enable()
        self._write(0.0)
        self._k = 0
        self._fault = False
        return self._read()           # latest inputs; the master's cyclic task is running

    def step(self, command: float) -> Measurement:
        command = float(command)
        if not math.isfinite(command):
            self._trip()
            raise ValueError(f"non-finite command {command}")
        self._write(0.0 if self._fault else command)
        self.io.wait_cycle()
        self._k += 1
        return self._read()

    def close(self) -> None:
        try:
            self._write(0.0)
        finally:
            self.io.disable()

    def _write(self, u: float) -> None:
        if self.mode == TORQUE:
            self.io.write_torque(self.sc.target_torque(u))
        else:
            self.io.write_velocity(self.sc.target_velocity(min(self.v_max, max(-self.v_max, u))))

    def _trip(self) -> None:
        if not self._fault:
            self._write(0.0)
            self.io.quick_stop()
            self._fault = True

    def _read(self) -> Measurement:
        d = self.io.read()
        idx = d.get("idx2")
        if idx is not None and idx != self._last_idx:     # as in cartpole_nmpc.control_loop
            self.sc.on_pend_index(idx)
            self._last_idx = idx
        x, th, xd, thd = self.sc.state(d["pos1"], d["vel1"], d["pos2"], d["vel2"])
        if abs(x) > self.rig.x_hard:
            self._trip()
        ta = d.get("torque_actual")
        tau = self.sc.torque_from_target(ta) if ta is not None else math.nan
        return Measurement(t=self._k * self.period, x=x, th=th, xd=xd, thd=thd, tau=tau,
                           fault=self._fault, pos1=int(d["pos1"]), vel1=int(d["vel1"]),
                           pos2=int(d["pos2"]), vel2=int(d["vel2"]))
