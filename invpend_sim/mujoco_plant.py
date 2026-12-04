"""Plant backed by MuJoCo, built from params.yaml (see mujoco_model.py)."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .mujoco_model import build_mjcf
from .plant import SimPlant


class MujocoPlant(SimPlant):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(self.cfg))
        self.data = mujoco.MjData(self.model)
        self.smooth_coulomb = self.cfg.mujoco_friction == "smooth"

    def _set_state(self, s4):
        if abs(s4[0]) > self.rig.x_stop:
            raise ValueError(f"initial x = {s4[0]} is beyond the end stop {self.rig.x_stop}")
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = s4[:2]
        self.data.qvel[:] = s4[2:]
        mujoco.mj_forward(self.model, self.data)

    def _get_state(self):
        d = self.data
        return np.array([d.qpos[0], d.qpos[1], d.qvel[0], d.qvel[1]])

    def _substep(self, tau):
        p, d = self.rig, self.data
        d.ctrl[0] = tau
        if self.smooth_coulomb:
            # held over the step (MuJoCo's RK4 keeps qfrc_applied fixed across its stages)
            d.qfrc_applied[0] = -p.F_coul * math.tanh(d.qvel[0] / p.v_eps)
            d.qfrc_applied[1] = -p.T_pend_coul * math.tanh(d.qvel[1] / p.w_eps)
        mujoco.mj_step(self.model, d)
