"""Gymnasium environment around any Plant.

    import gymnasium as gym, invpend_sim
    env = gym.make("InvPend-v0", backend="mujoco", task="swingup")

Observation  [x, sin th, cos th, xd, thd, a_{k-1}, ..., a_{k-n}]  from the *measured*
             (quantised) state, plus the last n = ceil(delay_cycles) actions, because with a
             command delay the measured state alone is not Markov.
Action       [-1, 1], scaled to +-tau_max (torque mode) or +-v_max (velocity mode).
Reward       upright term (1 + cos th) / 2 in [0, 1], minus small penalties on cart position,
             pendulum rate and action; -fault_penalty and termination on a watchdog trip.
Truncation   after episode_seconds.
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import TORQUE, load_config
from .plant import Plant, SimPlant


class InvPendEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, backend: str = "mujoco", task: str = "swingup", *, params=None,
                 overrides: dict | None = None, mode: str | None = None,
                 delay_cycles: float | None = None, episode_seconds: float = 10.0,
                 action_repeat: int = 1, fault_penalty: float = 100.0,
                 w_x: float = 0.2, w_thd: float = 0.002, w_u: float = 0.01,
                 random_init: bool = True, plant: Plant | None = None,
                 render_mode: str | None = None):
        if task not in ("swingup", "balance"):
            raise ValueError("task must be 'swingup' or 'balance'")
        if plant is None:
            from . import make_plant
            cfg = load_config(params, overrides)
            plant = make_plant(backend, cfg=cfg, mode=mode, delay_cycles=delay_cycles)
        self.plant = plant
        self.rig = plant.rig
        self.task = task
        self.random_init = random_init
        self.action_repeat = int(action_repeat)
        self.max_steps = int(round(episode_seconds / (plant.period * self.action_repeat)))
        self.fault_penalty = fault_penalty
        self.w = (w_x, w_thd, w_u)
        self.u_scale = plant.command_limit
        d = getattr(plant, "delay_cycles", None)
        if d is None:
            d = plant.cfg.delay_cycles
        self.n_hist = max(1, math.ceil(d))
        self.render_mode = render_mode
        self._renderer = None

        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        xs = 1.5 * self.rig.x_stop
        hi = np.r_[xs, 1.0, 1.0, np.inf, np.inf, np.ones(self.n_hist)].astype(np.float32)
        lo = np.r_[-xs, -1.0, -1.0, -np.inf, -np.inf, -np.ones(self.n_hist)].astype(np.float32)
        self.observation_space = spaces.Box(lo, hi, dtype=np.float32)

    # ---------------------------------------------------------------------------------------
    def _initial_state(self):
        if self.task == "swingup":
            s = np.array([0.0, math.pi, 0.0, 0.0])
            if self.random_init:
                s += self.np_random.uniform([-0.05, -0.1, -0.02, -0.2], [0.05, 0.1, 0.02, 0.2])
        else:
            s = np.zeros(4)
            if self.random_init:
                s += self.np_random.uniform([-0.05, -0.1, -0.05, -0.2], [0.05, 0.1, 0.05, 0.2])
        return s

    def _obs(self, m):
        return np.r_[m.x, math.sin(m.th), math.cos(m.th), m.xd, m.thd,
                     self._hist].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        state = (options or {}).get("state")
        if isinstance(self.plant, SimPlant):
            self._m = self.plant.reset(self._initial_state() if state is None else state)
        else:
            self._m = self.plant.reset()
        self._hist = np.zeros(self.n_hist)
        self._k = 0
        return self._obs(self._m), self._info(self._m)

    def step(self, action):
        a = float(np.clip(np.asarray(action, dtype=float).reshape(-1)[0], -1.0, 1.0))
        for _ in range(self.action_repeat):
            self._m = self.plant.step(a * self.u_scale)
            if self._m.fault:
                break
        self._hist = np.r_[a, self._hist[:-1]]
        self._k += 1
        m = self._m
        w_x, w_thd, w_u = self.w
        r = 0.5 * (1.0 + math.cos(m.th)) - w_x * (m.x / self.rig.x_max) ** 2 \
            - w_thd * m.thd ** 2 - w_u * a ** 2
        terminated = bool(m.fault)
        if terminated:
            r -= self.fault_penalty
        truncated = self._k >= self.max_steps and not terminated
        return self._obs(m), float(r), terminated, truncated, self._info(m)

    def _info(self, m):
        info = {"measurement": m, "upright": abs(math.remainder(m.th, 2 * math.pi)) < 0.1}
        if isinstance(self.plant, SimPlant):
            info["true_state"] = self.plant.true_state()
        return info

    # ---------------------------------------------------------------------------------------
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        import mujoco
        if self._renderer is None:
            from .mujoco_model import build_mjcf
            cfg = self.plant.cfg
            self._rmodel = mujoco.MjModel.from_xml_string(build_mjcf(cfg))
            self._rdata = mujoco.MjData(self._rmodel)
            self._renderer = mujoco.Renderer(self._rmodel, 540, 960)
        s = self.plant.true_state() if isinstance(self.plant, SimPlant) else self._m.state
        self._rdata.qpos[:] = s[:2]
        mujoco.mj_forward(self._rmodel, self._rdata)
        self._renderer.update_scene(self._rdata, camera="front")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self.plant.close()
