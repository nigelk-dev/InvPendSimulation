import math
import sys
from pathlib import Path

import numpy as np
import pytest

from invpend_sim import load_config, make_plant

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))


def chirp(k, period, amp, f0=0.3, f1=2.0, T=4.0):
    t = k * period
    return amp * math.sin(2 * math.pi * (f0 + 0.5 * (f1 - f0) * t / T) * t)


def run_pair(cfg, mode, command, T, s0, controller=None):
    """Step the Python and MuJoCo plants side by side with identical commands.
    `command(k)` gives an open-loop command; `controller(state)` (if given) is fed each
    plant's own measurement instead. Returns (true states, measurements) per plant."""
    plants = [make_plant(b, cfg=cfg, mode=mode) for b in ("python", "mujoco")]
    ctrls = [controller() for _ in plants] if controller else None
    ms = [p.reset(list(s0)) for p in plants]
    true = [[p.true_state()] for p in plants]
    meas = [[m] for m in ms]
    for k in range(int(round(T / cfg.period))):
        for i, p in enumerate(plants):
            u = ctrls[i](ms[i].state) if ctrls else command(k)
            ms[i] = p.step(u)
            true[i].append(p.true_state())
            meas[i].append(ms[i])
    return [np.array(t) for t in true], meas


@pytest.fixture
def cfg():
    return load_config()
