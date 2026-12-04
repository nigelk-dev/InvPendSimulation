import math

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import invpend_sim  # noqa: F401  (registers InvPend-v0)


@pytest.mark.parametrize("backend", ["python", "mujoco"])
def test_env_checker(backend):
    env = gym.make("InvPend-v0", backend=backend)
    check_env(env.unwrapped, skip_render_check=True)


@pytest.mark.parametrize("delay,n", [(1.0, 1), (1.5, 2), (2.0, 2)])
def test_action_history_matches_delay(delay, n):
    env = gym.make("InvPend-v0", backend="python", delay_cycles=delay)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (5 + n,)
    obs, *_ = env.step(np.array([0.5], dtype=np.float32))
    assert obs[5] == pytest.approx(0.5)


def test_seeded_reset_is_deterministic():
    a = gym.make("InvPend-v0", backend="mujoco")
    b = gym.make("InvPend-v0", backend="mujoco")
    oa, _ = a.reset(seed=3)
    ob, _ = b.reset(seed=3)
    np.testing.assert_array_equal(oa, ob)
    for _ in range(50):
        oa, ra, *_ = a.step(np.array([0.3], dtype=np.float32))
        ob, rb, *_ = b.step(np.array([0.3], dtype=np.float32))
    np.testing.assert_array_equal(oa, ob)
    assert ra == rb


@pytest.mark.parametrize("mode", ["torque", "velocity"])
def test_watchdog_terminates_episode(mode):
    env = gym.make("InvPend-v0", backend="python", mode=mode, task="balance")
    env.reset(seed=0, options={"state": [0.3, 0.0, 0.0, 0.0]})
    for _ in range(3000):
        obs, r, terminated, truncated, info = env.step(np.array([1.0], dtype=np.float32))
        if terminated:
            break
    assert terminated and info["measurement"].fault and r < -50


def test_truncates_after_episode_seconds():
    env = gym.make("InvPend-v0", backend="python", episode_seconds=0.05, random_init=False)
    env.reset(seed=0)
    for k in range(50):
        *_, terminated, truncated, _ = env.step(np.zeros(1, dtype=np.float32))
    assert truncated and not terminated


def test_upright_reward_higher_than_hanging():
    env = gym.make("InvPend-v0", backend="python", random_init=False)
    env.reset(options={"state": [0, 0.0, 0, 0]})
    _, r_up, *_ = env.step(np.zeros(1, dtype=np.float32))
    env.reset(options={"state": [0, math.pi, 0, 0]})
    _, r_down, *_ = env.step(np.zeros(1, dtype=np.float32))
    assert r_up > 0.9 and r_down < 0.1


def test_render_rgb_array():
    env = gym.make("InvPend-v0", backend="python", render_mode="rgb_array")
    env.reset(seed=0)
    try:
        img = env.render()
    except Exception as e:   # no OpenGL (headless without EGL/OSMesa)
        pytest.skip(f"no OpenGL context: {e}")
    assert img.shape == (540, 960, 3)
