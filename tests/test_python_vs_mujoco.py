"""Python model (cartpole_nmpc.f_cont) vs MuJoCo, stepped from the same initial state through
the same plant pipeline (command quantisation, delay, drive model, encoders)."""
import math

import mujoco
import numpy as np
import pytest

from cartpole_nmpc import RigParams, f4
from invpend_sim import load_config
from invpend_sim.mujoco_model import load_model
from conftest import chirp, run_pair

S0 = (0.0, math.pi - 0.4, 0.0, 0.0)          # 0.4 rad off hanging, cart centred


def max_err(true):
    return np.max(np.abs(true[0] - true[1]), axis=0)


def test_both_read_the_same_params(cfg):
    p = RigParams.from_yaml()
    assert cfg.rig == p
    m = load_model(cfg)
    cart, pend = m.body("cart").id, m.body("pendulum").id
    assert m.body_mass[cart] == pytest.approx(p.m_cart)
    assert m.body_mass[pend] == pytest.approx(p.m_pend)
    assert m.body_ipos[pend][2] == pytest.approx(p.l_com)
    assert m.body_inertia[pend][1] == pytest.approx(p.J_com)
    assert m.dof_armature[0] == pytest.approx(p.J_drive / p.r_pulley ** 2)
    assert m.dof_damping[:2] == pytest.approx([p.b_cart, p.b_pend])
    assert m.jnt_range[0] == pytest.approx([-p.x_stop, p.x_stop])
    assert m.actuator_gear[0][0] == pytest.approx(1 / p.r_pulley)
    assert m.opt.timestep == cfg.physics_dt
    assert -m.opt.gravity[2] == pytest.approx(p.g)


def test_mass_matrix_and_accelerations_match(cfg):
    """MuJoCo's M(q) and qacc equal the Lagrangian in cartpole_nmpc at random states."""
    p, m = cfg.rig, load_model(cfg)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(1)
    Mt, ml = p.M_eff + p.m_pend, p.m_pend * p.l_com
    for _ in range(100):
        s = np.r_[rng.uniform(-0.3, 0.3), rng.uniform(-7, 7), rng.uniform(-1, 1),
                  rng.uniform(-10, 10)]
        tau = rng.uniform(-p.tau_max, p.tau_max)
        d.qpos[:], d.qvel[:], d.ctrl[0] = s[:2], s[2:], tau
        d.qfrc_applied[:] = [-p.F_coul * math.tanh(s[2] / p.v_eps),
                             -p.T_pend_coul * math.tanh(s[3] / p.w_eps)]
        mujoco.mj_forward(m, d)
        M = np.zeros((2, 2))
        mujoco.mj_fullM(m, d, M)
        c = math.cos(s[1])
        np.testing.assert_allclose(M, [[Mt, ml * c], [ml * c, p.J_piv]], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(d.qacc, f4(s, tau, p)[2:], rtol=1e-10, atol=1e-10)


def test_frictionless_trajectories_identical():
    """Without Coulomb terms both integrate exactly the same ODE with RK4: machine precision."""
    cfg = load_config(overrides={"friction.F_coul": 0.0, "friction.T_pend_coul": 0.0})
    true, meas = run_pair(cfg, "torque", lambda k: chirp(k, cfg.period, 0.02), 4.0, S0)
    assert not meas[0][-1].fault
    assert max_err(true) == pytest.approx(np.zeros(4), abs=1e-9)
    assert [m.pos1 for m in meas[0]] == [m.pos1 for m in meas[1]]
    assert [m.pos2 for m in meas[0]] == [m.pos2 for m in meas[1]]


def test_open_loop_torque_mode(cfg):
    true, meas = run_pair(cfg, "torque", lambda k: chirp(k, cfg.period, 0.03), 4.0, S0)
    assert np.max(np.abs(true[0][:, 0])) > 0.1                    # it really moved
    assert np.ptp(true[0][:, 1]) > 0.8                            # and swung
    assert not meas[0][-1].fault and not meas[1][-1].fault
    # Residual is first order in physics_dt: MuJoCo holds the tanh Coulomb force over a
    # physics step, f_cont evaluates it at every RK4 stage.
    e = max_err(true)
    assert e[0] < 5e-5 and e[1] < 1e-3 and e[2] < 2e-4 and e[3] < 5e-3, e
    # measurements agree to within the true-state error (cart: 4.7 um per count)
    for a, b in zip(*meas):
        assert abs(a.pos1 - b.pos1) <= 2 and abs(a.pos2 - b.pos2) <= 2


def test_open_loop_velocity_mode(cfg):
    true, meas = run_pair(cfg, "velocity", lambda k: chirp(k, cfg.period, 0.3), 4.0, S0)
    assert np.max(np.abs(true[0][:, 2])) > 0.2
    e = max_err(true)
    assert e[0] < 5e-5 and e[1] < 1e-3 and e[2] < 5e-3 and e[3] < 1e-2, e


@pytest.mark.parametrize("delay", [1.0, 1.5, 2.0])
def test_delays_agree(delay):
    cfg = load_config(overrides={"control.delay_cycles": delay})
    true, _ = run_pair(cfg, "torque", lambda k: chirp(k, cfg.period, 0.03), 2.0, S0)
    assert max_err(true)[1] < 1e-3


def test_closed_loop_lqr_balance(cfg):
    """The same LQR, fed each plant's own quantised measurements, balances both alike."""
    from lqr_balance import LqrBalance
    true, meas = run_pair(cfg, "torque", None, 3.0, (0.02, 0.15, 0.0, 0.0),
                          controller=lambda: LqrBalance(cfg.rig, "torque", cfg.period))
    for t in true:
        assert abs(t[-1, 1]) < 0.01 and abs(t[-1, 0]) < 0.02
    assert np.max(np.abs(true[0][:, :2] - true[1][:, :2])) < 5e-3


def test_native_mujoco_friction_close(cfg):
    """MuJoCo's constraint-based Coulomb friction (true stiction) vs the tanh model: same
    behaviour, looser agreement."""
    cfg = load_config(overrides={"sim.mujoco_friction": "native"})
    true, _ = run_pair(cfg, "torque", lambda k: chirp(k, cfg.period, 0.03), 4.0, S0)
    e = max_err(true)
    assert e[0] < 0.01 and e[1] < 0.1, e


def test_end_stops_agree():
    """Drive into the end stop (watchdog moved out of the way): both stop at x_stop."""
    cfg = load_config(overrides={"limits.x_hard": 1.0})
    true, _ = run_pair(cfg, "torque", lambda k: 0.15, 1.0, (0.2, math.pi, 0.0, 0.0))
    xs = cfg.rig.x_stop
    for t in true:
        assert np.all(np.isfinite(t))
        assert np.max(t[:, 0]) < xs + 2e-3                          # MuJoCo's stop is soft
        assert t[-1, 0] == pytest.approx(xs, abs=2e-3)
        assert abs(t[-1, 2]) < 0.01
    # after the impact transient the pendulum motions agree
    assert np.max(np.abs(true[0][-200:, 1] - true[1][-200:, 1])) < 0.02
