import math

import numpy as np
import pytest

from cartpole_nmpc import MaxposScaling, RigParams
from invpend_sim import load_config, make_plant
from invpend_sim.maxpos_plant import MaxposPlant

BACKENDS = ["python", "mujoco"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("delay", [0.0, 1.0, 1.5, 2.0])
def test_command_delay(backend, delay):
    plant = make_plant(backend, mode="torque", delay_cycles=delay)
    plant.reset([0.0, math.pi, 0.0, 0.0])
    tau = []
    for k in range(4):
        plant.step(0.1 if k == 0 else 0.0)
        tau.append(plant.drive.tau)
    # the command sent at t=0 acts from t = delay * period, for one period
    first = math.floor(delay)
    assert all(t == 0.0 for t in tau[:first])
    assert tau[first] > 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_encoder_quantisation(backend, cfg):
    sc = cfg.scaling()
    assert sc.cart_inc_per_rev == 4 * 5000
    dx = 2 * math.pi * cfg.rig.r_pulley / sc.cart_inc_per_rev
    dth = 2 * math.pi / sc.pend_inc_per_rev
    plant = make_plant(backend, cfg=cfg)
    m = plant.reset([0.0123456, 0.0987654, 0.0, 0.0])
    assert m.x / dx == pytest.approx(round(m.x / dx), abs=1e-6)
    assert (m.th - math.pi) / dth == pytest.approx(round((m.th - math.pi) / dth), abs=1e-6)
    assert abs(m.x - 0.0123456) <= dx / 2 + 1e-12
    assert abs(m.th - 0.0987654) <= dth / 2 + 1e-12
    # velocities are differenced counts reported as integer rpm
    m = plant.step(0.0)
    assert isinstance(m.vel1, int) and isinstance(m.vel2, int)
    assert m.xd == pytest.approx(sc.cart_vel(m.vel1))

    ideal = make_plant(backend, cfg=load_config(overrides={"sim.ideal_sensors": True}))
    m = ideal.reset([0.0123456, 0.0987654, 0.1, -0.2])
    assert m.state == pytest.approx([0.0123456, 0.0987654, 0.1, -0.2])


def test_torque_command_quantised_to_permille(cfg):
    plant = make_plant("python", cfg=cfg, mode="torque", delay_cycles=0)
    plant.reset()
    for _ in range(5):
        m = plant.step(0.012345)
    step = cfg.rig.tau_rated / 1000
    assert plant.drive.tau == pytest.approx(round(0.012345 / step) * step, rel=1e-6)
    assert m.tau == pytest.approx(plant.drive.tau, abs=step)
    plant.step(10.0)
    for _ in range(3):
        plant.step(10.0)
    assert plant.drive.tau == pytest.approx(cfg.rig.tau_max, rel=1e-3)   # drive limit


@pytest.mark.parametrize("backend", BACKENDS)
def test_velocity_mode_tracks(backend):
    plant = make_plant(backend, mode="velocity")
    plant.reset([-0.2, math.pi, 0.0, 0.0])
    for _ in range(600):
        m = plant.step(0.25)
    assert plant.true_state()[2] == pytest.approx(0.25, abs=0.01)
    assert m.xd == pytest.approx(0.25, abs=0.02)


@pytest.mark.parametrize("backend", BACKENDS)
def test_watchdog_quick_stop(backend, cfg):
    plant = make_plant(backend, cfg=cfg, mode="torque")
    plant.reset([0.25, math.pi, 0.0, 0.0])
    tripped_at = None
    for k in range(2000):
        m = plant.step(cfg.rig.tau_max)
        if m.fault and tripped_at is None:
            tripped_at = k
            assert abs(m.x) > cfg.rig.x_hard
    assert tripped_at is not None
    s = plant.true_state()
    assert abs(s[2]) < 0.01                       # quick stop braked and holds, commands ignored
    assert abs(s[0]) <= cfg.rig.x_stop + 2e-3
    m = plant.reset()
    assert not m.fault


def test_python_end_stop_is_hard(cfg):
    cfg = load_config(overrides={"limits.x_hard": 1.0})       # watchdog off
    plant = make_plant("python", cfg=cfg, mode="torque")
    plant.reset([0.3, 0.5, 0.0, 0.0])
    xs = []
    for _ in range(1000):
        plant.step(-cfg.rig.tau_max)
        xs.append(plant.true_state()[0])
    assert min(xs) == pytest.approx(-cfg.rig.x_stop)
    assert min(xs) >= -cfg.rig.x_stop


def test_period_from_params():
    cfg = load_config(overrides={"control.period": 0.002})
    plant = make_plant("python", cfg=cfg)
    assert plant.period == 0.002 and plant.n_sub == 20
    plant.reset()
    assert plant.step(0.0).t == pytest.approx(0.002)
    with pytest.raises(ValueError):
        load_config(overrides={"control.period": 0.00105})


def test_params_file_env_var(tmp_path, monkeypatch):
    import yaml
    from cartpole_nmpc import load_yaml
    raw = load_yaml()
    raw["mechanics"]["m_pend"] = 0.2
    f = tmp_path / "rig.yaml"
    f.write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("INVPEND_PARAMS", str(f))
    assert RigParams.from_yaml().m_pend == 0.2
    assert make_plant("mujoco").model.body_mass[2] == pytest.approx(0.2)


# --- the real-drive plant, driven through a fake EtherCAT master ----------------------------
class SimulatedMaster:
    """Pretends to be the EtherCAT master + MAXPOS: decodes the PDO command, runs a SimPlant
    for one cycle and returns its PDO values. Only integer PDO values cross this boundary."""

    def __init__(self, sim, s0):
        self.sim, self.s0 = sim, s0
        self.sc = sim.sc
        self.calls = []

    def set_mode(self, mode):
        self.calls.append(("set_mode", mode))

    def enable(self):
        self.m = self.sim.reset(self.s0)

    def write_torque(self, pm):
        assert isinstance(pm, int) and -32768 <= pm <= 32767
        self.u = self.sc.torque_from_target(pm)

    def write_velocity(self, v):
        assert isinstance(v, int)
        self.u = self.sc.velocity_from_target(v)

    def wait_cycle(self):
        self.m = self.sim.step(self.u)

    def read(self):
        m = self.m
        return dict(pos1=m.pos1, vel1=m.vel1, pos2=m.pos2, vel2=m.vel2, idx2=0,
                    statusword=0x0237, torque_actual=self.sc.target_torque(m.tau))

    def quick_stop(self):
        self.calls.append(("quick_stop",))

    def disable(self):
        self.calls.append(("disable",))


@pytest.mark.parametrize("mode", ["torque", "velocity"])
def test_controller_cannot_tell_real_plant_from_sim(mode, cfg):
    """A controller driving MaxposPlant (over integer PDOs) sees exactly what it sees driving
    the simulator directly."""
    from lqr_balance import LqrBalance
    s0 = [0.02, 0.15, 0.0, 0.0]
    direct = make_plant("python", cfg=cfg, mode=mode)
    master = SimulatedMaster(make_plant("python", cfg=cfg, mode=mode), s0)
    real = MaxposPlant(master, cfg=cfg, mode=mode)
    seen = []
    for plant, kw in ((direct, {"state": s0}), (real, {})):
        ctrl = LqrBalance(cfg.rig, mode, cfg.period)
        m = plant.reset(**kw)
        log = [m]
        for _ in range(1500):
            m = plant.step(ctrl(m.state))
            log.append(m)
        seen.append(log)
    for a, b in zip(*seen):
        assert a.state == pytest.approx(b.state, abs=1e-12)
        assert (a.t, a.fault, a.pos1, a.pos2, a.vel1, a.vel2) == (b.t, b.fault, b.pos1, b.pos2,
                                                                b.vel1, b.vel2)
        assert a.tau == pytest.approx(b.tau, abs=1e-12)
    assert ("set_mode", 10 if mode == "torque" else 9) in master.calls
    real.close()
    assert ("disable",) in master.calls


def test_real_plant_watchdog_issues_quick_stop(cfg):
    master = SimulatedMaster(make_plant("python", cfg=cfg), [0.3, math.pi, 0.0, 0.0])
    real = MaxposPlant(master, cfg=cfg)
    real.reset()
    for _ in range(1000):
        m = real.step(cfg.rig.tau_max)
        if m.fault:
            break
    assert m.fault and ("quick_stop",) in master.calls
    with pytest.raises(ValueError):
        real.reset(state=[0, 0, 0, 0])


def test_maxpos_scaling_round_trips():
    p = RigParams.from_yaml()
    for units in ("rpm", "inc_s"):
        sc = MaxposScaling.from_yaml(p, vel_units=units, cart_sign=-1, pend_sign=-1)
        assert sc.cart_pos(sc.cart_inc(0.1234)) == pytest.approx(0.1234)
        assert sc.pend_angle(sc.pend_inc(2.5)) == pytest.approx(2.5)
        v = sc.target_velocity(0.5)
        assert sc.velocity_from_target(v) == pytest.approx(0.5, abs=0.51 * abs(sc.cart_vel(1)))
        assert sc.torque_from_target(sc.target_torque(0.05)) == pytest.approx(0.05)
