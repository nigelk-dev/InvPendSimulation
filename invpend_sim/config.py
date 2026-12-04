"""Everything the simulation needs from params.yaml, on top of cartpole_nmpc.RigParams."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

from cartpole_nmpc import MaxposScaling, RigParams, load_yaml

TORQUE, VELOCITY = "torque", "velocity"


@dataclass(frozen=True)
class VelocityLoop:
    period: float       # s
    kp: float           # N/(m/s)
    ki: float           # N/m
    filter_tau: float   # s


@dataclass(frozen=True)
class DriveConfig:
    mode: str                 # "torque" | "velocity"
    current_loop_tau: float   # s
    v_max: float              # m/s
    velocity_loop: VelocityLoop


@dataclass(frozen=True)
class SimConfig:
    rig: RigParams
    drive: DriveConfig
    encoders: dict
    period: float             # s   control period
    delay_cycles: float       # cycles
    velocity_window: int      # cycles
    physics_dt: float         # s
    ideal_sensors: bool
    mujoco_friction: str      # "smooth" | "native"
    stop_timeconst: float     # s
    raw: dict                 # the parsed YAML, for anything else

    @property
    def substeps(self) -> int:
        return _ratio(self.period, self.physics_dt, "control.period", "sim.physics_dt")

    def scaling(self, **overrides) -> MaxposScaling:
        return MaxposScaling.from_yaml(self.rig, cfg=self.raw, **overrides)


def _ratio(a: float, b: float, na: str, nb: str) -> int:
    n = round(a / b)
    if n < 1 or abs(n * b - a) > 1e-9 * max(a, 1e-12):
        raise ValueError(f"{na} = {a} must be a positive multiple of {nb} = {b}")
    return n


def _set_path(d: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    if keys[-1] not in d:
        raise KeyError(f"unknown parameter {dotted}")
    d[keys[-1]] = value


def load_config(path=None, overrides: dict | None = None) -> SimConfig:
    """Load params.yaml. `overrides` maps dotted keys to values, e.g.
    {"drive.mode": "velocity", "control.delay_cycles": 2, "friction.F_coul": 0.0}."""
    raw = copy.deepcopy(load_yaml(path))
    for k, v in (overrides or {}).items():
        _set_path(raw, k, v)
    return config_from_dict(raw)


def config_from_dict(raw: dict) -> SimConfig:
    d, c, s = raw["drive"], raw["control"], raw["sim"]
    vl = d["velocity_loop"]
    drive = DriveConfig(
        mode=str(d["mode"]),
        current_loop_tau=float(d["current_loop_tau"]),
        v_max=float(d["v_max"]),
        velocity_loop=VelocityLoop(float(vl["period"]), float(vl["kp"]), float(vl["ki"]),
                                   float(vl["filter_tau"])),
    )
    if drive.mode not in (TORQUE, VELOCITY):
        raise ValueError(f"drive.mode must be '{TORQUE}' or '{VELOCITY}', not {drive.mode!r}")
    cfg = SimConfig(
        rig=RigParams.from_dict(raw),
        drive=drive,
        encoders=dict(raw["encoders"]),
        period=float(c["period"]),
        delay_cycles=float(c["delay_cycles"]),
        velocity_window=int(c["velocity_window"]),
        physics_dt=float(s["physics_dt"]),
        ideal_sensors=bool(s["ideal_sensors"]),
        mujoco_friction=str(s["mujoco_friction"]),
        stop_timeconst=float(s["stop_timeconst"]),
        raw=raw,
    )
    cfg.substeps  # validates the period / dt ratio
    _ratio(drive.velocity_loop.period, cfg.physics_dt, "drive.velocity_loop.period",
           "sim.physics_dt")
    if cfg.delay_cycles < 0 or cfg.velocity_window < 1:
        raise ValueError("control.delay_cycles must be >= 0 and control.velocity_window >= 1")
    if cfg.mujoco_friction not in ("smooth", "native"):
        raise ValueError("sim.mujoco_friction must be 'smooth' or 'native'")
    if cfg.stop_timeconst < 2 * cfg.physics_dt:
        raise ValueError("sim.stop_timeconst must be >= 2 * sim.physics_dt")
    if not (math.isfinite(cfg.rig.x_stop) and cfg.rig.x_stop > 0 and cfg.rig.x_hard > 0):
        raise ValueError("limits.x_stop and limits.x_hard must be positive")
    # x_hard >= x_stop effectively disables the watchdog (useful for testing the end stops)
    return cfg
