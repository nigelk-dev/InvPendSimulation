"""MuJoCo / Python simulation of the MAXPOS linear inverted pendulum rig."""
from .config import TORQUE, VELOCITY, SimConfig, load_config
from .plant import Measurement, Plant, SimPlant
from .python_plant import PythonPlant


def make_plant(backend: str = "mujoco", **kwargs) -> Plant:
    """backend: "python" | "mujoco" | "maxpos" (maxpos needs io=..., see maxpos_plant)."""
    if backend == "python":
        return PythonPlant(**kwargs)
    if backend == "mujoco":
        from .mujoco_plant import MujocoPlant
        return MujocoPlant(**kwargs)
    if backend == "maxpos":
        from .maxpos_plant import MaxposPlant
        return MaxposPlant(**kwargs)
    raise ValueError(f"unknown backend {backend!r}")


__all__ = ["TORQUE", "VELOCITY", "SimConfig", "load_config", "Measurement", "Plant",
           "SimPlant", "PythonPlant", "make_plant"]


def _register():
    import gymnasium as gym
    if "InvPend-v0" not in gym.registry:
        gym.register(id="InvPend-v0", entry_point="invpend_sim.env:InvPendEnv")


_register()
