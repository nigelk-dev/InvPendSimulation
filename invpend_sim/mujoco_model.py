"""MJCF for the rig, generated from params.yaml.

Mapping from cartpole_nmpc's model:
  cart slide joint  qpos[0] = x,  mass m_cart, armature J_drive / r^2  (-> M_eff on the diagonal)
  pendulum hinge    qpos[1] = th, axis +y, so the COM at (0, 0, l_com) in the pendulum frame
                    sits at (x + l sin th, l cos th) in the world - th = 0 upright
  motor actuator    gear 1/r on the slide joint, ctrl = motor torque [N m]
  viscous friction  joint damping b_cart, b_pend
  Coulomb friction  sim.mujoco_friction: smooth -> applied by MujocoPlant as the same tanh law
                    as f_cont; native -> joint frictionloss (MuJoCo's constraint-based friction)
  end stops         joint range +-x_stop, constraint time constant sim.stop_timeconst

Run `python -m invpend_sim.mujoco_model > rig.xml` to inspect or open it in the MuJoCo viewer.
"""
from __future__ import annotations

from .config import SimConfig, load_config


def build_mjcf(cfg: SimConfig) -> str:
    p = cfg.rig
    native = cfg.mujoco_friction == "native"
    fl_x = p.F_coul if native else 0.0
    fl_th = p.T_pend_coul if native else 0.0
    L = 2.0 * p.l_com                       # visual rod length only
    track = p.x_stop + 0.08
    # rod about its long axis: tiny inertia; the hinge (y) axis carries J_com
    J_axial = min(1e-7, p.J_com)
    return f"""<mujoco model="linear_inverted_pendulum">
  <compiler angle="radian" inertiafromgeom="false" autolimits="true"/>
  <option timestep="{cfg.physics_dt!r}" integrator="RK4" gravity="0 0 {-p.g!r}">
    <flag contact="disable"/>
  </option>
  <visual><global offwidth="960" offheight="540"/></visual>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <light pos="0 -1 2" dir="0 1 -1"/>
    <camera name="front" pos="0 -1.6 0.25" xyaxes="1 0 0 0 0.15 1"/>
    <geom name="track" type="box" pos="0 0 -0.03" size="{track!r} 0.02 0.01" rgba="0.5 0.5 0.5 1"/>
    <geom name="stop_neg" type="box" pos="{-p.x_stop - 0.03!r} 0 -0.01" size="0.01 0.03 0.03" rgba="0.8 0.2 0.2 1"/>
    <geom name="stop_pos" type="box" pos="{p.x_stop + 0.03!r} 0 -0.01" size="0.01 0.03 0.03" rgba="0.8 0.2 0.2 1"/>
    <body name="cart">
      <joint name="cart_x" type="slide" axis="1 0 0" range="{-p.x_stop!r} {p.x_stop!r}"
             armature="{p.J_drive / p.r_pulley ** 2!r}" damping="{p.b_cart!r}" frictionloss="{fl_x!r}"
             solreflimit="{cfg.stop_timeconst!r} 1"/>
      <inertial pos="0 0 0" mass="{p.m_cart!r}" diaginertia="1e-3 1e-3 1e-3"/>
      <geom name="cart" type="box" size="0.03 0.03 0.02" rgba="0.2 0.4 0.8 1"/>
      <body name="pendulum">
        <joint name="pend_th" type="hinge" axis="0 1 0" damping="{p.b_pend!r}" frictionloss="{fl_th!r}"/>
        <inertial pos="0 0 {p.l_com!r}" mass="{p.m_pend!r}" diaginertia="{p.J_com!r} {p.J_com!r} {J_axial!r}"/>
        <geom name="rod" type="capsule" fromto="0 -0.035 0 0 -0.035 {L!r}" size="0.006" rgba="0.9 0.6 0.1 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="drive" joint="cart_x" gear="{1.0 / p.r_pulley!r}"/>
  </actuator>
</mujoco>
"""


def load_model(cfg: SimConfig | None = None):
    import mujoco
    cfg = cfg if cfg is not None else load_config()
    return mujoco.MjModel.from_xml_string(build_mjcf(cfg))


if __name__ == "__main__":
    import sys
    print(build_mjcf(load_config(sys.argv[1] if len(sys.argv) > 1 else None)))
