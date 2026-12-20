"""True state, beliefs and references, and the wrapper around the Crazyflow simulator.

Conventions: world frame z up, gravity (0, 0, -9.81); quaternions are (x, y, z, w) and rotate
body to world; velocities are in the world frame, angular velocities in the body frame.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.control import Control
from crazyflow.sim import Sim
from scipy.spatial.transform import Rotation

GRAVITY = np.array([0.0, 0.0, -9.81])
SCENE = Path(__file__).with_name("scene.xml")  # light arena instead of Crazyflow's default scene


@dataclass
class State:
    """Rigid-body state of the drone."""

    pos: np.ndarray  # (3,) position, m
    vel: np.ndarray  # (3,) velocity, m/s
    quat: np.ndarray  # (4,) attitude quaternion (x, y, z, w)
    ang_vel: np.ndarray  # (3,) body rates, rad/s

    @property
    def rot(self) -> np.ndarray:
        """Rotation matrix body -> world."""
        return Rotation.from_quat(self.quat).as_matrix()

    @property
    def yaw(self) -> float:
        return float(Rotation.from_quat(self.quat).as_euler("xyz")[2])

    def copy(self) -> State:
        return State(self.pos.copy(), self.vel.copy(), self.quat.copy(), self.ang_vel.copy())


@dataclass
class Belief:
    """What an estimator reports at each step.

    The controller only reads `mean`. The viewer also draws `pos_cov` (as an ellipsoid) and
    `particles` (as a point cloud) when they are given; `info` holds extra scalars for the
    heads-up display, e.g. an estimated parameter.
    """

    mean: State
    pos_cov: np.ndarray | None = None  # (3, 3) covariance of the position
    particles: np.ndarray | None = None  # (N, 3) particle positions
    weights: np.ndarray | None = None  # (N,) normalised particle weights
    info: dict = field(default_factory=dict)


@dataclass
class Reference:
    """Desired position (with velocity and acceleration feed-forward) and heading.

    For acrobatics a reference can also lift the controller's tilt limit (`max_tilt`, rad) and
    feed body rates forward to the onboard attitude controller (`ang_vel`, rad/s, body frame),
    which otherwise takes a zero rate as its setpoint and so brakes every fast rotation.
    """

    pos: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    acc: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw: float = 0.0
    max_tilt: float | None = None
    ang_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def as_cmd(self) -> np.ndarray:
        """Crazyflow full-state command [x, v, a, q (xyzw), body rates] of shape (16,)."""
        cmd = np.zeros(16)
        cmd[0:3], cmd[3:6], cmd[6:9] = self.pos, self.vel, self.acc
        cmd[9:13] = Rotation.from_euler("z", self.yaw).as_quat()
        cmd[13:16] = self.ang_vel
        return cmd


def attitude_from_side(z: np.ndarray, yaw: float) -> np.ndarray | None:
    """Rotation matrix with thrust axis z whose y axis lies in the plane of z and the side axis
    of the heading `yaw`; None where that is undefined (z along the side axis, a 90° bank).

    The firmware (Mellinger) puts the x axis in the plane of z and the heading instead, which is
    undefined when z points along the heading, as it does twice in a loop flown nose first.
    """
    side = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    x = np.cross(side, z)
    norm = np.linalg.norm(x)
    if norm < 1e-6:
        return None
    x /= norm
    return np.column_stack([x, np.cross(z, x), z])


def as_rpy(rot: np.ndarray) -> np.ndarray:
    """Roll, pitch, yaw ("xyz") of a rotation matrix, also at a pitch of +-90°."""
    with warnings.catch_warnings():  # gimbal lock only makes the split arbitrary, not wrong
        warnings.simplefilter("ignore", UserWarning)
        return Rotation.from_matrix(rot).as_euler("xyz")


class DroneSim:
    """One Crazyflie 2.1 in Crazyflow, commanded with [roll, pitch, yaw, thrust] at `ctrl_freq`.

    The command goes to the Crazyflie's onboard attitude controller, simulated by Crazyflow at
    `sim_freq` together with the rigid-body and motor dynamics. Three more entries, if given,
    are body rates fed forward to that controller (as in the firmware's setpoint).
    """

    def __init__(self, ctrl_freq: int = 100, sim_freq: int = 500):
        if sim_freq % ctrl_freq:
            raise ValueError("sim_freq must be a multiple of ctrl_freq")
        self.sim = Sim(n_worlds=1, n_drones=1, control=Control.attitude, freq=sim_freq,
                       attitude_freq=sim_freq, xml_path=SCENE)
        self.ctrl_freq = ctrl_freq
        self.dt = 1.0 / ctrl_freq
        self._substeps = sim_freq // ctrl_freq
        self._cmd = np.zeros((1, 1, 4))
        self._rates = np.zeros(3)  # body rates fed forward with the last command
        self.mass = float(np.asarray(self.sim.data.params.mass).ravel()[0])
        self.reset()

    def reset(self, pos=(0.0, 0.0, 0.0), yaw: float = 0.0) -> State:
        """Put the drone at rest at `pos` (on the floor by default)."""
        self.sim.reset()
        states = self.sim.data.states
        quat = Rotation.from_euler("z", yaw).as_quat()
        states = states.replace(
            pos=states.pos.at[0, 0].set(np.asarray(pos, dtype=float)),
            quat=states.quat.at[0, 0].set(quat),
        )
        core = self.sim.data.core.replace(mjx_synced=jnp.array(False))  # MuJoCo copy is stale
        self.sim.data = self.sim.data.replace(states=states, core=core)
        self.steps = 0
        self._rates = np.zeros(3)
        return self.state

    @property
    def t(self) -> float:
        return self.steps * self.dt

    @property
    def state(self) -> State:
        s = jax.device_get(self.sim.data.states)
        return State(
            np.array(s.pos[0, 0], dtype=float),
            np.array(s.vel[0, 0], dtype=float),
            np.array(s.quat[0, 0], dtype=float),
            np.array(s.ang_vel[0, 0], dtype=float),
        )

    def step(self, cmd: np.ndarray) -> State:
        """Hold the attitude command [roll, pitch, yaw (rad), collective thrust (N)] for dt,
        optionally followed by body rates (rad/s) to feed forward."""
        self._cmd[0, 0] = cmd[:4]
        self.sim.attitude_control(self._cmd)
        rates = np.zeros(3) if len(cmd) < 7 else np.asarray(cmd[4:7], dtype=float)
        if np.any(rates) or np.any(self._rates):
            att = self.sim.data.controls.attitude
            staged = jnp.asarray(rates, dtype=att.staged_ang_vel_des.dtype)
            att = att.replace(staged_ang_vel_des=jnp.broadcast_to(staged, att.staged_ang_vel_des.shape))
            self.sim.data = self.sim.data.replace(controls=self.sim.data.controls.replace(attitude=att))
            self._rates = rates
        self.sim.step(self._substeps)
        self.steps += 1
        return self.state
