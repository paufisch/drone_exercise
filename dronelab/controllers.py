"""Controllers map a belief and a reference to an attitude command [roll, pitch, yaw, thrust].

A controller is any object with

    reset()
    __call__(belief: Belief, ref: Reference) -> np.ndarray   # shape (4,), rad and N, or (7,)

where the optional last three entries are body rates fed forward to the onboard attitude
controller (rad/s).

It sees the drone only through the belief, so a poor estimate shows up as poor flight.
"""

from __future__ import annotations

from functools import partial

import numpy as np
from crazyflow.control import parametrize
from crazyflow.control.mellinger import state2attitude
from scipy.spatial.transform import Rotation

from dronelab.core import GRAVITY, Belief, DroneSim, Reference, as_rpy, attitude_from_side


class PositionController:
    """Position part of the Crazyflie firmware's Mellinger controller (Crazyflow's implementation).

    PID on position with acceleration feed-forward. As in real flight stacks, the
    output is limited to `max_tilt` and to a thrust range relative to hover, so that large
    errors (a bad estimate, rough stick input) cannot command a flip or negative thrust.

    A reference can lift the tilt limit for acrobatics (`Reference.max_tilt`, e.g. a loop). The
    attitude is then built with `attitude_from_side`, which unlike the firmware's construction
    works when the thrust points along the heading, as it does twice in a loop flown nose
    first; upright the two agree to within the small difference of a combined roll and pitch.
    The output carries the reference's body rates (`Reference.ang_vel`) as feed-forward.
    """

    def __init__(self, drone: DroneSim, max_tilt=np.pi / 6, thrust_range=(0.25, 2.5)):
        fn = parametrize(state2attitude, drone.sim.drone)
        # Like the firmware, the controller computes in PWM-scaled force units: its thrust output
        # is k times its internal force. Crazyflow 0.4.0's mass parameter ignores k (about 1.6
        # here), which leaves the drone hovering 8 cm above the reference. With mass / k the
        # hover thrust is exact and the tuned gains stay as they are.
        p = fn.keywords
        k = float(p["mass_thrust"] * 4 * p["thrust_max"] / p["pwm_max"])
        self._fn = partial(fn, ctrl_freq=drone.ctrl_freq, mass=drone.mass / k)
        self.max_tilt = max_tilt
        hover = drone.mass * -GRAVITY[2]
        self.thrust_min, self.thrust_max = thrust_range[0] * hover, thrust_range[1] * hover
        self.reset()

    def reset(self):
        self.pos_err_i = np.zeros(3)

    def __call__(self, belief: Belief, ref: Reference) -> np.ndarray:
        m = belief.mean
        cmd, self.pos_err_i = self._fn(m.pos, m.quat, m.vel, ref.as_cmd(), self.pos_err_i)
        cmd = np.asarray(cmd, dtype=float)
        if ref.max_tilt is not None:
            rot = attitude_from_side(Rotation.from_euler("xyz", cmd[:3]).as_matrix()[:, 2], ref.yaw)
            if rot is not None:
                cmd[:3] = as_rpy(rot)
        return np.concatenate([self.limit(cmd, ref.max_tilt), ref.ang_vel])

    def limit(self, cmd: np.ndarray, max_tilt: float | None = None) -> np.ndarray:
        """Tilt the commanded thrust axis back to at most max_tilt and clip the thrust.

        `max_tilt` overrides the controller's own limit, e.g. for a loop.
        """
        roll, pitch, yaw, thrust = cmd
        max_tilt = self.max_tilt if max_tilt is None else max_tilt
        z = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix()[:, 2]
        if np.arccos(np.clip(z[2], -1.0, 1.0)) > max_tilt:
            h = np.linalg.norm(z[:2])
            direction = z[:2] / h if h > 1e-9 else np.zeros(2)
            z = np.array([*np.sin(max_tilt) * direction, np.cos(max_tilt)])
            # Same construction as the Mellinger controller: keep the yaw, align body z with z
            x_c = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            y = np.cross(z, x_c)
            y /= np.linalg.norm(y)
            rot = np.column_stack([np.cross(y, z), y, z])
            roll, pitch, _ = Rotation.from_matrix(rot).as_euler("xyz")
        return np.array([roll, pitch, yaw, np.clip(thrust, self.thrust_min, self.thrust_max)])

