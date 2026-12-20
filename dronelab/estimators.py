"""State estimators: the interface, and the base class for your own filter.

An estimator is any object with two methods:

    reset(x0: State) -> Belief          # start from a known initial state
    step(u, y: dict) -> Belief          # advance one control step and condition on new readings

`u` is the command applied over the last step, [roll, pitch, yaw, thrust]; `y` maps sensor names
("imu", "attitude", "gps", "ranges", ...) to readings, or to None when a sensor delivered
nothing this step. The returned Belief must contain a full mean State, since the position
controller needs position, velocity and attitude.

SimpleFilter makes such an estimator from your predict and update functions: a Gaussian filter
on x = [p, v] in R^6 that drives its prediction with the IMU, a common practical design. With
the attitude q from the flight controller, the acceleration a = R(q) f + g follows from the
measured specific force f, so the prediction is linear in x, and the IMU noise acts as process
noise. Without IMU readings it falls back to the thrust model a = R(q) (0, 0, T/m) + g with the
commanded thrust T = u[3], which is less accurate (the motors lag the command, and m is the
filter's belief about the mass). Attitude and body rates are passed through from the attitude
sensor and the gyroscope.

The built-in filters the window compares against (Kalman filter, extended Kalman filter) are in
the private module _builtin_filters; dronelab.flights builds them by name.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from dronelab.core import GRAVITY, Belief, State
from dronelab.sensors import Ranges

MASS = 0.0434  # kg, mass of the Crazyflie 2.1 Brushless that DroneSim simulates (DroneSim.mass)


class InertialFilter:
    """Shared parts: attitude pass-through and the acceleration that drives the prediction."""

    def __init__(self, dt: float, accel_std: float, thrust_accel_std: float, mass: float):
        self.dt, self.mass = dt, mass
        self.accel_std = accel_std  # process noise with the IMU, m/s^2
        self.thrust_accel_std = thrust_accel_std  # process noise with the thrust model, m/s^2

    def _reset_attitude(self, x0: State):
        self.quat, self.ang_vel = x0.quat.copy(), x0.ang_vel.copy()

    def _read_attitude(self, y: dict):
        if y.get("attitude") is not None:
            self.quat = y["attitude"]
        if y.get("imu") is not None:
            self.ang_vel = y["imu"][3:]

    def _acceleration(self, u: np.ndarray, y: dict) -> tuple[np.ndarray, float]:
        """World-frame acceleration over the last step and its noise level."""
        rot = Rotation.from_quat(self.quat).as_matrix()
        if y.get("imu") is not None:  # measured specific force
            return rot @ y["imu"][:3] + GRAVITY, self.accel_std
        return rot @ np.array([0.0, 0.0, u[3] / self.mass]) + GRAVITY, self.thrust_accel_std


class SimpleFilter(InertialFilter):
    """Your own Gaussian filter on x = [p, v], made from your functions:

        predict(m, P, a, dt, accel_std) -> m, P               every control step (dt = 0.01 s)
        update_gps(m, P, z, gps_std) -> m, P                  when a GPS reading z (3,) arrived
        update_ranges(m, P, r, anchors, range_std) -> m, P    when UWB ranges r (K,) to anchors (K, 3)
                                                              arrived

    The functions work on plain arrays, the mean m (6,) and covariance P (6, 6) of x = [p, v]
    (position and velocity, world frame, z up). `extra` adds entries to the state, e.g. an
    unknown parameter: x = [p, v, extra], m (6 + k,), P (6 + k, 6 + k), with the prior mean
    `extra` and sd `extra_std` (a number or one per entry); their means and sds over a test
    flight are in its results. `a` is the world-frame acceleration over the
    step, from the IMU: a = R(q) f + g, with f the measured specific force and q the attitude;
    with the IMU off, from the commanded thrust (and accel_std is then thrust_accel_std). Each
    update gets only its own sensor's readings, and one left out ignores that sensor: give
    update_gps, update_ranges or both. The noise levels the filter assumes are the arguments
    accel_std, gps_std and range_std; the belief starts at the true state with sd init_std.

    This class does the rest, which is not filtering: it passes the attitude and body rates
    through to the controller, computes `a`, checks what your functions return, and reports the
    belief (the window draws P's position block as an ellipsoid). See examples/my_filter.py.
    """

    def __init__(self, predict, update_gps=None, update_ranges=None, name="my filter", dt=0.01,
                 accel_std=0.2, gps_std=0.05, range_std=0.05, thrust_accel_std=1.0, init_std=0.1,
                 extra=None, extra_std=1.0, anchors=None, mass=MASS):
        super().__init__(dt, accel_std, thrust_accel_std, mass)
        self.extra = np.zeros(0) if extra is None else np.atleast_1d(np.asarray(extra, dtype=float))
        self.extra_std = np.broadcast_to(np.asarray(extra_std, dtype=float), self.extra.shape).copy()
        self.n = 6 + len(self.extra)
        self.predict, self.update_gps, self.update_ranges = predict, update_gps, update_ranges
        self.name = self.label = name
        self.gps_std, self.range_std, self.init_std = gps_std, range_std, init_std
        self.anchors = Ranges.DEFAULT_ANCHORS if anchors is None else np.asarray(anchors, float)

    @property
    def measures(self) -> str:
        used = [what for what, fn in (("GPS", self.update_gps), ("UWB ranges", self.update_ranges))
                if fn is not None]
        return ", ".join(used) or "IMU only"

    @property
    def about(self) -> str:
        return f"Your filter: predicts with the IMU, updates with the {self.measures}."

    def reset(self, x0: State) -> Belief:
        self._reset_attitude(x0)
        self.m = np.concatenate([x0.pos, x0.vel, self.extra])
        self.P = np.diag(np.concatenate([np.full(6, self.init_std**2), self.extra_std**2]))
        return self.belief()

    def step(self, u, y) -> Belief:
        self._read_attitude(y)
        a, accel_std = self._acceleration(u, y)
        self.m, self.P = self._checked(self.predict, self.m.copy(), self.P.copy(), a, self.dt, accel_std)
        if self.update_gps is not None and y.get("gps") is not None:
            self.m, self.P = self._checked(self.update_gps, self.m.copy(), self.P.copy(), y["gps"],
                                           self.gps_std)
        if self.update_ranges is not None and y.get("ranges") is not None:
            self.m, self.P = self._checked(self.update_ranges, self.m.copy(), self.P.copy(), y["ranges"],
                                           self.anchors, self.range_std)
        return self.belief()

    def _checked(self, fn, *args) -> tuple[np.ndarray, np.ndarray]:
        """Call one of your functions; its new (m, P), or an error that says what is wrong."""
        out, where = fn(*args), getattr(fn, "__name__", repr(fn))
        try:
            m, P = out
        except (TypeError, ValueError):
            raise TypeError(f"{where} must return the two arrays m and P") from None
        m, P = np.asarray(m, dtype=float), np.asarray(P, dtype=float)
        n = self.n
        if m.shape != (n,) or P.shape != (n, n):
            raise ValueError(f"{where} returned m of shape {m.shape} and P of shape {P.shape}, "
                             f"not ({n},) and ({n}, {n})" + (f": 6 + {n - 6} extra states" if n > 6 else ""))
        if not (np.all(np.isfinite(m)) and np.all(np.isfinite(P))):
            raise FloatingPointError(f"{where} returned NaN or inf")
        return m, P

    def belief(self) -> Belief:
        mean = State(self.m[:3].copy(), self.m[3:6].copy(), self.quat.copy(), self.ang_vel.copy())
        info = {}
        if self.n > 6:  # the extra states, logged by the test flight
            info = {"extra": self.m[6:].copy(), "extra_sd": np.sqrt(np.diag(self.P)[6:])}
        return Belief(mean, pos_cov=self.P[:3, :3].copy(), info=info)
