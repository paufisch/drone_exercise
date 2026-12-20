"""Noisy sensors, sampled from the true state at the control rate.

A sensor has a `name` (the key of its measurement in the dict an estimator receives), a `rate`
in Hz (None: every control step) and an `enabled` flag; `measure(state, prev, dt)` returns a
flat array. A sensor that is disabled or not due in a step delivers None instead. `label` and
`about` are shown in the interactive window.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from dronelab.core import GRAVITY, State


class Sensor:
    name: str = "sensor"
    label: str = "Sensor"

    @property
    def about(self) -> str:
        return self.label

    def __init__(self, rate: float | None = None):
        self.rate = rate
        self.enabled = True
        self.rng = np.random.default_rng()

    def reset(self, rng: np.random.Generator):
        self.rng = rng

    def measure(self, state: State, prev: State, dt: float) -> np.ndarray:
        raise NotImplementedError


class IMU(Sensor):
    """Accelerometer and gyroscope: y = [f_body (3), omega_body (3)].

    f_body = R^T (a - g) is the specific force, with a the mean acceleration over the last
    control interval; each reading has white noise and a constant bias in the body frame, drawn
    at reset with sd accel_bias_std (and gyro_bias_std).

    For exercises, `accel_bias` (m/s^2, 3) is a constant bias b in the world frame instead: the
    reading is f_body = R^T (a + b - g), so that the acceleration the filters compute from it,
    R(q) f + g, is off by b, whatever the attitude.
    """

    name = "imu"
    label = "IMU"
    about = ("Accelerometer and gyroscope, every control step. The filters predict with the measured "
             "acceleration.")

    def __init__(self, accel_std=0.05, gyro_std=0.005, accel_bias_std=0.0, gyro_bias_std=0.0,
                 accel_bias=None):
        super().__init__(rate=None)
        self.accel_std, self.gyro_std = accel_std, gyro_std
        self.accel_bias_std, self.gyro_bias_std = accel_bias_std, gyro_bias_std
        self.world_bias = np.zeros(3) if accel_bias is None else np.asarray(accel_bias, dtype=float)

    def reset(self, rng):
        super().reset(rng)
        self.accel_bias = self.accel_bias_std * rng.normal(size=3)
        self.gyro_bias = self.gyro_bias_std * rng.normal(size=3)

    def measure(self, state, prev, dt):
        acc = (state.vel - prev.vel) / dt
        f = (state.rot.T @ (acc + self.world_bias - GRAVITY) + self.accel_bias
             + self.accel_std * self.rng.normal(size=3))
        w = state.ang_vel + self.gyro_bias + self.gyro_std * self.rng.normal(size=3)
        return np.concatenate([f, w])


class Attitude(Sensor):
    """Onboard attitude estimate (as from the flight controller): a noisy quaternion (x, y, z, w)."""

    name = "attitude"
    label = "Attitude"
    about = "The flight controller's attitude estimate (roll, pitch, yaw)."

    def __init__(self, std=0.01, rate=None):
        super().__init__(rate)
        self.std = std  # rad, per axis

    def measure(self, state, prev, dt):
        noise = Rotation.from_rotvec(self.std * self.rng.normal(size=3))
        return (Rotation.from_quat(state.quat) * noise).as_quat()


class GPS(Sensor):
    """GPS: the absolute position, y = p + noise (indoors: motion capture or Lighthouse)."""

    name = "gps"
    label = "GPS"

    @property
    def about(self):
        return (f"GPS, the drone's position: {self.rate:g} Hz, noise {100 * self.std:g} cm. "
                "Used by the Kalman filters.")

    def __init__(self, std=0.05, rate=10.0):
        super().__init__(rate)
        self.std = std

    def measure(self, state, prev, dt):
        return state.pos + self.std * self.rng.normal(size=3)


class Ranges(Sensor):
    """Ultra-wideband distances to fixed anchors: y_k = |p - a_k| + noise."""

    name = "ranges"
    label = "UWB ranges"

    @property
    def about(self):
        return (f"Distances to the {len(self.anchors)} anchors (dark cubes), like ultra-wideband radio: "
                f"{self.rate:g} Hz, noise {100 * self.std:g} cm. Used by the EKF.")

    # Eight anchors at the corners of a 5 m x 5 m x 3 m room, as in Crazyflie's Loco system
    DEFAULT_ANCHORS = np.array(
        [[x, y, z] for z in (0.0, 3.0) for x in (-2.5, 2.5) for y in (-2.5, 2.5)]
    )

    def __init__(self, anchors=None, std=0.05, rate=50.0):
        super().__init__(rate)
        self.anchors = self.DEFAULT_ANCHORS if anchors is None else np.asarray(anchors, dtype=float)
        self.std = std

    def measure(self, state, prev, dt):
        d = np.linalg.norm(state.pos - self.anchors, axis=1)
        return d + self.std * self.rng.normal(size=len(d))
