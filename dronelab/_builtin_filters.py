"""The built-in filters, which the window and the test flight compare against (private).

Not needed to write a filter of your own (see estimators.SimpleFilter); dronelab.flights builds
these by their short names:

    kf     KalmanFilter            linear updates with GPS readings
    ekf    ExtendedKalmanFilter    nonlinear UWB range updates, linearised at the predicted mean
    srkf   SquareRootKalmanFilter  kf carrying a Cholesky factor of the covariance (not in the window)

All estimate x = [p, v] and predict with the IMU, as described in dronelab.estimators.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

from dronelab.core import Belief, State
from dronelab.estimators import MASS, InertialFilter
from dronelab.sensors import Ranges


class KalmanFilter(InertialFilter):
    """Kalman filter on x = [p, v] with GPS readings."""

    label, measures = "Kalman filter", "GPS"
    about = "Linear Kalman filter: updates with the GPS, predicts with the IMU in between."

    def __init__(self, dt, gps_std=0.05, accel_std=0.2, init_std=0.1, thrust_accel_std=1.0,
                 mass=MASS):
        super().__init__(dt, accel_std, thrust_accel_std, mass)
        I, Z = np.eye(3), np.zeros((3, 3))
        self.F = np.block([[I, dt * I], [Z, I]])  # x_k = F x_{k-1} + G a_k
        self.G = np.vstack([0.5 * dt**2 * I, dt * I])
        self.gps_std, self.init_std = gps_std, init_std

    def reset(self, x0: State) -> Belief:
        self._reset_attitude(x0)
        self.m = np.concatenate([x0.pos, x0.vel])
        self.P = self.init_std**2 * np.eye(6)
        return self.belief()

    def predict(self, u: np.ndarray, y: dict):
        a, sa = self._acceleration(u, y)
        self.m = self.F @ self.m + self.G @ a
        self.P = self.F @ self.P @ self.F.T + sa**2 * self.G @ self.G.T

    def update(self, z: np.ndarray, z_pred: np.ndarray, H: np.ndarray, R: np.ndarray):
        """Condition on z ~ N(z_pred + H (x - m), R), the (linearised) measurement model."""
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T
        self.m = self.m + K @ (z - z_pred)
        A = np.eye(len(self.m)) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T  # Joseph form, stays symmetric positive definite

    def step(self, u, y) -> Belief:
        self._read_attitude(y)
        self.predict(u, y)
        if y.get("gps") is not None:
            H = np.hstack([np.eye(3), np.zeros((3, 3))])
            self.update(y["gps"], H @ self.m, H, self.gps_std**2 * np.eye(3))
        return self.belief()

    def belief(self) -> Belief:
        mean = State(self.m[:3].copy(), self.m[3:].copy(), self.quat.copy(), self.ang_vel.copy())
        return Belief(mean, pos_cov=self.P[:3, :3].copy())


def _tria(M: np.ndarray) -> np.ndarray:
    """Lower triangular T with T T^T = M M^T, from a QR factorisation of M^T (M^T = Q T^T)."""
    T = np.linalg.qr(M.T, mode="r").T
    return T * np.where(np.diag(T) < 0, -1.0, 1.0)  # flip columns for a positive diagonal


class SquareRootKalmanFilter(KalmanFilter):
    """The same Kalman filter, carrying a Cholesky factor L of the covariance, P = L L^T.

    Each step triangularises a stacked array by one QR factorisation (an orthogonal
    transformation), so P is never formed by subtraction: it stays symmetric positive
    semi-definite by construction, and L has the square root of P's condition number.
    In exact arithmetic the results equal KalmanFilter's.

    predict:  [F L, sa G]                ->  [L_pred, 0]
    update:   [[R^1/2, H L], [0, L]]     ->  [[S^1/2, 0], [K S^1/2, L_post]]
    with S = H P H^T + R the innovation covariance and K = P H^T S^-1 the gain.
    """

    label = "Square-root KF"
    about = ("Square-root Kalman filter: the Kalman filter with a Cholesky factor of the covariance, "
             "updated by QR steps. Same estimate up to round-off.")

    @property
    def P(self) -> np.ndarray:
        return self.L @ self.L.T

    def reset(self, x0: State) -> Belief:
        self._reset_attitude(x0)
        self.m = np.concatenate([x0.pos, x0.vel])
        self.L = self.init_std * np.eye(6)
        return self.belief()

    def predict(self, u: np.ndarray, y: dict):
        a, sa = self._acceleration(u, y)
        self.m = self.F @ self.m + self.G @ a
        self.L = _tria(np.hstack([self.F @ self.L, sa * self.G]))  # F P F^T + sa^2 G G^T

    def update(self, z: np.ndarray, z_pred: np.ndarray, H: np.ndarray, R: np.ndarray):
        n, k = len(self.m), len(z)
        T = _tria(np.block([[np.linalg.cholesky(R), H @ self.L], [np.zeros((n, k)), self.L]]))
        S_half, KS_half, self.L = T[:k, :k], T[k:, :k], T[k:, k:]
        self.m = self.m + KS_half @ solve_triangular(S_half, z - z_pred, lower=True)


class ExtendedKalmanFilter(KalmanFilter):
    """Kalman prediction with UWB range updates, linearised at the predicted position."""

    label, measures = "Extended KF", "UWB ranges"
    about = ("Extended Kalman filter: the ranges are nonlinear in the position, so it linearises "
             "them around the prediction.")

    def __init__(self, dt, anchors=None, range_std=0.05, **kwargs):
        super().__init__(dt, **kwargs)
        self.anchors = Ranges.DEFAULT_ANCHORS if anchors is None else np.asarray(anchors, float)
        self.range_std = range_std

    def step(self, u, y) -> Belief:
        self._read_attitude(y)
        self.predict(u, y)
        if y.get("ranges") is not None:
            d = self.m[:3] - self.anchors  # (K, 3)
            r = np.linalg.norm(d, axis=1)
            H = np.hstack([d / r[:, None], np.zeros_like(d)])  # Jacobian of |p - a_k|
            self.update(y["ranges"], r, H, self.range_std**2 * np.eye(len(r)))
        return self.belief()
