"""Blueprint for your own filter: a working extended Kalman filter. Change the functions, run it.

    uv run python examples/my_filter.py            # test flight: a figure-eight, plots the errors
    uv run python examples/my_filter.py --window   # fly with it: W takes off, P flies a figure-eight

The filter estimates x = [p, v], the drone's position and velocity (world frame, z up; m and
m/s), with a Gaussian belief N(m, P): the mean m has shape (6,), the covariance P (6, 6). Every
control step dronelab calls

    predict(m, P, a, dt, accel_std)              a (3,): the acceleration over the last dt = 0.01 s,
                                                 measured by the IMU, in the world frame, gravity added
    update_ranges(m, P, r, anchors, range_std)   only when UWB ranges r (8,) arrived (50 Hz): the
                                                 distances to the anchors (8, 3), r_i = |p - anchor_i|

and each returns the new m, P. A function gets only its own sensor's readings, and only the ones
handed to dl.SimpleFilter below are called: update_gps, a linear Kalman filter update with the
GPS readings (10 Hz), is here to try but not used. accel_std, range_std and gps_std are the
noise levels the filter assumes. Everything else (passing the attitude to the controller,
drawing the belief in the window) is done by dl.SimpleFilter. In the test flight your filter
steers the drone, next to the built-in Kalman filter (GPS) and extended Kalman filter (UWB
ranges), and a figure shows each one's error over time against the sd it predicts. In the
window your filter is under key 1.

Things to try:
  - Give the filter a wrong noise model, e.g. accel_std=0.02, or ranges noisier than it assumes:
    dl.test_flight(my_filter, range_std=0.2) (that sets the sensor). Does its predicted sd still
    match its RMSE, its NEES stay near 3? In the window, switch the ranges off (U) and on again.
  - Use the GPS as well, or instead: dl.SimpleFilter(predict, update_gps, update_ranges). Does
    fusing both beat the ranges alone?
  - Linearise better: an iterated extended Kalman filter repeats the update, linearising at the
    new mean each time. Does it change anything here, with anchors metres away and 5 cm noise?
"""

import argparse

import numpy as np

import dronelab as dl


def predict(m, P, a, dt, accel_std):
    """From one control step to the next: p += dt v + dt^2/2 a, v += dt a, with noise on a."""
    I, Z = np.eye(3), np.zeros((3, 3))
    F = np.block([[I, dt * I], [Z, I]])  # how the state moves on
    G = np.vstack([0.5 * dt**2 * I, dt * I])  # how the acceleration enters
    Q = accel_std**2 * G @ G.T  # the process noise: the acceleration's noise
    m = F @ m + G @ a
    P = F @ P @ F.T + Q
    return m, P


def update_ranges(m, P, r, anchors, range_std):
    """Condition on the ranges r_i = |p - anchor_i| + noise, noise ~ N(0, range_std^2 I).

    They are nonlinear in p, so linearise at the predicted mean: r ≈ h(m) + H (x - m).
    """
    d = m[:3] - anchors  # (8, 3): from each anchor to the predicted position
    r_pred = np.linalg.norm(d, axis=1)  # h(m), the ranges the prediction expects
    H = np.hstack([d / r_pred[:, None], np.zeros_like(d)])  # Jacobian of h: unit vectors, (8, 6)
    R = range_std**2 * np.eye(len(r))
    S = H @ P @ H.T + R  # the innovation's covariance
    K = P @ H.T @ np.linalg.inv(S)  # the Kalman gain
    m = m + K @ (r - r_pred)
    P = (np.eye(6) - K @ H) @ P
    return m, P


def update_gps(m, P, z, gps_std):
    """Condition on a GPS reading z = p + noise, noise ~ N(0, gps_std^2 I): linear, a Kalman filter."""
    H = np.hstack([np.eye(3), np.zeros((3, 3))])  # the GPS measures the position
    R = gps_std**2 * np.eye(3)
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    m = m + K @ (z - H @ m)
    P = (np.eye(6) - K @ H) @ P
    return m, P


my_filter = dl.SimpleFilter(predict, update_ranges=update_ranges, accel_std=0.2, range_std=0.05,
                            gps_std=0.05, name="my filter")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--window", action="store_true", help="fly with it in the window")
    parser.add_argument("--save", metavar="FILE", help="also save the figure, e.g. errors.png")
    args = parser.parse_args()
    if args.window:
        dl.fly_with(my_filter)
    else:
        dl.test_flight(my_filter, save=args.save)
