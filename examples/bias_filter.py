"""Numerics of ML, exercise sheet 11, Q2: estimate the accelerometer's bias online.

Implement the two functions marked TODO, predict_bias and update_gps_bias, then run

    uv run python examples/bias_filter.py

It flies the drone along a figure-eight with a biased accelerometer, checks whether your filter
removes the bias, and plots its position error and its estimate of the bias. To watch it in the
3D simulation instead, run it with --window: W takes off, P flies the figure-eight, and keys 1
and 2 make the drone fly with your filter or with the lecture's (0: with its true state).
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

import dronelab as dl

BIAS = np.array([0.2, -0.2, 0.3])  # the accelerometer's bias b, m/s^2: unknown to the filters
BIAS_STD = 0.5  # your filter's prior for it: b ~ N(0, BIAS_STD^2 I)
EPS = 0.01  # your filter's noise of the bias, db = EPS dW, m/s^2/sqrt(s)


# The lecture's Kalman filter, on x = [p, v] (6,). Start from it.

def predict(m, P, a, dt, accel_std):
    """Prediction step over dt with the measured acceleration a (3,), noise N(0, accel_std^2 I)."""
    I, Z = np.eye(3), np.zeros((3, 3))
    F = np.block([[I, dt * I], [Z, I]])
    G = np.vstack([0.5 * dt**2 * I, dt * I])
    Q = accel_std**2 * G @ G.T
    return F @ m + G @ a, F @ P @ F.T + Q


def update_gps(m, P, z, gps_std):
    """Update step with a GPS reading z (3,) of the position, noise N(0, gps_std^2 I)."""
    H = np.hstack([np.eye(3), np.zeros((3, 3))])
    S = H @ P @ H.T + gps_std**2 * np.eye(3)
    K = P @ H.T @ np.linalg.inv(S)
    return m + K @ (z - H @ m), (np.eye(6) - K @ H) @ P


# Your Kalman filter, on x = [p, v, b] (9,).

def predict_bias(m, P, a, dt, accel_std, eps):
    """Prediction step over dt with the measured acceleration a (3,), which is off by the bias b.

    m (9,) and P (9, 9) are the belief about [p, v, b]. Return the predicted m and P.
    """
    # TODO
    return m, P


def update_gps_bias(m, P, z, gps_std):
    """Update step with a GPS reading z (3,) of the position, noise N(0, gps_std^2 I).

    m (9,) and P (9, 9) are the predicted belief about [p, v, b]. Return the updated m and P.
    """
    # TODO
    return m, P


# Nothing to change from here on: the flight, the check and the figure.

def make_filter(name="your filter"):
    """Your filter, for the simulation: it starts at the true p and v, and at b = 0 with sd BIAS_STD."""

    def predict_with_eps(m, P, a, dt, accel_std):
        return predict_bias(m, P, a, dt, accel_std, EPS)

    predict_with_eps.__name__ = "predict_bias"  # for the error messages
    return dl.SimpleFilter(predict_with_eps, update_gps_bias, extra=np.zeros(3), extra_std=BIAS_STD,
                           name=name)


def check(r) -> bool:
    """Print how your filter did, next to the lecture's, and whether it removes the bias."""
    yours, lecture = r["stats"]["your filter"], r["stats"]["lecture's KF"]
    b_hat = r["your filter/extra"][-1]
    print(f"the accelerometer's bias b:   {np.array2string(BIAS, precision=2)} m/s^2")
    print(f"your estimate at the end:     {np.array2string(b_hat, precision=2)} m/s^2")
    print(f"position error (RMSE):        yours {100 * yours['rmse']:.1f} cm, the lecture's KF "
          f"{100 * lecture['rmse']:.1f} cm")
    print(f"NEES (3 if consistent):       yours {yours['nees']:.1f}, the lecture's KF {lecture['nees']:.0f}")
    checks = [(np.max(np.abs(b_hat - BIAS)) < 0.05, "your estimate of b is within 0.05 m/s^2 of the true b"),
              (yours["rmse"] < 0.05, "your position error is below 5 cm, as without a bias"),
              (1.5 < yours["nees"] < 4.5, "your NEES is between 1.5 and 4.5: your filter knows its error")]
    for passed, text in checks:
        print(f"  [{'x' if passed else ' '}] {text}")
    removed = all(passed for passed, _ in checks)
    print("Your filter removes the bias." if removed else "Not yet: your filter does not remove the bias.")
    return removed


def figure(r):
    """Left: the position error of both filters. Right: your estimate of the bias, and the true one."""
    ink, muted, grid = "#37414a", "#6b7680", "#e3e6e8"
    t = r["t"]
    window = np.ones(100)  # 1 s

    def rms(x):  # the root mean square over the last second, for a calmer line
        return np.sqrt(np.convolve(x**2, window)[: len(x)] / np.convolve(np.ones_like(x), window)[: len(x)])

    fig, (ax_err, ax_b) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax in (ax_err, ax_b):
        ax.grid(color=grid, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(grid)
        ax.tick_params(colors=muted)
        ax.set_xlim(0, t[-1])
        ax.set_xlabel("time (s)", color=ink)

    for name, color, lw in (("lecture's KF", "#9aa0a6", 1.4), ("your filter", "#0069AA", 2.0)):
        err = rms(100 * np.linalg.norm(r[f"{name}/pos"] - r["pos"], axis=1))
        ax_err.plot(t, err, color=color, lw=lw, label=name)
    ax_err.set_ylim(bottom=0)
    ax_err.set_ylabel("position error (cm)", color=ink)
    ax_err.legend(loc="center right", frameon=False, labelcolor=ink)

    est = r["your filter/extra"]
    for i, (axis, color) in enumerate(zip("xyz", ("#0069AA", "#D29600", "#983082"), strict=True)):
        ax_b.plot(t, est[:, i], color=color, lw=1.8, label=f"your estimate of $b_{axis}$")
        ax_b.hlines(BIAS[i], 0, t[-1], color=color, lw=1, ls=(0, (4, 3)))
    ax_b.plot([], [], color=muted, lw=1, ls=(0, (4, 3)), label="true values")
    ax_b.set_ylim(-0.5, 0.5)
    ax_b.set_ylabel("bias (m/s²)", color=ink)
    ax_b.legend(loc="lower right", ncol=2, frameon=False, labelcolor=ink)
    return fig


def main():
    """Fly the figure-eight with the biased accelerometer. The drone flies with its true state, so
    both filters see the same readings, whatever they estimate."""
    lecture = dl.SimpleFilter(predict, update_gps, name="lecture's KF")
    r = dl.test_flight(make_filter(), lecture, compare=(), feedback="truth", accel_bias=BIAS, plot=False,
                       quiet=True)
    removed = check(r)
    return figure(r), r, removed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--window", action="store_true", help="fly with your filter in the 3D window")
    if parser.parse_args().window:
        dl.fly_with(make_filter(), dl.SimpleFilter(predict, update_gps, name="lecture's KF"), compare=(),
                    feedback="truth", accel_bias=BIAS, ranges=False)  # flies with its true state, until 1 or 2
    else:
        main()
        plt.show()
