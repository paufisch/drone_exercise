"""Ready-made flights to try estimators in: a headless test flight, and the interactive window.

    dl.test_flight(MyFilter())   # a figure-eight without a window; prints each filter's errors
    dl.fly_with(MyFilter())      # the window, with your filter under key 1 and in the loop

Both use the sensors of the window (IMU, attitude, GPS at 10 Hz, UWB ranges at
50 Hz, all with 5 cm noise by default) and fly your filters next to built-in ones, which all see
the same readings. Estimators are any objects with reset(x0) and step(u, y), e.g. subclasses of
SimpleFilter; they are named by their `name`, or else their class.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from dronelab._builtin_filters import ExtendedKalmanFilter, KalmanFilter, SquareRootKalmanFilter
from dronelab.controllers import PositionController
from dronelab.core import DroneSim, Reference
from dronelab.loop import ClosedLoop
from dronelab.references import Figure8, Hover
from dronelab.sensors import GPS, IMU, Attitude, Ranges

BUILTIN = ("kf", "ekf")  # the built-in filters of the window (also "srkf", by name)
CTRL_FREQ = 100  # Hz, the control rate: estimators step every 1 / CTRL_FREQ = 0.01 s


def standard_sensors(gps_std: float = 0.05, range_std: float = 0.05, accel_bias=None,
                     ranges: bool = True) -> list:
    """IMU (its acceleration off by accel_bias; see IMU), attitude, GPS, and the UWB ranges unless
    ranges=False."""
    return [IMU(accel_bias=accel_bias), Attitude(), GPS(std=gps_std, rate=10),
            *([Ranges(std=range_std, rate=50)] if ranges else [])]


def builtin_filters(dt: float, names: Sequence[str] = BUILTIN, gps_std: float = 0.05,
                    range_std: float = 0.05) -> dict:
    """The built-in estimators (dronelab._builtin_filters) by their short names: kf, ekf, srkf."""
    make = {
        "kf": lambda: KalmanFilter(dt, gps_std=gps_std),
        "ekf": lambda: ExtendedKalmanFilter(dt, range_std=range_std),
        "srkf": lambda: SquareRootKalmanFilter(dt, gps_std=gps_std),
    }
    unknown = [n for n in names if n not in make]
    if unknown:
        raise ValueError(f"no built-in filter {', '.join(unknown)}; there are {', '.join(make)}")
    return {n: make[n]() for n in names}


def figure_eight(t0: float = 3.0, height: float = 1.0) -> Callable[[float], Reference]:
    """Take off and hover until t0, then fly the figure-eight around (0, 0, height)."""
    takeoff, figure8 = Hover((0, 0, height)), Figure8(center=(0, 0, height), t0=t0)
    return lambda t: takeoff(t) if t < t0 else figure8(t)


def _own(filters: Sequence, dt: float) -> dict:
    """Your estimators by name (their class's), checked against the loop's time step."""
    named = {}
    for f in filters:
        if not (callable(getattr(f, "reset", None)) and callable(getattr(f, "step", None))):
            raise TypeError(f"{f!r} is not an estimator: it needs methods reset(x0) and step(u, y)")
        if abs(getattr(f, "dt", dt) - dt) > 1e-12:
            raise ValueError(f"{type(f).__name__} has dt = {f.dt}, but the loop steps every {dt} s")
        base = getattr(f, "name", None) or type(f).__name__
        name, k = base, 2
        while name in named or name in (*BUILTIN, "srkf"):
            name, k = f"{base} {k}", k + 1
        named[name] = f
    return named


def _loop(filters, compare, feedback, reference, gps_std, range_std, seed, accel_bias=None,
          ranges=True) -> ClosedLoop:
    drone = DroneSim(ctrl_freq=CTRL_FREQ)
    estimators = {**_own(filters, drone.dt),
                  **builtin_filters(drone.dt, compare, gps_std=gps_std, range_std=range_std)}
    feedback = feedback or next(iter(estimators), "truth")
    if feedback != "truth" and feedback not in estimators:
        raise ValueError(f"feedback {feedback!r} is none of {', '.join(['truth', *estimators])}")
    if not ranges and "ekf" in compare:
        raise ValueError("the built-in ekf needs the ranges: leave ranges=True or drop it from compare")
    sensors = standard_sensors(gps_std, range_std, accel_bias, ranges=ranges)
    return ClosedLoop(drone, sensors, estimators, PositionController(drone), reference, feedback=feedback,
                      seed=seed)


T0 = 3.0  # s: the test flight takes off and hovers until then, and flies the figure-eight after
INSIDE_2SD = 0.739  # P(chi^2_3 <= 4): how often the truth is inside a consistent filter's 2-sd ellipsoid


def evaluate(r: dict, name: str, t0: float = T0) -> dict[str, float]:
    """How well one filter did in a flight (r from test_flight), from time t0 on: the position
    error's RMSE and maximum (m), the predicted sd sqrt(trace P) on average (m), and two checks of
    consistency: the mean NEES e^T P^-1 e (3 for a consistent filter) and the share of steps with
    the truth inside the 2-sd ellipsoid (INSIDE_2SD for a consistent filter)."""
    keep = r["t"] >= t0
    err = r[f"{name}/pos"][keep] - r["pos"][keep]
    dist = np.linalg.norm(err, axis=1)
    out = dict(rmse=float(np.sqrt(np.mean(dist**2))), max=float(dist.max()),
               sd=np.nan, nees=np.nan, inside=np.nan)
    cov = r[f"{name}/pos_cov"][keep]
    if np.all(np.isfinite(cov)):
        nees = np.einsum("ni,ni->n", err, np.linalg.solve(cov, err[..., None])[..., 0])
        out.update(sd=float(np.mean(np.sqrt(np.trace(cov, axis1=1, axis2=2)))),
                   nees=float(nees.mean()), inside=float(np.mean(nees <= 4)))
    return out


def test_flight(*filters, compare: Sequence[str] = ("kf", "ekf"), feedback: str | None = None,
                duration: float = 20.0, seed: int = 0, gps_std: float = 0.05, range_std: float = 0.05,
                accel_bias=None, plot: bool = True, save: str | None = None, quiet: bool = False) -> dict:
    """Fly a figure-eight without a window; print, and plot, how well each filter did.

    `filters` are your estimators; `compare` names built-in ones to run beside them (kf, ekf,
    srkf). The first of yours steers the drone (or `feedback`: a name from the table, or
    "truth"). `gps_std` and `range_std` set the sensors' noise. `accel_bias` (m/s^2, 3) biases
    the accelerometer: the acceleration the filters get is off by it, in the world frame. Prints
    for each filter the numbers of `evaluate`, in the figure-eight (from T0 on, after the
    take-off); `plot` shows each filter's position error over time against its predicted sd, and
    `save` writes that figure to a file.

    Returns the logged history (ClosedLoop.results) with each filter's position covariances
    ("<name>/pos_cov"), the numbers ("stats"), and for a SimpleFilter with extra states their
    means and sds over time ("<name>/extra", "<name>/extra_sd").
    """
    loop = _loop(filters, compare, feedback, figure_eight(T0), gps_std, range_std, seed, accel_bias)
    covs: dict[str, list] = {name: [] for name in loop.estimators}
    extras: dict[str, list] = {}
    for _ in range(round(duration / loop.dt)):
        loop.step()
        for name, b in loop.beliefs.items():
            covs[name].append(np.full((3, 3), np.nan) if b.pos_cov is None else b.pos_cov)
            for key in ("extra", "extra_sd"):
                if key in b.info:
                    extras.setdefault(f"{name}/{key}", []).append(b.info[key])
    r = loop.results()
    r.update({f"{name}/pos_cov": np.array(c) for name, c in covs.items()})
    r.update({key: np.array(v) for key, v in extras.items()})
    r["stats"] = {name: evaluate(r, name) for name in loop.estimators}
    track = float(np.linalg.norm(r["pos"] - r["ref"], axis=1).mean())
    title = (f"Figure-eight, {duration:g} s, {loop.feedback} in the loop: "
             f"tracking error {100 * track:.1f} cm (mean)")
    if not quiet:
        width = max(len(n) for n in [*loop.estimators, "filter"]) + 2
        print(title)
        widths = (8, 10, 13, 6, 10)  # RMSE, max error, predicted sd, NEES, inside 2σ

        def row(name, measures, cells):
            cells = "".join(f" {c:>{w}s}" for c, w in zip(cells, widths, strict=True))
            return f"{name:{width}s}{measures:15s}{cells}"

        print(row("filter", "measures", ["RMSE", "max error", "predicted sd", "NEES", "inside 2σ"]))
        for name, est in loop.estimators.items():
            st = r["stats"][name]
            print(row(name, getattr(est, "measures", ""),
                      [f"{100 * st['rmse']:.2f} cm", f"{100 * st['max']:.2f} cm", f"{100 * st['sd']:.2f} cm",
                       f"{st['nees']:.2f}", f"{100 * st['inside']:.0f} %"]))
        print(f"(in the figure-eight, t >= {T0:g} s; a consistent filter has its predicted sd close to its "
              f"RMSE, NEES close to 3, and the truth inside 2σ about {100 * INSIDE_2SD:.0f} % of the time)")
    if plot or save:
        import matplotlib.pyplot as plt

        fig = _figure(loop, r, title)
        if save:
            fig.savefig(save, dpi=150)
            if not quiet:
                print(f"figure saved to {save}")
        if plot:
            plt.show()
        plt.close(fig)
    return r


def _figure(loop: ClosedLoop, r: dict, title: str):
    """Each filter's position error over time against its predicted sd, both as RMS over 1 s.
    Colours as in the window; the filter in the loop is drawn wider, under the others."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from dronelab import ui

    def c(rgb):
        return tuple(v / 255 for v in rgb)

    names = list(loop.estimators)
    color = {n: c(ui.PALETTE[i % len(ui.PALETTE)]) for i, n in enumerate(names)}
    ink, muted, hair = c(ui.INK), c(ui.MUTED), c(ui.LINE)
    lead = loop.feedback if loop.feedback in names else names[0]
    order = [lead, *(n for n in names if n != lead)]  # the wide line first, the thin ones on it
    lw = {n: 2.6 if n == lead else 1.1 for n in names}
    t, true = r["t"], r["pos"]
    w = np.ones(max(1, round(1.0 / loop.dt)))

    def rms(x):
        return np.sqrt(np.convolve(x**2, w, "same") / np.convolve(np.ones_like(x), w, "same"))

    style = {"font.size": 9, "axes.edgecolor": hair, "axes.labelcolor": ink, "text.color": ink,
             "xtick.color": muted, "ytick.color": muted, "axes.grid": True, "grid.color": hair,
             "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
             "axes.titlesize": 10, "axes.titlelocation": "left", "legend.frameon": False}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(12, 4.4), layout="constrained")
        for n in order:
            ax.plot(t, 100 * rms(np.linalg.norm(r[f"{n}/pos"] - true, axis=1)), color=color[n], lw=lw[n])
            cov = r[f"{n}/pos_cov"]
            if np.all(np.isfinite(cov)):
                sd = np.sqrt(np.trace(cov, axis1=1, axis2=2))
                ax.plot(t, 100 * rms(sd), color=color[n], lw=min(lw[n], 1.6), ls=(0, (4, 2)))
        ax.axvline(T0, color=muted, lw=0.8, zorder=0)
        ax.text(T0 + 0.2, 0.97, "figure-eight starts, RMSE from here", transform=ax.get_xaxis_transform(),
                color=muted, va="top", fontsize=8)
        ax.set(xlabel="time t (s)", ylabel="position error (cm)", xlim=(t[0], t[-1]))
        ax.set_ylim(bottom=0)
        ax.set_title(title, fontweight="bold")
        stats = r["stats"]
        est = loop.estimators
        filters = [Line2D([], [], color=color[n], lw=lw[n], label=f"{getattr(est[n], 'label', n)} "
                          f"({getattr(est[n], 'measures', '')}): RMSE {100 * stats[n]['rmse']:.2f} cm")
                   for n in names]
        kinds = [Line2D([], [], color=ink, lw=1.4, label="actual error, RMS over 1 s"),
                 Line2D([], [], color=ink, lw=1.2, ls=(0, (4, 2)), label="predicted sd, √trace P")]
        fig.legend(handles=filters + kinds, loc="outside right upper")
    return fig


def fly_with(*filters, compare: Sequence[str] = ("kf", "ekf"), feedback: str | None = None,
             gps_std: float = 0.05, range_std: float = 0.05, accel_bias=None, ranges: bool = True):
    """Open the window with your filters under keys 1, 2, ... (the first in the loop) and the
    built-in ones named in `compare` after them. W takes off, P flies the figure-eight. With
    ranges=False the drone has no UWB ranges, and the window shows no anchors (for filters on the
    GPS alone)."""
    from dronelab.fly import open_window  # the window's libraries only when it opens

    open_window(_loop(filters, compare, feedback, None, gps_std, range_std, seed=0, accel_bias=accel_bias,
                      ranges=ranges))
