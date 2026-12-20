"""Reference generators: fixed hover point, figure-eight, race course, and a pilot driven by sticks
or keys."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from dronelab.core import Reference, attitude_from_side


class Hover:
    def __init__(self, pos=(0.0, 0.0, 1.0), yaw=0.0):
        self.pos, self.yaw = np.asarray(pos, dtype=float), yaw

    def __call__(self, t: float) -> Reference:
        return Reference(self.pos.copy(), yaw=self.yaw)


class Figure8:
    """Lemniscate in the horizontal plane through `center`, with exact velocity and acceleration.

    It starts at `center` after a smooth ramp-up of `ramp` seconds, so it can be engaged from
    hover without a jump in the reference. The heading follows the path's tangent, so the drone
    faces where it flies; during the ramp it turns smoothly there from the initial heading `yaw0`.
    """

    def __init__(self, center=(0.0, 0.0, 1.0), size=(1.0, 0.5), period=8.0, ramp=2.0, t0=0.0,
                 yaw0=0.0):
        self.center = np.asarray(center, dtype=float)
        self.size, self.omega, self.ramp, self.t0 = np.asarray(size), 2 * np.pi / period, ramp, t0
        ax, ay = self.size
        phi = np.linspace(0, 2 * np.pi, 200)
        self.path = self.center + np.column_stack([ax * np.sin(phi), ay * np.sin(2 * phi), 0 * phi])
        # Heading offset at the start (tangent at phi = 0 is (ax, 2 ay)), wrapped to (-pi, pi]
        self.yaw_offset = (yaw0 - np.arctan2(2 * ay, ax) + np.pi) % (2 * np.pi) - np.pi

    def __call__(self, t: float) -> Reference:
        # Phase phi(t) accelerates smoothly from rest to omega over the ramp
        s = t - self.t0
        if s < self.ramp:
            phi = self.omega * s**2 / (2 * self.ramp)
            dphi, ddphi = self.omega * s / self.ramp, self.omega / self.ramp
        else:
            phi = self.omega * (s - self.ramp / 2)
            dphi, ddphi = self.omega, 0.0
        if s < 0:
            phi = dphi = ddphi = 0.0
        ax, ay = self.size
        p = np.array([ax * np.sin(phi), ay * np.sin(2 * phi), 0.0])
        dp = np.array([ax * np.cos(phi), 2 * ay * np.cos(2 * phi), 0.0])  # d/dphi
        d2p = np.array([-ax * np.sin(phi), -4 * ay * np.sin(2 * phi), 0.0])
        # Face along the tangent dp, which never vanishes, so the heading is defined even at
        # rest. The offset from yaw0 fades out with a smoothstep over the ramp.
        x = np.clip(s / self.ramp, 0.0, 1.0) if self.ramp > 0 else 1.0
        yaw = np.arctan2(dp[1], dp[0]) + (1 - x * x * (3 - 2 * x)) * self.yaw_offset
        yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
        return Reference(self.center + p, dp * dphi, d2p * dphi**2 + dp * ddphi, yaw)


class StickPilot:
    """Position-hold flight mode: sticks command velocities, the reference integrates them.

    sticks = (forward, left, up, yaw_left), each in [-1, 1], forward/left relative to the
    current heading, or to another direction `frame_yaw` (e.g. the camera's, so that "forward"
    is into the screen). Velocities follow the sticks with time constant `tau`, which keeps the
    reference smooth enough for the position controller.
    """

    def __init__(self, v_max=1.0, vz_max=0.6, yaw_rate_max=1.5, tau=0.25, z_max=2.8):
        self.v_max, self.vz_max, self.yaw_rate_max = v_max, vz_max, yaw_rate_max
        self.tau, self.z_max = tau, z_max
        self.reset()

    def reset(self, pos=(0.0, 0.0, 0.0), yaw=0.0):
        self.pos, self.yaw = np.array(pos, dtype=float), yaw
        self.vel = np.zeros(3)
        self.acc = np.zeros(3)

    def take_over(self, ref: Reference):
        """Continue from another reference (e.g. when the autopilot is switched off)."""
        self.pos, self.vel, self.acc, self.yaw = ref.pos.copy(), ref.vel.copy(), np.zeros(3), ref.yaw

    def __call__(self, sticks, dt: float, frame_yaw: float | None = None) -> Reference:
        fwd, left, up, yaw_cmd = np.clip(sticks, -1, 1)
        frame_yaw = self.yaw if frame_yaw is None else frame_yaw
        c, s = np.cos(frame_yaw), np.sin(frame_yaw)
        v_des = np.array([
            self.v_max * (c * fwd - s * left),
            self.v_max * (s * fwd + c * left),
            self.vz_max * up,
        ])
        alpha = dt / (self.tau + dt)
        vel = self.vel + alpha * (v_des - self.vel)
        self.acc, self.vel = (vel - self.vel) / dt, vel
        self.pos = self.pos + dt * self.vel
        if not 0.0 <= self.pos[2] <= self.z_max:  # floor and ceiling
            self.pos[2] = np.clip(self.pos[2], 0.0, self.z_max)
            self.vel[2] = self.acc[2] = 0.0
        self.yaw = (self.yaw + dt * self.yaw_rate_max * yaw_cmd + np.pi) % (2 * np.pi) - np.pi
        return Reference(self.pos.copy(), self.vel.copy(), self.acc.copy(), self.yaw)


def _course():
    """The default race course: four gates and a vertical loop in the 5 m x 5 m x 3 m room.

    A counterclockwise lap seen from above. On the south straight the drone passes gate 1, flies
    a loop of 0.6 m radius with gate 2 at its top (shifted sideways by 0.3 m like a corkscrew, so
    that the path does not cross itself), climbs to gate 3 in the north, dives through gate 4 and
    turns back onto the straight. Returns the waypoints, which of them belong to the loop, and
    the indices of the gates.
    """
    before = [(-1.2, -1.5, 1.0), (-0.3, -1.5, 0.95)]
    theta = np.radians(np.arange(0, 361, 45))
    r, cx, cz = 0.6, 0.6, 1.55
    loop = np.column_stack([cx + r * np.sin(theta), np.linspace(-1.65, -1.35, len(theta)),
                            cz - r * np.cos(theta)])
    after = [(1.5, -1.2, 1.1), (1.9, -0.3, 1.4), (1.6, 0.8, 1.8), (0.8, 1.5, 2.0),
             (-0.3, 1.6, 1.4), (-1.2, 1.3, 0.7), (-1.8, 0.4, 0.8), (-1.8, -0.7, 0.9),
             (-1.6, -1.3, 1.0)]
    points = np.vstack([before, loop, after])
    in_loop = np.zeros(len(points), dtype=bool)
    in_loop[len(before):len(before) + len(loop)] = True
    gates = [1, len(before) + 4, len(before) + len(loop) + 3, len(before) + len(loop) + 5]
    return points, in_loop, gates


class RaceCourse:
    """A closed race course through gates with an upside-down loop, flown lap after lap.

    The path is a periodic cubic spline through the waypoints. The speed along it is planned
    once, as a linear program over v^2 at about every 1.5 cm (the acceleration along the path
    is linear in v^2, so are the limits below), maximising the speed everywhere:
    - outside the loop the thrust tilts at most `max_tilt`, inside the PositionController's 30°,
      and stays between `f_min` and `f_max` times the weight;
    - in the loop the thrust may point anywhere, up to `f_max` times the weight, but at least
      `f_in` times the weight of it towards the loop's centre. At the top this means upside
      down, which takes v^2 / r >= (1 + f_in) g there: 2.8 m/s for the 0.6 m radius;
    - the acceleration along the path changes by at most `jerk` per metre, and v <= `v_max`.
    The default f_max leaves the Crazyflie, which lifts about 1.9 times its weight, a margin.

    The heading follows the path; through the loop it keeps the loop's direction, so the drone
    pitches round it nose first. There the reference lifts the controller's tilt limit
    (`Reference.max_tilt`), which also makes the controller build the attitude in a way that
    works upside down (see PositionController). All along the course the reference carries the
    body rates of the attitude it implies, so the onboard controller turns with the path instead
    of braking: without them it cannot swing the thrust round the top of the loop in time.

    From `start` (where the reference is now, with its velocity and acceleration) a lead-in
    joins the course where that is quickest without leaving the room, smoothly in position,
    velocity, acceleration and heading.
    """

    def __init__(self, t0=0.0, start: Reference | None = None, course=None, v_max=3.0,
                 max_tilt=24 * np.pi / 180, f_min=0.35, f_max=1.6, f_in=0.3, jerk=8.0,
                 n=1000):
        points, in_loop, gate_ids = _course() if course is None else course
        self.t0, self.gate_size = t0, 0.6  # gates are drawn 0.6 m wide
        knots = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        knots = np.append(knots, knots[-1] + np.linalg.norm(points[0] - points[-1]))
        self._spline = spline = CubicSpline(knots, np.vstack([points, points[:1]]), bc_type="periodic")

        # Arc length s along the spline parameter u, then n + 1 samples evenly spaced in s
        u = np.linspace(0.0, knots[-1], 20001)
        speed_u = np.linalg.norm(spline(u, 1), axis=1)
        s = np.concatenate([[0.0], np.cumsum(0.5 * (speed_u[1:] + speed_u[:-1]) * np.diff(u))])
        self.length = s[-1]
        self._s = np.linspace(0.0, self.length, n + 1)
        self._u = np.interp(self._s, s, u)
        tangent, curv = _frame(spline, self._u)
        ds = self.length / n
        s_knots = np.interp(knots[:-1], u, s)
        loop_ids = np.flatnonzero(in_loop)
        first, last = s_knots[loop_ids[0]], s_knots[loop_ids[-1]]
        loop = (self._s >= first) & (self._s <= last)

        w = _plan_speed(tangent[:-1], curv[:-1], loop[:-1], ds, v_max, max_tilt, f_min, f_max,
                        f_in, jerk)
        w = np.append(w, w[0])
        self._v = np.sqrt(w)
        self._at = np.diff(w) / (2 * ds)  # along the path, between samples
        self._t = np.concatenate([[0.0], np.cumsum(ds / (0.5 * (self._v[1:] + self._v[:-1])))])
        self.lap_time = self._t[-1]

        # Heading along the path, and the loop's direction through the loop; smoothed twice
        heading = np.arctan2(tangent[:, 1], tangent[:, 0])
        heading[loop] = np.interp(first, self._s, heading)
        k = max(1, int(0.3 / ds))
        c = _circular_mean(_circular_mean(np.cos(heading[:-1]), k), k)
        sn = _circular_mean(_circular_mean(np.sin(heading[:-1]), k), k)
        self._cos, self._sin = np.append(c, c[0]), np.append(sn, sn[0])
        self._free = (self._s >= first - 0.3) & (self._s <= last + 0.3)  # no tilt limit here

        self.path = spline(np.linspace(0, knots[-1], 300))  # for drawing
        self.gates = []  # (centre, rotation with columns (through, side, up)), standing upright
        for i in gate_ids:
            through = _frame(spline, np.array([knots[i]]))[0][0] * [1.0, 1.0, 0.0]
            through /= np.linalg.norm(through)
            up = np.array([0.0, 0.0, 1.0])
            self.gates.append((points[i], np.column_stack([through, np.cross(up, through), up])))

        self._lead_in(Reference(np.array([0.0, 0.0, 1.0])) if start is None else start)

    def _at_time(self, tc: float, h=0.005) -> Reference:
        """The course at course time tc, with the body rates of the attitude it implies."""
        before, ref, after = (self._at_s(float(np.interp((tc + d) % self.lap_time, self._t, self._s)))
                              for d in (-h, 0.0, h))
        rots = [attitude_from_side(_unit(r.acc + [0.0, 0.0, 9.81]), r.yaw) for r in (before, after)]
        if rots[0] is not None and rots[1] is not None:
            ref.ang_vel = Rotation.from_matrix(rots[0].T @ rots[1]).as_rotvec() / (2 * h)
        return ref

    def _at_s(self, s: float) -> Reference:
        u = np.interp(s, self._s, self._u)
        tangent, curv = (x[0] for x in _frame(self._spline, np.array([u])))
        v = np.interp(s, self._s, self._v)
        at = np.interp(s, 0.5 * (self._s[1:] + self._s[:-1]), self._at, period=self.length)
        yaw = np.arctan2(np.interp(s, self._s, self._sin), np.interp(s, self._s, self._cos))
        i = min(int(round(s / self.length * (len(self._s) - 1))), len(self._s) - 1)
        return Reference(self._spline(u), v * tangent, v**2 * curv + at * tangent, float(yaw),
                         max_tilt=np.pi if self._free[i] else None)

    def _lead_in(self, start: Reference, room=(2.2, 2.2, 0.3, 2.6)):
        """Quintic from `start` onto the course: the quickest join that stays gentle and in the room.

        Tries joins every 0.25 m along the course and durations from 1.5 s up; the gentle ones
        accelerate at most 3 m/s^2 in each of the horizontal and vertical directions. The room
        is widened to include the start (e.g. on the floor); failing all, it takes 8 s.
        """
        lo = np.minimum([-room[0], -room[1], room[2]], start.pos)
        hi = np.maximum([room[0], room[1], room[3]], start.pos)
        best = None
        tau = np.linspace(0.0, 1.0, 60)
        for s in np.arange(0.0, self.length, 0.25):
            end = self._at_time(float(np.interp(s, self._s, self._t)))
            for T in np.arange(1.5, 8.0, 0.25):
                if best is not None and T >= best[0]:
                    break
                coef = _quintic(start, end, T)
                p, _, a = _poly_eval(coef, T * tau)
                if (np.max(np.linalg.norm(a[:, :2], axis=1)) <= 3.0
                        and np.max(np.abs(a[:, 2])) <= 3.0
                        and np.all((p >= lo) & (p <= hi))):
                    best = (T, s, coef, end)
                    break
        if best is None:
            end = self._at_time(0.0)
            best = (8.0, 0.0, _quintic(start, end, 8.0), end)
        self.lead_time, s, self._coef, end = best
        self._t_join = float(np.interp(s, self._s, self._t))  # course time at the join
        self._yaw_offset = (start.yaw - end.yaw + np.pi) % (2 * np.pi) - np.pi
        self._yaw_end = end.yaw

    def __call__(self, t: float) -> Reference:
        tau = max(t - self.t0, 0.0)
        if tau < self.lead_time:
            p, v, a = (x[0] for x in _poly_eval(self._coef, np.array([tau])))
            x = tau / self.lead_time
            yaw = self._yaw_end + (1 - x * x * (3 - 2 * x)) * self._yaw_offset
            return Reference(p, v, a, float((yaw + np.pi) % (2 * np.pi) - np.pi))
        return self._at_time(tau - self.lead_time + self._t_join)


def _unit(x):
    return x / np.linalg.norm(x)


def _frame(spline, u):
    """Unit tangent and curvature vector d^2p/ds^2 of a spline at parameters u."""
    d1, d2 = spline(u, 1), spline(u, 2)
    speed = np.linalg.norm(d1, axis=1, keepdims=True)
    tangent = d1 / speed
    return tangent, (d2 - np.sum(d2 * tangent, axis=1, keepdims=True) * tangent) / speed**2


def _plan_speed(tangent, curv, loop, ds, v_max, max_tilt, f_min, f_max, f_in, jerk):
    """w = v^2 at n samples of a closed path, ds apart: the linear program in RaceCourse.

    The specific thrust at sample i is f_i = w_i curv_i + a_i tangent_i + g with the acceleration
    along the path a_i = (w_{i+1} - w_i) / (2 ds); every limit has the form d . f_i <= b.
    """
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    n, g = len(tangent), np.array([0.0, 0.0, 9.81])
    rows, cols, vals, rhs = [], [], [], []

    def limit(idx, d, b):
        """d . f_i <= b for the samples idx, with directions d (len(idx), 3)."""
        r0 = len(rhs)
        dc, dt = np.sum(d * curv[idx], axis=1), np.sum(d * tangent[idx], axis=1) / (2 * ds)
        r = r0 + np.arange(len(idx))
        rows.extend([r, r])
        cols.extend([idx, (idx + 1) % n])
        vals.extend([dc - dt, dt])
        rhs.extend(np.broadcast_to(b, len(idx)) - d @ g)

    out, inside = np.flatnonzero(~loop), np.flatnonzero(loop)
    for phi in np.linspace(0, 2 * np.pi, 16, endpoint=False):  # tilt cone, as 16 planes
        limit(out, np.tile([np.cos(phi), np.sin(phi), -np.tan(max_tilt)], (len(out), 1)), 0.0)
    limit(out, np.tile([0.0, 0.0, -1.0], (len(out), 1)), -f_min * g[2])
    limit(out, np.tile([0.0, 0.0, 1.0], (len(out), 1)), f_max * g[2] * np.cos(max_tilt))
    k = np.arange(64) + 0.5  # |f| <= f_max g in the loop, as 64 planes (Fibonacci sphere)
    z, a = 1 - 2 * k / 64, np.pi * (1 + 5**0.5) * k
    for d in np.column_stack([np.sqrt(1 - z**2) * np.cos(a), np.sqrt(1 - z**2) * np.sin(a), z]):
        limit(inside, np.tile(d, (len(inside), 1)), f_max * g[2])
    centre = curv[inside] / np.linalg.norm(curv[inside], axis=1, keepdims=True)
    limit(inside, -centre, -f_in * g[2])
    # |a_{i+1} - a_i| <= jerk ds, i.e. |w_{i+2} - 2 w_{i+1} + w_i| <= 2 jerk ds^2
    i = np.arange(n)
    for sign in (1.0, -1.0):
        r = len(rhs) + i
        rows.extend([r, r, r])
        cols.extend([i, (i + 1) % n, (i + 2) % n])
        vals.extend([sign * np.ones(n), -2 * sign * np.ones(n), sign * np.ones(n)])
        rhs.extend(np.full(n, 2 * jerk * ds**2))

    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(len(rhs), n)).tocsr()
    res = linprog(-np.ones(n), A_ub=A, b_ub=np.array(rhs), bounds=(0.05, v_max**2), method="highs")
    if res.status != 0:
        raise ValueError(f"no speed profile satisfies the limits: {res.message}")
    return res.x


def _circular_mean(x, w):
    idx = (np.arange(len(x))[:, None] + np.arange(-(w // 2), w // 2 + 1)) % len(x)
    return x[idx].mean(axis=1)


def _quintic(start: Reference, end: Reference, T: float) -> np.ndarray:
    """Coefficients (6, 3) of the quintic matching position, velocity, acceleration at 0 and T."""
    A = np.array([
        [1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 2, 0, 0, 0],
        [1, T, T**2, T**3, T**4, T**5], [0, 1, 2 * T, 3 * T**2, 4 * T**3, 5 * T**4],
        [0, 0, 2, 6 * T, 12 * T**2, 20 * T**3],
    ], dtype=float)
    b = np.vstack([start.pos, start.vel, start.acc, end.pos, end.vel, end.acc])
    return np.linalg.solve(A, b)


def _poly_eval(coef, tau):
    k = np.arange(6)
    p = (tau[:, None] ** k) @ coef
    v = (k[1:] * tau[:, None] ** (k[1:] - 1)) @ coef[1:]
    a = (k[2:] * (k[2:] - 1) * tau[:, None] ** (k[2:] - 2)) @ coef[2:]
    return p, v, a
