# dronelab: the quadcopter running example

A thin layer on the [Crazyflow](https://github.com/learnsyslab/crazyflow) simulator (TUM Learning Systems Lab, MIT licence) for the Numerics of ML lectures on filtering, state estimation, control and RL, and for the exercises. Crazyflow simulates a Crazyflie 2.1 Brushless: rigid body, motors and the onboard attitude controller. dronelab adds noisy sensors, plug-in estimators and controllers, an interactive 3D window to fly the drone by keyboard, and a recorder for slide videos.

```
true state -> sensors -> estimator -> belief -> controller -> [roll, pitch, yaw, thrust] -> Crazyflow
```

## Setup and quick start

```sh
uv sync                                          # Python 3.12, installs crazyflow 0.4.0 (JAX, MuJoCo)
uv run python -m dronelab.fly                    # interactive window
uv run python examples/compare_estimators.py     # headless: RMSE and predicted std per filter
uv run python examples/my_filter.py [--window]   # your own filter: test flight, or fly with it
uv run python examples/bias_filter.py [--window] # the exercise: estimate an accelerometer bias online
uv run python examples/record_video.py --feedback ekf --out ekf.mp4   # video + still for slides
```

`python -m dronelab.fly --help` lists the options (sensor noise, the filter in the loop). On start-up MuJoCo prints two harmless messages: `Failed to import warp`, because its optional NVIDIA GPU backend is not installed (dronelab doesn't use it), and a warning about attaching a spec with an empty prefix, which comes from how Crazyflow assembles the drone into the scene.

### The window

The panel on the right holds a button for everything besides flying, with its key next to the label; with the mouse over a button, the text at its bottom explains what it does. After each action a short message at the top says what changed, for example what a filter does once its sensor is off. Top left are the flight keys (lit while pressed), bottom left the error of each filter next to its 2σ and the legend.

| | |
|---|---|
| W / S, A / D | up, down; turn left, right (left hand) |
| Arrows | move forward, back, left, right, relative to the view: forward is into the screen (right hand) |
| P, L | autopilots: a figure-eight from the current position; race laps through four gates with an upside-down loop. Arrows or W, S take over again (in the loop, once out of it) |
| 0, 1, 2 | what the controller uses: the true state, `kf`, `ekf` (with `examples/my_filter.py --window`: your filter first, under 1) |
| G, U, I | GPS, UWB ranges, IMU on/off |
| V, M, T, X, C | all filters or only the one in the loop; sensor readings; trails; target (reference); camera follows the drone |
| Space, - / +, R, H, Esc | pause; slower, faster (1/16 to 4 times real time); reset; hide the panels; quit |
| Mouse | drag: rotate, right drag: pan, scroll: zoom |

A gamepad (mode 2: left stick height and yaw, right stick horizontal) is read when one is connected; this is untested.

In the scene: dark, the true path; green ball, the reference (X hides it); per filter (blue `kf`, orange `ekf`), the trail of its mean and a 2σ ellipsoid; red dots, the latest GPS readings; dark cubes on grey posts, the UWB anchors (grey when the ranges are off), with red lines for the ranges; on the floor, the drone's position and heading; with an autopilot on, its planned path as a faint green line and the race gates as dark frames. The colours follow the lecture figures (Tübingen palette).

Things to show in the lecture:
- Switch the GPS off (G) with `kf` in the loop: the ellipsoid grows while the filter integrates the IMU, and shrinks again when the sensor comes back.
- Compare filters on the same sensors (V), or fly on each of them (1, 2).
- Switch the IMU off (I): the filters then predict with the commanded thrust instead of the measured acceleration (the classic `B u` input), and the estimate gets noticeably worse.

Videos from `examples/record_video.py` carry the error and legend card as well (`--no-legend` leaves it out); `--course race` records the race instead of the figure-eight.

### The race

`RaceCourse` is a closed spline through four gates and a vertical loop of 0.6 m radius, about 16 m a lap and 7 s at up to 3 m/s. Its speed is planned once as a linear program in v² (the acceleration along the path is linear in v², and so are the limits): as fast as possible with the thrust within 24° of vertical outside the loop, at most 1.6 times the weight (the Crazyflie lifts about 1.9), and in the loop pointing at least partly towards its centre, which makes the drone fly the top upside down. The heading follows the path and keeps the loop's direction through it, so the drone pitches round nose first.

Two things make the loop flyable. In the loop the reference lifts the controller's 30° tilt limit (`Reference.max_tilt`), and the controller then builds the attitude from the heading's side axis, because the firmware's construction from the heading itself breaks down when the thrust points along the heading. And the reference carries the body rates of the attitude it implies (`Reference.ang_vel`), which go to the onboard attitude controller as feed-forward: with its default rate setpoint of zero, its damping term brakes every rotation, and it cannot swing the thrust round the top of the loop (more than 10 rad/s) in time. Switching autopilots or taking over with the sticks waits until the drone is out of the loop, since the tilt limit of the other modes cannot catch it upside down.

## Your own filter

`examples/my_filter.py` is the blueprint: a working extended Kalman filter on the UWB ranges in plain functions, which students change. They work on the mean `m` (6,) and covariance `P` (6, 6) of x = [p, v] and return the new ones:

```python
def predict(m, P, a, dt, accel_std):             # every 0.01 s; a: the IMU's acceleration, world frame
    ...
    return m, P

def update_ranges(m, P, r, anchors, range_std):  # when UWB ranges r (8,) arrived, 50 Hz
    ...                                          # linearised at the predicted mean
    return m, P

def update_gps(m, P, z, gps_std):                # when a GPS reading z (3,) arrived, 10 Hz (not used)
    ...
    return m, P

my_filter = dl.SimpleFilter(predict, update_ranges=update_ranges, name="my filter")
dl.test_flight(my_filter)   # figure-eight without a window: the errors, next to the built-in filters
dl.fly_with(my_filter)      # the window, with it under key 1 and in the loop
```

`SimpleFilter` does everything that is not filtering: it passes the attitude and body rates through to the controller, turns the IMU reading into the world-frame acceleration a = R(q) f + g (with the IMU off, the commanded thrust, and `accel_std` becomes `thrust_accel_std`), checks the shapes of what the functions return, and reports the belief, so the window draws its 2σ ellipsoid.

- **Which updates run.** Each update gets only its own sensor's readings, and only the updates passed to `SimpleFilter` are called: nothing switches to the ranges by itself. `update_gps` alone makes a Kalman filter on the GPS, `update_ranges` alone the extended Kalman filter, both together a filter that fuses the two.
- **The test flight** prints how each filter did in the figure-eight (from t = 3 s, after the take-off): the RMSE, maximum error, predicted sd √trace P, NEES (3 for a consistent filter) and the share of time the truth is inside the 2σ ellipsoid (74 % for a consistent filter). It plots each filter's error over time against its predicted sd; `save="errors.png"` (or `--save` in the script) writes the figure to a file.
- **More in the state**, e.g. an unknown parameter or a sensor bias: `extra=np.zeros(k)` and `extra_std` make x = [p, v, extra], with m (6 + k,) and P (6 + k, 6 + k). The test flight logs the extra entries' means and sds (`r["<name>/extra"]`, `r["<name>/extra_sd"]`).
- **A biased accelerometer:** with `accel_bias=(bx, by, bz)`, `test_flight` and `fly_with` make the acceleration the filters get off by b, in the world frame. `examples/bias_filter.py` is an exercise on it (Numerics of ML, sheet 11, Q2): estimate the bias online, as part of the state; it checks the solution and plots it.
- **Without the ranges:** `fly_with(..., ranges=False)` flies without the UWB ranges, for filters on the GPS alone; the window then shows no anchors.

For filters that are not Gaussian on [p, v], write the general interface below directly; `test_flight` and `fly_with` take any estimator.

## The interfaces

Conventions: world frame z up, gravity (0, 0, -9.81); quaternions (x, y, z, w), body to world; velocities in the world frame, body rates in the body frame. Control runs at 100 Hz, the simulation at 500 Hz.

- **`State`** (`pos`, `vel`, `quat`, `ang_vel`): the true state, and the mean of a belief.
- **`Belief`** (`mean: State`, optional `pos_cov` (3×3), `particles` (N×3), `weights`, `info`): what an estimator returns. The controller reads only `mean`; the window draws `pos_cov` as an ellipsoid and `particles` as a cloud.
- **Sensors** (`dronelab/sensors.py`): `IMU` (specific force and body rates, white noise and optional constant bias), `Attitude` (noisy quaternion from the onboard attitude estimator), `GPS` (position, 10 Hz), `Ranges` (UWB distances to 8 anchors, 50 Hz). Each has a `name`, a `rate` and an `enabled` flag; a new sensor only needs `measure(state, prev, dt) -> array`.
- **Estimators**: any object with `reset(x0: State) -> Belief` and `step(u, y) -> Belief`, where `u` is the last command and `y` maps sensor names to readings, or to `None` when a sensor delivered nothing this step.
- **`Reference`** (`pos`, `vel`, `acc`, `yaw`): where the controller should steer; for acrobatics also `max_tilt`, which lifts the controller's tilt limit, and `ang_vel`, body rates to feed forward.
- **Controllers**: any object with `reset()` and `__call__(belief, ref) -> [roll, pitch, yaw, thrust]` (rad, N), optionally followed by three body rates (rad/s) that `DroneSim` feeds forward to the onboard attitude controller.
- **`ClosedLoop`** runs the sensors, several estimators side by side and one controller; `feedback` names the estimator in the loop (or `"truth"`). `run(T)` returns the logged history as arrays.

A new estimator, for example one that takes the latest GPS reading as the position and finite differences of the readings as the velocity:

```python
import numpy as np
import dronelab as dl

class LastGPS:
    def __init__(self, dt):
        self.dt = dt

    def reset(self, x0):
        self.x = x0.copy()
        return dl.Belief(self.x.copy())

    def step(self, u, y):
        if y["gps"] is not None:
            p = y["gps"]
            self.x.vel = (p - self.x.pos) / (self.dt * 10)  # GPS readings arrive at 10 Hz
            self.x.pos = p
        if y["attitude"] is not None:
            self.x.quat = y["attitude"]
        return dl.Belief(self.x.copy())

drone = dl.DroneSim()
loop = dl.ClosedLoop(
    drone,
    sensors=[dl.IMU(), dl.Attitude(), dl.GPS()],
    estimators={"last": LastGPS(drone.dt)},
    controller=dl.PositionController(drone),
    reference=dl.Hover((0, 0, 1)),
    feedback="last",
)
r = loop.run(10.0)
print(np.abs(r["pos"][-100:, 2] - 1).mean())   # hover error of the last second
```

To fly such a filter interactively, `dl.fly_with(LastGPS(0.01))` opens the window with it under key 1 and in the loop, next to the built-in filters; `dl.test_flight(LastGPS(0.01))` runs the figure-eight test. Import `dronelab` before scipy: it switches on scipy's array API support, which the simulator needs (dronelab says so if scipy came first).

## The filters included

All of them estimate x = [p, v] in R⁶ and use the IMU as the input of the prediction: with the attitude q from the flight controller, a = R(q) f + g, so the prediction is linear, and the IMU noise enters as process noise. Without the IMU they predict with the commanded thrust, a = R(q) (0, 0, T/m) + g.

| | measurements | in the figure-eight of the test flight (`compare_estimators.py`) |
|---|---|---|
| `kf`, Kalman filter | GPS, 10 Hz, σ = 5 cm | RMSE 3.2 cm, predicted σ 3.4 cm, NEES 2.6 |
| `ekf`, extended Kalman filter | UWB ranges, 50 Hz, σ = 5 cm, linearised at the prediction | 1.2 cm, 1.4 cm, 2.1 |

Their code is in `dronelab/_builtin_filters.py`, which a filter of your own does not need; `dl.flights.builtin_filters` builds them by name. It also holds `srkf`, the Kalman filter in square-root form (a Cholesky factor of the covariance, updated by QR factorisations), which agrees with `kf` to round-off in the test flight and is not in the window.

## Changes to Crazyflow's defaults

- **Hover offset.** The firmware's Mellinger controller computes in PWM-scaled force units (gain k ≈ 1.6 for this drone), which Crazyflow 0.4.0's mass parameter does not account for, so the drone hovered 8 cm above its reference. `PositionController` passes mass/k, which removes the offset and keeps the tuned gains.
- **Limits.** `PositionController` limits the tilt to 30° and the thrust to 0.25 to 2.5 times hover. Without this, a poor estimate made the controller command a flip with negative thrust.

## Limitations and next steps

- Crazyflow's onboard attitude controller uses the true attitude and body rates; only the position loop runs on estimates.
- No wind or other disturbances yet. Crazyflow has a disturbance plugin (`examples/plugins/disturbance.py` in its repository) that could be added.
- Natural extensions for the lecture: joint state and mass estimation (the thrust model above, with unknown m), a UKF, multimodality with fewer anchors, and RL with Crazyflow's Gymnasium environments or `ClosedLoop` as the environment.

## Licence

MIT, see [LICENSE](LICENSE). Crazyflow, which dronelab builds on, is MIT-licensed as well.
