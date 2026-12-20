"""Fly the drone by keyboard (or gamepad), with live state estimation.

    uv run python -m dronelab.fly [--feedback kf] [--range-std 0.05]

The controller acts on the estimate of the selected filter, so switching sensors off or
selecting a worse filter changes how the drone flies. Every button in the window shows its key
and explains itself when the mouse is over it.
"""

from __future__ import annotations

import argparse
import time

import glfw
import numpy as np

import dronelab as dl
from dronelab import ui
from dronelab.flights import BUILTIN, CTRL_FREQ, builtin_filters, standard_sensors
from dronelab.ui import Button, Card
from dronelab.viewer import SceneDrawer, Window, blend_pose, status_card

KEYS = {
    glfw.KEY_0: "feedback:truth",
    glfw.KEY_G: "sensor:gps",
    glfw.KEY_U: "sensor:ranges",
    glfw.KEY_I: "sensor:imu",
    glfw.KEY_P: "autopilot",
    glfw.KEY_L: "race",
    glfw.KEY_R: "reset",
    glfw.KEY_V: "all",
    glfw.KEY_M: "readings",
    glfw.KEY_T: "trails",
    glfw.KEY_X: "target",
    glfw.KEY_C: "follow",
    glfw.KEY_H: "panels",
    glfw.KEY_SPACE: "pause",
}
CHARS = {"-": "slower", "+": "faster", "=": "faster"}  # as typed, so any keyboard layout works
SENSOR_KEYS = {"gps": "G", "ranges": "U", "imu": "I"}

ABOUT = {  # shown in the side panel while the mouse is over a button
    "feedback:truth": "The controller gets the true state, as if the drone knew exactly where it "
                      "is: the baseline for the filters.",
    "sensor:imu": "Accelerometer and gyroscope. All filters predict with the measured acceleration; "
                  "without it, with the commanded thrust and a model of the drone.",
    "autopilot": "Flies a figure-eight around the current position. Arrow keys or W, S take over.",
    "race": "Races laps through four gates with an upside-down loop, as fast as the thrust "
            "allows (about 3 m/s). Arrow keys or W, S take over.",
    "reset": "Back to the floor at the origin; the filters start again.",
    "all": "Draw every filter, or only the one the controller uses.",
    "readings": "Draw the latest GPS readings (red dots) and the ranges to the anchors (red lines).",
    "trails": "Draw the last 4 seconds of the true path (dark) and of the estimate.",
    "target": "Draw the reference the controller steers to (green ball), with its line to the floor.",
    "follow": "Keep the camera centred on the drone.",
    "panels": "Hide all panels for a clean view. H brings them back.",
    "pause": "Stop and continue the simulation.",
    "slower": "Slow motion, down to 1/16 of real time.",
    "faster": "Faster than real time, up to 4 times.",
}
FOLLOW_TAU = 0.1  # time constant of the camera following the drone, s
HELLO = ("Press W to take off, then fly with the arrow keys. P flies a figure-eight, L a race. "
         "Hover over a button on the right to see what it does.")


def build_loop(args) -> dl.ClosedLoop:
    drone = dl.DroneSim(ctrl_freq=CTRL_FREQ)
    sensors = standard_sensors(args.gps_std, args.range_std)
    estimators = builtin_filters(drone.dt, BUILTIN, gps_std=args.gps_std, range_std=args.range_std)
    return dl.ClosedLoop(drone, sensors, estimators, dl.PositionController(drone),
                         feedback=args.feedback)


def open_window(loop: dl.ClosedLoop):
    """Fly `loop` by keyboard until the window is closed."""
    window = Window(loop, title="dronelab: fly the Crazyflie")
    try:
        FlyApp(loop, window).run()
    finally:
        window.close()


def speed_text(speed: float) -> str:
    return f"{speed:g}×" if speed >= 1 else f"1/{1 / speed:g}×"


class FlyApp:
    def __init__(self, loop: dl.ClosedLoop, window: Window):
        self.loop, self.win = loop, window
        self.drawer = SceneDrawer(loop)
        self.win.decorate = self.drawer
        self.pilot = dl.StickPilot()
        self.autopilot: dl.Figure8 | dl.RaceCourse | None = None
        self.paused, self.speed, self.follow, self.show_panels = False, 1.0, True, True
        self.message, self.message_until = HELLO, time.perf_counter() + 12.0
        self._status_at = -1.0
        self._pending: str | None = None  # an autopilot switch asked for in the loop
        self.reset()

    def reset(self):
        self.loop.reset()
        self.pilot.reset(self.loop.state.pos, self.loop.state.yaw)
        self.drawer.reset()
        self.autopilot = self.drawer.course = None
        self._pending = None

    def say(self, text: str, seconds: float = 5.0):
        self.message, self.message_until = text, time.perf_counter() + seconds

    def label(self, name: str) -> str:
        return "true state" if name == "truth" else getattr(self.loop.estimators[name], "label", name)

    # -- input -------------------------------------------------------------------------------
    def sticks(self) -> np.ndarray:
        pad = self.win.gamepad_sticks()
        if pad is not None and np.any(pad):
            return pad
        down = self.win.is_down
        return np.array([
            down(glfw.KEY_UP) - down(glfw.KEY_DOWN),
            down(glfw.KEY_LEFT) - down(glfw.KEY_RIGHT),
            down(glfw.KEY_W) - down(glfw.KEY_S),
            down(glfw.KEY_A) - down(glfw.KEY_D),
        ], dtype=float)

    def held(self) -> frozenset[str]:
        keys = {"up": glfw.KEY_UP, "down": glfw.KEY_DOWN, "left": glfw.KEY_LEFT,
                "right": glfw.KEY_RIGHT, "w": glfw.KEY_W, "a": glfw.KEY_A, "s": glfw.KEY_S,
                "d": glfw.KEY_D}
        return frozenset(name for name, key in keys.items() if self.win.is_down(key))

    def on_event(self, event: int | str):
        """A key (GLFW code), a typed character ("char:+") or a clicked button's action."""
        if isinstance(event, int):
            names = list(self.loop.estimators)
            if glfw.KEY_1 <= event <= glfw.KEY_9 and event - glfw.KEY_1 < len(names):
                event = f"feedback:{names[event - glfw.KEY_1]}"
            else:
                event = KEYS.get(event)
        elif event.startswith("char:"):
            event = CHARS.get(event[5:])
        if event is not None:
            self.do(event)

    def acrobatic(self) -> bool:
        """In the loop: upside down, the 30° tilt limit of other flight modes cannot catch it."""
        return self.autopilot is not None and self.loop.ref.max_tilt is not None

    def do(self, action: str):
        loop, drawer = self.loop, self.drawer
        if action in ("autopilot", "race") and self.acrobatic():
            self._pending = action  # switch once out of the loop
            return
        if action.startswith("feedback:"):
            loop.feedback = action.split(":", 1)[1]
            self.say("The controller now gets the true state." if loop.feedback == "truth" else
                     f"{self.label(loop.feedback)} in the loop: the controller now flies on its estimate.")
        elif action.startswith("sensor:"):
            try:
                s = loop.sensor(action.split(":", 1)[1])
            except StopIteration:
                return
            s.enabled = not s.enabled
            if s.name == "imu":
                self.say("IMU on: the filters predict with the measured acceleration again." if s.enabled
                         else "IMU off: the filters now predict with the commanded thrust and a "
                              "model of the drone.")
            else:
                self.say(f"{s.label} on: the filters that use it correct their estimates again."
                         if s.enabled else f"{s.label} off: the filters that use it only integrate "
                                           "the IMU, and their 2σ region grows.")
        elif action == "autopilot":
            if isinstance(self.autopilot, dl.Figure8):
                self.manual()
            else:
                c = loop.ref.pos.copy()
                c[2] = max(c[2], 1.0)
                self.autopilot = dl.Figure8(center=c, t0=loop.t, yaw0=loop.ref.yaw)
                self.say("Autopilot: figure-eight. The arrow keys or W, S take over again.")
        elif action == "race":
            if isinstance(self.autopilot, dl.RaceCourse):
                self.manual()
            else:
                self.autopilot = dl.RaceCourse(t0=loop.t, start=loop.ref)
                self.say(f"Race: four gates and an upside-down loop, {self.autopilot.lap_time:.1f} s "
                         "a lap. The arrow keys or W, S take over again.", 8.0)
        if action in ("autopilot", "race"):
            drawer.course = self.autopilot
        elif action == "reset":
            self.reset()
            self.say("Reset. Press W to take off.")
        elif action == "pause":
            self.paused = not self.paused
            self.say("Paused. Space continues." if self.paused else "Running.", 2.0)
        elif action in ("slower", "faster"):
            self.speed = max(self.speed / 2, 1 / 16) if action == "slower" else min(self.speed * 2, 4.0)
            self.say(f"Simulation at {speed_text(self.speed)} real time.", 2.0)
        elif action == "follow":
            self.follow = not self.follow
            self.say("The camera follows the drone." if self.follow else "The camera stays put.", 2.0)
        elif action == "all":
            drawer.show_all = not drawer.show_all
            self.say("Showing all filters." if drawer.show_all else
                     "Showing only the filter the controller uses.", 2.0)
        elif action == "readings":
            drawer.show_measurements = not drawer.show_measurements
        elif action == "trails":
            drawer.show_trails = not drawer.show_trails
        elif action == "target":
            drawer.show_reference = not drawer.show_reference
        elif action == "panels":
            self.show_panels = not self.show_panels
        self._status_at = -1.0  # show the effect at once

    def manual(self):
        self.pilot.take_over(self.loop.ref)
        self.autopilot = self.drawer.course = None
        self.say("Manual flight.", 2.0)

    # -- panels ------------------------------------------------------------------------------
    def controls_card(self) -> Card:
        loop, drawer = self.loop, self.drawer
        card = Card(250, self.win.scale)
        card.heading("Controller uses")
        options = [Button("feedback:truth", "True state", "0", loop.feedback == "truth", ui.INK)]
        for i, name in enumerate(loop.estimators):
            options.append(Button(f"feedback:{name}", self.label(name), str(i + 1),
                                  loop.feedback == name, drawer.colors[name]))
        card.buttons(options)
        card.heading("Sensors")
        names = [s.name for s in loop.sensors]
        card.buttons([Button(f"sensor:{n}", loop.sensor(n).label, key, loop.sensor(n).enabled)
                      for n, key in SENSOR_KEYS.items() if n in names])
        card.heading("Flight")
        card.buttons([Button("autopilot", "Figure-eight", "P", isinstance(self.autopilot, dl.Figure8)),
                      Button("race", "Race", "L", isinstance(self.autopilot, dl.RaceCourse)),
                      Button("reset", "Reset", "R")], columns=2)
        card.heading("View")
        card.buttons([Button("all", "All filters", "V", drawer.show_all),
                      Button("readings", "Readings", "M", drawer.show_measurements),
                      Button("trails", "Trails", "T", drawer.show_trails),
                      Button("target", "Target", "X", drawer.show_reference),
                      Button("follow", "Follow", "C", self.follow),
                      Button("panels", "Hide panels", "H")], columns=2)
        card.heading("Simulation", right=speed_text(self.speed) + " real time")
        card.buttons([Button("pause", "Pause", "Space", self.paused)])
        card.buttons([Button("slower", "Slower", "-"), Button("faster", "Faster", "+")], columns=2)
        card.space(4)
        card.text(self.about(self.win.hover) or "Hover over a button to see what it does.",
                  muted=True, size=11.5)
        return card

    def about(self, action: str | None) -> str | None:
        if action is None:
            return None
        kind, _, name = action.partition(":")
        if kind == "feedback" and name in self.loop.estimators:
            est = self.loop.estimators[name]
            return getattr(est, "about", "") or f"The controller flies on the {name} estimate."
        if kind == "sensor" and name != "imu":
            return self.loop.sensor(name).about
        return ABOUT.get(action)

    def fly_card(self) -> Card:
        card = Card(250, self.win.scale)
        card.heading("Fly", right="arrows move relative to the view")
        card.keys(self.held())
        card.text("Mouse: drag to rotate, right-drag to pan, scroll to zoom. Esc quits.",
                  muted=True, size=10.5)
        return card

    def status_title(self) -> str:
        loop = self.loop
        mode = {dl.Figure8: "figure-eight", dl.RaceCourse: "race"}.get(type(self.autopilot), "manual")
        parts = [f"{loop.t:5.1f} s", mode, f"height {loop.state.pos[2]:.2f} m"]
        if self.paused:
            parts.append("paused")
        elif self.speed != 1:
            parts.append(speed_text(self.speed))
        return "  ·  ".join(parts)

    def update_panels(self, now: float):
        overlay = self.win.overlay
        if not self.show_panels:
            for name in ("controls", "fly", "status", "message"):
                overlay.set(name, None)
            hint = Card(130, self.win.scale)
            hint.buttons([Button("panels", "Show panels", "H")])
            overlay.set("hint", hint, "top-left")
            return
        overlay.set("hint", None)
        overlay.set("controls", self.controls_card(), "top-right")
        overlay.set("fly", self.fly_card(), "top-left")
        if now - self._status_at > 0.1:  # numbers at 10 Hz
            overlay.set("status", status_card(self.loop, self.drawer, self.status_title(),
                                              scale=self.win.scale), "bottom-left")
            self._status_at = now
        if now < self.message_until:
            msg = Card(min(440, self.win.size[0] - 2 * 330 - 60), self.win.scale, dark=True)
            msg.text(self.message, size=12.5)
            overlay.set("message", msg, "top-center")
        else:
            overlay.set("message", None)

    # -- main loop ---------------------------------------------------------------------------
    def step(self, sticks):
        loop = self.loop
        if self._pending is not None and not self.acrobatic():
            self.do(self._pending)
            self._pending = None
        if self.autopilot is not None and np.any(sticks[:3]) and not self.acrobatic():
            self.manual()  # in the loop, the sticks take over once out of it
        if self.autopilot is not None:
            ref = self.autopilot(loop.t)
        else:  # stick directions relative to the camera: "forward" is into the screen
            ref = self.pilot(sticks, loop.dt, frame_yaw=np.radians(self.win.cam.azimuth))
        loop.step(ref)
        self.drawer.record()

    def run(self, max_steps_per_frame=20, duration=None, on_frame=None):
        loop, last = self.loop, time.perf_counter()
        budget, start = 0.0, last
        frame = 1 / 60  # smoothed time between frames, s
        while not self.win.should_close():
            for event in self.win.pop_events():
                self.on_event(event)
            now = time.perf_counter()
            # Frames are shown at the display's steady refresh, but the loop reaches this point
            # at uneven times around it (e.g. 6 and 10.5 ms in turn at 120 Hz): advance by the
            # average frame time, which adds up to the same time and keeps the motion even
            frame += 0.1 * (now - last - frame)
            last = now
            if not self.paused:
                budget += frame * self.speed
            n = min(int(budget / loop.dt), max_steps_per_frame)
            budget = budget - n * loop.dt if n < max_steps_per_frame else 0.0  # drop lag
            sticks = self.sticks()
            for _ in range(n):
                self.step(sticks)
            # The frame falls between the last two steps: draw what moves in between, so that
            # the motion stays smooth although 100 Hz steps do not line up with the frames
            self.win.blend = self.drawer.blend = min(budget / loop.dt, 1.0)
            if self.follow:
                target = blend_pose(loop.prev, loop.state, self.win.blend)[0]
                lookat = self.win.cam.lookat
                lookat += (1 - np.exp(-frame / FOLLOW_TAU)) * (target - lookat)
            self.update_panels(now)
            self.win.draw()
            if on_frame is not None:
                on_frame(self)
            if duration is not None and now - start > duration:
                break


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--feedback", default="kf", choices=[*BUILTIN, "truth"],
                        help="filter in the loop (truth: the true state)")
    parser.add_argument("--gps-std", type=float, default=0.05, help="GPS noise [m]")
    parser.add_argument("--range-std", type=float, default=0.05, help="UWB range noise [m]")
    args = parser.parse_args(argv)

    open_window(build_loop(args))


if __name__ == "__main__":
    main()
