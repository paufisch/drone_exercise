"""3D views of a ClosedLoop: an interactive GLFW window and an offscreen recorder for videos.

Both plug into Crazyflow's `Sim.render()`, which copies the simulated state into MuJoCo (pose,
spinning propellers) and then calls `viewer.render()`; on top of the MuJoCo scene, `SceneDrawer`
draws the reference, trails, beliefs (covariance ellipsoids, particle clouds) and sensor readings.
"""

from __future__ import annotations

from collections import deque

import glfw
import mujoco
import numpy as np
from OpenGL import GL

from dronelab import ui
from dronelab.core import State
from dronelab.loop import ClosedLoop

GEOM = mujoco.mjtGeom
DOT = 0.01  # radius of the dots for the reference and the estimates' means, m


def tint(color, alpha=1.0):
    """0-255 RGB (as in dronelab.ui) to the 0-1 RGBA that MuJoCo expects."""
    return (*(c / 255 for c in color), alpha)


def add_geom(scn, kind, size, pos, mat=None, rgba=(1, 1, 1, 1)):
    """Append a decorative geom to a MuJoCo scene (silently skipped when the scene is full)."""
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    mat = np.eye(3) if mat is None else mat
    mujoco.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(pos, float),
                        np.asarray(mat, float).ravel(), np.asarray(rgba, np.float32))
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scn.ngeom += 1
    return g


def add_line(scn, p0, p1, width=2.0, rgba=(1, 1, 1, 1), kind=GEOM.mjGEOM_LINE):
    g = add_geom(scn, kind, np.zeros(3), np.zeros(3), rgba=rgba)
    if g is not None:
        mujoco.mjv_connector(g, kind, width, np.asarray(p0, float), np.asarray(p1, float))
    return g


def lerp(a, b, s: float):
    """a + s (b - a); `a` None means there is nothing to blend from."""
    return b if a is None or s >= 1.0 else a + s * (b - a)


def blend_pose(prev: State, now: State, s: float) -> tuple[np.ndarray, np.ndarray]:
    """Position and quaternion (x, y, z, w) a fraction `s` of the way from `prev` to `now`."""
    q0, q1 = prev.quat, now.quat
    if np.dot(q0, q1) < 0:  # q and -q are the same rotation: take the short way
        q1 = -q1
    q = lerp(q0, q1, s)
    return lerp(prev.pos, now.pos, s), q / np.linalg.norm(q)


def add_ellipsoid(scn, mean, cov, nsigma=2.0, rgba=(1, 1, 1, 0.3)):
    vals, vecs = np.linalg.eigh(0.5 * (cov + cov.T))
    if np.linalg.det(vecs) < 0:
        vecs[:, 0] = -vecs[:, 0]
    radii = nsigma * np.sqrt(np.maximum(vals, 1e-10))
    add_geom(scn, GEOM.mjGEOM_ELLIPSOID, radii, mean, vecs, rgba)


class SceneDrawer:
    """Draws the state of a ClosedLoop into a scene. Call `record()` after every loop step.

    Colours follow the lecture figures: the truth in dark grey, measurements in red, the
    reference in green, and one colour per estimator (see `colors`).

    The loop advances in control steps (100 Hz), the screen in frames (often 60 or 120 Hz), so
    a frame usually falls between two steps. `blend` says where: what moves is drawn that
    fraction of the way from the previous step to the latest, which keeps the motion smooth
    when the camera is close. With the default 1.0 it is drawn at the latest step.
    """

    def __init__(self, loop: ClosedLoop, trail_seconds=4.0, max_particles=400, nsigma=2.0):
        self.loop, self.max_particles, self.nsigma = loop, max_particles, nsigma
        self.colors = {name: ui.PALETTE[i % len(ui.PALETTE)] for i, name in enumerate(loop.estimators)}
        self.colors["truth"] = ui.INK
        self._every = 2  # trail sample every 2 control steps
        self._trail_len = int(trail_seconds * loop.drone.ctrl_freq / self._every)
        self.show_all = False  # all estimators, or only the one in the loop
        self.show_measurements = True
        self.show_trails = True
        self.show_reference = True
        self.course = None  # the autopilot flying, to draw its path (and gates, if it has any)
        self.blend = 1.0
        self.reset()

    def reset(self):
        self.trails = {k: deque(maxlen=self._trail_len) for k in ["truth", *self.loop.estimators]}
        self.gps_readings = deque(maxlen=6)  # the latest, drawn as red dots
        self._k = 0
        self._prev, self._now = None, self._snapshot()

    def _snapshot(self):
        """What `blend` interpolates, besides the drone: the reference and the beliefs."""
        beliefs = {name: (b.mean.pos.copy(), None if b.pos_cov is None else b.pos_cov.copy())
                   for name, b in self.loop.beliefs.items()}
        return self.loop.ref.pos.copy(), beliefs

    def record(self):
        loop = self.loop
        self._prev, self._now = self._now, self._snapshot()
        if self._k % self._every == 0:
            self.trails["truth"].append(loop.prev.pos.copy())
            for name, b in loop.beliefs.items():
                self.trails[name].append(b.mean.pos.copy())
        self._k += 1
        if loop.y.get("gps") is not None:
            self.gps_readings.append(loop.y["gps"].copy())

    def shown(self) -> list[str]:
        if self.show_all:
            return list(self.loop.estimators)
        return [] if self.loop.feedback == "truth" else [self.loop.feedback]

    def icon(self, name: str) -> str:
        """Legend icon of an estimator: its particles or its ellipsoid."""
        return "particles" if self.loop.beliefs[name].particles is not None else "ellipse"

    def __call__(self, scn):
        self._room(scn)
        self._drone_marker(scn)
        if self.course is not None:
            self._course(scn)
        if self.show_reference:
            self._reference(scn)
        if self.show_trails:
            head = lerp(self.loop.prev.pos, self.loop.state.pos, self.blend)
            self._trail(scn, "truth", alpha=0.85, width=2.5, head=head)
        for name in self.shown():
            self._belief(scn, name)
        if self.show_measurements:
            self._measurements(scn)

    def _room(self, scn):
        """UWB anchors as dark cubes on thin posts, which also outline the room."""
        try:
            sensor = self.loop.sensor("ranges")
        except StopIteration:
            return
        color = tint(ui.INK if sensor.enabled else ui.FAINT)
        anchors = sensor.anchors
        for a in anchors:
            add_geom(scn, GEOM.mjGEOM_BOX, [0.035] * 3, a, rgba=color)
        for i, a in enumerate(anchors):  # posts between anchors stacked at the same x, y
            for b in anchors[i + 1:]:
                if np.allclose(a[:2], b[:2]):
                    add_line(scn, a, b, 1.5, tint(ui.FAINT, 0.7))

    def _drone_marker(self, scn):
        """Height line and a disc with the heading on the floor below the drone."""
        pos, quat = blend_pose(self.loop.prev, self.loop.state, self.blend)
        add_line(scn, pos, [pos[0], pos[1], 0.0], 1.0, tint(ui.INK, 0.35))
        floor = np.array([pos[0], pos[1], 0.002])
        # a cylinder's size is (radius, half-height)
        add_geom(scn, GEOM.mjGEOM_CYLINDER, [0.07, 0.001, 0.0], floor, rgba=tint(ui.INK, 0.12))
        yaw = State(pos, np.zeros(3), quat, np.zeros(3)).yaw
        heading = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        add_line(scn, floor, floor + 0.11 * heading, 3.0, tint(ui.INK, 0.6))

    def _reference(self, scn):
        ref = lerp(self._prev and self._prev[0], self.loop.ref.pos, self.blend)
        add_geom(scn, GEOM.mjGEOM_SPHERE, [DOT] * 3, ref, rgba=tint(ui.GREEN, 0.9))
        add_line(scn, ref, [ref[0], ref[1], 0.0], 1.0, tint(ui.GREEN, 0.5))
        add_geom(scn, GEOM.mjGEOM_CYLINDER, [0.03, 0.001, 0.0], [ref[0], ref[1], 0.003],
                 rgba=tint(ui.GREEN, 0.5))

    def _course(self, scn):
        """Gates as dark square frames, and the planned path as a faint green line."""
        h = 0.5 * getattr(self.course, "gate_size", 0.6)
        for centre, rot in getattr(self.course, "gates", []):
            side, up = h * rot[:, 1], h * rot[:, 2]
            corners = [centre + a * side + b * up for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
            for p0, p1 in zip(corners, corners[1:] + corners[:1], strict=True):
                add_line(scn, p0, p1, 0.012, tint(ui.INK, 0.9), kind=GEOM.mjGEOM_CAPSULE)
        if self.show_reference:
            path = self.course.path
            for p0, p1 in zip(path, np.roll(path, -1, axis=0), strict=True):
                add_line(scn, p0, p1, 1.5, tint(ui.GREEN, 0.35))

    def _trail(self, scn, name, alpha, width=2.0, head=None):
        """The recorded samples, joined to the point drawn now (`head`) if one is given."""
        pts = list(self.trails[name])
        if head is not None and pts:
            pts.append(head)
        c = self.colors[name]
        for p0, p1 in zip(pts[:-1], pts[1:], strict=True):
            add_line(scn, p0, p1, width, tint(c, alpha))

    def _belief(self, scn, name):
        b, c = self.loop.beliefs[name], self.colors[name]
        mean, cov = b.mean.pos, b.pos_cov
        prev = self._prev[1].get(name) if self._prev else None
        if prev is not None:
            mean = lerp(prev[0], mean, self.blend)
            if cov is not None and prev[1] is not None:
                cov = lerp(prev[1], cov, self.blend)
        if self.show_trails:
            self._trail(scn, name, alpha=0.9, head=mean)
        add_geom(scn, GEOM.mjGEOM_SPHERE, [DOT] * 3, mean, rgba=tint(c))
        if b.particles is not None:
            # The particles of the latest step, moved along with the blended mean
            shift = mean - b.mean.pos
            stride = max(1, len(b.particles) // self.max_particles)
            for p in b.particles[::stride]:
                add_geom(scn, GEOM.mjGEOM_SPHERE, [0.004] * 3, p + shift, rgba=tint(c, 0.6))
        elif cov is not None:
            add_ellipsoid(scn, mean, cov, self.nsigma, tint(c, 0.28))

    def _measurements(self, scn):
        loop = self.loop
        pos = lerp(loop.prev.pos, loop.state.pos, self.blend)
        for s in loop.sensors:
            if s.name == "ranges" and s.enabled:
                for a in s.anchors:
                    add_line(scn, pos, a, 1.0, tint(ui.RED, 0.22))
            if s.name == "gps" and s.enabled:
                for i, p in enumerate(self.gps_readings):
                    alpha = 0.25 + 0.75 * (i + 1) / len(self.gps_readings)
                    add_geom(scn, GEOM.mjGEOM_SPHERE, [0.011] * 3, p, rgba=tint(ui.RED, alpha))


def status_card(loop: ClosedLoop, drawer: SceneDrawer, title: str, width=330, scale=1.0) -> ui.Card:
    """Estimation errors of all filters next to their 2-sigma, and the legend of the scene."""
    card = ui.Card(width, scale)
    card.text(title, bold=True)
    card.heading("Position estimates", right="error         2σ   ")
    for name, est in loop.estimators.items():
        b = loop.beliefs[name]
        err = float(np.linalg.norm(b.mean.pos - loop.state.pos))
        sd = float(np.sqrt(np.trace(b.pos_cov))) if b.pos_cov is not None else float("nan")
        card.estimate(drawer.colors[name], drawer.icon(name), getattr(est, "label", name),
                      getattr(est, "measures", ""), err, sd, name == loop.feedback)
    card.heading("In the scene")
    card.legend([
        ("line", ui.INK, "true path"),
        *([("dot", ui.GREEN, "reference (target)")] if drawer.show_reference else []),
        *([("thin", ui.GREEN, "planned path")] if drawer.show_reference and drawer.course else []),
        *([("line", ui.INK, "race gate")] if getattr(drawer.course, "gates", None) else []),
        ("dot", ui.RED, "GPS reading"),
        *([("thin", ui.RED, "UWB range"), ("cube", ui.INK, "UWB anchor")]
          if any(s.name == "ranges" for s in loop.sensors) else []),
        ("ellipse", ui.FAINT, "2σ region"),
    ])
    return card


class Overlay:
    """Cards drawn over the scene, each at an anchor such as "top-left" or "bottom-center"."""

    def __init__(self):
        self.cards: dict[str, tuple[ui.Card, str]] = {}
        self._cache = ui.CardCache()

    def set(self, name: str, card: ui.Card | None, anchor: str = "top-left"):
        if card is None:
            self.cards.pop(name, None)
        else:
            self.cards[name] = (card, anchor)

    def layout(self, frame: tuple[int, int], margin: int, hover=None):
        """[(name, RGBA image, x, y, hits in frame pixels)] for a frame of size (W, H)."""
        out = []
        for name, (card, anchor) in list(self.cards.items()):
            img, hits = self._cache.render(name, card, hover)
            x, y = ui.place(anchor, (img.shape[1], img.shape[0]), frame, margin)
            out.append((name, img, x, y, [(x + a, y + b, x + c, y + d, act) for a, b, c, d, act in hits]))
        return out


class CardTextures:
    """Draws card images over the rendered scene as OpenGL textures, blended by their alpha.

    A texture is uploaded only when its card image changes; glDrawPixels, the alternative MuJoCo
    offers (mjr_drawPixels), takes several milliseconds per frame on macOS and has no alpha.
    """

    def __init__(self):
        self._textures: dict[str, tuple] = {}  # name -> (image, texture id)

    def _texture(self, name: str, img: np.ndarray) -> int:
        entry = self._textures.get(name)
        if entry is not None and entry[0] is img:
            return entry[1]
        tex = entry[1] if entry is not None else GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        h, w = img.shape[:2]
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE,
                        np.ascontiguousarray(img))
        self._textures[name] = (img, tex)
        return tex

    def draw(self, layers, width: int, height: int):
        for name in set(self._textures) - {layer[0] for layer in layers}:  # cards gone
            GL.glDeleteTextures([self._textures.pop(name)[1]])
        GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
        GL.glViewport(0, 0, width, height)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPushMatrix()
        GL.glLoadIdentity()
        GL.glOrtho(0, width, height, 0, -1, 1)  # pixels, origin top left
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glPushMatrix()
        GL.glLoadIdentity()
        for cap in (GL.GL_DEPTH_TEST, GL.GL_LIGHTING, GL.GL_CULL_FACE, GL.GL_FOG):
            GL.glDisable(cap)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glTexEnvi(GL.GL_TEXTURE_ENV, GL.GL_TEXTURE_ENV_MODE, GL.GL_REPLACE)
        for name, img, x, y, _ in layers:
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._texture(name, img))
            h, w = img.shape[:2]
            GL.glBegin(GL.GL_QUADS)
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                GL.glTexCoord2f(u, v)
                GL.glVertex2f(x + u * w, y + v * h)
            GL.glEnd()
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glPopAttrib()


def default_camera(cam: mujoco.MjvCamera, lookat=(0.0, 0.0, 0.6), distance=2.2):
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, -130.0, -22.0


class Window:
    """Interactive GLFW window with cards (buttons, text) over the 3D scene.

    Mouse: left drag rotates the camera, right drag pans, scroll zooms; a click on a button
    queues its action. `pop_events()` returns, in order, pressed keys (GLFW key codes), typed
    characters ("char:+", which unlike key codes follow the keyboard layout) and the actions of
    clicked buttons (other strings).
    """

    def __init__(self, loop: ClosedLoop, width=1400, height=900, title="dronelab"):
        if not glfw.init():
            raise RuntimeError("GLFW could not be initialised (no display?)")
        glfw.window_hint(glfw.SAMPLES, 4)
        self.window = glfw.create_window(width, height, title, None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Could not open a window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)

        self.loop, self.sim = loop, loop.drone.sim
        self.model, self.data = self.sim.mj_model, self.sim.mj_data
        self._mocap = int(np.asarray(self.sim.data.core.drone_mocap_ids).ravel()[0])
        self.blend = 1.0  # draw the drone this far from the previous step to the latest
        self.scn = mujoco.MjvScene(self.model, maxgeom=6000)
        self.cam = mujoco.MjvCamera()
        default_camera(self.cam)
        self.scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0  # mirrored floor confuses
        self.opt, self.pert = mujoco.MjvOption(), mujoco.MjvPerturb()
        self.con = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.scale = glfw.get_framebuffer_size(self.window)[0] / glfw.get_window_size(self.window)[0]

        self.overlay = Overlay()
        self.hover: str | None = None  # action of the button under the mouse
        self._layers: list = []
        self._textures = CardTextures()
        self._hand = glfw.create_standard_cursor(glfw.HAND_CURSOR)
        self._capture = False
        self._events: list[int | str] = []
        self._buttons = [False, False]
        self._last_cursor = (0.0, 0.0)
        glfw.set_key_callback(self.window, self._on_key)
        glfw.set_char_callback(self.window, self._on_char)
        glfw.set_mouse_button_callback(self.window, self._on_button)
        glfw.set_cursor_pos_callback(self.window, self._on_cursor)
        glfw.set_scroll_callback(self.window, self._on_scroll)

        self.decorate = None  # callable(scn), e.g. a SceneDrawer
        self.sim.viewer = self  # Crazyflow's Sim.render() now draws into this window

    @property
    def size(self) -> tuple[int, int]:
        """Window size in points (cards are laid out in points, drawn at `scale`)."""
        return glfw.get_window_size(self.window)

    # -- drawing ---------------------------------------------------------------------------
    def draw(self):
        self.sim.render()  # syncs MuJoCo with the simulation, then calls self.render()

    def render(self, mode=None):
        w, h = glfw.get_framebuffer_size(self.window)
        viewport = mujoco.MjrRect(0, 0, w, h)
        if self.blend < 1.0:
            self._blend_drone()
        mujoco.mjv_updateScene(self.model, self.data, self.opt, self.pert, self.cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        if self.decorate is not None:
            self.decorate(self.scn)
        mujoco.mjr_render(viewport, self.scn, self.con)
        self._layers = self.overlay.layout((w, h), round(12 * self.scale), self.hover)
        self._textures.draw(self._layers, w, h)
        if self._capture:
            img = np.zeros((h, w, 3), dtype=np.uint8)
            mujoco.mjr_readPixels(img, None, viewport, self.con)
            self._capture = np.flipud(img)
        glfw.swap_buffers(self.window)
        glfw.poll_events()

    def _blend_drone(self):
        """Move the drone's body, which Crazyflow has just put at the latest step, to `blend`."""
        pos, quat = blend_pose(self.loop.prev, self.loop.state, self.blend)
        self.data.mocap_pos[self._mocap] = pos
        self.data.mocap_quat[self._mocap] = np.roll(quat, 1)  # MuJoCo's order is (w, x, y, z)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def screenshot(self) -> np.ndarray:
        """Draw a frame and return it as an RGB image."""
        self._capture = True
        self.draw()
        img, self._capture = self._capture, False
        return img

    # -- input -------------------------------------------------------------------------------
    def should_close(self) -> bool:
        return bool(glfw.window_should_close(self.window))

    def is_down(self, key: int) -> bool:
        return glfw.get_key(self.window, key) == glfw.PRESS

    def pop_events(self) -> list[int | str]:
        events, self._events = self._events, []
        return events

    def gamepad_sticks(self) -> np.ndarray | None:
        """(forward, left, up, yaw_left) from the first gamepad in mode 2, or None."""
        try:
            if not glfw.joystick_is_gamepad(glfw.JOYSTICK_1):
                return None
            axes = np.array(glfw.get_gamepad_state(glfw.JOYSTICK_1).axes[:4])
        except (AttributeError, TypeError):
            return None
        axes[np.abs(axes) < 0.1] = 0.0  # dead zone
        lx, ly, rx, ry = axes  # stick y axes point down
        return np.array([-ry, -rx, -ly, -lx])

    def _hit(self, x: float, y: float) -> tuple[bool, str | None]:
        """(cursor over a card, action of the button under it) for a cursor in points."""
        px, py = x * self.scale, y * self.scale
        for _, img, x0, y0, hits in self._layers:
            if x0 <= px < x0 + img.shape[1] and y0 <= py < y0 + img.shape[0]:
                for a, b, c, d, action in hits:
                    if a <= px < c and b <= py < d:
                        return True, action
                return True, None
        return False, None

    def _on_key(self, window, key, scancode, action, mods):
        if action == glfw.PRESS:
            self._events.append(key)
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)

    def _on_char(self, window, codepoint):
        self._events.append(f"char:{chr(codepoint)}")

    def _on_button(self, window, button, action, mods):
        x, y = glfw.get_cursor_pos(window)
        if action == glfw.PRESS and not any(self._buttons):
            on_card, clicked = self._hit(x, y)
            if on_card:  # clicks on cards never move the camera
                if clicked is not None and button == glfw.MOUSE_BUTTON_LEFT:
                    self._events.append(clicked)
                return
        self._buttons = [glfw.get_mouse_button(window, b) == glfw.PRESS
                         for b in (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT)]
        self._last_cursor = (x, y)

    def _on_cursor(self, window, x, y):
        if not any(self._buttons):
            hover = self._hit(x, y)[1]
            if hover != self.hover:
                self.hover = hover
                glfw.set_cursor(window, self._hand if hover else None)
            return
        dx, dy = x - self._last_cursor[0], y - self._last_cursor[1]
        self._last_cursor = (x, y)
        width, height = glfw.get_window_size(window)
        shift = self.is_down(glfw.KEY_LEFT_SHIFT) or self.is_down(glfw.KEY_RIGHT_SHIFT)
        if self._buttons[1]:
            action = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
        else:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        mujoco.mjv_moveCamera(self.model, action, dx / width, dy / height, self.cam)

    def _on_scroll(self, window, dx, dy):
        mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * dy, self.cam)

    def close(self):
        if self.window is not None:
            glfw.destroy_window(self.window)
            self.window = None
            glfw.terminate()


class Recorder:
    """Offscreen renderer for videos and stills of a ClosedLoop, from a free camera."""

    def __init__(self, loop: ClosedLoop, width=1280, height=720, decorate=None):
        self.sim = loop.drone.sim
        model = self.sim.mj_model
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        self.renderer = mujoco.Renderer(model, height, width, max_geom=6000)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        self.cam = mujoco.MjvCamera()
        default_camera(self.cam)
        self.decorate = decorate
        self.overlay = Overlay()  # cards pasted into each frame, e.g. a status_card
        self.size = (width, height)
        self.sim.viewer = self

    def frame(self) -> np.ndarray:
        return self.sim.render()  # syncs MuJoCo with the simulation, then calls self.render()

    def render(self, mode=None) -> np.ndarray:
        self.renderer.update_scene(self.sim.mj_data, self.cam)
        if self.decorate is not None:
            self.decorate(self.renderer.scene)
        frame = self.renderer.render()
        if self.overlay.cards:
            frame = frame.copy()
            for _, img, x, y, _ in self.overlay.layout(self.size, 16):
                region = frame[y:y + img.shape[0], x:x + img.shape[1]]
                img = img[:region.shape[0], :region.shape[1]]
                alpha = img[..., 3:] / 255.0
                region[:] = (alpha * img[..., :3] + (1 - alpha) * region).astype(np.uint8)
        return frame

    def close(self):
        self.renderer.close()
