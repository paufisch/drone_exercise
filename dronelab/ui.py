"""Flat 2D interface drawn with Pillow: cards with text, buttons, legends and key caps.

A `Card` collects what to draw; `render()` lays it out as an RGB image and returns the clickable
regions. The window draws cards on top of the 3D scene (MuJoCo's own text overlay is very slow
on macOS), the recorder pastes them into video frames. Sizes are in points, times `scale`.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Colours of the Tübingen palette (tueplots), as in the lecture figures
INK = (55, 65, 74)  # tue_dark
MUTED = (112, 120, 130)
FAINT = (175, 179, 183)  # tue_gray
LINE = (220, 223, 227)
PAPER = (251, 251, 252)
BUTTON = (238, 240, 243)
HOVER = (222, 227, 233)
WHITE = (255, 255, 255)
BLUE = (0, 105, 170)  # tue_blue
ORANGE = (210, 150, 0)  # tue_orange
PLUM = (152, 48, 130)  # tue_ai_plum
GREEN = (125, 165, 75)  # tue_green
RED = (141, 45, 57)  # tue_red
LIGHTBLUE = (80, 170, 200)  # tue_lightblue
BROWN = (145, 105, 70)  # tue_brown
PALETTE = [BLUE, ORANGE, PLUM, LIGHTBLUE, BROWN]  # one colour per estimator, in order; not green (reference)


def mix(color, background=PAPER, alpha=0.35):
    return tuple(round(alpha * c + (1 - alpha) * b) for c, b in zip(color, background, strict=True))


def _font_candidates():
    """(file, face index) of the regular and the bold face, best first."""
    helvetica = "/System/Library/Fonts/HelveticaNeue.ttc"  # macOS
    yield (helvetica, 0), (helvetica, 1)
    yield ("segoeui.ttf", 0), ("segoeuib.ttf", 0)  # Windows
    spec = importlib.util.find_spec("matplotlib")  # DejaVu Sans ships with matplotlib
    if spec is not None and spec.origin is not None:
        d = Path(spec.origin).parent / "mpl-data" / "fonts" / "ttf"
        yield (str(d / "DejaVuSans.ttf"), 0), (str(d / "DejaVuSans-Bold.ttf"), 0)


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    for regular, bold_face in _font_candidates():
        path, index = bold_face if bold else regular
        try:
            return ImageFont.truetype(path, size, index=index)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


@dataclass(frozen=True)
class Button:
    """A clickable button. `on` is None for a push button, else the state of a toggle."""

    action: str
    label: str
    hint: str = ""  # keyboard shortcut, shown on the right
    on: bool | None = None
    color: tuple | None = None  # accent: a dot when off, the fill when on


class Card:
    """A panel of rows, laid out top to bottom. Build it, then `render()` it."""

    def __init__(self, width: float, scale: float = 1.0, dark: bool = False):
        self.width, self.scale, self.dark = width, scale, dark
        self.ops: list[tuple] = []

    # -- building ------------------------------------------------------------------------------
    def heading(self, text: str, right: str = ""):
        self.ops.append(("heading", text, right))

    def text(self, text: str, bold=False, muted=False, size=12.0):
        self.ops.append(("text", text, bold, muted, size))

    def buttons(self, buttons: list[Button], columns: int = 1):
        self.ops.append(("buttons", tuple(buttons), columns))

    def legend(self, items: list[tuple[str, tuple, str]], columns: int = 2):
        """items: (icon, colour, label), icon one of line, thin, dot, cube, ellipse, particles."""
        self.ops.append(("legend", tuple(items), columns))

    def estimate(self, color, icon, name, detail, err, sd, in_loop, bar_max=0.2):
        """Row of a filter: name, what it measures, error and 2 sigma, as numbers and a bar."""
        self.ops.append(("estimate", color, icon, name, detail, round(err, 3), round(sd, 3),
                         in_loop, bar_max))

    def keys(self, held: frozenset[str]):
        """Key caps for flying: W A S D and the arrows, filled while held."""
        self.ops.append(("keys", frozenset(held)))

    def space(self, h: float = 6.0):
        self.ops.append(("space", h))

    @property
    def actions(self) -> set[str]:
        return {b.action for op in self.ops if op[0] == "buttons" for b in op[1]}

    def signature(self, hover: str | None) -> tuple:
        return (self.width, self.scale, self.dark, tuple(self.ops),
                hover if hover in self.actions else None)

    # -- rendering -----------------------------------------------------------------------------
    def px(self, v: float) -> int:
        return round(v * self.scale)

    def render(self, hover: str | None = None) -> tuple[np.ndarray, list[tuple]]:
        """RGBA image (top row first) and clickable regions (x0, y0, x1, y1, action) in pixels."""
        px = self.px
        w, pad = px(self.width), px(12)
        self.bg = INK if self.dark else PAPER
        self.fg = WHITE if self.dark else INK
        self.fg_muted = (205, 210, 216) if self.dark else MUTED
        img = Image.new("RGB", (w, px(1600)), self.bg)
        draw = ImageDraw.Draw(img)
        self._hits: list[tuple] = []
        self._hover = hover
        y = pad
        for i, op in enumerate(self.ops):
            if op[0] == "heading" and i > 0:
                y += px(8)
            y = getattr(self, "_" + op[0])(draw, pad, y, w - pad, *op[1:])
        h = y + pad
        img = img.crop((0, 0, w, h))
        radius = px(9)
        if not self.dark:
            ImageDraw.Draw(img).rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, outline=LINE,
                                                  width=max(1, px(1)))
        alpha = Image.new("L", (w, h), 0)  # rounded corners, slightly translucent
        ImageDraw.Draw(alpha).rounded_rectangle((0, 0, w - 1, h - 1), radius=radius,
                                                fill=235 if self.dark else 242)
        img.putalpha(alpha)
        return np.asarray(img), self._hits

    def _heading(self, draw, x0, y, x1, text, right):
        f = font(self.px(10), bold=True)
        draw.text((x0, y), text.upper(), font=f, fill=self.fg_muted)
        if right:
            draw.text((x1, y), right, font=font(self.px(10)), fill=self.fg_muted, anchor="ra")
        return y + self.px(17)

    def _wrap(self, text, f, width):
        lines = []
        for paragraph in text.split("\n"):
            line = ""
            for word in paragraph.split(" "):
                trial = f"{line} {word}" if line else word
                if f.getlength(trial) <= width or not line:
                    line = trial
                else:
                    lines.append(line)
                    line = word
            lines.append(line)
        return lines

    def _text(self, draw, x0, y, x1, text, bold, muted, size):
        f = font(self.px(size), bold=bold)
        step = round(1.38 * self.px(size))
        for line in self._wrap(text, f, x1 - x0):
            draw.text((x0, y), line, font=f, fill=self.fg_muted if muted else self.fg)
            y += step
        return y + self.px(2)

    def _buttons(self, draw, x0, y, x1, buttons, columns):
        px = self.px
        gap, bh = px(6), px(28)
        bw = (x1 - x0 - (columns - 1) * gap) / columns
        f, fh = font(px(12)), font(px(10.5))
        for i, b in enumerate(buttons):
            r, c = divmod(i, columns)
            bx0, by0 = round(x0 + c * (bw + gap)), y + r * (bh + gap)
            bx1, by1 = round(x0 + c * (bw + gap) + bw), by0 + bh
            hovered = b.action == self._hover
            if b.on and b.color is not None:  # selected option: filled with its colour
                fill, fg, fg_hint = b.color, WHITE, (230, 233, 237)
            else:  # push buttons and toggles (a toggle that is off has a grey label)
                fill = HOVER if hovered else BUTTON
                fg, fg_hint = (MUTED if b.on is False else INK), MUTED
            draw.rounded_rectangle((bx0, by0, bx1, by1), radius=px(6), fill=fill)
            tx, cy = bx0 + px(10), (by0 + by1) // 2
            if b.color is not None and not b.on:
                draw.ellipse((tx, cy - px(4), tx + px(8), cy + px(4)), fill=b.color)
                tx += px(14)
            elif b.on is not None and b.color is None:  # toggle without colour: a check box
                box = (tx, cy - px(5), tx + px(10), cy + px(5))
                if b.on:
                    draw.rounded_rectangle(box, radius=px(2), fill=INK)
                    draw.line([(tx + px(2), cy), (tx + px(4.5), cy + px(2.5)), (tx + px(8), cy - px(3))],
                              fill=WHITE, width=max(1, px(1.6)))
                else:
                    draw.rounded_rectangle(box, radius=px(2), outline=FAINT, width=max(1, px(1.2)))
                tx += px(16)
            draw.text((tx, cy), b.label, font=f, fill=fg, anchor="lm")
            if b.hint:
                draw.text((bx1 - px(9), cy), b.hint, font=fh, fill=fg_hint, anchor="rm")
            self._hits.append((bx0, by0, bx1, by1, b.action))
        rows = -(-len(buttons) // columns)
        return y + rows * (bh + gap) - gap + px(2)

    def _icon(self, draw, kind, color, x, cy):
        """A 16-point wide legend icon at x, centred vertically at cy."""
        px = self.px
        if kind == "line":
            draw.line([(x, cy), (x + px(16), cy)], fill=color, width=max(1, px(2.2)))
        elif kind == "thin":
            draw.line([(x, cy), (x + px(16), cy)], fill=mix(color, self.bg, 0.6), width=max(1, px(1)))
        elif kind == "dot":
            draw.ellipse((x + px(4), cy - px(4), x + px(12), cy + px(4)), fill=color)
        elif kind == "cube":
            draw.rectangle((x + px(4.5), cy - px(3.5), x + px(11.5), cy + px(3.5)), fill=color)
        elif kind == "ellipse":
            draw.ellipse((x, cy - px(5), x + px(16), cy + px(5)), fill=mix(color, self.bg),
                         outline=color, width=max(1, px(1)))
            draw.ellipse((x + px(6), cy - px(2), x + px(10), cy + px(2)), fill=color)
        elif kind == "particles":
            for dx, dy in [(2, -2), (6, 3), (9, -4), (12, 1), (15, -1), (8, 0), (4, 4)]:
                draw.ellipse((x + px(dx) - px(1.4), cy + px(dy) - px(1.4),
                              x + px(dx) + px(1.4), cy + px(dy) + px(1.4)), fill=color)

    def _legend(self, draw, x0, y, x1, items, columns):
        px = self.px
        f, row = font(px(11.5)), px(19)
        cw = (x1 - x0) / columns
        for i, (kind, color, label) in enumerate(items):
            r, c = divmod(i, columns)
            x, cy = round(x0 + c * cw), y + r * row + row // 2
            self._icon(draw, kind, color, x, cy)
            draw.text((x + px(22), cy), label, font=f, fill=self.fg, anchor="lm")
        return y + -(-len(items) // columns) * row + px(2)

    def _estimate(self, draw, x0, y, x1, color, icon, name, detail, err, sd, in_loop, bar_max):
        px = self.px
        f, fb, fs = font(px(12)), font(px(12), bold=True), font(px(10.5))
        cy = y + px(9)
        self._icon(draw, icon, color, x0, cy)
        tx = x0 + px(24)
        draw.text((tx, cy), name, font=fb if in_loop else f, fill=self.fg, anchor="lm")
        if in_loop:  # pill after the name
            lx = tx + (fb if in_loop else f).getlength(name) + px(7)
            label = "IN LOOP"
            pw = font(px(8.5), bold=True).getlength(label) + px(10)
            draw.rounded_rectangle((lx, cy - px(7), lx + pw, cy + px(7)), radius=px(7), fill=color)
            draw.text((lx + pw / 2, cy), label, font=font(px(8.5), bold=True), fill=WHITE, anchor="mm")
        col = px(54)
        draw.text((x1 - col, cy), f"{100 * err:.1f} cm", font=f, fill=self.fg, anchor="rm")
        draw.text((x1, cy), f"{200 * sd:.1f} cm" if np.isfinite(sd) else "-", font=f,
                  fill=self.fg_muted, anchor="rm")
        y += px(19)
        draw.text((tx, y), detail, font=fs, fill=self.fg_muted)
        # Bar from 0 to bar_max: band up to 2 sigma, tick at the error
        bx0, bx1, by = x1 - px(118), x1, y + px(7)
        scale = (bx1 - bx0) / bar_max
        draw.rounded_rectangle((bx0, by - px(2), bx1, by + px(2)), radius=px(2), fill=LINE)
        if np.isfinite(sd):
            draw.rounded_rectangle((bx0, by - px(3), bx0 + min(2 * sd * scale, bx1 - bx0), by + px(3)),
                                   radius=px(3), fill=mix(color, self.bg, 0.45))
        ex = bx0 + min(err * scale, bx1 - bx0)
        draw.rectangle((ex - px(1), by - px(6), ex + px(1), by + px(6)), fill=self.fg)
        return y + px(20)

    def _keys(self, draw, x0, y, x1, held):
        px = self.px
        k, g = px(26), px(4)
        letter, small = font(px(11), bold=True), font(px(10.5))

        def cap(x, yy, name, glyph):
            on = name in held
            draw.rounded_rectangle((x, yy, x + k, yy + k), radius=px(5),
                                   fill=INK if on else BUTTON, outline=None if on else LINE,
                                   width=max(1, px(1)))
            c, fg = (x + k / 2, yy + k / 2), WHITE if on else INK
            if len(glyph) == 1:
                draw.text(c, glyph, font=letter, fill=fg, anchor="mm")
                return
            s = px(5)  # arrow head as a triangle
            pts = {"up": [(0, -s), (-s, s * 0.6), (s, s * 0.6)],
                   "down": [(0, s), (-s, -s * 0.6), (s, -s * 0.6)],
                   "left": [(-s, 0), (s * 0.6, -s), (s * 0.6, s)],
                   "right": [(s, 0), (-s * 0.6, -s), (-s * 0.6, s)]}[glyph]
            draw.polygon([(c[0] + dx, c[1] + dy) for dx, dy in pts], fill=fg)

        def cluster(x, top, keys, caption):
            cap(x + k + g, top, *keys[0])
            for i, key in enumerate(keys[1:]):
                cap(x + i * (k + g), top + k + g, *key)
            draw.text((x + (3 * k + 2 * g) / 2, top + 2 * k + g + px(6)), caption, font=small,
                      fill=self.fg_muted, anchor="ma")

        left = x0 + px(4)  # as the hands lie: W A S D left, the arrows right (a gamepad's mode 2)
        cluster(left, y, [("w", "W"), ("a", "A"), ("s", "S"), ("d", "D")], "up, down, turn")
        right = left + 3 * k + 2 * g + px(28)
        cluster(right, y, [("up", "up"), ("left", "left"), ("down", "down"), ("right", "right")],
                "move")
        return y + 2 * k + g + px(24)

    def _space(self, draw, x0, y, x1, h):
        return y + self.px(h)


class CardCache:
    """Renders each named card only when its content (or the hovered button) changed."""

    def __init__(self):
        self._cache: dict[str, tuple] = {}

    def render(self, name: str, card: Card, hover: str | None = None):
        sig = card.signature(hover)
        cached = self._cache.get(name)
        if cached is None or cached[0] != sig:
            cached = (sig, *card.render(hover))
            self._cache[name] = cached
        return cached[1], cached[2]


def place(anchor: str, size: tuple[int, int], frame: tuple[int, int], margin: int) -> tuple[int, int]:
    """Top-left corner of a w x h card at `anchor` in a W x H frame."""
    (w, h), (W, H) = size, frame
    x = {"left": margin, "right": W - w - margin, "center": (W - w) // 2}
    y = {"top": margin, "bottom": H - h - margin}
    vertical, horizontal = anchor.split("-")
    return x[horizontal], y[vertical]
