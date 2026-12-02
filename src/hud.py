"""Everything drawn on the frame besides the turret: panels, marks, FPS and buttons."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from decoder import ARMED, ENTERING, LOCKED, PENALTY, SequenceDecoder

STATE_COLORS = {  # BGR
    LOCKED: (40, 40, 230),
    ENTERING: (0, 190, 255),
    ARMED: (60, 200, 60),
    PENALTY: (200, 60, 200),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX
ARROW_MIN_SPEED = 120.0
ARROW_SECONDS = 0.15
ON_COLOR = (60, 200, 60)        # BGR, same green as the ARMED state
OFF_COLOR = (170, 170, 170)
DEAD_COLOR = (90, 90, 90)

# HUD size factor, set from display.hud_scale
HUD_SCALE = 1.0


def set_hud_scale(scale: float) -> None:
    global HUD_SCALE
    HUD_SCALE = max(0.3, float(scale))


def _k(v: float) -> int:
    """A HUD length in pixels, scaled."""
    return int(round(v * HUD_SCALE))


def _text(img, txt, org, scale=0.5, color=(255, 255, 255), thick=1):
    cv2.putText(img, txt, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, FONT, scale, color, thick, cv2.LINE_AA)


def _shade(img, x0, y0, x1, y1, alpha: float = 0.35) -> None:
    """Translucent dark background for a panel or a button."""
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * alpha).astype(roi.dtype)


# ------------------------------------------------------------------ frame rate

class FPSCounter:
    """FPS smoothed with an exponential moving average (EMA)."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.fps = 0.0
        self._last = None

    def tick(self, now: float | None = None) -> float:
        now = time.perf_counter() if now is None else now
        if self._last is not None:
            dt = now - self._last
            if dt > 0:
                inst = 1.0 / dt
                self.fps = inst if self.fps == 0 else (1 - self.alpha) * self.fps + self.alpha * inst
        self._last = now
        return self.fps


def draw_stats(frame, lines: list[str], corner: str = "bottom-left", scale: float = 0.42,
               margin: int = 8) -> None:
    """Draw small text lines on a dark box so they are readable over any image."""
    scale *= HUD_SCALE
    thick, pad, gap, margin = 1, _k(4), _k(5), _k(margin)
    sizes = [cv2.getTextSize(t, FONT, scale, thick)[0] for t in lines]
    if not sizes:
        return
    line_h = max(h for _, h in sizes)
    box_w = max(w for w, _ in sizes) + 2 * pad
    box_h = len(lines) * line_h + (len(lines) - 1) * gap + 2 * pad
    x0 = margin
    y0 = frame.shape[0] - margin - box_h if corner == "bottom-left" else margin
    _shade(frame, x0, y0, x0 + box_w, y0 + box_h)
    y = y0 + pad + line_h
    for text in lines:
        cv2.putText(frame, text, (x0 + pad, y), FONT, scale, (0, 255, 0), thick, cv2.LINE_AA)
        y += line_h + gap


# ------------------------------------------------------------------ panels and track marks


def draw_decoder_panel(img: np.ndarray, dec: SequenceDecoder, now: float, compact: bool = False) -> None:
    """Security panel (top right): state, stored cards, reading progress, message and timers."""
    h, w = img.shape[:2]
    S = HUD_SCALE
    if compact and dec.state == ARMED:
        x0, y0, x1, y1 = w - _k(108), _k(8), w - _k(8), _k(40)
        _shade(img, x0, y0, x1, y1)
        cv2.rectangle(img, (x0, y0), (x1, y1), STATE_COLORS[ARMED], 2)
        _text(img, ARMED, (x0 + _k(14), y0 + _k(23)), 0.65 * S, STATE_COLORS[ARMED], 2)
        return
    pw, ph = _k(230), _k(118)
    x0, y0 = w - pw - _k(8), _k(8)
    _shade(img, x0, y0, x0 + pw, y0 + ph)
    color = STATE_COLORS.get(dec.state, (255, 255, 255))
    cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), color, 2)
    _text(img, dec.state, (x0 + _k(10), y0 + _k(26)), 0.75 * S, color, 2)

    rem = dec.remaining(now)
    if dec.state in (PENALTY, ENTERING) and rem > 0:
        _text(img, f"{rem:4.1f} s", (x0 + pw - _k(70), y0 + _k(26)), 0.55 * S)

    n = len(dec.code)
    for k in range(n):
        sx = x0 + _k(10 + k * 36)
        filled = k < len(dec.entered) or dec.state == ARMED
        cv2.rectangle(img, (sx, y0 + _k(38)), (sx + _k(28), y0 + _k(60)), color if filled else (180, 180, 180),
                      -1 if filled else 1)

    label, prog = dec.hold_progress()
    by = y0 + _k(72)
    cv2.rectangle(img, (x0 + _k(10), by), (x0 + pw - _k(10), by + _k(8)), (120, 120, 120), 1)
    if prog > 0:
        cv2.rectangle(img, (x0 + _k(10), by), (x0 + _k(10) + int((pw - _k(20)) * prog), by + _k(8)),
                      (255, 255, 255), -1)
        _text(img, label, (x0 + _k(10), by + _k(24)), 0.45 * S)
    elif dec.awaiting_release and dec.state in (LOCKED, ENTERING):
        _text(img, "remove the card", (x0 + _k(10), by + _k(24)), 0.45 * S, (200, 200, 200))
    _text(img, dec.message[:32], (x0 + _k(10), y0 + ph - _k(8)), 0.42 * S, (230, 230, 230))


TRACK_COLORS = {"x_card": (40, 60, 240), "tennis": (0, 255, 200), "basketball": (0, 140, 255), "orange": (0, 140, 255),
                "red": (40, 40, 230), "green": (60, 200, 60), "blue": (230, 120, 30), "yellow": (0, 220, 240)}


def target_label(track, friend_colors=()) -> str:
    """IFF in one word."""
    return "FRIEND" if track.color in friend_colors else "ENEMY"


def _simple_marker(img, tr, color, friend_colors) -> None:
    """Box, FRIEND / ENEMY and an arrow to where it is heading. A target missed for a moment keeps exactly the"""
    x, y = tr.shown_position
    r = tr.shown_size
    cv2.rectangle(img, (int(x - r), int(y - r)), (int(x + r), int(y + r)), color, 2, cv2.LINE_AA)
    _text(img, target_label(tr, friend_colors), (int(x - r), int(y - r) - _k(7)), 0.5 * HUD_SCALE, color)
    speed = tr.speed
    if tr.state != "LOST" and speed > ARROW_MIN_SPEED:
        ux, uy = tr.velocity / speed
        start = 1.5 * r + 6                                  # clear of the box
        end = start + min(max(ARROW_SECONDS * speed, 18.0), 60.0)
        cv2.arrowedLine(img, (int(x + ux * start), int(y + uy * start)), (int(x + ux * end), int(y + uy * end)),
                        color, 3, cv2.LINE_AA, tipLength=0.4)


def draw_tracks(img: np.ndarray, tracks, friend_colors=(), cam_model=None, undistorted: bool = False,
                trail: bool = True, detailed: bool = True) -> None:
    """Mark every track, at its Kalman position."""
    for tr in tracks:
        col = TRACK_COLORS.get(tr.color, (255, 255, 255))
        lost = tr.state == "LOST"
        x0, y0, x1, y1 = tr.bbox()
        if not detailed:
            _simple_marker(img, tr, col, friend_colors)
            continue
        if trail and len(tr.history) > 1:
            pts = np.array(tr.history, np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, col, 1, cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 1 if lost else 2)
        px, py = tr.position
        vx, vy = tr.velocity
        cv2.arrowedLine(img, (int(px), int(py)), (int(px + 0.25 * vx), int(py + 0.25 * vy)), col, 2,
                        cv2.LINE_AA, tipLength=0.25)                     # where it will be in 0.25 s
        tag = f"#{tr.id} {tr.color}" + (" FRIEND" if tr.color in friend_colors else "") + (" (lost)" if lost else "")
        _text(img, tag, (x0, y0 - 6), 0.45, col)
        info = f"{tr.speed:.0f} px/s"
        if cam_model is not None:
            az, el = cam_model.pixel_to_angles([[px, py]], undistorted=undistorted)
            info += f"  az {np.degrees(az[0]):+.1f} el {np.degrees(el[0]):+.1f}"
        _text(img, info, (x0, y1 + 14), 0.4)


# ------------------------------------------------------------------ clickable buttons

@dataclass
class ToggleButton:
    """One button: a label, what to call on click and (optionally) its on/off state."""
    label: str
    on_click: Callable[[], object]
    is_on: Optional[Callable[[], bool]] = None
    hotkey: str = ""
    enabled: Callable[[], bool] = lambda: True
    rect: tuple = (0, 0, 0, 0)          # (x0, y0, x1, y1), filled in by the bar

    @property
    def on(self) -> bool:
        return bool(self.is_on()) if self.is_on is not None else False

    @property
    def live(self) -> bool:
        return bool(self.enabled())

    def contains(self, x: float, y: float) -> bool:
        x0, y0, x1, y1 = self.rect
        return x0 <= x <= x1 and y0 <= y <= y1

    def click(self) -> bool:
        """Run the action if the button is live. Returns True if it ran."""
        if not self.live:
            return False
        self.on_click()
        return True

    def text(self) -> str:
        suffix = "" if self.is_on is None else ("  ON" if self.on else "  OFF")
        key = f" [{self.hotkey}]" if self.hotkey else ""
        return f"{self.label}{key}{suffix}"


class ButtonBar:
    """A row/column of buttons anchored to a corner of the frame."""

    CORNERS = ("bottom-right", "bottom-left", "top-right", "top-left")

    def __init__(self, buttons, corner: str = "bottom-right", margin: int = 8,
                 size=(132, 30), gap: int = 6, vertical: bool = True, scale: float = 0.46,
                 top: Optional[int] = None):
        if corner not in self.CORNERS:
            raise ValueError(f"corner must be one of {self.CORNERS}")
        self.buttons = list(buttons)
        self.corner = corner
        self.top = None if top is None else _k(top)
        self.margin = _k(margin)
        self.bw, self.bh = _k(size[0]), _k(size[1])
        self.gap = _k(gap)
        self.vertical = bool(vertical)
        self.scale = float(scale) * HUD_SCALE
        self.hover: Optional[ToggleButton] = None
        self.on_pointer: Optional[Callable[[int, int, int], object]] = None   # events off the buttons
        self._shape = None

    # ------------------------------------------------------------------ geometry
    def layout(self, shape) -> None:
        """Place the buttons for a frame of this shape (cheap, but only on change)."""
        h, w = shape[0], shape[1]
        if self._shape == (h, w):
            return
        self._shape = (h, w)
        n = len(self.buttons)
        span = n * self.bh + (n - 1) * self.gap if self.vertical else n * self.bw + (n - 1) * self.gap
        right, bottom = self.corner.endswith("right"), self.corner.startswith("bottom")
        if self.vertical:
            x0 = w - self.margin - self.bw if right else self.margin
            y0 = h - self.margin - span if bottom else (self.margin if self.top is None else self.top)
        else:
            x0 = w - self.margin - span if right else self.margin
            y0 = h - self.margin - self.bh if bottom else self.margin
        for i, b in enumerate(self.buttons):
            bx = x0 if self.vertical else x0 + i * (self.bw + self.gap)
            by = y0 + i * (self.bh + self.gap) if self.vertical else y0
            b.rect = (bx, by, bx + self.bw, by + self.bh)

    def hit(self, x: float, y: float) -> Optional[ToggleButton]:
        for b in self.buttons:
            if b.contains(x, y):
                return b
        return None

    # -------------------------------------------------------------------- events
    def attach(self, window: str) -> None:
        cv2.setMouseCallback(window, self.on_mouse)

    def on_mouse(self, event, x, y, flags=0, param=None) -> None:
        """cv2 mouse callback: left click = press the button under the cursor."""
        if event == cv2.EVENT_MOUSEMOVE:
            self.hover = self.hit(x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            b = self.hit(x, y)
            if b is not None:
                b.click()
                return
        if self.on_pointer is not None and self.hit(x, y) is None:
            self.on_pointer(event, x, y)

    def handle_key(self, key: int) -> bool:
        """Press the button whose hotkey matches. Returns True if one ran."""
        if key in (-1, 255):
            return False
        try:
            ch = chr(key).lower()
        except ValueError:
            return False
        for b in self.buttons:
            if b.hotkey and b.hotkey.lower() == ch:
                return b.click()
        return False

    # ------------------------------------------------------------------- drawing
    def draw(self, img: np.ndarray) -> None:
        self.layout(img.shape)
        for b in self.buttons:
            x0, y0, x1, y1 = (int(v) for v in b.rect)
            if x0 < 0 or y0 < 0 or x1 > img.shape[1] or y1 > img.shape[0]:
                continue                                  # frame too small for the bar
            col = DEAD_COLOR if not b.live else (ON_COLOR if b.on else OFF_COLOR)
            _shade(img, x0, y0, x1, y1, 0.3)
            if b.on and b.live:                           # tinted fill when it is active
                roi = img[y0:y1, x0:x1]
                roi[:] = (roi * 0.6 + np.array(col, np.float32) * 0.4).astype(np.uint8)
            thick = 2 if (self.hover is b or b.on) else 1
            cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), col, thick)
            txt = b.text()
            (tw, th), _ = cv2.getTextSize(txt, FONT, self.scale, 1)
            tx = x0 + max(4, ((x1 - x0) - tw) // 2)
            ty = y0 + ((y1 - y0) + th) // 2
            ink = (255, 255, 255) if (b.on and b.live) else col   # white over the tinted fill
            _text(img, txt, (tx, ty), self.scale, ink, 1)


# ------------------------------------------------------------------ YOLO boxes
def class_color(cls_id: int) -> tuple[int, int, int]:
    """Stable BGR colour per class (same class = same colour across frames)."""
    hsv = np.uint8([[[(cls_id * 47) % 180, 200, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


DOWN_COLOR = (150, 150, 150)
ENEMY_BOX_COLOR = (40, 60, 240)


def draw_yolo_targets(img: np.ndarray, targets, enemy_class=None, downed=()) -> None:
    """YOLO boxes, always on: every held object with its class and confidence. The class chosen as the"""
    for t in targets:
        b = t.box
        x0, y0, x1, y1 = b.xyxy()
        enemy = enemy_class is not None and t.label == enemy_class
        if enemy and t.id in downed:
            col, txt, thick = DOWN_COLOR, f"DOWN {b.label}", 2
        elif enemy:
            col, txt, thick = ENEMY_BOX_COLOR, f"ENEMY {b.label} {b.conf:.2f}", 3
        else:
            col, txt, thick = class_color(b.cls_id), f"{b.label} {b.conf:.2f}", 2
        if t.state == "LOST":
            thick = 1
        cv2.rectangle(img, (x0, y0), (x1, y1), col, thick, cv2.LINE_AA)
        fs = 0.5 * HUD_SCALE
        (tw, th), _ = cv2.getTextSize(txt, FONT, fs, 1)
        ty = y0 - 5 if y0 - th - 8 >= 0 else y1 + th + 5
        cv2.rectangle(img, (x0, ty - th - 4), (x0 + tw + 6, ty + 4), col, -1)
        cv2.putText(img, txt, (x0 + 3, ty), FONT, fs, (0, 0, 0), 1, cv2.LINE_AA)


class _TargetButton(ToggleButton):
    """Entry of the target list: key, label and how many of them the network sees now."""
    seen = 0

    def text(self) -> str:
        return f"{self.hotkey} {self.label}" + (f"  x{self.seen}" if self.seen else "")


class TargetPicker:
    """List of labels on the right edge (shown while YOLO is on): the chosen one is the only enemy."""

    def __init__(self, targets: dict, top: int = 134):
        self.targets = dict(targets)
        self.selected: Optional[str] = None
        buttons = [_TargetButton(label, lambda name=label: self.select(name),
                                 lambda name=label: self.selected == name, str(i + 1))
                   for i, label in enumerate(self.targets)]
        self.bar = ButtonBar(buttons, corner="top-right", size=(118, 24), gap=3, scale=0.44, top=top)
        for label in self.targets:
            TRACK_COLORS.setdefault(label, (40, 60, 240))          # an enemy: red marks

    @property
    def counts(self) -> dict:
        return {b.label: b.seen for b in self.bar.buttons}

    def select(self, label: str) -> None:
        self.selected = None if label == self.selected else label

    def layout(self, shape) -> None:
        self.bar.layout(shape)

    def press(self, event: int, x: int, y: int) -> bool:
        """Mouse event of the window: True if it was a click on the list."""
        b = self.bar.hit(x, y)
        if b is None or event != cv2.EVENT_LBUTTONDOWN:
            return False
        b.click()
        return True

    def handle_key(self, key: int) -> bool:
        return self.bar.handle_key(key)

    def draw(self, img: np.ndarray, boxes=()) -> None:
        for b in self.bar.buttons:
            b.seen = sum(box.label == self.targets[b.label] for box in boxes)
        self.bar.draw(img)
