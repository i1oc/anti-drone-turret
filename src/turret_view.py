"""Draws the turret and its beam over the image; it decides nothing."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from fire_control import (MANUAL, ON_TARGET, OUT_OF_TRAVEL, SAFE, SCANNING, SLEWING, SPLASH_S,
                          AimSolution, FireController, arc_point, direction, project)
import hud
from hud import TRACK_COLORS
from tracking import LOST

WATER_COLOR = (20, 255, 57)            # fluorescent green (BGR)
BEAM_CORE_COLOR = (190, 255, 210)      # the almost white heart of the beam
STATUS_COLORS = {  # BGR
    SAFE: (150, 150, 150), SCANNING: (235, 190, 70), SLEWING: (0, 190, 255),
    ON_TARGET: (70, 210, 70), OUT_OF_TRAVEL: (60, 60, 255), MANUAL: (255, 200, 60),
}
SIMPLE_STATUS = {SAFE: "SAFE", SCANNING: "SEARCHING", SLEWING: "AIMING", ON_TARGET: "ON TARGET",
                 OUT_OF_TRAVEL: "OUT OF REACH", MANUAL: "MANUAL"}            # plain words for the game view
FONT = cv2.FONT_HERSHEY_SIMPLEX
CHI2_95_2D = 5.991                   # 95 % ellipse of a 2D Gaussian
LIGHT = np.array([-0.3, -0.8, -0.5]) / np.linalg.norm([-0.3, -0.8, -0.5])   # towards the light: above, camera side
AMBIENT = 0.35
GUN_COLOR = (185, 140, 80)            # BGR of the weapon mesh
BASE_COLOR = (110, 110, 118)          # BGR of the fixed mount
LEAD_COLOR = (0, 230, 255)            # point where the jet meets the target
FIRE_COLOR = (255, 200, 60)           # line of fire / where the barrel points


def _text(img, txt, org, scale=0.45, color=(255, 255, 255), thick=1, outline=True):
    """Text with a dark outline so it reads on any background (outline=False on a dark panel: half the cost)."""
    if outline:
        cv2.putText(img, txt, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, FONT, scale, color, thick, cv2.LINE_AA)


def _ipt(p) -> Optional[tuple[int, int]]:
    """Pixel as an int tuple, or None when it is not finite (behind the camera)."""
    if p is None or not np.all(np.isfinite(p)):
        return None
    q = np.clip(np.asarray(p, dtype=float), -30000, 30000)
    return int(round(q[0])), int(round(q[1]))


def _dashed(img, p0, p1, color, thickness=1, dash=7, gap=5):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    length = float(np.linalg.norm(p1 - p0))
    if length < 1.0:
        return
    if length > 2000.0:
        cv2.line(img, _ipt(p0), _ipt(p1), color, thickness, cv2.LINE_AA)
        return
    u, pos = (p1 - p0) / length, 0.0
    while pos < length:
        a, b = p0 + u * pos, p0 + u * min(pos + dash, length)
        cv2.line(img, _ipt(a), _ipt(b), color, thickness, cv2.LINE_AA)
        pos += dash + gap


def _ellipse(img, center, cov, color, thickness=1):
    """95 % covariance ellipse of a 2D position."""
    c = _ipt(center)
    if c is None:
        return
    vals, vecs = np.linalg.eigh(np.asarray(cov, float))
    axes = np.minimum(np.sqrt(CHI2_95_2D * np.maximum(vals, 1e-6)), 400.0)       # semi-axes, ascending
    angle = math.degrees(math.atan2(vecs[1, 1], vecs[0, 1]))                      # direction of the major axis
    cv2.ellipse(img, c, (max(1, int(axes[1])), max(1, int(axes[0]))), angle, 0, 360, color, thickness, cv2.LINE_AA)


def _brackets(img, box, color, thickness=2):
    x0, y0, x1, y1 = box
    pad = 6
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    n = max(6, min(x1 - x0, y1 - y0) // 3)
    for (x, y, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(img, (x, y), (x + sx * n, y), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x, y), (x, y + sy * n), color, thickness, cv2.LINE_AA)


# --------------------------------------------------------------------- 3D models
# The body of the turret is NOT modelled here: it is a mesh downloaded from the Kenney
# Tower Defense Kit (Creative Commons Zero), kept in assets/models with its licence.
# Those models are Y-up with the barrel along -Z; the camera frame is Y-down with +Z
# forward, and flipping Y and Z at load time is a 180 deg turn that keeps the handedness.
MODEL_FLIP = np.array([1.0, -1.0, -1.0])


@lru_cache(maxsize=8)
def load_obj(path: str):
    """Wavefront OBJ -> (vertices (N, 3) in camera axes, triangles (M, 3))."""
    verts, tris = [], []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(p.split("/")[0]) - 1 for p in line.split()[1:]]
            tris += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    if not verts or not tris:
        raise ValueError(f"{Path(path).name} has no geometry")
    return np.asarray(verts, float) * MODEL_FLIP, np.asarray(tris, int)


def place(verts: np.ndarray, az: float, el: float, pivot, scale: float = 1.0,
          drop: float = 0.0) -> np.ndarray:
    """Model vertices -> camera frame: scale, aim along (az, el), hang from the pivot."""
    ce, se = math.cos(el), math.sin(el)
    ca, sa = math.cos(az), math.sin(az)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]])
    ry = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])
    local = (verts + np.array([0.0, drop, 0.0])) * scale       # +Y is down, so this lowers it
    return local @ (ry @ rx).T + np.asarray(pivot, dtype=float)


class _Panel:
    """Translucent panel at the bottom left, measured in units of a 640 px wide image."""

    def __init__(self, img, width: int, height: int, color):
        h, w = img.shape[:2]
        self.img, self.s, self.color = img, w / 640.0 * hud.HUD_SCALE, color
        pw, ph = int(width * self.s), int(height * self.s)
        self.x0, self.y0 = int(8 * self.s), h - ph - int(8 * self.s)
        self.ok = self.x0 + pw <= w and self.y0 >= 0
        if self.ok:
            roi = img[self.y0:self.y0 + ph, self.x0:self.x0 + pw]
            roi[:] = cv2.convertScaleAbs(roi, alpha=0.35)
            cv2.rectangle(img, (self.x0, self.y0), (self.x0 + pw, self.y0 + ph), color, 2)

    def at(self, x: float, y: float) -> tuple[int, int]:
        """Panel units -> pixels of the image."""
        return self.x0 + int(x * self.s), self.y0 + int(y * self.s)

    def text(self, txt, x, y, scale: float = 0.42, color=(255, 255, 255), thick: int = 1) -> None:
        _text(self.img, txt, self.at(x, y), scale * self.s, color, thick, outline=False)

    def bar(self, x, y, width: int, frac: float, centred: bool = False) -> None:
        """Horizontal gauge. centred=True fills from the middle, for a signed rate."""
        bx, by = self.at(x, y)
        bw, bh = int(width * self.s), int(9 * self.s)
        cv2.rectangle(self.img, (bx, by - bh), (bx + bw, by), (150, 150, 150), 1)
        frac = max(-1.0, min(1.0, frac))
        if centred:
            half = bw // 2
            cv2.rectangle(self.img, (bx + half, by - bh + 1), (bx + half + int(half * frac), by),
                          self.color, -1)
            cv2.line(self.img, (bx + half, by - bh - 2), (bx + half, by + 3), (255, 255, 255), 1)
        elif frac > 0.01:
            cv2.rectangle(self.img, (bx, by - bh), (bx + int(bw * frac), by), self.color, -1)


class TurretView:
    """Turns the fire controller state into pixels. It decides nothing itself."""

    def __init__(self, cfg: dict):
        self.fc = FireController(cfg)
        t = cfg.get("turret", {})
        root = Path(__file__).resolve().parents[1]
        self.gun_model = str(root / t.get("model", "assets/models/weapon-turret.obj"))
        base = t.get("model_base", "assets/models/tower-round-base.obj")
        self.base_model = str(root / base) if base else ""
        self.model_scale = float(t.get("model_scale", 0.55))
        self.model_drop = float(t.get("model_drop", 0.36))
        self.visible = True
        self.detailed = bool(cfg.get("display", {}).get("detailed", False))   # False = simple game view

    @classmethod
    def from_config(cls, cfg: dict) -> "TurretView":
        return cls(cfg)

    turret = property(lambda self: self.fc.turret)
    pivot = property(lambda self: self.fc.pivot)
    K = property(lambda self: self.fc.K)
    body = property(lambda self: self.fc.body)
    water = property(lambda self: self.fc.water)
    hits = property(lambda self: self.fc.hits)
    shots = property(lambda self: self.fc.shots)
    notice = property(lambda self: self.fc.notice)
    pointer = property(lambda self: self.fc.pointer)
    range = property(lambda self: self.fc.range)
    jet_arc = property(lambda self: self.fc.jet_arc)
    solution = property(lambda self: self.fc.solution)
    _now = property(lambda self: self.fc._now)
    _model = property(lambda self: self.fc._model)
    _undistorted = property(lambda self: self.fc._undistorted)

    @property
    def manual(self) -> bool:
        return self.fc.manual

    @manual.setter
    def manual(self, on: bool) -> None:
        self.fc.manual = bool(on)

    @property
    def auto_fire(self) -> bool:
        return self.fc.auto_fire

    @auto_fire.setter
    def auto_fire(self, on: bool) -> None:
        self.fc.auto_fire = bool(on)

    def update(self, *args, **kwargs) -> AimSolution:
        return self.fc.update(*args, **kwargs)

    def on_pointer(self, event: int, x: int, y: int) -> None:
        self.fc.on_pointer(event, x, y)

    def point_at(self, x: float, y: float) -> None:
        self.fc.point_at(x, y)

    def click(self, x: float, y: float) -> None:
        self.fc.click(x, y)

    def _prepare(self, size, cam_model, undistorted: bool) -> None:
        self.fc._prepare(size, cam_model, undistorted)

    # ------------------------------------------------------------------ drawing
    def draw(self, img: np.ndarray, tracks=()) -> None:
        if not self.visible:
            return
        h, w = img.shape[:2]
        self._prepare((w, h), self._model, self._undistorted)
        sol = self.solution
        if self.detailed:
            self._draw_kalman(img, tracks)
        self._draw_body(img, dim=sol.status == SAFE)
        self._draw_water(img)
        if sol.status == MANUAL:
            self._draw_manual(img)
        elif self.detailed:
            self._draw_aim(img, sol)
            self._draw_panel(img, sol)
        else:
            self._draw_simple_panel(img, sol)

    def _draw_body(self, img, dim: bool) -> None:
        """The turret: a fixed mount plus the gun that aims. Both are downloaded meshes."""
        for path, color, aimed in ((self.base_model, BASE_COLOR, False),
                                   (self.gun_model, GUN_COLOR, True)):
            if not path:
                continue
            verts, tris = load_obj(path)
            az, el = (self.turret.az, self.turret.el) if aimed else (0.0, 0.0)
            if dim:                                   # parked: washed out
                g = sum(color) / 3
                color = tuple(0.5 * c + 0.5 * g for c in color)
            self._draw_mesh(img, place(verts, az, el, self.pivot, self.model_scale,
                                       self.model_drop), tris, color)   # both share the ground

    def _draw_mesh(self, img, verts: np.ndarray, tris: np.ndarray, color) -> None:
        """Flat-shaded triangles: back faces and faces off the image culled, far to near."""
        h, w = img.shape[:2]
        p = verts[tris]
        nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        centre = p.mean(axis=1)
        front = np.einsum("ij,ij->i", nrm, -centre) > 0          # the camera is at the origin
        shade = AMBIENT + (1 - AMBIENT) * np.clip(nrm @ LIGHT, 0.0, 1.0)
        polys = project(verts, self.K)[tris]
        ok = front & np.isfinite(polys).all(axis=(1, 2))
        self._fill(img, polys[ok], centre[ok, 2], shade[ok], color, w, h)

    @staticmethod
    def _fill(img, polys, depth, light, color, w, h) -> None:
        """Fill polygons (m, p, 2) far to near with a flat colour = base colour x light."""
        if len(polys) == 0:
            return
        on = ((polys[..., 0].max(1) >= 0) & (polys[..., 0].min(1) < w)
              & (polys[..., 1].max(1) >= 0) & (polys[..., 1].min(1) < h))
        if not on.any():
            return
        order = np.argsort(-depth[on])
        polys = np.rint(np.clip(polys[on][order], -30000, 30000)).astype(np.int32)
        cols = np.minimum(255.0, light[on][order, None] * np.asarray(color)).astype(np.int32).tolist()
        for poly, c in zip(polys, cols):
            cv2.fillConvexPoly(img, poly, tuple(c))

    def _draw_kalman(self, img, tracks) -> None:
        """What the Kalman filter estimates for every target."""
        for tr in tracks:
            col = TRACK_COLORS.get(tr.color, (255, 255, 255))
            lost = tr.state == LOST
            c = _ipt(tr.position)
            if c is None:
                continue
            if tr.kf.P is not None:                             # YOLO boxes have no filter
                _ellipse(img, tr.position, tr.kf.P[:2, :2], col)
            d = tr.last_detection
            if d is not None:                                   # raw measurement vs filtered estimate
                cv2.circle(img, (int(d.x), int(d.y)), 3, (255, 255, 255), 1, cv2.LINE_AA)
            t = 1 if lost else 2
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cv2.line(img, (c[0] + 2 * dx, c[1] + 2 * dy), (c[0] + 7 * dx, c[1] + 7 * dy), col, t, cv2.LINE_AA)

    def _draw_line_of_fire(self, img, sol: AimSolution) -> np.ndarray:
        """Dashed line from the muzzle to where the barrel points now; returns that pixel."""
        aim = self.turret.aim
        tip = project((self.pivot + self.body["barrel_len"] * aim)[None], self.K)[0]
        ref = sol.range_m if sol.track is not None else self.range
        mark = project((self.pivot + ref * aim)[None], self.K)[0]       # where the barrel points
        if _ipt(tip) is not None and _ipt(mark) is not None:
            _dashed(img, tip, mark, FIRE_COLOR)
            m = _ipt(mark)
            cv2.circle(img, m, 9, FIRE_COLOR, 1, cv2.LINE_AA)
            cv2.circle(img, m, 2, FIRE_COLOR, -1, cv2.LINE_AA)
        return mark

    def _draw_water(self, img) -> None:
        """Each shot is a beam of water that shoots out of the muzzle, then fades; a splash where it lands."""
        if not self.water:
            return
        muzzle = self.pivot + self.body["barrel_len"] * self.turret.aim     # stays on the barrel if it moves
        for shot in self.water:
            u = shot.progress(self._now)
            age = min(1.0, max(0.0, u - 1.0) * shot.flight_s / SPLASH_S)         # 0 flying .. 1 gone
            head = arc_point(muzzle, shot.end, min(u, 1.0), self.jet_arc)
            a, b = project(np.stack([muzzle, head]), self.K)
            if _ipt(a) is None or _ipt(b) is None:
                continue
            self._beam(img, a, b, 1.0 - 0.8 * age)
            if u >= 1.0:
                c = _ipt(b)
                big, n = (2.0, 12) if shot.hit else (1.0, 7)
                for k in range(n):
                    ang = 2 * math.pi * k / n
                    d = big * (8 + 26 * age)
                    p = (int(c[0] + d * math.cos(ang)), int(c[1] + d * math.sin(ang) + 20 * age * age))
                    cv2.circle(img, p, max(1, int(big * 3 * (1 - age))), WATER_COLOR, -1, cv2.LINE_AA)
                cv2.circle(img, c, int(big * (6 + 20 * age)), WATER_COLOR, 2, cv2.LINE_AA)
                if shot.hit:
                    _text(img, "HIT!", (c[0] - int(24 * hud.HUD_SCALE), c[1] - int(40 * hud.HUD_SCALE)), 0.9 * hud.HUD_SCALE, WATER_COLOR, 2)

    @staticmethod
    def _beam(img, a, b, strength: float) -> None:
        """Beam from pixel a (muzzle, wide) to b (far, narrow): soft glow, green body and a bright core."""
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 2.0:
            return
        side = np.array([-d[1], d[0]]) / length
        s = img.shape[1] / 640.0
        for near, far, color, alpha in ((26, 14, WATER_COLOR, 0.35), (13, 7, WATER_COLOR, 1.0),
                                        (4, 2, BEAM_CORE_COLOR, 1.0)):
            w0, w1 = 0.5 * near * s * strength, 0.5 * far * s * strength
            quad = np.array([a + side * w0, b + side * w1, b - side * w1, a - side * w0])
            quad = np.rint(np.clip(quad, -30000, 30000)).astype(np.int32)
            if alpha < 1.0:                              # blend only the box around the beam
                x, y, bw, bh = cv2.boundingRect(quad)
                roi = img[max(y, 0):y + bh, max(x, 0):x + bw]
                if roi.size == 0:
                    continue
                layer = roi.copy()
                cv2.fillConvexPoly(layer, quad - [max(x, 0), max(y, 0)], color, cv2.LINE_AA)
                cv2.addWeighted(layer, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
            else:
                cv2.fillConvexPoly(img, quad, color, cv2.LINE_AA)

    def _draw_manual(self, img) -> None:
        """Crosshair on the mouse and a small panel with the score (no line of fire: one reticle only)."""
        col = STATUS_COLORS[MANUAL]
        c = _ipt(self.pointer)
        if c is not None:
            cv2.circle(img, c, 14, col, 2, cv2.LINE_AA)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cv2.line(img, (c[0] + 8 * dx, c[1] + 8 * dy), (c[0] + 22 * dx, c[1] + 22 * dy),
                         col, 2, cv2.LINE_AA)
        p = _Panel(img, 214, 66, col)
        if not p.ok:
            return
        p.text(MANUAL, 9, 23, 0.65, col, 2)
        p.text(self.notice or "click to shoot", 9, 42, 0.45)
        p.text(f"hits {self.hits} / {self.shots} shots", 9, 58, 0.45)

    def _draw_simple_panel(self, img, sol: AimSolution) -> None:
        """Game view: what the cannon is doing, to whom and how fast it is turning."""
        col = STATUS_COLORS[sol.status]
        p = _Panel(img, 214, 66, col)
        if not p.ok:
            return
        p.text(SIMPLE_STATUS[sol.status], 9, 23, 0.65, col, 2)
        tr = sol.track
        if sol.status == SAFE:
            who = "show the code to arm"
        elif tr is None:
            who = "no enemy in sight"
        else:
            who = f"enemy #{tr.id}   hits {self.hits}/{self.shots}"
        p.text(who, 9, 42, 0.45)
        if sol.status == SAFE:
            return
        t = self.turret
        frac = min(1.0, max(abs(t.az_rate) / t.max_rate[0], abs(t.el_rate) / t.max_rate[1]))
        p.text("turn", 9, 58)
        p.bar(50, 58, 80, frac)
        p.text(f"{math.degrees(math.hypot(t.az_rate, t.el_rate)):.0f} deg/s", 138, 58)

    def _draw_aim(self, img, sol: AimSolution) -> None:
        if sol.status == SAFE:
            return
        col = STATUS_COLORS[sol.status]
        mark = self._draw_line_of_fire(img, sol)
        tr = sol.track
        if tr is None:
            return
        _brackets(img, tr.bbox(), col)
        a, t = _ipt(sol.aim_px), _ipt(sol.target_px)
        if a is None or t is None:
            return
        F, Q = tr.kf.matrices(sol.lead_s)                               # uncertainty of the prediction
        _ellipse(img, sol.aim_px, (F @ tr.kf.P @ F.T + Q)[:2, :2], LEAD_COLOR)
        if np.hypot(a[0] - t[0], a[1] - t[1]) > 3:
            cv2.arrowedLine(img, t, a, LEAD_COLOR, 2, cv2.LINE_AA, tipLength=0.2)
        cv2.drawMarker(img, a, LEAD_COLOR, cv2.MARKER_DIAMOND, 12, 2, cv2.LINE_AA)
        m = _ipt(mark)
        if m is not None and sol.status != ON_TARGET:                    # aiming error on screen
            cv2.line(img, m, a, col, 1, cv2.LINE_AA)

    def _draw_panel(self, img, sol: AimSolution) -> None:
        """Detailed view: angles now vs commanded, their rates, and the Kalman state of the target."""
        col = STATUS_COLORS[sol.status]
        p = _Panel(img, 292, 112, col)
        if not p.ok:
            return
        tr = sol.track
        p.text(sol.status, 8, 21, 0.54, col, 2)
        p.text(f"#{tr.id} {tr.color}" + (" (lost)" if tr.state == LOST else "") if tr else "no target",
               150, 20)
        t = self.turret
        for i, (name, cur, cmd, rate, rmax) in enumerate(
                (("AZ", t.az, t.cmd_az, t.az_rate, t.max_rate[0]),
                 ("EL", t.el, t.cmd_el, t.el_rate, t.max_rate[1]))):
            y = 43 + 20 * i
            p.text(f"{name} {math.degrees(cur):+6.1f} > {math.degrees(cmd):+6.1f}", 8, y)
            p.bar(152, y, 62, rate / rmax, centred=True)
            p.text(f"{math.degrees(rate):+4.0f} deg/s", 220, y, 0.38)
        if tr is not None:
            x, y = sol.target_px
            kf = f"KF ({x:3.0f},{y:3.0f}) px  v {tr.speed:4.0f} px/s"
            info = (f"err {math.degrees(sol.error_rad):.1f} deg  lead {sol.lead_s * 1000:.0f} ms"
                    f"  hits {self.hits}/{self.shots}")
        else:
            kf = "KF  -"
            info = (f"travel az {math.degrees(t.az_limits[0]):.0f}.."
                    f"{math.degrees(t.az_limits[1]):.0f} deg")
        p.text(kf, 8, 87, 0.40, LEAD_COLOR if tr else (200, 200, 200))
        p.text(info, 8, 105, 0.40)
