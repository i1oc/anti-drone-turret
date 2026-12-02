"""Fire control: target choice, lead, turret kinematics and the beam (no OpenCV)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

from tracking import CONFIRMED, LOST, Track

# ------------------------------------------------------------------ angles and projection
def direction(az: float, el: float) -> np.ndarray:
    """Unit vector of the line of sight with azimuth az (+ right) and elevation el (+ up)."""
    ce = math.cos(el)
    return np.array([ce * math.sin(az), -math.sin(el), ce * math.cos(az)])


def angles_of(v) -> tuple[float, float]:
    """(az, el) of a vector; inverse of direction()."""
    v = np.asarray(v, dtype=float)
    return math.atan2(v[0], v[2]), math.atan2(-v[1], math.hypot(v[0], v[2]))


def aim_at(point, pivot) -> tuple[float, float, float]:
    """(az, el, distance) of the straight line from the pivot to a 3D point."""
    v = np.asarray(point, dtype=float) - np.asarray(pivot, dtype=float)
    dist = float(np.linalg.norm(v))
    if dist < 1e-9:
        return 0.0, 0.0, 0.0
    az, el = angles_of(v)
    return az, el, dist


def project(points, K, near: float = 1e-3) -> np.ndarray:
    """Pinhole projection of 3D camera-frame points (N, 3) -> pixels (N, 2)."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    out = np.full((len(p), 2), np.nan)
    ok = p[:, 2] > near
    out[ok, 0] = K[0, 0] * p[ok, 0] / p[ok, 2] + K[0, 2]
    out[ok, 1] = K[1, 1] * p[ok, 1] / p[ok, 2] + K[1, 2]
    return out


def _angle_between(a, b) -> float:
    """Angle (rad) between two vectors, accurate for tiny angles (atan2, not acos)."""
    return math.atan2(float(np.linalg.norm(np.cross(a, b))), float(np.dot(a, b)))


# --------------------------------------------------------------------- target choice
def threat(radius_px: float, speed_px_s: float, speed_weight: float = 0.0) -> float:
    """Priority score of a target: the apparent radius is a proxy of proximity (bigger = closer);"""
    return float(radius_px + speed_weight * speed_px_s)


def pick_target(scores: Mapping[int, float], current: Optional[int] = None,
                hysteresis: float = 1.25) -> Optional[int]:
    """Id of the target to engage: the best score, but a new one must beat the current target by the"""
    if not scores:
        return None
    best = max(sorted(scores), key=scores.get)          # lowest id wins ties
    if current in scores and best != current and scores[best] <= hysteresis * scores[current]:
        return current
    return best


# ------------------------------------------------------------------ idle scan
class ScanPattern:
    """Back-and-forth sweep in azimuth at constant angular speed, used while there is nothing to engage."""

    def __init__(self, amplitude: float, rate: float, elevation: float = 0.0):
        self.amplitude = float(amplitude)
        self.rate = float(rate)               # rad/s
        self.elevation = float(elevation)
        self.az = 0.0
        self._sign = 1.0

    @classmethod
    def from_config(cls, cfg: dict) -> "ScanPattern":
        t = cfg.get("turret", {})
        max_az = math.radians(t.get("max_rate_deg_s", [90.0, 60.0])[0])
        return cls(math.radians(t.get("scan_az_deg", 25.0)), t.get("scan_rate_frac", 0.35) * max_az)

    def reset(self, az: float) -> None:
        """Resume the sweep from the azimuth the turret has now (after losing a target)."""
        self.az = min(max(float(az), -self.amplitude), self.amplitude)

    def step(self, dt: float) -> tuple[float, float]:
        """Advance the sweep and return the (az, el) the turret should be sent to."""
        self.az += self._sign * self.rate * dt
        if self.az > self.amplitude:
            self.az, self._sign = 2 * self.amplitude - self.az, -1.0
        elif self.az < -self.amplitude:
            self.az, self._sign = -2 * self.amplitude - self.az, 1.0
        self.az = min(max(self.az, -self.amplitude), self.amplitude)
        return self.az, self.elevation


# ------------------------------------------------------------------ turret mechanics
class Turret:
    """Two-axis mount (azimuth, elevation) with a maximum angular speed and a mechanical travel."""

    def __init__(self, max_rate, az_limits, el_limits, tolerance: float, gain: float = 8.0):
        self.max_rate = np.asarray(max_rate, dtype=float)       # (az, el) rad/s
        self.az_limits = np.asarray(az_limits, dtype=float)     # (min, max) rad
        self.el_limits = np.asarray(el_limits, dtype=float)
        self.tolerance = float(tolerance)                       # rad: "on target" below this error
        self.gain = float(gain)                                 # 1/s: rate = gain * error, then saturated
        self.az = self.el = 0.0                                 # current angles (rad)
        self.az_rate = self.el_rate = 0.0                       # angular speed of the last step (rad/s)
        self.cmd_az = self.cmd_el = 0.0                         # last command, clamped to the travel
        self.limited = False

    @classmethod
    def from_config(cls, cfg: dict) -> "Turret":
        t = cfg.get("turret", {})
        return cls(max_rate=np.radians(t.get("max_rate_deg_s", [90.0, 60.0])),
                   az_limits=np.radians(t.get("az_limits_deg", [-50.0, 50.0])),
                   el_limits=np.radians(t.get("el_limits_deg", [-25.0, 35.0])),
                   tolerance=math.radians(t.get("tolerance_deg", 1.5)),
                   gain=float(t.get("slew_gain", 8.0)))

    @property
    def aim(self) -> np.ndarray:
        """Unit vector the barrel points along."""
        return direction(self.az, self.el)

    def step(self, dt: float, az_des: float, el_des: float) -> None:
        """Move towards the wanted (az, el) for dt seconds."""
        self.cmd_az = float(np.clip(az_des, *self.az_limits))
        self.cmd_el = float(np.clip(el_des, *self.el_limits))
        self.limited = _angle_between(direction(az_des, el_des),
                                      direction(self.cmd_az, self.cmd_el)) > self.tolerance
        if dt <= 0.0:
            self.az_rate = self.el_rate = 0.0
            return
        self.az, self.az_rate = self._slew(self.az, self.cmd_az, self.max_rate[0], dt)
        self.el, self.el_rate = self._slew(self.el, self.cmd_el, self.max_rate[1], dt)

    def _slew(self, cur: float, cmd: float, max_rate: float, dt: float) -> tuple[float, float]:
        err = cmd - cur
        rate = min(max(self.gain * err, -max_rate), max_rate)
        delta = rate * dt
        if abs(delta) > abs(err):               # never overshoot the command
            delta = err
        return cur + delta, delta / dt

    def error(self, az_des: float, el_des: float) -> float:
        """Angle (rad) between where the barrel points and where it should."""
        return _angle_between(self.aim, direction(az_des, el_des))

    def on_target(self, az_des: float, el_des: float) -> bool:
        return self.error(az_des, el_des) <= self.tolerance


# ------------------------------------------------------------------ the water jet
@dataclass
class Shot:
    """One shot of water: it flies from the muzzle to the point the barrel was aiming at, on a small"""
    start: np.ndarray            # muzzle (m)
    end: np.ndarray              # where it lands (m)
    t0: float                    # time it was fired (s)
    flight_s: float
    resolved: bool = False       # it has landed and been judged
    hit: bool = False
    target_id: Optional[int] = None   # track it was fired at (automatic fire)

    def progress(self, now: float) -> float:
        """0 at the muzzle, 1 on landing (it keeps growing afterwards: the splash)."""
        return (now - self.t0) / self.flight_s


def flight_time(range_m: float, jet_mps: float, lo: float = 0.1, hi: float = 1.0) -> float:
    """Clipped so the water can always be seen and never takes forever."""
    return float(min(max(range_m / max(jet_mps, 1e-6), lo), hi))


def arc_point(start: np.ndarray, end: np.ndarray, u, arc_m: float) -> np.ndarray:
    """Point(s) of the jet at fraction u of the way: straight line plus a parabolic rise of arc_m."""
    u = np.asarray(u, dtype=float)
    p = start + (end - start) * u[..., None]
    p[..., 1] -= arc_m * 4.0 * u * (1.0 - u)
    return p


def hit_index(pixel, targets, margin: float) -> Optional[int]:
    """Index of the target (x, y, radius in px) the water lands on, the closest one if several; else None."""
    best, best_d = None, np.inf
    for i, (x, y, r) in enumerate(targets):
        d = float(np.hypot(pixel[0] - x, pixel[1] - y))
        if d <= r + margin and d < best_d:
            best, best_d = i, d
    return best


# ------------------------------------------------------------- the fire-control loop

SAFE, SCANNING, SLEWING, ON_TARGET, OUT_OF_TRAVEL = "SAFE", "SCANNING", "SLEWING", "ON TARGET", "OUT OF TRAVEL"
MANUAL = "MANUAL"                      # the mouse aims and a click shoots
SPLASH_S, HIT_MARGIN_PX, EVENT_CLICK = 0.45, 6.0, 1     # EVENT_CLICK = cv2.EVENT_LBUTTONDOWN
FALLBACK_FOCAL_FRAC = 0.77


@dataclass
class AimSolution:
    """Result of one update(): what the turret is doing and why."""
    status: str = SAFE
    track: Optional[Track] = None             # locked target (None = scanning / safe)
    target_px: Optional[np.ndarray] = None    # Kalman position now (px)
    aim_px: Optional[np.ndarray] = None
    range_m: float = 0.0
    lead_s: float = 0.0
    az_des: float = 0.0
    el_des: float = 0.0
    error_rad: float = 0.0


class FireController:
    """Decides what the turret does, frame by frame: pick a target, lead it, slew, shoot."""

    def __init__(self, cfg: dict):
        t = cfg.get("turret", {})
        self.turret = Turret.from_config(cfg)
        self.scan = ScanPattern.from_config(cfg)
        self.pivot_frac = tuple(t.get("pivot", (0.5, 1.02)))
        self.distance = float(t.get("distance_m", 0.45))
        self.body = dict(barrel_len=float(t.get("barrel_len_m", 0.30)),
                         barrel_radius=float(t.get("barrel_radius_m", 0.035)),
                         base_radius=float(t.get("base_radius_m", 0.11)),
                         rear_len=float(t.get("rear_len_m", 0.10)),
                         mount_height=float(t.get("mount_height_m", 0.08)))
        self.max_lead = float(t.get("max_lead_s", 0.4))
        self.range = float(t.get("range_m", 3.0))
        self.hysteresis = float(t.get("hysteresis", 1.25))
        self.speed_weight = float(t.get("speed_weight", 0.0))
        self.jet_mps = float(t.get("jet_mps", 20.0))
        self.jet_arc = float(t.get("jet_arc_m", 0.06))
        self.cooldown = float(t.get("fire_cooldown_s", 0.4))
        self.auto_fire = bool(t.get("auto_fire", True))
        self.auto_cooldown = float(t.get("auto_cooldown_s", 0.8))
        self.manual = False
        self.pointer = (0.0, 0.0)                  # mouse position (px)
        self.shots = self.hits = 0
        self.notice = ""
        self.water: list[Shot] = []
        self._trigger = False
        self._last_shot = -1e9
        self.solution = AimSolution()
        self.K: Optional[np.ndarray] = None        # intrinsics of the image being drawn
        self.pivot: Optional[np.ndarray] = None    # pivot in the camera frame (m)
        self._key = None
        self._model = None
        self._undistorted = False
        self._t: Optional[float] = None
        self._now = 0.0
        self._target_id: Optional[int] = None
        # one-shot mode (YOLO): a target hit once is not shot again
        self.one_shot = False
        self.downed: set[int] = set()

    def reset_targets(self) -> None:
        """Forget the lock and the downed targets (the target list changed)."""
        self._target_id = None
        self.downed.clear()

    def _prepare(self, size, cam_model, undistorted: bool) -> None:
        """Intrinsics of the displayed image and the pivot position (recomputed when they change)."""
        w, h = int(size[0]), int(size[1])
        key = (w, h, id(cam_model), bool(undistorted))
        if key == self._key:
            return
        self._key = key
        usable = cam_model is not None and tuple(cam_model.size) == (w, h)
        self._model, self._undistorted = (cam_model if usable else None), bool(undistorted)
        if usable:
            K = cam_model.new_K if undistorted else cam_model.K
        else:
            f = FALLBACK_FOCAL_FRAC * w
            K = np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])
        self.K = np.array(K, dtype=float)
        u, v = self.pivot_frac[0] * w, self.pivot_frac[1] * h
        self.pivot = self.distance * np.array([(u - self.K[0, 2]) / self.K[0, 0],
                                               (v - self.K[1, 2]) / self.K[1, 1], 1.0])

    def _point(self, px, depth: float) -> np.ndarray:
        """3D point (camera frame) of a pixel at a given depth."""
        if self._model is not None:
            x, y = self._model.normalize([px], self._undistorted)[0]
        else:
            x, y = (px[0] - self.K[0, 2]) / self.K[0, 0], (px[1] - self.K[1, 2]) / self.K[1, 1]
        return depth * np.array([float(x), float(y), 1.0])

    # ------------------------------------------------------------------ manual control
    def point_at(self, x: float, y: float) -> None:
        self.pointer = (float(x), float(y))

    def click(self, x: float, y: float) -> None:
        """Pull the trigger (the shot is made on the next update, with that frame's targets)."""
        self.point_at(x, y)
        self._trigger = self.manual

    def on_pointer(self, event: int, x: int, y: int) -> None:
        """Mouse events of the window that did not land on a button."""
        if event == EVENT_CLICK:
            self.click(x, y)
        else:
            self.point_at(x, y)

    def _target_at(self, pixel, tracks) -> Optional[Track]:
        i = hit_index(pixel, [(*(tr.position if tr.state == CONFIRMED else tr.shown_position), tr.radius) for tr in tracks], HIT_MARGIN_PX)
        return None if i is None else tracks[i]

    def _fire(self, az: float, el: float, range_m: float, now: float, target_id: Optional[int] = None) -> None:
        """Shoot along (az, el): the barrel snaps there (within its travel) and the beam leaves the muzzle."""
        self.turret.az = float(np.clip(az, *self.turret.az_limits))
        self.turret.el = float(np.clip(el, *self.turret.el_limits))
        aim = self.turret.aim
        muzzle = self.pivot + self.body["barrel_len"] * aim
        self.water.append(Shot(muzzle, self.pivot + range_m * aim, now, flight_time(range_m, self.jet_mps),
                               target_id=target_id))
        self.shots += 1
        self._last_shot = now
        self.notice = ""

    def _manual(self, tracks, now: float, dt: float, friend_colors) -> AimSolution:
        """The barrel follows the mouse; a click shoots there."""
        under = self._target_at(self.pointer, tracks)
        az, el, dist = aim_at(self._point(self.pointer, self.range), self.pivot)
        self.turret.step(dt, az, el)
        self.scan.reset(self.turret.az)
        if self._trigger and now - self._last_shot >= self.cooldown:
            if under is not None and under.color in friend_colors:
                self.notice = "FRIEND - hold fire"
            else:
                self._fire(az, el, dist, now)
        return AimSolution(status=MANUAL, range_m=dist, az_des=az, el_des=el,
                           aim_px=np.array(self.pointer), error_rad=self.turret.error(az, el))

    def _land_water(self, tracks, now: float, friend_colors) -> None:
        """Judge the jets that have arrived and forget the finished splashes."""
        for shot in self.water:
            if not shot.resolved and shot.progress(now) >= 1.0:
                shot.resolved = True
                px = project(shot.end[None], self.K)[0]
                enemies = [tr for tr in tracks if tr.color not in friend_colors]
                struck = self._target_at(px, enemies)
                shot.hit = struck is not None
                self.hits += int(shot.hit)
                if shot.hit and self.one_shot:
                    self.downed.add(struck.id)
                self.notice = ("DOWN!" if self.one_shot else "HIT!") if shot.hit else "missed"
        self.water = [s for s in self.water if now - s.t0 < s.flight_s + SPLASH_S]

    # ------------------------------------------------------------------ logic
    def update(self, tracks, now: float, armed: bool, size, cam_model=None, undistorted: bool = False,
               friend_colors=()) -> AimSolution:
        """Choose the target, compute the lead and move the turret. `tracks` are the visible tracks"""
        self._prepare(size, cam_model, undistorted)
        dt = 1 / 30 if self._t is None else min(max(now - self._t, 1e-3), 0.1)
        self._t = now
        self._now = now
        self._land_water(tracks, now, friend_colors)
        if self.manual and armed:
            self._target_id = None
            self.solution = self._manual(tracks, now, dt, friend_colors)
            self._trigger = False
            return self.solution
        self._trigger = False

        cands = {}
        if armed:
            # IFF: friends are never engaged
            cands = {tr.id: tr for tr in tracks
                     if tr.color not in friend_colors and (tr.state == CONFIRMED or tr.id == self._target_id)
                     and not (self.one_shot and tr.id in self.downed)}
            scores = {i: threat(tr.radius, tr.speed, self.speed_weight) for i, tr in cands.items()}
            self._target_id = pick_target(scores, self._target_id, self.hysteresis)
        else:
            self._target_id = None

        sol = AimSolution()
        if self._target_id is not None:
            sol = self._solve(cands[self._target_id])
            az_des, el_des = sol.az_des, sol.el_des
            self.scan.reset(self.turret.az)
        elif armed:
            az_des, el_des = self.scan.step(dt)
        else:
            az_des = el_des = 0.0                    # parked
            self.scan.reset(self.turret.az)

        self.turret.step(dt, az_des, el_des)
        sol.az_des, sol.el_des = az_des, el_des
        sol.error_rad = self.turret.error(az_des, el_des)
        if not armed:
            sol.status = SAFE
        elif sol.track is None:
            sol.status = SCANNING
        elif self.turret.limited:
            sol.status = OUT_OF_TRAVEL
        elif self.turret.on_target(az_des, el_des):
            sol.status = ON_TARGET
        else:
            sol.status = SLEWING
        if (self.auto_fire and sol.status == ON_TARGET and sol.track.state == CONFIRMED
                and now - self._last_shot >= self.auto_cooldown):
            friends = [tr for tr in tracks if tr.color in friend_colors]
            in_flight = self.one_shot and any(not s.resolved and s.target_id == sol.track.id for s in self.water)
            if self._target_at(sol.aim_px, friends) is None and not in_flight:   # never through a friend
                self._fire(az_des, el_des, sol.range_m, now, sol.track.id)
        self.solution = sol
        return sol

    def _solve(self, track: Track) -> AimSolution:
        """Aim at where the target will be when the beam arrives (two fixed-point passes: the flight time"""
        pos, lead = track.position, 0.0
        if track.state == LOST and track.seen_pos is not None:   # not seen: hold where it was, no lead
            pos = aim_px = np.array(track.seen_pos, float)
        else:
            aim_px = pos
            for _ in range(2):
                _, _, dist = aim_at(self._point(aim_px, self.range), self.pivot)
                lead = min(flight_time(dist, self.jet_mps), self.max_lead)
                aim_px = track.kf.predict_ahead(lead)
        aim_px = np.asarray(aim_px, dtype=float)
        az, el, dist = aim_at(self._point(aim_px, self.range), self.pivot)
        return AimSolution(track=track, target_px=pos, aim_px=aim_px, range_m=dist, lead_s=lead,
                           az_des=az, el_des=el)
