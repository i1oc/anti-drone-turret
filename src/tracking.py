"""Multi-target tracking: Kalman filter, Mahalanobis gating and Hungarian assignment."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

CV = "cv"
CA = "ca"
TENTATIVE = "TENTATIVE"
CONFIRMED = "CONFIRMED"
LOST = "LOST"
CHI2_GATE_95_2D = 5.991      # chi2.ppf(0.95, df=2)
_BIG = 1e6

__all__ = ["CV", "CA", "KalmanFilter", "CHI2_GATE_95_2D", "associate", "Detection", "Track",
           "MultiTracker", "TENTATIVE", "CONFIRMED", "LOST"]


# --------------------------------------------------------------------- Kalman filter
def _block(dt: float, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-axis transition matrix and noise shape for a model of the given order (1 = CV, 2 = CA)."""
    if order == 1:
        F = np.array([[1.0, dt], [0.0, 1.0]])
        G = np.array([[0.5 * dt * dt], [dt]])
    else:
        F = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        G = np.array([[dt ** 3 / 6.0], [0.5 * dt * dt], [dt]])
    return F, G @ G.T


class KalmanFilter:
    def __init__(self, model: str, x0: float, y0: float, q: float, r: float, v0_std: float = 500.0,
                 a0_std: float = 2000.0):
        if model not in (CV, CA):
            raise ValueError(f"Unknown model {model!r}")
        self.model = model
        self.order = 1 if model == CV else 2
        n = self.order + 1                       # states per axis
        self.dim = 2 * n
        self.x = np.zeros(self.dim)              # state [px, py, vx, vy, (ax, ay)]
        self.x[0], self.x[1] = x0, y0
        self.P = np.diag([r * r, r * r, v0_std ** 2, v0_std ** 2] + ([a0_std ** 2] * 2 if n == 3 else []))
        self.q = float(q)
        self.R = np.eye(2) * r * r
        self.H = np.zeros((2, self.dim))
        self.H[0, 0] = self.H[1, 1] = 1.0

    def matrices(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """F and Q for a time step dt, in the [px, py, vx, vy, ...] state order."""
        Fb, Gb = _block(dt, self.order)
        n = self.order + 1
        F = np.zeros((self.dim, self.dim))
        Q = np.zeros((self.dim, self.dim))
        for axis in range(2):
            idx = [axis + 2 * k for k in range(n)]   # px,vx,(ax) or py,vy,(ay)
            F[np.ix_(idx, idx)] = Fb
            Q[np.ix_(idx, idx)] = self.q * Gb
        return F, Q

    def predict(self, dt: float) -> None:
        F, Q = self.matrices(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def innovation(self, z) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(z, float) - self.H @ self.x
        return y, self.H @ self.P @ self.H.T + self.R

    def mahalanobis2(self, z) -> float:
        """Squared Mahalanobis distance of a measurement to the predicted position."""
        y, S = self.innovation(z)
        return float(y @ np.linalg.solve(S, y))

    def update(self, z) -> None:
        y, S = self.innovation(z)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(self.dim) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T

    @property
    def position(self) -> np.ndarray:
        return self.x[:2].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.x[2:4].copy()

    def predict_ahead(self, t: float) -> np.ndarray:
        """Predicted position t seconds ahead, without changing the filter (for lead aiming)."""
        F, _ = self.matrices(t)
        return (F @ self.x)[:2]


# ----------------------------------------------------------------- data association
def associate(cost: np.ndarray, gate: float = CHI2_GATE_95_2D):
    """Optimal assignment on a cost matrix (tracks x detections), with gating."""
    n_t, n_d = cost.shape
    if n_t == 0 or n_d == 0:
        return [], list(range(n_t)), list(range(n_d))
    c = np.where(np.isfinite(cost) & (cost <= gate), cost, _BIG)
    rows, cols = linear_sum_assignment(c)
    matches = [(int(i), int(j)) for i, j in zip(rows, cols) if c[i, j] < _BIG]
    mt = {i for i, _ in matches}
    md = {j for _, j in matches}
    return matches, [i for i in range(n_t) if i not in mt], [j for j in range(n_d) if j not in md]


# --------------------------------------------------------------- tracks and tracker
@dataclass
class Detection:
    x: float
    y: float
    r: float            # radius in px
    color: str = ""


@dataclass
class Track:
    kf: KalmanFilter
    color: str
    radius: float
    uid: int = 0                  # internal id (every track)
    id: int = 0                   # visible id (assigned on confirmation)
    state: str = TENTATIVE
    hits: int = 1
    misses: int = 0
    age: int = 1
    history: deque = field(default_factory=lambda: deque(maxlen=40))
    last_detection: Detection | None = None
    seen_pos: np.ndarray | None = None
    shown_xy: np.ndarray | None = None   # smoothed position of the on-screen mark
    shown_r: float = 0.0                 # smoothed size of the on-screen mark

    def smooth_mark(self) -> None:
        """Low-pass of what is drawn, adaptive: small moves (noise) are damped hard, big ones followed."""
        if self.shown_xy is None:
            self.shown_xy, self.shown_r = self.position, self.radius
            return
        delta = self.position - self.shown_xy
        self.shown_xy = self.shown_xy + min(max(float(np.hypot(*delta)) / 20.0, 0.2), 1.0) * delta
        self.shown_r += 0.15 * (self.radius - self.shown_r)

    @property
    def shown_size(self) -> float:
        return self.shown_r if self.shown_xy is not None else self.radius

    @property
    def shown_position(self) -> np.ndarray:
        """Where to draw it: the smoothed mark, which stays still while lost (the prediction goes on in"""
        if self.shown_xy is not None:
            return self.shown_xy
        return self.seen_pos if self.state == LOST and self.seen_pos is not None else self.position

    @property
    def position(self) -> np.ndarray:
        return self.kf.position

    @property
    def velocity(self) -> np.ndarray:
        return self.kf.velocity

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.kf.velocity))

    def bbox(self) -> tuple[int, int, int, int]:
        """Bounding box (x0, y0, x1, y1) around the filtered position."""
        x, y = self.position
        r = self.radius
        return int(x - r), int(y - r), int(x + r), int(y + r)


class MultiTracker:
    def __init__(self, model: str = CV, process_noise: float = 3000.0, meas_noise: float = 2.0,
                 gate: float = CHI2_GATE_95_2D, confirm_hits: int = 3, max_misses: int = 10,
                 tentative_max_misses: int = 2, radius_alpha: float = 0.3,
                 relaxed_gate_factor: float = 4.0, established_hits: int = 0, short_max_misses: int = 5):
        self.model = model
        self.q = process_noise ** 2
        self.r = meas_noise
        self.gate = gate
        self.confirm_hits = confirm_hits
        self.max_misses = max_misses
        self.tentative_max_misses = tentative_max_misses
        self.radius_alpha = radius_alpha
        self.established_hits = established_hits
        self.short_max_misses = short_max_misses
        self.relaxed_gate = relaxed_gate_factor * gate
        self.tracks: list[Track] = []
        self._next_uid = 1
        self._next_id = 1
        self._last_t: float | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> "MultiTracker":
        t = cfg.get("tracker", {})
        return cls(t.get("model", CV), t.get("process_noise", 3000.0), t.get("meas_noise_px", 2.0),
                   t.get("gate", CHI2_GATE_95_2D), t.get("confirm_hits", 3), t.get("max_misses", 10),
                   t.get("tentative_max_misses", 2), 0.3, t.get("relaxed_gate_factor", 4.0),
                   t.get("established_hits", 0), t.get("short_max_misses", 5))

    def reset(self) -> None:
        self.tracks = []
        self._last_t = None

    @property
    def confirmed(self) -> list[Track]:
        """Tracks to show: confirmed or temporarily lost (coasting)."""
        return [t for t in self.tracks if t.state in (CONFIRMED, LOST)]

    def _new_track(self, d: Detection) -> Track:
        tr = Track(KalmanFilter(self.model, d.x, d.y, self.q, self.r), d.color, d.r, uid=self._next_uid)
        self._next_uid += 1
        tr.history.append((d.x, d.y))
        tr.last_detection = d
        tr.seen_pos = tr.position
        tr.smooth_mark()
        return tr

    def _cost(self, detections: list[Detection]) -> np.ndarray:
        """Squared Mahalanobis distance of every track to every detection, inf across colours."""
        cost = np.full((len(self.tracks), len(detections)), np.inf)
        for i, tr in enumerate(self.tracks):
            for j, d in enumerate(detections):
                if d.color == tr.color:
                    cost[i, j] = tr.kf.mahalanobis2((d.x, d.y))
        return cost

    def _second_chance(self, cost, matches, lost_idx, new_idx, detections):
        """Re-associate established tracks with a wider gate (see the module docstring)."""
        old = [i for i in lost_idx if self.tracks[i].state != TENTATIVE]
        if not old or not new_idx:
            return matches, lost_idx, new_idx
        sub = cost[np.ix_(old, new_idx)].copy()
        for a, i in enumerate(old):
            for b, j in enumerate(new_idx):
                d = detections[j]
                inside = np.hypot(*(self.tracks[i].position - (d.x, d.y))) <= self.tracks[i].radius
                if inside and np.isfinite(sub[a, b]):
                    sub[a, b] = min(sub[a, b], self.gate)   # a detection inside the ball always fits
        extra, _, _ = associate(sub, self.relaxed_gate)
        matches += [(old[a], new_idx[b]) for a, b in extra]
        used_t = {old[a] for a, _ in extra}
        used_d = {new_idx[b] for _, b in extra}
        return (matches, [i for i in lost_idx if i not in used_t],
                [j for j in new_idx if j not in used_d])

    def _hit(self, tr: Track, d: Detection) -> None:
        tr.kf.update((d.x, d.y))
        tr.radius += self.radius_alpha * (d.r - tr.radius)
        tr.hits += 1
        tr.misses = 0
        tr.last_detection = d
        tr.seen_pos = tr.position
        tr.smooth_mark()
        if tr.state == TENTATIVE and tr.hits >= self.confirm_hits:
            tr.state = CONFIRMED
            tr.id = self._next_id
            self._next_id += 1
        elif tr.state == LOST:
            tr.state = CONFIRMED
        tr.history.append(tuple(tr.position))

    def _miss(self, tr: Track) -> None:
        tr.misses += 1
        tr.last_detection = None
        if tr.state == CONFIRMED:
            tr.state = LOST
        if tr.state != TENTATIVE:
            tr.history.append(tuple(tr.position))

    def _alive(self, tr: Track) -> bool:
        if tr.state == TENTATIVE:
            return tr.misses < self.tentative_max_misses
        if tr.state == LOST:
            return tr.misses <= (self.max_misses if tr.hits >= self.established_hits else self.short_max_misses)
        return True

    def step(self, detections: list[Detection], t: float) -> list[Track]:
        """Process the detections of one frame taken at time t (seconds). Returns all tracks."""
        dt = 1 / 30 if self._last_t is None else max(t - self._last_t, 1e-3)
        self._last_t = t
        for tr in self.tracks:
            tr.kf.predict(dt)
            tr.age += 1

        cost = self._cost(detections)
        matches, lost_idx, new_idx = associate(cost, self.gate)
        matches, lost_idx, new_idx = self._second_chance(cost, matches, lost_idx, new_idx, detections)

        for i, j in matches:
            self._hit(self.tracks[i], detections[j])
        for i in lost_idx:
            self._miss(self.tracks[i])

        self.tracks = [tr for tr in self.tracks if self._alive(tr)]
        self.tracks += [self._new_track(detections[j]) for j in new_idx]
        return self.tracks
