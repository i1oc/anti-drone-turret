"""Ids and a short hold for the YOLO boxes (no Kalman: it would only add lag)."""
from __future__ import annotations

from collections import deque

import numpy as np

from tracking import CONFIRMED, LOST, TENTATIVE


def iou(a, b) -> float:
    """Intersection over union of two (x, y, w, h) boxes."""
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return float(inter / union) if union > 0 else 0.0


class _NoFilter:
    """Stands in for the KalmanFilter the fire controller expects: no motion model, so the"""
    P = None

    def __init__(self, target: "BoxTarget"):
        self._target = target

    @property
    def position(self) -> np.ndarray:
        return self._target.position

    @property
    def velocity(self) -> np.ndarray:
        return np.zeros(2)

    def predict_ahead(self, t: float) -> np.ndarray:
        return self._target.position


class BoxTarget:
    """One object seen by YOLO, with a stable id while it stays in view."""

    def __init__(self, box, uid: int, now: float):
        self.box = box
        self.uid = uid
        self.id = 0                       # visible id, given on confirmation
        self.label = box.label            # class name of the model
        self.color = box.label
        self.state = TENTATIVE
        self.hits = 1
        self.misses = 0
        self.last_seen = now
        self.last_detection = None
        self.history: deque = deque(maxlen=40)
        self.history.append(tuple(self.position))
        self.kf = _NoFilter(self)

    # --- the Track interface used by fire_control.py, hud.py and turret_view.py
    @property
    def position(self) -> np.ndarray:
        return np.array(self.box.center, dtype=float)

    seen_pos = shown_position = position

    @property
    def radius(self) -> float:
        return float(min(self.box.w, self.box.h) / 2)

    shown_size = radius

    @property
    def velocity(self) -> np.ndarray:
        return np.zeros(2)

    @property
    def speed(self) -> float:
        return 0.0

    def bbox(self) -> tuple[int, int, int, int]:
        return self.box.xyxy()


class BoxTracker:
    """Greedy IoU matching of the boxes of one inference with the objects of the previous ones."""

    def __init__(self, hold_s: float = 0.5, min_iou: float = 0.2, confirm_hits: int = 2):
        self.hold_s = float(hold_s)
        self.min_iou = float(min_iou)
        self.confirm_hits = int(confirm_hits)
        self.targets: list[BoxTarget] = []
        self._next_uid = 1
        self._next_id = 1

    @classmethod
    def from_config(cls, cfg: dict) -> "BoxTracker":
        y = cfg.get("yolo", {}) or {}
        return cls(float(y.get("hold_s", 0.5)), float(y.get("match_iou", 0.2)), int(y.get("confirm_hits", 2)))

    def reset(self) -> None:
        self.targets = []

    def step(self, boxes, now: float) -> list[BoxTarget]:
        """Boxes of a NEW inference (call it once per inference, not once per frame)."""
        pairs = []
        for i, tr in enumerate(self.targets):
            tb = (tr.box.x, tr.box.y, tr.box.w, tr.box.h)
            for j, b in enumerate(boxes):
                if b.label == tr.label:
                    o = iou(tb, (b.x, b.y, b.w, b.h))
                    if o >= self.min_iou:
                        pairs.append((o, i, j))
        used_t, used_b = set(), set()
        for _, i, j in sorted(pairs, reverse=True):
            if i in used_t or j in used_b:
                continue
            used_t.add(i)
            used_b.add(j)
            tr = self.targets[i]
            tr.box, tr.last_seen = boxes[j], now
            tr.hits += 1
            tr.misses = 0
            if tr.state == TENTATIVE and tr.hits >= self.confirm_hits:
                tr.id, self._next_id = self._next_id, self._next_id + 1
            if tr.hits >= self.confirm_hits:
                tr.state = CONFIRMED
            tr.history.append(tuple(tr.position))
        keep = []
        for i, tr in enumerate(self.targets):
            if i not in used_t:
                tr.misses += 1
                if tr.state == TENTATIVE:
                    continue                          # seen once and gone: it was noise
                tr.state = LOST
                if now - tr.last_seen > self.hold_s:
                    continue
            keep.append(tr)
        for j, b in enumerate(boxes):
            if j not in used_b:
                tr = BoxTarget(b, self._next_uid, now)
                self._next_uid += 1
                if self.confirm_hits <= 1:
                    tr.state, tr.id, self._next_id = CONFIRMED, self._next_id, self._next_id + 1
                keep.append(tr)
        self.targets = keep
        return self.targets

    def expire(self, now: float) -> None:
        """Drop held boxes older than hold_s (between inferences)."""
        self.targets = [t for t in self.targets if t.state != LOST or now - t.last_seen <= self.hold_s]

    def of_class(self, class_name: str, color: str) -> list[BoxTarget]:
        """Confirmed or held objects of one class, tagged with the label the turret engages."""
        out = []
        for t in self.targets:
            if t.label == class_name and t.state in (CONFIRMED, LOST):
                t.color = color
                out.append(t)
        return out
