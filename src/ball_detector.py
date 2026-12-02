"""Coloured ball detection: HSV mask, morphology and shape filters."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from tracking import Detection


@dataclass
class ColorSpec:
    ranges: list
    close_px: int = 7
    motion_confirm: bool = False
    min_circularity: float | None = None   # None = detector default
    min_fill: float | None = None
    use_hull: bool = False
    group_px: int = 0
    grow_ranges: list = field(default_factory=list)
    seed_frac: float = 0.25


def parse_color(spec) -> ColorSpec:
    """Colour entry of the config (list of ranges or dict) -> ColorSpec."""
    if isinstance(spec, ColorSpec):
        return spec
    d = {"ranges": spec} if isinstance(spec, list) else dict(spec)
    def arrays(ranges):
        return [(np.array(lo, np.uint8), np.array(hi, np.uint8)) for lo, hi in ranges]

    return ColorSpec(arrays(d["ranges"]), int(d.get("close_px", 7)), bool(d.get("motion_confirm", False)),
                     d.get("min_circularity"), d.get("min_fill"), bool(d.get("use_hull", False)),
                     int(d.get("group_px", 0)), arrays(d.get("grow_ranges", [])), float(d.get("seed_frac", 0.25)))


class BallDetector:
    def __init__(self, colors: dict, min_area: float = 80.0, min_circularity: float = 0.82,
                 blur: int = 5, motion_min_frac: float = 0.15, min_fill: float = 0.65):
        self.colors: dict[str, ColorSpec] = {name: parse_color(s) for name, s in colors.items()}
        self.min_area = min_area
        self.min_circularity = min_circularity
        self.min_fill = min_fill
        self.blur = blur | 1
        self.motion_min_frac = motion_min_frac
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernels: dict[int, np.ndarray] = {}
        self.mog2 = None
        if any(s.motion_confirm for s in self.colors.values()):
            self.mog2 = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=16, detectShadows=False)
        self.timings: dict[str, float] = {}
        self.disabled: set[str] = set()

    @classmethod
    def from_config(cls, cfg: dict, root: Path | None = None) -> "BallDetector":
        t = cfg.get("tracker", {})
        colors = {name: parse_color(s) for name, s in t.get("colors", {}).items()}
        colors_file = t.get("colors_file")
        if colors_file and root is not None and (root / colors_file).exists():
            with open(root / colors_file, encoding="utf-8") as f:
                tuned = yaml.safe_load(f) or {}
            for name, ranges in tuned.items():
                if name in colors:
                    colors[name].ranges = parse_color(ranges).ranges
        det = cls(colors, t.get("min_area", 80.0), t.get("min_circularity", 0.82), t.get("blur", 5),
                  t.get("motion_min_frac", 0.15), t.get("min_fill", 0.65))
        det.disabled = set(t.get("disabled_colors", []))
        return det

    def set_ranges(self, name: str, ranges: list) -> None:
        self.colors[name].ranges = parse_color(ranges).ranges

    def _close_kernel(self, px: int) -> np.ndarray:
        if px not in self._kernels:
            self._kernels[px] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px | 1, px | 1))
        return self._kernels[px]

    @staticmethod
    def _in_ranges(hsv: np.ndarray, ranges: list) -> np.ndarray:
        mask = None
        for lo, hi in ranges:
            m = cv2.inRange(hsv, lo, hi)
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        return mask

    def color_mask(self, hsv: np.ndarray, name: str) -> np.ndarray:
        return self._in_ranges(hsv, self.colors[name].ranges)

    def _blobs(self, raw: np.ndarray, spec: ColorSpec) -> tuple[np.ndarray, list]:
        """Raw colour mask -> (cleaned mask, candidate contours)."""
        mask = np.zeros_like(raw)
        x, y, w, h = cv2.boundingRect(raw)
        if w == 0:
            return mask, []
        pad = spec.close_px + spec.group_px + 2
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        box = (slice(y0, y + h + pad), slice(x0, x + w + pad))
        part = cv2.morphologyEx(raw[box], cv2.MORPH_OPEN, self.k_open)
        part = cv2.morphologyEx(part, cv2.MORPH_CLOSE, self._close_kernel(spec.close_px))
        mask[box] = part
        if spec.group_px > 0:
            contours = self._grouped_hulls(part, spec.group_px)
        else:
            contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if spec.use_hull:
            contours = [cv2.convexHull(c) for c in contours]
        offset = np.array([[[x0, y0]]], np.int32)
        return mask, [c + offset for c in contours]

    def _grown_raw(self, hsv: np.ndarray, core: np.ndarray, spec: ColorSpec) -> np.ndarray:
        """Strict plus pale pixels, only around the strict ones: a ball with enough strict pixels"""
        grown = np.zeros_like(core)
        x, y, w, h = cv2.boundingRect(core)
        if w:
            m = max(w, h)
            box = (slice(max(y - m, 0), y + h + m), slice(max(x - m, 0), x + w + m))
            grown[box] = cv2.bitwise_or(core[box], self._in_ranges(hsv[box], spec.grow_ranges))
        return grown

    @staticmethod
    def _fraction_inside(mask: np.ndarray, contour: np.ndarray) -> float:
        """Fraction of the area enclosed by a contour that is set in the mask."""
        x, y, w, h = cv2.boundingRect(contour)
        region = np.zeros((h, w), np.uint8)
        cv2.drawContours(region, [contour], -1, 255, -1, offset=(-x, -y))
        inside = cv2.countNonZero(region)
        return cv2.countNonZero(cv2.bitwise_and(mask[y:y + h, x:x + w], region)) / max(inside, 1)

    def _grouped_hulls(self, mask: np.ndarray, group_px: int) -> list[np.ndarray]:
        """Convex hull of each group of fragments closer than group_px (e.g. a ball split by a seam)."""
        grown = cv2.dilate(mask, self._close_kernel(group_px))
        groups, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hulls = []
        for g in groups:
            x, y, w, h = cv2.boundingRect(g)
            region = np.zeros((h, w), np.uint8)
            cv2.drawContours(region, [g], -1, 255, -1, offset=(-x, -y))
            pts = cv2.findNonZero(cv2.bitwise_and(mask[y:y + h, x:x + w], region))
            if pts is not None:
                hulls.append(cv2.convexHull(pts + np.array([[x, y]], np.int32)))
        return hulls

    def motion_mask(self, frame: np.ndarray) -> np.ndarray:
        """MOG2 foreground at half resolution, resized back (≈4x cheaper than full size)."""
        small = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2), interpolation=cv2.INTER_AREA)
        fg = self.mog2.apply(small)
        return cv2.resize(fg, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)

    def detect(self, frame: np.ndarray, debug: dict | None = None) -> list[Detection]:
        t0 = time.perf_counter()
        blurred = cv2.GaussianBlur(frame, (self.blur, self.blur), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        motion = self.motion_mask(frame) if self.mog2 is not None else None
        out: list[Detection] = []
        if debug is not None:
            debug["1_hsv_hue"] = cv2.applyColorMap((hsv[..., 0].astype(np.uint16) * 255 // 180).astype(np.uint8),
                                                   cv2.COLORMAP_HSV)
            if motion is not None:
                debug["1_motion_mog2"] = motion
            vis = frame.copy()
        for name, spec in self.colors.items():
            if name in self.disabled:
                continue
            min_circ = spec.min_circularity if spec.min_circularity is not None else self.min_circularity
            min_fill = spec.min_fill if spec.min_fill is not None else self.min_fill

            def check(c) -> tuple[Detection | None, str]:
                """Shape (and motion) tests of one contour; also returns the debug label."""
                area = cv2.contourArea(c)
                if area < self.min_area:
                    return None, ""
                peri = cv2.arcLength(c, True)
                circ = 4 * np.pi * area / (peri * peri) if peri > 0 else 0.0
                (x, y), r = cv2.minEnclosingCircle(c)
                fill = area / (np.pi * r * r) if r > 0 else 0.0
                ok = circ >= min_circ and fill >= min_fill
                label = f"{name} c={circ:.2f} f={fill:.2f}"
                if ok and spec.motion_confirm and motion is not None:
                    moving = self._fraction_inside(motion, c)
                    label += f" mov={moving:.2f}"
                    ok = moving >= self.motion_min_frac
                return (Detection(float(x), float(y), float(r), name) if ok else None), label

            raw = self.color_mask(hsv, name)
            mask, contours = self._blobs(raw, spec)
            checked = [(c, *check(c)) for c in contours]          # (contour, detection or None, label)
            if spec.grow_ranges:
                grown_mask, grown = self._blobs(self._grown_raw(hsv, raw, spec), spec)
                better = []
                for c in grown:
                    if cv2.contourArea(c) >= self.min_area and self._fraction_inside(mask, c) >= spec.seed_frac:
                        d, label = check(c)
                        if d is not None:
                            better.append((c, d, label))
                checked = [t for t in checked if t[1] is None or not any(
                    np.hypot(t[1].x - g.x, t[1].y - g.y) <= g.r for _, g, _ in better)] + better
                if debug is not None:
                    debug[f"3_mask_grown_{name}"] = grown_mask
            out.extend(d for _, d, _ in checked if d is not None)
            if debug is not None:
                for c, d, label in checked:
                    if label:
                        (x, y), r = cv2.minEnclosingCircle(c)
                        cv2.drawContours(vis, [c], -1, (0, 255, 0) if d is not None else (0, 0, 255), 2)
                        cv2.putText(vis, label, (int(x - r), int(y - r) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                                    (255, 255, 255), 1, cv2.LINE_AA)
                debug[f"2_mask_{name}"] = raw
                debug[f"3_mask_clean_{name}"] = mask
        if debug is not None:
            debug["4_contours"] = vis
        self.timings = {"detect_ms": (time.perf_counter() - t0) * 1000}
        return out


def hsv_ranges_from_samples(hsv_pixels: np.ndarray, min_half_width: int = 6, max_half_width: int = 22) -> list:
    """HSV ranges that cover a set of sampled pixels (N, 3) of one colour."""
    px = np.asarray(hsv_pixels, float).reshape(-1, 3)
    if np.median(px[:, 1]) < 35:
        s_hi = int(np.clip(np.percentile(px[:, 1], 95) + 25, 30, 90))
        v_lo = int(np.clip(np.percentile(px[:, 2], 5) - 30, 100, 230))
        return [[[0, 0, v_lo], [180, s_hi, 255]]]
    ang = px[:, 0] * (2 * np.pi / 180.0)
    centre = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180
    dev = np.abs(((px[:, 0] - centre + 90) % 180) - 90)       # circular distance in hue units
    half = int(np.clip(np.percentile(dev, 95) + 4, min_half_width, max_half_width))
    s_lo = int(np.clip(np.percentile(px[:, 1], 5) - 20, 30, 200))   # pale lit side of a ball: S ~50
    v_lo = int(np.clip(np.percentile(px[:, 2], 5) - 40, 30, 200))
    lo, hi = int(round(centre)) - half, int(round(centre)) + half
    if lo < 0:
        return [[[0, s_lo, v_lo], [hi, 255, 255]], [[180 + lo, s_lo, v_lo], [180, 255, 255]]]
    if hi > 180:
        return [[[lo, s_lo, v_lo], [180, 255, 255]], [[0, s_lo, v_lo], [hi - 180, 255, 255]]]
    return [[[lo, s_lo, v_lo], [hi, 255, 255]]]
