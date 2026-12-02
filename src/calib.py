"""The camera as geometry: offline chessboard calibration and the live camera model."""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import cv2
import numpy as np
import yaml

# ---------------------------------------------------------------------- offline: chessboard calibration
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)


def pattern_size(squares_x: int, squares_y: int) -> tuple[int, int]:
    """Number of inner corners (columns, rows) from the number of squares."""
    return squares_x - 1, squares_y - 1


def board_points(pattern: tuple[int, int], square: float) -> np.ndarray:
    """3D coordinates (N, 3) of the inner corners in the board frame (Z = 0)."""
    cols, rows = pattern
    pts = np.zeros((cols * rows, 3), np.float32)
    pts[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return pts


def _subpix_window(corners: np.ndarray, pattern: tuple[int, int]) -> int:
    """Half-width of the cornerSubPix window: less than half a square in the image."""
    cols, _ = pattern
    grid = corners.reshape(-1, cols, 2)
    d = np.linalg.norm(np.diff(grid, axis=1), axis=2).min()  # smallest visible square, in px
    return int(np.clip(0.4 * d, 2, 7))


def find_corners(gray: np.ndarray, pattern: tuple[int, int], fast: bool = False,
                 subpix: bool = True) -> np.ndarray | None:
    """Detect the inner corners of the board. Returns (N, 1, 2) float32 or None."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    if fast:
        flags |= cv2.CALIB_CB_FAST_CHECK
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags=flags)
    if not ok:
        return None
    if subpix:
        w = _subpix_window(corners, pattern)
        corners = cv2.cornerSubPix(gray, corners, (w, w), (-1, -1), SUBPIX_CRITERIA)
    return corners.astype(np.float32)


def calibrate(obj_points: list, img_points: list, image_size: tuple[int, int],
              flags: int = 0) -> dict:
    """Calibrate with cv2.calibrateCameraExtended."""
    rms, K, dist, rvecs, tvecs, std_int, _, per_view = cv2.calibrateCameraExtended(
        obj_points, img_points, image_size, None, None, flags=flags)
    return {
        "rms": float(rms),
        "K": K,
        "dist": dist.ravel(),
        "rvecs": rvecs,
        "tvecs": tvecs,
        "std_intrinsics": std_int.ravel(),
        "per_view_rms": per_view.ravel(),
    }


def reprojection_residuals(obj: np.ndarray, img: np.ndarray, rvec, tvec,
                           K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Residuals (N, 2) = projection - detection, in pixels."""
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    return (proj - img).reshape(-1, 2)


def validation_residuals(obj_points: list, img_points: list, K: np.ndarray,
                         dist: np.ndarray) -> list[np.ndarray]:
    """Residuals on images NOT used for calibration."""
    out = []
    for obj, img in zip(obj_points, img_points):
        _, rvec, tvec = cv2.solvePnP(obj, img, K, dist)
        out.append(reprojection_residuals(obj, img, rvec, tvec, K, dist))
    return out


def rms_of(residuals: list[np.ndarray]) -> float:
    """Global RMS with the same definition as OpenCV: sqrt(sum ||e||^2 / number of points)."""
    r = np.concatenate([np.asarray(x).reshape(-1, 2) for x in residuals])
    return float(np.sqrt(np.mean(np.sum(r ** 2, axis=1))))


def split_train_val(n: int, val_fraction: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Reproducible random split of n images into training and validation."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = int(round(n * val_fraction))
    if n >= 2 and val_fraction > 0:
        n_val = min(max(n_val, 1), n - 1)
    return np.sort(idx[n_val:]), np.sort(idx[:n_val])


def _to_builtin(v):
    """Convert numpy arrays and scalars (also nested) to Python types for YAML."""
    if isinstance(v, dict):
        return {k: _to_builtin(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_to_builtin(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def save_calibration(path: str | Path, K: np.ndarray, dist: np.ndarray,
                     image_size: tuple[int, int], **extra) -> None:
    """Save the calibration as readable YAML (lists of floats, not numpy objects)."""
    data = {
        "image_width": int(image_size[0]),
        "image_height": int(image_size[1]),
        "K": np.asarray(K, float).tolist(),
        "dist": np.asarray(dist, float).ravel().tolist(),
        "date": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    data.update(_to_builtin(extra))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def load_calibration(path: str | Path) -> dict:
    """Load the calibration YAML. K (3x3) and dist (1D) are returned as numpy arrays."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    data["K"] = np.array(data["K"], dtype=np.float64)
    data["dist"] = np.array(data["dist"], dtype=np.float64)
    data["image_size"] = (data["image_width"], data["image_height"])
    return data


# ---------------------------------------------------------------------- live: the calibrated camera

def angles_from_normalized(x, y):
    """(azimuth, elevation) in radians of a ray with normalized coordinates (x, y, 1)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    az = np.arctan(x)
    el = -np.arctan(y / np.sqrt(1.0 + x * x))
    return az, el


class CameraModel:
    def __init__(self, K: np.ndarray, dist: np.ndarray, image_size: tuple[int, int],
                 alpha: float = 0.0):
        self.K = np.asarray(K, dtype=np.float64)
        self.dist = np.asarray(dist, dtype=np.float64).ravel()
        self.size = (int(image_size[0]), int(image_size[1]))  # (width, height)
        # alpha=0 crops the black borders, alpha=1 keeps them
        self.new_K, self.roi = cv2.getOptimalNewCameraMatrix(self.K, self.dist, self.size, alpha, self.size)
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.dist, None, self.new_K, self.size, cv2.CV_16SC2)

    @classmethod
    def from_yaml(cls, path: str | Path, alpha: float = 0.0) -> "CameraModel":
        c = load_calibration(path)
        return cls(c["K"], c["dist"], c["image_size"], alpha)

    @property
    def focal(self) -> float:
        return 0.5 * (self.K[0, 0] + self.K[1, 1])

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if (w, h) != self.size:
            raise ValueError(f"The frame is {w}x{h} but the calibration is {self.size[0]}x{self.size[1]}")
        return cv2.remap(frame, self.map1, self.map2, cv2.INTER_LINEAR)

    def normalize(self, points_px, undistorted: bool = False) -> np.ndarray:
        """Pixels (N, 2) -> undistorted normalized coordinates (N, 2)."""
        pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
        if undistorted:
            K = self.new_K
            return np.column_stack(((pts[:, 0] - K[0, 2]) / K[0, 0], (pts[:, 1] - K[1, 2]) / K[1, 1]))
        return cv2.undistortPoints(pts.reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)

    def pixel_to_angles(self, points_px, undistorted: bool = False):
        """Pixels (N, 2) -> (az, el) in radians."""
        n = self.normalize(points_px, undistorted)
        return angles_from_normalized(n[:, 0], n[:, 1])

    def depth_from_diameter(self, diameter_px, diameter_m: float):
        """Depth Z = f * D / d (pinhole model, spherical object of diameter D)."""
        d = np.asarray(diameter_px, dtype=np.float64)
        return self.focal * diameter_m / d
