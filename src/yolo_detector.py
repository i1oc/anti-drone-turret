"""YOLO detector (ONNX on cv2.dnn, or ultralytics) running in its own thread."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# COCO class names (a bare .onnx file carries none)
COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)


@dataclass
class YoloBox:
    """One detection, in pixels of the original frame (top-left corner + size)."""
    x: float
    y: float
    w: float
    h: float
    conf: float
    cls_id: int
    label: str = ""

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2

    @property
    def radius(self) -> float:
        """Radius of the circle inscribed in the box: comparable to the ball detector's."""
        return min(self.w, self.h) / 2

    def xyxy(self) -> tuple[int, int, int, int]:
        return (int(round(self.x)), int(round(self.y)),
                int(round(self.x + self.w)), int(round(self.y + self.h)))


def to_numpy(t) -> np.ndarray:
    """Tensor (possibly on the GPU) -> numpy array. A plain array passes straight through."""
    cpu = getattr(t, "cpu", None)
    if callable(cpu):
        t = cpu()
    return np.asarray(t, dtype=np.float32)


def letterbox(frame: np.ndarray, size: int, pad_value: int = 114) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping the aspect ratio and pad to size x size. Returns (image, scale, pad_x, pad_y)."""
    h, w = frame.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
    canvas = np.full((size, size, 3), pad_value, np.uint8)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(frame, (nw, nh), interpolation=interp)
    return canvas, scale, pad_x, pad_y


def unletterbox(box, scale: float, pad_x: int, pad_y: int) -> tuple[float, float, float, float]:
    """Inverse of letterbox() for an (x, y, w, h) box: letterbox pixels -> frame pixels."""
    x, y, w, h = box
    return (x - pad_x) / scale, (y - pad_y) / scale, w / scale, h / scale


def decode_output(raw: np.ndarray, n_names: int, conf: float):
    """Raw YOLO tensor -> (boxes cxcywh, scores, class ids), already filtered by conf."""
    a = np.squeeze(np.asarray(raw, np.float32))
    if a.ndim != 2:
        raise ValueError(f"unexpected YOLO output shape {np.asarray(raw).shape}")
    if a.shape[0] in (n_names + 4, n_names + 5):
        a = a.T
    elif a.shape[1] not in (n_names + 4, n_names + 5) and a.shape[0] < a.shape[1]:
        a = a.T                                      # last resort: anchors are the long axis
    cols = a.shape[1]
    if cols == n_names + 5:                          # v5: objectness * class score
        scores = a[:, 4:5] * a[:, 5:]
    elif cols == n_names + 4:
        scores = a[:, 4:]
    else:
        raise ValueError(f"{cols} columns do not match {n_names} classes (+4 or +5)")
    cls_ids = np.argmax(scores, axis=1)
    best = scores[np.arange(scores.shape[0]), cls_ids]
    keep = best >= conf
    return a[keep, :4], best[keep], cls_ids[keep]


class YoloDetector:
    """YOLO detector with a swappable backend, lazy loading and a worker thread."""

    def __init__(self, model="models/yolov8n.onnx", input_size: int = 640,
                 conf: float = 0.35, iou: float = 0.45, classes=(),
                 enabled: bool = False, max_det: int = 50, root: Path | None = None):
        self.model_path = Path(model)
        if root is not None and not self.model_path.is_absolute():
            self.model_path = Path(root) / self.model_path
        self.input_size = int(input_size)
        self.conf = float(conf)
        self.iou = float(iou)
        self.wanted = tuple(classes or ())
        self.enabled = bool(enabled)
        self.max_det = int(max_det)

        self.names = COCO_NAMES
        self.backend: str | None = None
        self.boxes: list[YoloBox] = []
        self.infer_ms = 0.0
        self.status = "not loaded"
        self._net = None             # cv2.dnn.Net or ultralytics.YOLO
        self._tried = False          # the load is attempted only once
        # inference runs in its own thread on the newest frame
        self.generation = 0
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending = None
        self._worker = None

    @classmethod
    def from_config(cls, cfg: dict, root: Path | None = None) -> "YoloDetector":
        y = dict(cfg.get("yolo", {}) or {})
        return cls(model=y.get("model", "models/yolov8n.onnx"),
                   input_size=int(y.get("input_size", 640)),
                   conf=float(y.get("conf", 0.35)),
                   iou=float(y.get("iou", 0.45)),
                   classes=y.get("classes", ()) or (),
                   enabled=bool(y.get("enabled", False)),
                   max_det=int(y.get("max_det", 50)),
                   root=root)

    # ------------------------------------------------------------------ loading
    @property
    def available(self) -> bool:
        return self._net is not None

    def load(self) -> bool:
        """Load the model once. Never raises: on failure `status` explains why."""
        if self._tried:
            return self.available
        self._tried = True
        suffix = self.model_path.suffix.lower()
        try:
            if suffix in (".pt", ".pth", ".engine") or not suffix:
                self._load_ultralytics()
            else:
                self._load_opencv()
        except Exception as exc:
            self._net = None
            self.backend = None
            self.status = f"unavailable: {type(exc).__name__}: {exc}"[:160]
        return self.available

    def _load_opencv(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"{self.model_path.name} not found in models/")
        if self.model_path.suffix.lower() == ".onnx":
            # read as bytes: cv2.dnn cannot open non-ASCII paths on Windows
            net = cv2.dnn.readNetFromONNX(np.fromfile(self.model_path, dtype=np.uint8))
        else:
            net = cv2.dnn.readNet(str(self.model_path))
        self._net, self.backend = net, "opencv-dnn"
        self.status = f"{self.model_path.name} (cv2.dnn, {self.input_size}px)"

    def _load_ultralytics(self) -> None:
        from ultralytics import YOLO                 # optional dependency, imported on demand
        model = YOLO(str(self.model_path))
        names = getattr(model, "names", None)
        if isinstance(names, dict):
            self.names = tuple(names[k] for k in sorted(names))
        elif names:
            self.names = tuple(names)
        self._net, self.backend = model, "ultralytics"
        self.status = f"{self.model_path.name} (ultralytics, {self.input_size}px)"

    # ------------------------------------------------------------------ helpers
    def class_ids(self) -> list[int]:
        """Ids of the requested classes ([] = all). Accepts names or integer ids."""
        ids = []
        for c in self.wanted:
            if isinstance(c, bool):
                continue
            if isinstance(c, int):
                ids.append(c)
            else:
                key = str(c).strip().lower()
                ids += [i for i, n in enumerate(self.names) if n.lower() == key]
        return sorted(set(ids))

    def name_of(self, cls_id: int) -> str:
        return self.names[cls_id] if 0 <= cls_id < len(self.names) else str(cls_id)

    def toggle(self) -> bool:
        """Flip the detector on/off (what the on-screen button and the 'y' key call)."""
        self.enabled = not self.enabled
        if self.enabled:
            self.load()
            if not self.available:
                self.enabled = False
                print(f"YOLO {self.status}")
        else:
            self.boxes = []
        return self.enabled

    def reset(self) -> None:
        with self._lock:
            self.boxes = []
            self._pending = None

    # ------------------------------------------------------------------ worker
    def _loop(self) -> None:
        """Inference, for ever: take the newest frame waiting and publish its boxes."""
        while True:
            self._wake.wait(0.5)
            self._wake.clear()
            with self._lock:
                frame, self._pending = self._pending, None
            if frame is None or not self.enabled:
                continue
            t0 = time.perf_counter()
            try:
                boxes = (self._detect_ultralytics(frame) if self.backend == "ultralytics"
                         else self._detect_opencv(frame))
            except Exception as exc:
                self.enabled = False
                self.status = f"error: {type(exc).__name__}: {exc}"[:160]
                print(f"YOLO {self.status}")
                boxes = []
            with self._lock:
                if self.enabled:
                    self.boxes = boxes
                    self.infer_ms = (time.perf_counter() - t0) * 1000
                    self.generation += 1

    # ---------------------------------------------------------------- inference
    def detect(self, frame: np.ndarray) -> list[YoloBox]:
        """Hand the newest frame to the worker (dropping any older one still waiting) and return"""
        if not self.enabled or not self.load():
            return []
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._loop, daemon=True)
            self._worker.start()
        with self._lock:
            self._pending = frame
        self._wake.set()
        return self.boxes

    def _detect_opencv(self, frame: np.ndarray) -> list[YoloBox]:
        img, scale, pad_x, pad_y = letterbox(frame, self.input_size)
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (self.input_size, self.input_size),
                                     swapRB=True, crop=False)
        self._net.setInput(blob)
        raw = self._net.forward()
        cxcywh, scores, cls_ids = decode_output(raw, len(self.names), self.conf)
        wanted = self.class_ids()
        if wanted:
            keep = np.isin(cls_ids, wanted)
            cxcywh, scores, cls_ids = cxcywh[keep], scores[keep], cls_ids[keep]
        if len(scores) == 0:
            return []
        xywh = np.column_stack([cxcywh[:, 0] - cxcywh[:, 2] / 2, cxcywh[:, 1] - cxcywh[:, 3] / 2,
                                cxcywh[:, 2], cxcywh[:, 3]])
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.astype(float).tolist(), self.conf, self.iou)
        order = np.array(idx, int).reshape(-1)[:self.max_det]
        out = []
        for i in order:
            x, y, w, h = unletterbox(xywh[i], scale, pad_x, pad_y)
            out.append(YoloBox(x, y, w, h, float(scores[i]), int(cls_ids[i]),
                               self.name_of(int(cls_ids[i]))))
        return out

    def _detect_ultralytics(self, frame: np.ndarray) -> list[YoloBox]:
        ids = self.class_ids()
        res = self._net.predict(frame, imgsz=self.input_size, conf=self.conf, iou=self.iou,
                                classes=ids or None, max_det=self.max_det, verbose=False)
        # back to the CPU first: a CUDA tensor cannot go to numpy
        rows = to_numpy(res[0].boxes.data).reshape(-1, 6)
        out = []
        for x0, y0, x1, y1, conf, cls in rows:
            cid = int(cls)
            out.append(YoloBox(float(x0), float(y0), float(x1 - x0), float(y1 - y0),
                               float(conf), cid, self.name_of(cid)))
        return out

    def summary(self) -> str:
        """One line for the HUD / the stats block."""
        if not self.enabled:
            return "YOLO off"
        if not self.available:
            return f"YOLO {self.status}"
        ms = f"{self.infer_ms:.0f} ms" if self.infer_ms else "cached"
        return f"YOLO {self.backend} {ms}  |  {len(self.boxes)} obj"
