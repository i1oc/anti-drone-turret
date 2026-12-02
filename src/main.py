"""Anti-drone turret: the real-time loop.

Keys: q quit, s snapshot, u undistort, c card overlay, d save stages, r reset,
t turret, i detailed view, y YOLO, 1-9 YOLO class, m manual.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import yaml

from camera import ThreadedCamera
from calib import CameraModel, _to_builtin
from ball_detector import BallDetector
from cards import CardDetector, CardTarget, draw_detections
from decoder import ARMED, PENALTY, SequenceDecoder, select_label
import hud
from hud import (ButtonBar, FPSCounter, TargetPicker, ToggleButton, draw_decoder_panel, draw_stats,
                 draw_tracks, draw_yolo_targets)
from settings import DEFAULT_CONFIG, ROOT, load_config, project_path
from tracking import MultiTracker
from turret_view import TurretView
from yolo_detector import YoloDetector
from yolo_tracking import BoxTracker


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Virtual anti-drone turret")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--camera", type=int, help="camera index (overrides the config)")
    return p.parse_args()


def load_camera_model(cfg: dict, resolution) -> CameraModel | None:
    cal = cfg.get("calibration", {})
    path = project_path(cal.get("output", "calibration/calib.yaml"))
    if not path.exists():
        print(f"No calibration ({path}): run calibration/capture.py and calibration/calibrate.py")
        return None
    model = CameraModel.from_yaml(path, alpha=float(cal.get("alpha", 0.0)))
    if model.size != tuple(resolution):
        print(f"WARNING: calibrated at {model.size} but the camera runs at {resolution}: correction disabled")
        return None
    print(f"Calibration loaded from {path}. Press 'u' to correct distortion.")
    return model


def save_png(path: Path, img) -> None:
    """Write a PNG. cv2.imwrite cannot open a path with an accent in it on Windows (it uses a"""
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(str(path))


def save_stages(prefix: str, dbg: dict, frame, out, dets=()) -> Path:
    """Every stage of the active detector as PNG, the sequence of transformations for the report."""
    folder = ROOT / "data" / "debug" / f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
    folder.mkdir(parents=True, exist_ok=True)
    save_png(folder / "0_original.png", frame)
    for name, img in dbg.items():
        save_png(folder / f"{name}.png", img)
    save_png(folder / "9_result.png", out)
    if dets:
        feats = [{"label": d.label, "corners": d.quad.round(1).tolist(), **d.features} for d in dets]
        with open(folder / "features.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(_to_builtin(feats), f, sort_keys=False, allow_unicode=True)
    return folder


def save_decoder_log(dec: SequenceDecoder) -> Path | None:
    """Decoder events (reads, wrong codes, unlocks...) to CSV, for the unlock-time experiment."""
    if not dec.events:
        return None
    folder = ROOT / "data" / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"decoder_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["t_s", "event", "detail"])
        for e in dec.events:
            wr.writerow([f"{e.t:.3f}", e.name, e.detail])
    return path


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cam_cfg, disp_cfg = cfg["camera"], cfg["display"]
    index = args.camera if args.camera is not None else cam_cfg["index"]

    snapshot_dir = ROOT / disp_cfg["snapshot_dir"]
    window = disp_cfg["window_name"]
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)  # resizing keeps the aspect ratio

    hud.set_hud_scale(disp_cfg.get("hud_scale", 1.0))   # before the buttons are created
    fps = FPSCounter()
    last_id = -1
    undistort = False
    detector = CardDetector.from_config(cfg)
    decoder = SequenceDecoder.from_config(cfg)
    balls = BallDetector.from_config(cfg, ROOT)
    x_card = CardTarget.from_config(cfg)
    tracker = MultiTracker.from_config(cfg)
    turret = TurretView.from_config(cfg) if cfg.get("turret", {}).get("enabled", False) else None
    yolo = YoloDetector.from_config(cfg, ROOT)
    boxes_held = BoxTracker.from_config(cfg)
    last_gen = -1
    # on-screen buttons, each one mirrors a hotkey
    controls = [ToggleButton("YOLO", yolo.toggle, lambda: yolo.enabled, "y")]
    if turret is not None:
        controls.append(ToggleButton("MANUAL", lambda: setattr(turret, "manual", not turret.manual),
                                     lambda: turret.manual, "m", enabled=lambda: turret.visible))
    buttons = ButtonBar(controls)
    picker = TargetPicker(cfg.get("yolo", {}).get("targets", {}))

    def on_pointer(event, x, y):
        if yolo.enabled and picker.press(event, x, y):
            return                                   # a click on the list never shoots
        if turret is not None:
            turret.on_pointer(event, x, y)

    buttons.on_pointer = on_pointer
    buttons.attach(window)
    tcfg = cfg.get("tracker", {})
    friends = tuple(tcfg.get("friend_colors", []))
    show_cards, save_debug = True, False
    detailed = bool(disp_cfg.get("detailed", False))  # False = simple game view
    t_start = time.perf_counter()
    mode = None

    with ThreadedCamera(index, cam_cfg["width"], cam_cfg["height"], cam_cfg["fps"],
                        cam_cfg.get("autofocus"), cam_cfg.get("exposure")) as cam:
        w, h = cam.resolution
        print(f"Camera {index} opened at {w}x{h}. Press 'q' to quit, 's' to capture.")
        model = load_camera_model(cfg, (w, h))

        last_frame = None
        while True:
            # the only place where keys are read
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s") and last_frame is not None:
                snapshot_dir.mkdir(parents=True, exist_ok=True)
                name = snapshot_dir / f"snap_{time.strftime('%Y%m%d_%H%M%S')}_{last_id}.png"
                save_png(name, last_frame)  # saved without overlay
                print(f"Saved {name}")
            elif key == ord("i"):
                detailed = not detailed
                if turret is not None:
                    turret.detailed = detailed
            elif key == ord("c"):
                show_cards = not show_cards
            elif key == ord("d"):
                if decoder.state != PENALTY:
                    save_debug = True  # saved on the next frame
                else:
                    print("Nothing runs during the penalty")
            elif key == ord("r"):
                decoder.reset(time.perf_counter() - t_start)
            elif key == ord("t") and turret is not None:
                turret.visible = not turret.visible
            elif key == ord("u"):
                if model is None:
                    print("No valid calibration to correct distortion")
                else:
                    undistort = not undistort
            elif buttons.handle_key(key):
                pass
            elif yolo.enabled and picker.handle_key(key):
                pass  # 1-9: choose the YOLO target

            frame_id, frame = cam.read()
            if frame_id == last_id:
                continue
            last_id = frame_id

            t0 = time.perf_counter()
            if cam_cfg.get("mirror", False):
                frame = cv2.flip(frame, 1)
            if undistort:
                frame = model.undistort(frame)
            last_frame = frame
            now = t0 - t_start
            dets, dbg = [], ({} if save_debug else None)
            cards_on = decoder.state not in (ARMED, PENALTY)
            if cards_on:
                dets = detector.detect(frame, dbg)
                decoder.update(select_label([(d.label, d.area) for d in dets]), now)
            else:
                decoder.update(None, now)  # lets the penalty expire
            yolo_boxes = yolo.detect(frame)
            if yolo.enabled:
                if yolo.generation != last_gen:
                    last_gen = yolo.generation
                    boxes_held.step(yolo_boxes, now)
                else:
                    boxes_held.expire(now)
            elif boxes_held.targets:
                boxes_held.reset()
            enemy_class = picker.targets.get(picker.selected) if yolo.enabled else None
            tracks, yolo_tracks = [], []
            if decoder.state == ARMED:
                t1 = time.perf_counter()
                found = balls.detect(frame, dbg)
                if yolo.enabled:
                    found = [d for d in found if d.color in friends]   # YOLO targets skip the Kalman tracker
                elif x_card is not None:
                    found += x_card.detect(frame)
                if mode != (yolo.enabled, picker.selected):
                    mode = (yolo.enabled, picker.selected)
                    tracker.reset()
                    if turret is not None:
                        turret.fc.reset_targets()
                t2 = time.perf_counter()
                tracker.step(found, now)
                tracks = tracker.confirmed
                if enemy_class is not None:
                    yolo_tracks = boxes_held.of_class(enemy_class, picker.selected)
                track_ms = (time.perf_counter() - t2) * 1000
                detect_ms = (t2 - t1) * 1000
            elif tracker.tracks:
                tracker.reset()  # disarmed: forget the targets
            turret_ms = 0.0
            if turret is not None:
                t3 = time.perf_counter()
                turret.fc.one_shot = yolo.enabled   # YOLO: a target hit once is down
                turret.update(tracks + yolo_tracks, now, decoder.state == ARMED, (w, h), model, undistort, friends)
                turret_ms = (time.perf_counter() - t3) * 1000
            proc_ms = (time.perf_counter() - t0) * 1000

            out = frame.copy()
            rate = fps.tick()
            lines = [f"FPS {rate:.1f}  |  proc {proc_ms:.1f} ms" if detailed else f"FPS {rate:.0f}"]
            if cards_on:
                if detailed:
                    t = detector.timings
                    lines.append(f"cards {t['frame_ms']:.1f} + {t['symbol_ms']:.1f} ms")
                if show_cards:
                    draw_detections(out, dets, detector.roi(frame.shape), show_features=detailed)
            if decoder.state == ARMED:
                if detailed:
                    lines.append(f"balls {detect_ms:.1f} ms  |  tracker {track_ms:.1f} ms  |  targets {len(tracks)}")
                draw_tracks(out, tracks, friends, model, undistort, detailed=detailed)
            if yolo.enabled:
                draw_yolo_targets(out, boxes_held.targets, enemy_class,
                                  turret.fc.downed if turret is not None else ())
                if detailed:
                    lines.append(yolo.summary())
                elif picker.selected is None:
                    lines.append("choose a target: keys 1-9")
            if turret is not None:
                t4 = time.perf_counter()
                turret.draw(out, tracks + yolo_tracks)
                if detailed:
                    lines.append(f"turret {turret_ms:.1f} + {(time.perf_counter() - t4) * 1000:.1f} ms")
            if undistort:
                lines.append("UNDISTORTED")
            draw_stats(out, lines, corner="top-left")  # bottom-left is the turret panel
            draw_decoder_panel(out, decoder, now, compact=not detailed)
            if yolo.enabled:
                picker.draw(out, yolo_boxes)
            buttons.draw(out)
            cv2.imshow(window, out)
            if save_debug:
                if decoder.state == ARMED:
                    print(f"Stages saved to {save_stages('balls', dbg, frame, out)}")
                elif cards_on:
                    print(f"Stages saved to {save_stages('cards', dbg, frame, out, dets)}")
                save_debug = False

    cv2.destroyAllWindows()
    log = save_decoder_log(decoder)
    if log:
        print(f"Decoder events saved to {log}")


if __name__ == "__main__":
    main()
