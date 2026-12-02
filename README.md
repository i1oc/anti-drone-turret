# Virtual anti-drone turret

Computer Vision I · Comillas ICAI · 2026/27 · Hugo Lara Rodríguez, Pablo Santiago Hernández Muñoz

A camera watches the scene. The system stays **locked** until four printed cards are shown in the
right order. Once **armed**, it detects the tennis ball, tracks it with a Kalman filter, and a 3D turret
drawn on screen aims at it and fires. It also has a manual mode (mouse) and a YOLO mode (pick any class).

## What it does

- **Security:** detects the arming cards (black frame + symbol) and checks the 4-card code.
- **Detection:** finds the tennis ball by colour (HSV) and shape.
- **Tracking:** one Kalman filter per target, Mahalanobis gating and Hungarian assignment.
- **Turret:** aims ahead of the target and fires a beam when it is aligned.
- **Manual mode:** aim with the mouse and click to fire.
- **YOLO mode:** choose a class from the on-screen list and the turret engages it.
- **Real time:** about 30 FPS on a laptop CPU, shown on every frame.

## Run

```bash
pip install -r requirements.txt   # Python 3.9
python src/main.py
python src/main.py --camera 1     # another camera
```

Keys: `q` quit · `s` snapshot · `u` undistort · `r` reset · `t` turret · `i` detailed view ·
`m` manual · `y` YOLO · `1`-`9` YOLO class.

Print `cards/cards_90mm.pdf` at 100 %. Every parameter is in `config/config.yaml`.

## Calibration

Done once, offline, with an 11 × 8 chessboard of 20 mm squares (`calibration/chessboard_11x8_20mm.pdf`).
The result is already in `calibration/calib.yaml` (RMS 0.22 px).

```bash
python calibration/capture.py     # save board images
python calibration/calibrate.py   # write calib.yaml
```

## Structure

```text
src/           the system, one module per stage (see docs/ARQUITECTURA.md)
config/        every parameter
calibration/   offline calibration and calib.yaml
cards/         printable arming cards
assets/models/ turret mesh (Kenney, CC0)
models/        yolov8n.onnx
docs/          ARQUITECTURA.md
requirements.txt
```

## Results

- Calibration RMS 0.22 px (validation 0.23 px).
- All 8 cards are read rotated, tilted and under uneven light.
- The ball keeps its id through short occlusions.
- About 30 FPS, also with YOLO on (it runs in its own thread).
