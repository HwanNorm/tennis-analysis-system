# Tennis Analysis System

A computer vision system that analyzes tennis match videos to detect and track players, the tennis ball, and court keypoints — then overlays real-time statistics such as shot speed and player movement speed.

---

## What It Does

| Feature | Description |
|---|---|
| **Court detection** | Detects 14 court keypoints using a fine-tuned ResNet50 model |
| **Player tracking** | Detects and tracks all people in the frame via YOLOv8; filters to the 2 closest players to the court |
| **Ball tracking** | Detects the tennis ball every frame using a custom-trained YOLOv8 model; interpolates missing positions |
| **Shot detection** | Identifies frames where the ball is hit by analyzing vertical trajectory changes |
| **Stats overlay** | Renders a live HUD with shot speed, player movement speed, and running averages (km/h) |
| **Stubbed caching** | Saves detection results to `.pkl` files so inference doesn't re-run on every execution |

---

## Tech Stack

| Library | Version | Purpose |
|---|---|---|
| [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) | `>=8.0.0` | Player and ball object detection/tracking |
| [PyTorch](https://pytorch.org/) | `>=1.13.1` | Neural network inference (court keypoint model) |
| [TorchVision](https://pytorch.org/vision/) | `>=0.14.1` | ResNet50 backbone + image transforms |
| [OpenCV](https://opencv.org/) | `>=4.6.0` | Video I/O, frame processing, annotation drawing |
| [NumPy](https://numpy.org/) | `>=1.23.0` | Array operations and keypoint coordinate scaling |
| [Pandas](https://pandas.pydata.org/) | `>=1.5.0` | Ball trajectory interpolation and shot detection logic |
| [Pillow](https://pillow.readthedocs.io/) | `>=7.1.2` | Image preprocessing for the court keypoint model |

---

## Models

The models are too large to include in the repository. Download them from Google Drive:

**[Download Models](https://drive.google.com/drive/folders/1JZTGKvdDRNcIEfYP0PF1j-uk_5uKesg6?usp=sharing)**

Place the downloaded files at the following paths:

```
models/
├── best.pt              # Custom YOLOv8 model fine-tuned for tennis ball detection
├── keypoints_model.pth  # ResNet50 fine-tuned to predict 14 court keypoints (28 coordinates)
└── yolov8x.pt           # Standard YOLOv8x weights for player detection (high accuracy)

yolov8n.pt               # Standard YOLOv8n weights (lightweight, used in main.py)
```

---

## Project Structure

```
tennis-analysis-system/
│
├── main.py                        # Entry point — runs the full analysis pipeline
├── inferance_yolo.py              # Standalone script: test YOLOv8x player tracking
├── inferance_yolo_ ball.py        # Standalone script: test custom ball detection model
├── requirements.txt               # Python dependencies
├── yolov8n.pt                     # YOLOv8 nano weights (player detection)
│
├── court_line_detector/
│   ├── __init__.py
│   └── court_line_detector.py     # CourtLineDetector: ResNet50 predicts 14 court keypoints
│
├── trackers/
│   ├── __init__.py
│   ├── player_tracker.py          # PlayerTracker: YOLOv8 tracking + player filtering
│   └── ball_tracker.py            # BallTracker: ball detection, interpolation, shot detection
│
├── utils/
│   ├── __init__.py
│   ├── video_utils.py             # read_video() and save_video() helpers
│   ├── bbox_utils.py              # Bounding box geometry (center, distance, foot position)
│   ├── conversions.py             # Pixel ↔ meter distance conversion
│   └── player_stats_drawer_utils.py  # draw_player_stats(): renders HUD overlay on frames
│
├── inputs/                        # Place your input video here (input_video.mp4)
├── models/                        # Trained model weights (see Models section)
├── output_videos/                 # Generated output videos are saved here
├── tracker_stubs/                 # Cached detection results (.pkl) for faster re-runs
└── runs/                          # YOLOv8 inference output (auto-generated)
```

---

## How It Works

### Pipeline (as implemented in `main.py`)

```
Input Video
    │
    ▼
Read all frames (cv2.VideoCapture)
    │
    ├──► CourtLineDetector.predict(frame[0])
    │        ResNet50 → 14 keypoints scaled to original resolution
    │
    ├──► PlayerTracker.detect_frames(frames)
    │        YOLOv8 tracks all "person" objects across frames
    │        → choose_and_filter_players() keeps only the 2 people
    │          closest to any court keypoint (Euclidean distance)
    │
    ├──► Draw player bounding boxes + Player IDs
    │
    ├──► Draw court keypoints (numbered red circles)
    │
    └──► Draw frame counter → Save to output_videos/output_video.mp4
```

### Ball Tracking & Stats (implemented, ready to use)

`BallTracker` and `draw_player_stats` are fully implemented but not yet wired into `main.py`. They provide:

- **Ball detection** — custom YOLOv8 model (`best.pt`) with `conf=0.15`
- **Interpolation** — fills missing ball positions using `pandas.DataFrame.interpolate()`
- **Shot detection** — detects ball hits by finding direction reversals in the vertical trajectory (rolling mean of `mid_y` with a 25-frame consistency check)
- **Stats HUD** — semi-transparent overlay with: Shot Speed, Player Speed, Avg Shot Speed, Avg Player Speed (all in km/h) using pixel-to-meter conversion

---

## Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd tennis-analysis-system
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download models

Download all model files from the [Google Drive link](#models) and place them in `models/` and the root directory as shown in the structure above.

### 5. Add your input video

Place your tennis match video at:

```
inputs/input_video.mp4
```

---

## Running the System

```bash
python main.py
```

The processed video will be saved to `output_videos/output_video.mp4`.

### First run vs. subsequent runs

On the **first run**, player detection runs inference on every frame and caches the results to `tracker_stubs/player_detections.pkl`.

On **subsequent runs**, detections load from the cache for near-instant startup. To force re-detection, delete the `.pkl` file or set `read_from_stub=False` in `main.py`.

---

## Quick Inference Scripts

Test the models independently without running the full pipeline:

```bash
# Test YOLOv8x player tracking (saves results to runs/detect/)
python inferance_yolo.py

# Test custom ball detection model
python "inferance_yolo_ ball.py"
```

---

## Configuration

Key parameters you can adjust directly in `main.py`:

| Variable | Default | Description |
|---|---|---|
| `input_video_path` | `"inputs/input_video.mp4"` | Path to the input tennis video |
| `court_model_path` | `"models/keypoints_model.pth"` | Path to court keypoint model |
| `model_path` (PlayerTracker) | `"yolov8n.pt"` | YOLOv8 variant (`yolov8n.pt` = fast, `models/yolov8x.pt` = accurate) |
| `read_from_stub` | `True` | Load cached detections instead of re-running inference |
| `stub_path` | `"tracker_stubs/player_detections.pkl"` | Cache file location |

---

## Output

The output video contains:
- **Blue bounding boxes** around each detected player with their tracking ID
- **Red numbered circles** at each of the 14 detected court keypoints
- **Frame counter** in the top-left corner

When player stats are enabled, a semi-transparent HUD in the bottom-right shows shot speed and movement speed per player.
