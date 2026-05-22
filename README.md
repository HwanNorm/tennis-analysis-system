# Tennis Analysis System

A computer vision system that analyzes tennis match videos to detect and track players and court lines, drawing them on the output video.

![Output preview](output_videos/preview.gif)

[Watch full output video](output_videos/output_video_fixed_3.mp4)

---

## What It Does

| Feature | Description |
|---|---|
| **Court keypoint detection** | Runs a fine-tuned ResNet50 once on the first frame to detect 14 court keypoints — used to set the ROI and filter players |
| **Court line detection** | Uses Canny edge detection + Hough transform to draw court lines on every frame |
| **Player tracking** | Detects and tracks all people via YOLOv8n; filters down to the 2 tennis players closest to the court |
| **Stub caching** | Saves player detections to `.pkl` so inference doesn't re-run on every execution |

---

## Tech Stack

| Library | Purpose |
|---|---|
| [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) | Player detection and tracking |
| [PyTorch](https://pytorch.org/) + [TorchVision](https://pytorch.org/vision/) | ResNet50 court keypoint model inference |
| [OpenCV](https://opencv.org/) | Video I/O, Canny edges, Hough lines, drawing |
| [NumPy](https://numpy.org/) | Array operations and coordinate math |
| [Pillow](https://pillow.readthedocs.io/) | Image preprocessing for the keypoint model |

---

## Models

The model files are too large for GitHub. Download them from Google Drive:

**[Download Models (Google Drive)](https://drive.google.com/drive/folders/1oWYHsjTI0kLgKhhQw8R6ZPHb41TMEH4S?usp=sharing)**

After downloading, place them here:

```
tennis-analysis-system/
├── yolov8n.pt                   ← place in root directory
└── models/
    ├── keypoints_model.pth      ← ResNet50 court keypoint model
    ├── best.pt                  ← custom YOLOv8 ball detection model (optional)
    └── yolov8x.pt               ← YOLOv8x for higher accuracy player detection (optional)
```

> `yolov8n.pt` and `keypoints_model.pth` are required to run `main.py`.

---

## Project Structure

```
tennis-analysis-system/
│
├── main.py                        # Entry point — runs the full pipeline
├── config.py                      # Hough/Canny tuning parameters and profiles
├── inferance_yolo.py              # Standalone: test YOLOv8x player tracking
├── inferance_yolo_ ball.py        # Standalone: test ball detection model
├── requirements.txt
├── yolov8n.pt                     # YOLOv8 nano weights (required)
│
├── court_line_detector/
│   ├── court_line_detector.py     # CourtLineDetector: ResNet50 → 14 keypoints
│   └── edge_court_detector.py     # EdgeCourtDetector: Canny + Hough line drawing
│
├── trackers/
│   ├── player_tracker.py          # YOLOv8 tracking + 2-player filtering
│   └── ball_tracker.py            # Ball detection, interpolation, shot detection
│
├── utils/
│   ├── video_utils.py             # read_video() and save_video()
│   ├── bbox_utils.py              # Bounding box geometry helpers
│   ├── conversions.py             # Pixel ↔ meter conversion
│   └── player_stats_drawer_utils.py  # HUD stats overlay
│
├── inputs/                        # Place input video here
├── models/                        # Model weights (see above)
├── output_videos/                 # Output video saved here
└── tracker_stubs/                 # Cached detections (.pkl)
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/HwanNorm/tennis-analysis-system.git
cd tennis-analysis-system
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download models

Download from the [Google Drive link](https://drive.google.com/drive/folders/1oWYHsjTI0kLgKhhQw8R6ZPHb41TMEH4S?usp=sharing) and place the files as shown in the Models section above.

### 5. Add your input video

Place your tennis match video at:

```
inputs/input_video.mp4
```

---

## Running

```bash
python main.py
```

Output is saved to `output_videos/output_video_fixed_3.mp4`.

### First run vs. subsequent runs

On the **first run**, player detection runs on every frame and caches results to `tracker_stubs/<video_name>_player_detections.pkl`.

On **subsequent runs**, detections load from cache instantly. To force re-detection, delete the `.pkl` file or set `read_from_stub=False` in `main.py`.

---

## Configuration

Edit `config.py` to tune detection parameters. Switch between profiles by changing `ACTIVE_PROFILE`:

```python
ACTIVE_PROFILE = "vienna"   # "vienna" (tuned for indoor blue courts) or "default"
```

Key parameters:

| Parameter | Default | Description |
|---|---|---|
| `CANNY_LOW` / `CANNY_HIGH` | `50` / `150` | Edge detection thresholds |
| `HOUGH_THRESHOLD` | `35` | Minimum votes for a Hough line |
| `HOUGH_MIN_LENGTH` | `80` | Minimum line length in pixels |
| `ROI_MARGIN_PCT` | `9` | How much to expand the court ROI boundary |
| `NET_FILTER_BAND` | `0.18` | Vertical band around the net to suppress lines |
| `STATIC_LINES` | `True` | Lock lines after `STATIC_LOCK_FRAMES` for stability |
| `EMA_ALPHA` | `0.3` | Smoothing factor for line positions across frames |

To change the input video, edit `main.py`:

```python
input_video_path = "inputs/your_video.mp4"
```

---

## Output

The output video shows:
- **Green horizontal lines** and **orange vertical lines** for detected court lines
- **Bounding boxes** around the 2 tracked players with their IDs
- **Frame counter** in the top-left corner
