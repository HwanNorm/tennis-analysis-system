# Plan: Live Edge-Based Court Line Detector

Replace the ResNet50 keypoint model with a classical computer vision pipeline using Canny edge detection and Hough Line Transform. The goal is a lightweight detector suitable for real-time or near-real-time video streams.

---

## Current vs. Proposed

| | Current (`CourtLineDetector`) | Proposed (`EdgeCourtDetector`) |
|---|---|---|
| **Method** | ResNet50 deep learning model | Classical CV (Canny + Hough) |
| **Output** | 14 discrete keypoints | Classified line segments |
| **Per-frame cost** | ~80–200 ms (CPU inference) | ~2–5 ms |
| **Models required** | `keypoints_model.pth` | None |
| **ROI source** | Implicit (learned) | Derived from first-frame keypoints OR fixed polygon |

**Recommended hybrid approach:** Run the existing ResNet50 model **once** on the first frame to derive a tight ROI polygon around the court. Then use the classical pipeline on every subsequent frame. This gives you accuracy at initialization and speed at runtime.

---

## Pipeline Overview

```
Raw Frame
    │
    ▼
[Step 1] Pre-processing  →  Grayscale + Gaussian Blur + Canny edges
    │
    ▼
[Step 2] ROI Masking     →  Mask out everything outside the court boundary
    │
    ▼
[Step 3] Hough Transform →  Detect line segments (HoughLinesP)
    │
    ▼
[Step 4] Classification  →  Separate horizontal vs. vertical lines by slope
    │
    ▼
[Step 5] Lane Overlay    →  Draw classified lines blended onto original frame
```

---

## Step-by-Step Design

### Step 1 — Pre-processing (Grayscale → Blur → Canny)

Convert to grayscale and suppress noise before edge detection.

```python
def preprocess(frame, scale=0.5):
    # Optional: downsample for speed (process at 50% resolution)
    small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
    gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, threshold1=50, threshold2=150)
    return edges, scale
```

**Why these values:**
- `GaussianBlur(5, 5)` removes camera noise without destroying line edges
- Canny `50 / 150` — the 1:3 ratio is the recommended heuristic; court lines are bright/white on a coloured surface so contrast is high and thresholds can be generous

> **Lightweight tip:** Downscale to 50% before processing (`scale=0.5`). Canny runtime is O(pixels), so half-resolution = 4× faster. Scale detected line coordinates back up afterwards.

---

### Step 2 — Region of Interest (ROI) Masking

Mask out the crowd, net posts, and sky so Hough only sees court lines.

```python
def apply_roi(edges, roi_polygon):
    """
    roi_polygon : np.array of shape (N, 2), dtype=np.int32
                  Vertices of a convex polygon enclosing the court.
    """
    mask   = np.zeros_like(edges)
    cv2.fillPoly(mask, [roi_polygon], 255)
    masked = cv2.bitwise_and(edges, mask)
    return masked
```

**How to obtain `roi_polygon`:**

- **Option A (hybrid):** Run the existing `CourtLineDetector.predict()` on the first frame to get the 14 keypoints. Take the 4 outermost ones as the polygon corners. Re-use for all subsequent frames.
- **Option B (static):** Hard-code a trapezoid that covers the typical broadcast court area (e.g., from (10%, 30%) to (90%, 90%) of the frame). Good enough when the camera is fixed.
- **Option C (adaptive):** Every _K_ frames (e.g., K=60), recompute the polygon from keypoints or via a simple bright-region detector.

**Option A is recommended** — it requires no manual tuning and the one-time ResNet50 call costs nothing at 24 fps over a full match.

---

### Step 3 — Hough Line Transform

Use the **probabilistic** variant (`HoughLinesP`) — it returns line *segments* rather than infinite lines and is significantly faster.

```python
def detect_lines(masked_edges):
    lines = cv2.HoughLinesP(
        masked_edges,
        rho=1,              # distance resolution (pixels)
        theta=np.pi / 180,  # angle resolution (1 degree)
        threshold=40,       # minimum votes to count as a line
        minLineLength=60,   # reject short noise segments
        maxLineGap=15       # bridge small gaps in a line
    )
    return lines  # shape (N, 1, 4): [[x1, y1, x2, y2], ...]
```

**Parameter tuning guide:**

| Parameter | Lower value | Higher value |
|---|---|---|
| `threshold` | More lines (incl. noise) | Fewer, more confident lines |
| `minLineLength` | Picks up short marks | Only long court lines |
| `maxLineGap` | No gap bridging | Connects dashed/interrupted lines |

Start with the values above; if too many spurious lines appear, increase `threshold` to 60–80.

---

### Step 4 — Slope and Spatial Classification

Separate detected segments into semantic groups based on their slope and position.

```python
def classify_lines(lines, frame_h, frame_w, scale=1.0):
    horizontal, vertical = [], []

    if lines is None:
        return horizontal, vertical

    for line in lines:
        x1, y1, x2, y2 = (coord / scale for coord in line[0])  # un-scale
        dx, dy = (x2 - x1), (y2 - y1)

        if dx == 0:                        # perfectly vertical
            slope = float('inf')
        else:
            slope = dy / dx

        if abs(slope) < 0.3:               # nearly horizontal → baselines, service lines
            horizontal.append((x1, y1, x2, y2))
        elif abs(slope) > 2.5:             # nearly vertical → sidelines, center line
            vertical.append((x1, y1, x2, y2))
        # else: diagonal / noise — discard

    return horizontal, vertical
```

**Optional refinements:**
- **Merge duplicates:** Cluster nearby parallel lines (by y-intercept for horizontals, x-intercept for verticals) and average them into a single representative line.
- **Extend to full width/height:** Fit a line through the segment endpoints and draw it across the full ROI to get continuous court lines.

```python
def extend_line(x1, y1, x2, y2, frame_h, frame_w):
    """Extend a segment to the frame edges using the line equation."""
    if x2 == x1:  # vertical
        return x1, 0, x1, frame_h
    slope = (y2 - y1) / (x2 - x1)
    b     = y1 - slope * x1
    x_l, x_r = 0, frame_w
    return x_l, int(slope * x_l + b), x_r, int(slope * x_r + b)
```

---

### Step 5 — Lane Overlay

Blend detected lines onto the original frame.

```python
def draw_court_lines(frame, horizontal_lines, vertical_lines):
    overlay = frame.copy()

    for (x1, y1, x2, y2) in horizontal_lines:
        cv2.line(overlay, (int(x1), int(y1)), (int(x2), int(y2)),
                 color=(0, 255, 0), thickness=2)   # green = baselines / service lines

    for (x1, y1, x2, y2) in vertical_lines:
        cv2.line(overlay, (int(x1), int(y1)), (int(x2), int(y2)),
                 color=(255, 165, 0), thickness=2)  # orange = sidelines

    # Blend: 70% original + 30% overlay
    return cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
```

---

## Proposed Class Structure

Replaces `CourtLineDetector` while staying compatible with the rest of the pipeline.

```python
class EdgeCourtDetector:
    def __init__(self, roi_polygon=None, scale=0.5,
                 canny_low=50, canny_high=150,
                 hough_threshold=40, min_line_length=60, max_line_gap=15):
        self.roi_polygon     = roi_polygon   # set later via set_roi_from_keypoints()
        self.scale           = scale
        self.canny_low       = canny_low
        self.canny_high      = canny_high
        self.hough_threshold = hough_threshold
        self.min_line_length = min_line_length
        self.max_line_gap    = max_line_gap

    def set_roi_from_keypoints(self, keypoints, margin=20):
        """Build ROI polygon from the 14 ResNet50 keypoints (run once)."""
        pts = keypoints.reshape(-1, 2).astype(np.int32)
        hull = cv2.convexHull(pts)
        # Add margin
        center = pts.mean(axis=0)
        expanded = ((hull.squeeze() - center) * (1 + margin / 100) + center).astype(np.int32)
        self.roi_polygon = expanded

    def detect(self, frame):
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (0, 0), fx=self.scale, fy=self.scale)
        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blur  = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, self.canny_low, self.canny_high)

        if self.roi_polygon is not None:
            scaled_roi = (self.roi_polygon * self.scale).astype(np.int32)
            mask = np.zeros_like(edges)
            cv2.fillPoly(mask, [scaled_roi], 255)
            edges = cv2.bitwise_and(edges, mask)

        lines = cv2.HoughLinesP(
            edges,
            rho=1, theta=np.pi / 180,
            threshold=self.hough_threshold,
            minLineLength=self.min_line_length,
            maxLineGap=self.max_line_gap
        )
        horizontal, vertical = self._classify(lines, h, w)
        return horizontal, vertical

    def _classify(self, lines, frame_h, frame_w):
        horizontal, vertical = [], []
        if lines is None:
            return horizontal, vertical
        s = self.scale
        for line in lines:
            x1, y1, x2, y2 = [c / s for c in line[0]]
            dx, dy = (x2 - x1), (y2 - y1)
            slope  = float('inf') if dx == 0 else dy / dx
            if abs(slope) < 0.3:
                horizontal.append((x1, y1, x2, y2))
            elif abs(slope) > 2.5:
                vertical.append((x1, y1, x2, y2))
        return horizontal, vertical

    def draw_lines_on_video(self, video_frames):
        output = []
        for frame in video_frames:
            h_lines, v_lines = self.detect(frame)
            output.append(draw_court_lines(frame, h_lines, v_lines))
        return output
```

---

## Integration with `main.py`

```python
# main.py (hybrid approach)

from court_line_detector import CourtLineDetector      # existing — used once
from court_line_detector import EdgeCourtDetector      # new — used per frame

# 1. Run ResNet50 once to get ROI
keypoint_detector = CourtLineDetector("models/keypoints_model.pth")
court_keypoints   = keypoint_detector.predict(video_frames[0])

# 2. Initialise the edge detector and set ROI from keypoints
edge_detector = EdgeCourtDetector(scale=0.5)
edge_detector.set_roi_from_keypoints(court_keypoints)

# 3. Replace draw_keypoints_on_video with edge-based overlay
output_video_frames = edge_detector.draw_lines_on_video(video_frames)
```

---

## Lightweight Optimisations Summary

| Technique | Saving |
|---|---|
| Process at 50% resolution (`scale=0.5`) | ~4× faster Canny + Hough |
| `HoughLinesP` instead of `HoughLines` | Fewer false positives, faster |
| ROI masking before Hough | Reduces search space significantly |
| ResNet50 runs only on frame 0 | No per-frame neural network cost |
| Skip every other frame (`frame_idx % 2`) | Halves total processing if needed |

For a 1080p 24 fps stream, the full classical pipeline (Steps 1–5) should comfortably run under 10 ms per frame on a modern CPU, compared to 80–200 ms for the ResNet50 model.
