import cv2
import numpy as np
import queue
import threading
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import config


def _clip_line_to_roi(x1, y1, x2, y2, roi_polygon):
    """
    Clip a line segment to the convex ROI polygon using the Liang-Barsky approach
    via cv2.clipLine against the polygon's bounding rect, then verify both endpoints
    are inside the polygon.
    """
    if roi_polygon is None:
        return x1, y1, x2, y2

    h = int(roi_polygon[:, 1].max()) + 10
    w = int(roi_polygon[:, 0].max()) + 10
    rect = (0, 0, w, h)
    inside, pt1, pt2 = cv2.clipLine(rect, (int(x1), int(y1)), (int(x2), int(y2)))
    if not inside:
        return None

    # Further clamp: walk each endpoint inward if outside the polygon
    def _inside(pt):
        return cv2.pointPolygonTest(roi_polygon.astype(np.float32), (float(pt[0]), float(pt[1])), False) >= 0

    # Binary search to find the last point on the segment that's inside the polygon
    def _clamp_endpoint(inside_pt, outside_pt, steps=12):
        a = np.array(inside_pt, dtype=float)
        b = np.array(outside_pt, dtype=float)
        for _ in range(steps):
            mid = (a + b) / 2
            if _inside(tuple(mid.astype(int))):
                a = mid
            else:
                b = mid
        return tuple(a.astype(int))

    p1, p2 = pt1, pt2
    if not _inside(p1):
        if not _inside(p2):
            return None
        p1 = _clamp_endpoint(p2, p1)
    if not _inside(p2):
        p2 = _clamp_endpoint(p1, p2)

    return p1[0], p1[1], p2[0], p2[1]


def draw_court_lines(frame, horizontal_lines, vertical_lines, roi_polygon=None):
    """Blend classified court lines onto a frame."""
    overlay = frame.copy()

    for (x1, y1, x2, y2) in horizontal_lines:
        clipped = _clip_line_to_roi(x1, y1, x2, y2, roi_polygon)
        if clipped is None:
            continue
        cx1, cy1, cx2, cy2 = clipped
        cv2.line(overlay, (int(cx1), int(cy1)), (int(cx2), int(cy2)),
                 color=config.LINE_COLOR_H, thickness=config.LINE_THICKNESS)

    for (x1, y1, x2, y2) in vertical_lines:
        clipped = _clip_line_to_roi(x1, y1, x2, y2, roi_polygon)
        if clipped is None:
            continue
        cx1, cy1, cx2, cy2 = clipped
        cv2.line(overlay, (int(cx1), int(cy1)), (int(cx2), int(cy2)),
                 color=config.LINE_COLOR_V, thickness=config.LINE_THICKNESS)

    alpha = config.OVERLAY_ALPHA
    return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)


class EdgeCourtDetector:
    """
    Lightweight classical CV court line detector.

    Pipeline per frame:
        Step 1 – Pre-processing  : resize → grayscale → Gaussian blur → Canny
        Step 2 – ROI masking     : mask out everything outside the court polygon
        Step 3 – Hough transform : HoughLinesP to find line segments
        Step 4 – Classification  : separate horizontal vs. vertical lines by slope
        Step 5 – Lane overlay    : draw colour-coded lines blended onto the frame

    Designed for use in a streaming context via run_stream(). For batch/offline
    use call detect() + draw_court_lines() directly per frame.

    Parameters
    ----------
    roi_polygon : np.ndarray or None
        Convex polygon (N×2 int32) enclosing the court. Set via
        set_roi_from_keypoints() or pass a manually defined polygon.
    scale : float
        Downscale factor applied before Canny/Hough (0.5 = 4× faster).
    canny_low, canny_high : int
        Lower and upper thresholds for Canny edge detection.
    hough_threshold : int
        Minimum accumulator votes for a Hough line.
    min_line_length : int
        Minimum segment length (pixels, at full resolution).
    max_line_gap : int
        Maximum gap to bridge within a segment (pixels, at full resolution).
    hough_every_n : int
        Re-run Hough only once every N frames; reuse cached result otherwise.
        Set to 1 to run every frame.
    ema_alpha : float
        Smoothing weight for exponential moving average on line endpoints.
        0 = never update, 1 = no smoothing. ~0.3 is a good default.
    static_mode : bool
        When True, detect lines on the very first frame and lock them permanently.
        All subsequent frames reuse those lines with zero per-frame compute.
        Ideal for fixed broadcast cameras where the court never moves.
    """

    def __init__(
        self,
        roi_polygon=None,
        scale=None,
        canny_low=None,
        canny_high=None,
        hough_threshold=None,
        min_line_length=None,
        max_line_gap=None,
        hough_every_n=None,
        ema_alpha=None,
        static_mode=None,
    ):
        self.roi_polygon      = roi_polygon
        self.scale            = scale            if scale            is not None else config.EDGE_SCALE
        self.canny_low        = canny_low        if canny_low        is not None else config.CANNY_LOW
        self.canny_high       = canny_high       if canny_high       is not None else config.CANNY_HIGH
        self.hough_threshold  = hough_threshold  if hough_threshold  is not None else config.HOUGH_THRESHOLD
        self.min_line_length  = min_line_length  if min_line_length  is not None else config.HOUGH_MIN_LENGTH
        self.max_line_gap     = max_line_gap     if max_line_gap     is not None else config.HOUGH_MAX_GAP
        self.hough_every_n    = hough_every_n    if hough_every_n    is not None else config.HOUGH_EVERY_N
        self.ema_alpha        = ema_alpha        if ema_alpha        is not None else config.EMA_ALPHA
        self.static_mode      = static_mode      if static_mode      is not None else config.STATIC_LINES

        # Internal state
        self._frame_count      = 0
        self._cached_h_lines   = []
        self._cached_v_lines   = []
        self._smoothed_h       = []   # EMA-smoothed horizontal line endpoints
        self._smoothed_v       = []   # EMA-smoothed vertical line endpoints
        self._lines_locked     = False
        self._locked_h         = []
        self._locked_v         = []
        self._roi_y_min        = None   # used for net-line exclusion
        self._roi_y_max        = None
        # Auto-derived per-video slopes (set by _auto_derive_slopes, else use config)
        self.slope_horizontal  = None
        self.slope_vertical    = None

    # ------------------------------------------------------------------
    # ROI helpers
    # ------------------------------------------------------------------

    def set_roi_from_keypoints(self, keypoints, margin_pct=None):
        """
        Build a convex-hull ROI polygon from the 14 ResNet50 keypoints and
        auto-derive slope thresholds so the detector adapts to any camera angle.

        Parameters
        ----------
        keypoints   : flat np.ndarray of shape (28,) — alternating x, y values
        margin_pct  : how much to expand the hull outward from its centroid (%)
        """
        if margin_pct is None:
            margin_pct = config.ROI_MARGIN_PCT
        pts    = keypoints.reshape(-1, 2).astype(np.float32)
        hull   = cv2.convexHull(pts).squeeze()          # (M, 2)
        hull_center = hull.mean(axis=0)
        expanded = (hull - hull_center) * (1.0 + margin_pct / 100.0) + hull_center
        self.roi_polygon = np.round(expanded).astype(np.int32)
        self._update_roi_y_range()
        self._auto_derive_slopes(pts)

    def set_roi_from_polygon(self, polygon):
        """Manually set the ROI from an (N, 2) int32 array of vertices."""
        self.roi_polygon = np.asarray(polygon, dtype=np.int32)
        self._update_roi_y_range()

    def _update_roi_y_range(self):
        """Cache the vertical extent of the ROI for net-line filtering."""
        if self.roi_polygon is not None:
            self._roi_y_min = float(self.roi_polygon[:, 1].min())
            self._roi_y_max = float(self.roi_polygon[:, 1].max())

    def _auto_derive_slopes(self, pts):
        """
        Estimate SLOPE_HORIZONTAL and SLOPE_VERTICAL from the keypoint geometry
        so the classifier adapts automatically to any camera angle.

        Strategy:
          - Find the top-left, top-right, bottom-left, bottom-right corners of
            the convex hull (by min/max of x+y and x-y).
          - The sideline slope is estimated from left-side top→bottom corner pair.
          - SLOPE_HORIZONTAL = midpoint between 0 and half the sideline slope.
          - SLOPE_VERTICAL   = midpoint between the sideline slope and infinity,
            capped at 3× the sideline slope so near-vertical cameras stay sane.
        """
        # Identify the four extreme corners of the court keypoints
        scores_sum  = pts[:, 0] + pts[:, 1]
        scores_diff = pts[:, 0] - pts[:, 1]
        top_left     = pts[np.argmin(scores_sum)]
        bottom_right = pts[np.argmax(scores_sum)]
        top_right    = pts[np.argmax(scores_diff)]
        bottom_left  = pts[np.argmin(scores_diff)]

        # Sideline slope from left side (top-left → bottom-left)
        dx_l = bottom_left[0] - top_left[0]
        dy_l = bottom_left[1] - top_left[1]
        slope_left = abs(dy_l / dx_l) if abs(dx_l) > 1 else 10.0

        # Sideline slope from right side (top-right → bottom-right)
        dx_r = bottom_right[0] - top_right[0]
        dy_r = bottom_right[1] - top_right[1]
        slope_right = abs(dy_r / dx_r) if abs(dx_r) > 1 else 10.0

        sideline_slope = (slope_left + slope_right) / 2.0

        # Set thresholds with a 30% margin on each side of the midpoint gap
        self.slope_horizontal = round(sideline_slope * 0.25, 3)
        self.slope_vertical   = round(sideline_slope * 0.60, 3)

        print(f"[EdgeCourtDetector] Auto slopes — sideline≈{sideline_slope:.2f} "
              f"→ SLOPE_HORIZONTAL={self.slope_horizontal}, SLOPE_VERTICAL={self.slope_vertical}")

    # ------------------------------------------------------------------
    # Core per-frame detection
    # ------------------------------------------------------------------

    def lock_lines_from_frame(self, frame):
        """
        Detect lines on the given frame and lock them permanently.
        All subsequent detect() calls will return these lines without
        running any further processing.
        """
        h_lines, v_lines = self._run_hough(frame)
        self._locked_h = h_lines
        self._locked_v = v_lines
        self._lines_locked = True

    def lock_lines_from_frames(self, frames):
        """
        Scan a list of frames and lock on the one with the most detected
        court lines. This avoids locking on a frame where a player is
        blocking part of the court boundary.
        """
        best_h, best_v = [], []
        best_count = -1
        for frame in frames:
            h, v = self._run_hough(frame)
            if len(h) + len(v) > best_count:
                best_count = len(h) + len(v)
                best_h, best_v = h, v
        self._locked_h = best_h
        self._locked_v = best_v
        self._lines_locked = True

    def unlock_lines(self):
        """Resume per-frame detection (disables static mode for this instance)."""
        self._lines_locked = False

    def detect(self, frame):
        """
        Run the full 5-step pipeline on a single frame.

        Returns
        -------
        horizontal_lines : list of (x1, y1, x2, y2) at full resolution
        vertical_lines   : list of (x1, y1, x2, y2) at full resolution
        """
        if self._lines_locked:
            return self._locked_h, self._locked_v

        self._frame_count += 1
        run_hough = (self._frame_count % self.hough_every_n == 0)

        if run_hough:
            h_lines, v_lines = self._run_hough(frame)
            self._cached_h_lines = h_lines
            self._cached_v_lines = v_lines
        else:
            h_lines = self._cached_h_lines
            v_lines = self._cached_v_lines

        # --- EMA smoothing ---
        h_lines = self._smooth(h_lines, '_smoothed_h')
        v_lines = self._smooth(v_lines, '_smoothed_v')

        return h_lines, v_lines

    # ------------------------------------------------------------------
    # Step 4 helper: classify by slope
    # ------------------------------------------------------------------

    def _classify(self, lines):
        horizontal, vertical = [], []
        if lines is None:
            return horizontal, vertical

        s = self.scale
        slope_h = self.slope_horizontal if self.slope_horizontal is not None else config.SLOPE_HORIZONTAL
        slope_v = self.slope_vertical   if self.slope_vertical   is not None else config.SLOPE_VERTICAL
        for line in lines:
            x1, y1, x2, y2 = [c / s for c in line[0]]   # un-scale to full resolution
            dx = x2 - x1
            dy = y2 - y1
            slope = float('inf') if dx == 0 else dy / dx

            if abs(slope) < slope_h:    # nearly horizontal → baselines, service lines
                # Exclude the net: it runs across the vertical centre of the court.
                # Any horizontal line whose midpoint Y falls within ±NET_FILTER_BAND
                # of the ROI centre is discarded.
                if self._roi_y_min is not None:
                    roi_height  = self._roi_y_max - self._roi_y_min
                    net_y       = ((self._roi_y_min + self._roi_y_max) / 2.0
                                   + roi_height * config.NET_FILTER_OFFSET)
                    half_band   = roi_height * config.NET_FILTER_BAND
                    mid_y       = (y1 + y2) / 2.0
                    if net_y - half_band < mid_y < net_y + half_band:
                        continue   # this is the net — skip
                horizontal.append((x1, y1, x2, y2))
            elif abs(slope) > slope_v:      # nearly vertical   → sidelines, center line
                vertical.append((x1, y1, x2, y2))
            # else: diagonal noise — discard

        return horizontal, vertical

    # ------------------------------------------------------------------
    # EMA smoothing
    # ------------------------------------------------------------------

    def _smooth(self, new_lines, attr):
        """
        Apply exponential moving average to a list of line endpoints.
        Handles the case where the number of detected lines changes between frames.
        """
        prev = getattr(self, attr)
        alpha = self.ema_alpha

        if not prev or len(prev) != len(new_lines):
            # First detection or line count changed — reset without smoothing
            setattr(self, attr, list(new_lines))
            return new_lines

        smoothed = []
        for (px1, py1, px2, py2), (nx1, ny1, nx2, ny2) in zip(prev, new_lines):
            sx1 = alpha * nx1 + (1 - alpha) * px1
            sy1 = alpha * ny1 + (1 - alpha) * py1
            sx2 = alpha * nx2 + (1 - alpha) * px2
            sy2 = alpha * ny2 + (1 - alpha) * py2
            smoothed.append((sx1, sy1, sx2, sy2))

        setattr(self, attr, smoothed)
        return smoothed

    # ------------------------------------------------------------------
    # Step 5: batch overlay (offline / VOD use)
    # ------------------------------------------------------------------

    def _run_hough(self, frame):
        """Run Steps 1–4 on a single frame and return (h_lines, v_lines)."""
        s     = self.scale
        small = cv2.resize(frame, (0, 0), fx=s, fy=s)
        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blur  = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, self.canny_low, self.canny_high)

        if self.roi_polygon is not None:
            scaled_roi = np.round(self.roi_polygon * s).astype(np.int32)
            mask = np.zeros_like(edges)
            cv2.fillPoly(mask, [scaled_roi], 255)
            edges = cv2.bitwise_and(edges, mask)

        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=self.hough_threshold,
            minLineLength=int(self.min_line_length * s),
            maxLineGap=int(self.max_line_gap * s),
        )
        return self._classify(lines)

    def draw_lines_on_video(self, video_frames):
        """
        Process a list of pre-loaded frames (batch/offline mode).
        Returns a new list with court lines drawn on every frame.
        In static_mode, scans the first STATIC_LOCK_FRAMES frames and locks
        on whichever yields the most detected lines — avoiding false locks
        on frames where a player is blocking part of the court.
        """
        if self.static_mode and not self._lines_locked:
            n = min(config.STATIC_LOCK_FRAMES, len(video_frames))
            self.lock_lines_from_frames(video_frames[:n])

        output = []
        for frame in video_frames:
            h_lines, v_lines = self.detect(frame)
            output.append(draw_court_lines(frame, h_lines, v_lines, self.roi_polygon))
        return output

    # ------------------------------------------------------------------
    # Streaming mode: producer-consumer with frame dropping
    # ------------------------------------------------------------------

    def run_stream(self, source=0, on_frame=None):
        """
        Run the pipeline on a live stream or video file with minimal latency.

        Uses a 3-thread producer-consumer architecture:
            Thread 1 (capture)  → cap_queue  → Thread 2 (process) → out_queue → Main (display)

        Both queues have maxsize=1 and use non-blocking puts so stale frames
        are dropped rather than buffered, ensuring display latency stays at 0.

        Parameters
        ----------
        source   : int or str — camera index or video file path
        on_frame : optional callback(frame, h_lines, v_lines) called after
                   each processed frame (e.g. for writing to disk)
        """
        cap_queue = queue.Queue(maxsize=1)
        out_queue = queue.Queue(maxsize=1)
        stop_event = threading.Event()

        def _capture():
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                print(f"[EdgeCourtDetector] Cannot open source: {source}")
                stop_event.set()
                return
            while not stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    stop_event.set()
                    break
                try:
                    cap_queue.put_nowait(frame)   # drop if processor is busy
                except queue.Full:
                    pass
            cap.release()

        def _process():
            while not stop_event.is_set():
                try:
                    frame = cap_queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                h_lines, v_lines = self.detect(frame)
                result = draw_court_lines(frame, h_lines, v_lines, self.roi_polygon)
                if on_frame:
                    on_frame(result, h_lines, v_lines)
                try:
                    out_queue.put_nowait(result)  # drop if display is busy
                except queue.Full:
                    pass

        t_cap  = threading.Thread(target=_capture, daemon=True)
        t_proc = threading.Thread(target=_process, daemon=True)
        t_cap.start()
        t_proc.start()

        print("[EdgeCourtDetector] Stream started. Press 'q' to quit.")
        while not stop_event.is_set():
            try:
                frame = out_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            cv2.imshow("Court Line Detector", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                stop_event.set()
                break

        t_cap.join()
        t_proc.join()
        cv2.destroyAllWindows()
        print("[EdgeCourtDetector] Stream stopped.")
