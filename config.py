# =============================================================================
# Tennis Analysis System — Configuration
# Switch profiles by changing ACTIVE_PROFILE below.
# =============================================================================

ACTIVE_PROFILE = "default"   # Options: "vienna", "default"

# =============================================================================
# PROFILES
# =============================================================================

_PROFILES = {

    # -------------------------------------------------------------------------
    # Vienna indoor court (dark blue, broadcast overhead angle) — tuned & working
    # -------------------------------------------------------------------------
    "vienna": dict(
        EDGE_SCALE        = 0.5,
        CANNY_LOW         = 50,
        CANNY_HIGH        = 150,
        ROI_MARGIN_PCT    = 9,
        HOUGH_THRESHOLD   = 35,
        HOUGH_MIN_LENGTH  = 80,
        HOUGH_MAX_GAP     = 80,
        NET_FILTER_BAND   = 0.18,
        NET_FILTER_OFFSET = -0.12,
        SLOPE_HORIZONTAL  = 0.3,
        SLOPE_VERTICAL    = 0.5,
        STATIC_LINES      = True,
        STATIC_LOCK_FRAMES= 15,
        HOUGH_EVERY_N     = 3,
        EMA_ALPHA         = 0.3,
        LINE_COLOR_H      = (0, 255, 0),
        LINE_COLOR_V      = (0, 165, 255),
        LINE_THICKNESS    = 2,
        OVERLAY_ALPHA     = 0.7,
    ),

    # -------------------------------------------------------------------------
    # Default / generic — starting point for new videos, tweak from here
    # -------------------------------------------------------------------------
    "default": dict(
        EDGE_SCALE        = 0.5,
        CANNY_LOW         = 50,
        CANNY_HIGH        = 150,
        ROI_MARGIN_PCT    = 9,
        HOUGH_THRESHOLD   = 35,
        HOUGH_MIN_LENGTH  = 80,
        HOUGH_MAX_GAP     = 80,
        NET_FILTER_BAND   = 0.18,
        NET_FILTER_OFFSET = -0.12,
        SLOPE_HORIZONTAL  = 0.3,
        SLOPE_VERTICAL    = 0.5,
        STATIC_LINES      = True,
        STATIC_LOCK_FRAMES= 15,
        HOUGH_EVERY_N     = 3,
        EMA_ALPHA         = 0.3,
        LINE_COLOR_H      = (0, 255, 0),
        LINE_COLOR_V      = (0, 165, 255),
        LINE_THICKNESS    = 2,
        OVERLAY_ALPHA     = 0.7,
    ),
}

# =============================================================================
# Load active profile into module-level names (rest of code is unchanged)
# =============================================================================

_p = _PROFILES[ACTIVE_PROFILE]

EDGE_SCALE         = _p["EDGE_SCALE"]
CANNY_LOW          = _p["CANNY_LOW"]
CANNY_HIGH         = _p["CANNY_HIGH"]
ROI_MARGIN_PCT     = _p["ROI_MARGIN_PCT"]
HOUGH_THRESHOLD    = _p["HOUGH_THRESHOLD"]
HOUGH_MIN_LENGTH   = _p["HOUGH_MIN_LENGTH"]
HOUGH_MAX_GAP      = _p["HOUGH_MAX_GAP"]
NET_FILTER_BAND    = _p["NET_FILTER_BAND"]
NET_FILTER_OFFSET  = _p["NET_FILTER_OFFSET"]
SLOPE_HORIZONTAL   = _p["SLOPE_HORIZONTAL"]
SLOPE_VERTICAL     = _p["SLOPE_VERTICAL"]
STATIC_LINES       = _p["STATIC_LINES"]
STATIC_LOCK_FRAMES = _p["STATIC_LOCK_FRAMES"]
HOUGH_EVERY_N      = _p["HOUGH_EVERY_N"]
EMA_ALPHA          = _p["EMA_ALPHA"]
LINE_COLOR_H       = _p["LINE_COLOR_H"]
LINE_COLOR_V       = _p["LINE_COLOR_V"]
LINE_THICKNESS     = _p["LINE_THICKNESS"]
OVERLAY_ALPHA      = _p["OVERLAY_ALPHA"]
