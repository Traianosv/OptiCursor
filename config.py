"""
config.py — OptiCursor Global Configuration
============================================
Central store for all application-wide constants and user-editable settings.
Import this module wherever a tunable parameter is needed; never hard-code
magic numbers in other modules.

No dependencies on other OptiCursor modules.
"""

# ---------------------------------------------------------------------------
# Camera / Capture Settings
# ---------------------------------------------------------------------------

# Index of the webcam to use (0 = default system camera).
CAMERA_INDEX: int = 0

# Desired capture resolution (pixels).  Higher values improve landmark
# accuracy but increase CPU load.
FRAME_WIDTH: int = 1280
FRAME_HEIGHT: int = 720

# Target frames per second for the capture/processing loop.
TARGET_FPS: int = 30

# ---------------------------------------------------------------------------
# Gaze Smoothing
# ---------------------------------------------------------------------------

# Exponential moving-average coefficient applied to the mapped cursor
# position.  Range [0, 1]: higher = smoother but laggier, lower = snappier.
SMOOTHING_FACTOR: float = 0.7

# ---------------------------------------------------------------------------
# Blink Detection
# ---------------------------------------------------------------------------

# Eye Aspect Ratio below which an eye is considered "closed".
# Typical open-eye EAR ≈ 0.25-0.30; blink dips below ~0.21.
EAR_BLINK_THRESHOLD: float = 0.21

# Maximum inter-blink gap (milliseconds) that groups two blinks into a
# double-blink gesture (→ left-click).
DOUBLE_BLINK_WINDOW_MS: int = 600

# Maximum inter-blink gap (milliseconds) that groups three blinks into a
# triple-blink gesture (→ right-click).
TRIPLE_BLINK_WINDOW_MS: int = 1000

# Minimum duration (milliseconds) an EAR dip must last to count as a blink
# (filters out noise / micro-saccades).
MIN_BLINK_DURATION_MS: int = 50

# Maximum duration (milliseconds) for a blink; longer closures are treated
# as deliberate eye-closes, not click gestures.
MAX_BLINK_DURATION_MS: int = 300

# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

# Normalised (x, y) screen positions used during calibration.
# Values in range [0.0, 1.0] relative to screen width/height.
CALIBRATION_POINTS: list[tuple[float, float]] = [
    (0.1, 0.1),   # top-left
    (0.5, 0.1),   # top-center
    (0.9, 0.1),   # top-right
    (0.1, 0.9),   # bottom-left
    (0.5, 0.5),   # center
    (0.9, 0.9),   # bottom-right
]

# File path (relative to CWD) where the calibration model is persisted.
CALIBRATION_PROFILE_PATH: str = "calibration_profile.json"

# ---------------------------------------------------------------------------
# Hotkeys
# ---------------------------------------------------------------------------

# Key combination that toggles the tracking pause/resume state.
# Format follows pynput's HotKey string convention.
PAUSE_HOTKEY: str = "ctrl+shift+p"
