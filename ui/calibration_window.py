"""
ui/calibration_window.py — Full-Screen OpenCV Calibration UI
=============================================================
Presents a guided, animated dot-fixation sequence that drives a
:class:`~core.calibration.CalibrationSession` with live camera input,
then returns a saved :class:`~core.gaze.CalibrationProfile`.

Visual design
-------------
* Pure black background, full-screen borderless window.
* White filled target dot (r = 15 px) at each calibration point.
* Animated shrinking ring (r: 60 → 15 px) shows collection progress.
* Green flash (0.2 s) on point completion before advancing.
* "Calibration Complete" message centred on screen for 2 s at the end.
* Small 160 × 90 camera preview in the top-right corner (toggleable).
* ESC cancels at any time and returns ``None``.

Loop
----
::

    get_frame()
        │
        ▼
    detector.process_frame()
        │
        ▼  (if face_detected)
    session.record_sample(avg_iris_x, avg_iris_y)
        │
        ▼  (render)
    draw target dot + animated ring + optional preview overlay
        │
        ▼  (on completion)
    session.compute_mapping() → CalibrationProfile → save → return

Dependencies (external):
    - opencv-python  (cv2 — windowed rendering)
    - numpy          (array operations)

Dependencies (internal):
    - core.camera        (CameraManager)
    - core.detector      (FaceDetector)
    - core.calibration   (CalibrationSession, SAMPLES_PER_POINT)
    - core.gaze          (CalibrationProfile)
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import cv2
import numpy as np

import config
from core.camera import CameraManager
from core.calibration import CalibrationSession, SAMPLES_PER_POINT
from core.detector import FaceDetector
from core.gaze import CalibrationProfile

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
log = logging.getLogger(__name__)
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    log.addHandler(_h)
    log.setLevel(logging.DEBUG)

# ---------------------------------------------------------------------------
# Visual constants
# ---------------------------------------------------------------------------
_BG         = (0, 0, 0)            # background  — pure black
_DOT_COL    = (255, 255, 255)       # target dot  — white
_RING_COL   = (180, 180, 180)       # outer ring  — light grey
_FLASH_COL  = (40, 200, 80)         # completion flash — green
_TEXT_COL   = (230, 230, 230)       # instruction text — off-white
_WARN_COL   = (50, 50, 220)         # "no face" warning — red (BGR)
_FACE_COL   = (60, 200, 60)         # "face OK" indicator — green (BGR)

_DOT_R      = 15    # target dot radius (pixels)
_RING_R_MAX = 60    # animated ring maximum radius
_RING_R_MIN = _DOT_R

_PREVIEW_W  = 160   # camera preview width
_PREVIEW_H  = 90    # camera preview height
_FLASH_SECS = 0.20  # green flash duration
_DONE_SECS  = 2.0   # "Calibration Complete" display duration

_FONT       = cv2.FONT_HERSHEY_SIMPLEX
_WINDOW     = "OptiCursor Calibration"


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

def run_calibration_ui(
    screen_width:      int,
    screen_height:     int,
    calibration_points: list[tuple[float, float]],
    save_path:          str,
    camera_index:       int  = 0,
    show_preview:       bool = True,
) -> Optional[CalibrationProfile]:
    """
    Run the full-screen interactive calibration sequence.

    The function blocks until calibration completes successfully, the user
    presses ESC to cancel, or the camera fails to open.

    Args:
        screen_width:         Physical screen width in pixels.
        screen_height:        Physical screen height in pixels.
        calibration_points:   Normalised (x, y) target positions — e.g.
                              ``[(0.1, 0.1), (0.5, 0.1), …]``.
        save_path:            JSON path where the profile is saved on success.
        camera_index:         Index of the camera to open (default 0).
        show_preview:         Whether to show the small live camera overlay.

    Returns:
        A :class:`~core.gaze.CalibrationProfile` on success, or ``None``
        if the user cancelled (ESC) or the camera could not be opened.
    """
    session = CalibrationSession(
        screen_width        = screen_width,
        screen_height       = screen_height,
        calibration_points  = calibration_points,
    )
    session.start()

    cam      = CameraManager(camera_index=camera_index,
                             width=config.FRAME_WIDTH,
                             height=config.FRAME_HEIGHT,
                             fps=config.TARGET_FPS)
    detector = FaceDetector()

    if not cam.connect():
        log.error("Calibration UI: camera failed to open.")
        return None

    _setup_window(screen_width, screen_height)

    result: Optional[CalibrationProfile] = None
    flash_until: float = 0.0     # monotonic time until green flash ends
    flashing: bool = False

    try:
        with detector:
            while True:
                # ── Capture frame ─────────────────────────────────────
                ok, frame = cam.get_frame()
                face_detected = False
                avg_iris: Optional[tuple[float, float]] = None

                if ok and frame is not None:
                    eye_data = detector.process_frame(frame)
                    face_detected = eye_data.face_detected
                    if face_detected:
                        lx, ly = eye_data.left_iris_center
                        rx, ry = eye_data.right_iris_center
                        avg_iris = ((lx + rx) * 0.5, (ly + ry) * 0.5)
                    preview_frame = _make_preview(frame) if show_preview else None
                else:
                    preview_frame = None

                # ── Record sample (if not flashing and face visible) ──
                now = time.monotonic()
                if not flashing and avg_iris is not None and not session.is_complete():
                    advanced = session.record_sample(avg_iris[0], avg_iris[1])
                    if advanced:
                        flashing   = True
                        flash_until = now + _FLASH_SECS

                # ── Check flash timeout ────────────────────────────────
                if flashing and now >= flash_until:
                    flashing = False

                # ── Build render canvas ────────────────────────────────
                canvas = np.zeros((screen_height, screen_width, 3), dtype=np.uint8)

                if session.is_complete():
                    _draw_complete(canvas, screen_width, screen_height)
                    cv2.imshow(_WINDOW, canvas)
                    cv2.waitKey(int(_DONE_SECS * 1_000))
                    # Compute + save profile.
                    try:
                        profile = session.compute_mapping()
                        session.save_profile(save_path)
                        result = profile
                    except Exception as exc:
                        log.error("compute_mapping failed: %s", exc)
                    break

                else:
                    tx, ty = session.current_target()
                    progress = session.collection_progress

                    if flashing:
                        _draw_flash(canvas, tx, ty)
                    else:
                        _draw_target(canvas, tx, ty, progress, face_detected)

                    _draw_hud(
                        canvas,
                        current   = session.current_index + 1,
                        total     = session.total_points,
                        face_ok   = face_detected,
                        sw        = screen_width,
                        sh        = screen_height,
                    )

                    if show_preview and preview_frame is not None:
                        _draw_preview(canvas, preview_frame, screen_width)

                cv2.imshow(_WINDOW, canvas)

                # ── Handle keyboard ────────────────────────────────────
                key = cv2.waitKey(1) & 0xFF
                if key == 27:   # ESC
                    log.info("Calibration cancelled by user (ESC).")
                    result = None
                    break

    finally:
        cam.disconnect()
        cv2.destroyWindow(_WINDOW)

    return result


# ---------------------------------------------------------------------------
# Window setup
# ---------------------------------------------------------------------------

def _setup_window(w: int, h: int) -> None:
    """Create a borderless full-screen OpenCV window."""
    cv2.namedWindow(_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(_WINDOW, w, h)
    cv2.setWindowProperty(_WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    log.debug("Calibration window created (%dx%d).", w, h)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _draw_target(
    canvas:       np.ndarray,
    tx:           int,
    ty:           int,
    progress:     float,
    face_ok:      bool,
) -> None:
    """
    Draw the animated target: shrinking outer ring + filled inner dot.

    The ring radius shrinks linearly from :data:`_RING_R_MAX` to
    :data:`_RING_R_MIN` as ``progress`` goes from 0.0 to 1.0.

    Args:
        canvas:   BGR image to draw onto (modified in place).
        tx, ty:   Target pixel coordinates.
        progress: Collection progress for the active point, in [0, 1].
        face_ok:  Whether the detector currently sees a face.
    """
    # Animated ring.
    ring_r = int(_RING_R_MAX - (_RING_R_MAX - _RING_R_MIN) * progress)
    thickness = max(1, int(3 * (1.0 - progress)) + 1)
    cv2.circle(canvas, (tx, ty), ring_r, _RING_COL, thickness, cv2.LINE_AA)

    # Target dot (dim red when face not detected, white when OK).
    dot_col = _DOT_COL if face_ok else (80, 80, 200)
    cv2.circle(canvas, (tx, ty), _DOT_R, dot_col, -1, cv2.LINE_AA)


def _draw_flash(canvas: np.ndarray, tx: int, ty: int) -> None:
    """Draw a solid green flash circle at the completed target position."""
    cv2.circle(canvas, (tx, ty), _RING_R_MAX, _FLASH_COL,  3,  cv2.LINE_AA)
    cv2.circle(canvas, (tx, ty), _DOT_R,      _FLASH_COL, -1,  cv2.LINE_AA)


def _draw_hud(
    canvas:  np.ndarray,
    current: int,
    total:   int,
    face_ok: bool,
    sw:      int,
    sh:      int,
) -> None:
    """Draw the instruction label and face-detection status indicator."""
    # Point counter.
    label = f"Look at the dot and hold still   [{current}/{total}]"
    _put_centred(canvas, label, sw // 2, sh - 40, scale=0.7, col=_TEXT_COL)

    # Face status badge (top-left corner).
    badge_col  = _FACE_COL if face_ok else _WARN_COL
    badge_text = "Face OK" if face_ok else "No face detected"
    cv2.putText(canvas, badge_text, (16, 36),
                _FONT, 0.65, badge_col, 2, cv2.LINE_AA)

    # ESC hint.
    cv2.putText(canvas, "ESC to cancel", (16, sh - 16),
                _FONT, 0.45, (120, 120, 120), 1, cv2.LINE_AA)


def _draw_complete(canvas: np.ndarray, sw: int, sh: int) -> None:
    """Draw the 'Calibration Complete' end screen."""
    _put_centred(canvas, "Calibration Complete", sw // 2, sh // 2 - 20,
                 scale=1.4, col=(80, 220, 80), thickness=2)
    _put_centred(canvas, "Saving profile…", sw // 2, sh // 2 + 40,
                 scale=0.7, col=_TEXT_COL)


def _draw_preview(
    canvas:       np.ndarray,
    preview:      np.ndarray,
    screen_width: int,
) -> None:
    """Composite the camera preview thumbnail into the top-right corner."""
    ph, pw = preview.shape[:2]
    x0 = screen_width - pw - 12
    y0 = 12
    canvas[y0:y0 + ph, x0:x0 + pw] = preview
    # Thin border.
    cv2.rectangle(canvas, (x0 - 1, y0 - 1), (x0 + pw, y0 + ph),
                  (80, 80, 80), 1)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _make_preview(frame: np.ndarray) -> np.ndarray:
    """
    Resize and horizontally flip a camera frame for the overlay thumbnail.

    The flip mirrors the image so the preview acts like a "selfie cam"
    which is more intuitive for users positioning their face.

    Args:
        frame: Raw BGR camera frame.

    Returns:
        BGR thumbnail of size (_PREVIEW_W, _PREVIEW_H).
    """
    thumb = cv2.resize(frame, (_PREVIEW_W, _PREVIEW_H),
                       interpolation=cv2.INTER_LINEAR)
    return cv2.flip(thumb, 1)


def _put_centred(
    canvas:    np.ndarray,
    text:      str,
    cx:        int,
    cy:        int,
    scale:     float = 1.0,
    col:       tuple[int, int, int] = (255, 255, 255),
    thickness: int = 1,
) -> None:
    """
    Draw ``text`` horizontally centred at ``(cx, cy)``.

    Args:
        canvas:    BGR image to draw onto (modified in place).
        text:      String to render.
        cx, cy:    Centre pixel coordinates.
        scale:     Font scale factor.
        col:       BGR colour tuple.
        thickness: Line thickness.
    """
    (tw, th), _ = cv2.getTextSize(text, _FONT, scale, thickness)
    x = cx - tw // 2
    y = cy + th // 2
    cv2.putText(canvas, text, (x, y), _FONT, scale, col, thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Convenience wrapper used by main.py / startup sequence
# ---------------------------------------------------------------------------

def calibrate_if_needed(
    screen_width:  int,
    screen_height: int,
    save_path:     str,
    show_preview:  bool = True,
) -> Optional[CalibrationProfile]:
    """
    Thin wrapper that runs the calibration UI using the points from
    :mod:`config`, passing all display parameters through.

    This is the function called from ``main.py`` when a fresh or
    forced calibration is required.

    Args:
        screen_width:  Physical screen width.
        screen_height: Physical screen height.
        save_path:     JSON path for the output profile.
        show_preview:  Whether to show the live camera thumbnail.

    Returns:
        A :class:`~core.gaze.CalibrationProfile`, or ``None`` if cancelled.
    """
    return run_calibration_ui(
        screen_width       = screen_width,
        screen_height      = screen_height,
        calibration_points = config.CALIBRATION_POINTS,
        save_path          = save_path,
        camera_index       = config.CAMERA_INDEX,
        show_preview       = show_preview,
    )
