"""
core/gaze.py — Gaze Estimation & Cursor Mapping Module
=======================================================
Converts raw iris-centre positions (normalised [0, 1] frame coordinates)
produced by :class:`~core.detector.FaceDetector` into 2-D screen pixel
coordinates, with optional homography calibration and Kalman smoothing.

Pipeline
--------
::

    EyeData
        │
        ▼
    average(left_iris, right_iris)   →  normalised gaze point (0–1, 0–1)
        │
        ▼ (if calibrated)
    cv2.perspectiveTransform(gaze, mapping_matrix)
        │  (else)
    linear stretch to screen dimensions
        │
        ▼
    KalmanSmoother.update(x, y)      →  smoothed pixel position
        │
        ▼
    clamp to [0, W-1] × [0, H-1]    →  (int x, int y)

Privacy guarantee
-----------------
This module never calls pyautogui or any OS API.  It only computes
coordinates.  Cursor movement is dispatched from ``main.py``.

Dependencies (external):
    - numpy          (matrix arithmetic)
    - opencv-python  (cv2.perspectiveTransform for homography mapping)

Dependencies (internal):
    - core.detector  (EyeData)
    - core.smoother  (KalmanSmoother, ExponentialSmoother)
"""

from __future__ import annotations

import datetime
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

from core.detector import EyeData
from core.smoother import ExponentialSmoother, KalmanSmoother

# ---------------------------------------------------------------------------
# Module-level logger (stdlib only — keeps this module self-contained)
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

# Type alias accepted by GazeMapper's smoother slot.
_Smoother = Union[KalmanSmoother, ExponentialSmoother]


# ---------------------------------------------------------------------------
# CalibrationProfile
# ---------------------------------------------------------------------------

@dataclass
class CalibrationProfile:
    """
    Stores a perspective (homography) mapping from normalised gaze space to
    screen pixel space, along with metadata for persistence.

    The ``mapping_matrix`` is a **3 × 3** float64 array produced by
    :func:`cv2.findHomography` or :func:`cv2.getPerspectiveTransform`.
    It transforms a normalised gaze point ``(gx, gy, 1)`` into screen
    pixel coordinates via :func:`cv2.perspectiveTransform`.

    Attributes:
        screen_width:   Target screen width in pixels.
        screen_height:  Target screen height in pixels.
        mapping_matrix: ``numpy.ndarray`` of shape ``(3, 3)`` float64.
        created_at:     ISO 8601 timestamp string set at construction time.
    """

    screen_width:   int
    screen_height:  int
    mapping_matrix: np.ndarray
    created_at:     str = field(
        default_factory=lambda: datetime.datetime.utcnow().isoformat() + "Z"
    )

    def __post_init__(self) -> None:
        mat = np.asarray(self.mapping_matrix, dtype=np.float64)
        if mat.shape != (3, 3):
            raise ValueError(
                f"mapping_matrix must be shape (3, 3), got {mat.shape}."
            )
        self.mapping_matrix = mat

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """
        Serialise the profile to a JSON file.

        The ``mapping_matrix`` is stored as a nested list via
        ``ndarray.tolist()`` so the file is human-readable.

        Args:
            path: Destination file path (created or overwritten).
        """
        payload = {
            "screen_width":   self.screen_width,
            "screen_height":  self.screen_height,
            "mapping_matrix": self.mapping_matrix.tolist(),
            "created_at":     self.created_at,
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        log.info("CalibrationProfile saved → '%s'.", path)

    @classmethod
    def load(cls, path: str) -> "CalibrationProfile":
        """
        Deserialise a profile from a JSON file produced by :meth:`save`.

        Args:
            path: Source file path.

        Returns:
            A :class:`CalibrationProfile` instance.

        Raises:
            FileNotFoundError: If the file does not exist.
            KeyError:          If required keys are missing from the JSON.
            ValueError:        If the matrix has an unexpected shape.
        """
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        try:
            profile = cls(
                screen_width   = int(raw["screen_width"]),
                screen_height  = int(raw["screen_height"]),
                mapping_matrix = np.array(raw["mapping_matrix"], dtype=np.float64),
                created_at     = raw.get(
                    "created_at",
                    datetime.datetime.utcnow().isoformat() + "Z",
                ),
            )
        except KeyError as exc:
            raise KeyError(f"Calibration file missing key: {exc}") from exc
        log.info(
            "CalibrationProfile loaded ← '%s' (screen=%dx%d, created=%s).",
            path, profile.screen_width, profile.screen_height, profile.created_at,
        )
        return profile


# ---------------------------------------------------------------------------
# GazeMapper
# ---------------------------------------------------------------------------

class GazeMapper:
    """
    Converts :class:`~core.detector.EyeData` into screen pixel coordinates.

    The mapper supports two modes:

    * **Calibrated** (via :meth:`set_calibration`): applies a 3 × 3
      homography transform for accurate, personalised mapping.
    * **Uncalibrated** (default): uses a direct linear stretch of normalised
      iris position to screen dimensions — useful as a first-run approximation.

    In both modes the raw pixel estimate is passed through a pluggable
    :attr:`smoother` (defaults to :class:`~core.smoother.KalmanSmoother`)
    before being clamped to valid screen bounds and returned.

    This class **does not** call pyautogui or any OS cursor API.
    Cursor movement is the responsibility of the caller.

    Args:
        screen_width:  Physical screen width in pixels.
        screen_height: Physical screen height in pixels.
        smoother:      A :class:`KalmanSmoother` or :class:`ExponentialSmoother`
                       instance.  If ``None``, a default
                       :class:`KalmanSmoother` is created automatically.
    """

    def __init__(
        self,
        screen_width:  int,
        screen_height: int,
        smoother: Optional[_Smoother] = None,
    ) -> None:
        self._sw: int = screen_width
        self._sh: int = screen_height
        self._smoother: _Smoother = (
            smoother if smoother is not None else KalmanSmoother()
        )
        self._profile: Optional[CalibrationProfile] = None
        self.gaze_offscreen: bool = False
        log.info(
            "GazeMapper initialised (screen=%dx%d, smoother=%s).",
            screen_width, screen_height, type(self._smoother).__name__,
        )

    # ------------------------------------------------------------------
    # Calibration management
    # ------------------------------------------------------------------

    def set_calibration(self, profile: CalibrationProfile) -> None:
        """
        Load a :class:`CalibrationProfile` into the mapper.

        After calling this method, :meth:`map_gaze` uses the profile's
        homography matrix instead of the linear fallback.

        Args:
            profile: A :class:`CalibrationProfile` whose ``screen_width``
                     and ``screen_height`` should match those passed to
                     ``__init__`` for correct results.
        """
        if (profile.screen_width != self._sw
                or profile.screen_height != self._sh):
            log.warning(
                "CalibrationProfile screen size (%dx%d) differs from "
                "GazeMapper screen size (%dx%d) — mapping may be inaccurate.",
                profile.screen_width, profile.screen_height,
                self._sw, self._sh,
            )
        self._profile = profile
        log.info(
            "Calibration profile set (created=%s).", profile.created_at
        )

    def clear_calibration(self) -> None:
        """Remove the current calibration, reverting to linear mapping."""
        self._profile = None
        self._smoother.reset()
        log.info("Calibration cleared — reverting to linear mapping.")

    @property
    def is_calibrated(self) -> bool:
        """``True`` if a calibration profile is currently loaded."""
        return self._profile is not None

    # ------------------------------------------------------------------
    # Primary mapping API
    # ------------------------------------------------------------------

    def map_gaze(self, eye_data: EyeData) -> Optional[tuple[int, int]]:
        """
        Convert :class:`~core.detector.EyeData` to smoothed screen coordinates.

        Steps:

        a. Return ``None`` immediately if ``eye_data.face_detected`` is ``False``.
        b. Average left and right iris centres to form a single gaze point.
        c. Apply calibrated homography (if available) or linear stretch.
        d. Pass through the smoother.
        e. Clamp to ``[0, screen_width-1] × [0, screen_height-1]``.
        f. Return ``(x_pixels, y_pixels)`` as a pair of integers.

        Args:
            eye_data: Structured eye data from the detector.

        Returns:
            ``(x, y)`` pixel coordinates, or ``None`` if no face was detected.
        """
        if not eye_data.face_detected:
            self._smoother.reset()
            return None

        # (a) Calculate relative iris position within the eye socket.
        gx, gy = self._extract_relative_gaze(eye_data)

        # (b) Map normalised gaze → raw screen pixels.
        if self._profile is not None:
            raw_x, raw_y = self._apply_homography(gx, gy, self._profile.mapping_matrix)
        else:
            raw_x, raw_y = self._linear_map(gx, gy)

        # (c) Smooth.
        if self._smoother is not None:
            sx, sy = self._smoother.update(raw_x, raw_y)
        else:
            sx, sy = raw_x, raw_y

        # (c.1) Check bounds before clamp
        self.gaze_offscreen = bool(sx < 0 or sx >= self._sw or sy < 0 or sy >= self._sh)

        # (d) Clamp.
        px = int(max(0, min(self._sw - 1, round(sx))))
        py = int(max(0, min(self._sh - 1, round(sy))))

        log.debug("map_gaze → raw=(%.1f, %.1f) smooth=(%.1f, %.1f) px=(%d, %d)",
                  raw_x, raw_y, sx, sy, px, py)
        return px, py

    def estimate_without_calibration(
        self, eye_data: EyeData
    ) -> Optional[tuple[int, int]]:
        """
        Approximate screen position using a direct linear stretch.

        This method bypasses the stored calibration profile entirely and
        uses the raw iris position.  It is useful as a first-run preview
        before the user completes calibration.

        The result is **not** passed through the smoother so that the caller
        can see the raw jitter (useful for UI feedback during calibration).

        Args:
            eye_data: Structured eye data from the detector.

        Returns:
            ``(x, y)`` pixel coordinates, or ``None`` if no face was detected.
        """
        if not eye_data.face_detected:
            return None

        gx, gy = self._extract_relative_gaze(eye_data)
        raw_x, raw_y = self._linear_map(gx, gy)
        px = int(max(0, min(self._sw - 1, round(raw_x))))
        py = int(max(0, min(self._sh - 1, round(raw_y))))
        return px, py

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_relative_gaze(
        self, eye_data: EyeData
    ) -> tuple[float, float]:
        """
        Calculate the normalised position of the irises relative to the eye sockets.
        This isolates eye movement from head movement.
        """
        def rel_pos(iris, inner, outer, top, bottom):
            min_x = min(inner[0], outer[0])
            max_x = max(inner[0], outer[0])
            min_y = min(top[1], bottom[1])
            max_y = max(top[1], bottom[1])
            w = max_x - min_x
            h = max_y - min_y
            rx = (iris[0] - min_x) / w if w > 1e-5 else 0.5
            ry = (iris[1] - min_y) / h if h > 1e-5 else 0.5
            return max(0.0, min(1.0, rx)), max(0.0, min(1.0, ry))

        left_rx, left_ry = rel_pos(
            eye_data.left_iris_center,
            eye_data.left_eye_inner, eye_data.left_eye_outer,
            eye_data.left_eyelid_top, eye_data.left_eyelid_bottom
        )
        right_rx, right_ry = rel_pos(
            eye_data.right_iris_center,
            eye_data.right_eye_inner, eye_data.right_eye_outer,
            eye_data.right_eyelid_top, eye_data.right_eyelid_bottom
        )

        return (left_rx + right_rx) * 0.5, (left_ry + right_ry) * 0.5

    def _linear_map(self, gx: float, gy: float) -> tuple[float, float]:
        """
        Scale normalised gaze coordinates linearly to screen pixels.

        Args:
            gx: Normalised gaze X in [0, 1].
            gy: Normalised gaze Y in [0, 1].

        Returns:
            ``(pixel_x, pixel_y)`` — not yet clamped.
        """
        return gx * self._sw, gy * self._sh

    @staticmethod
    def _apply_homography(
        gx: float,
        gy: float,
        matrix: np.ndarray,
    ) -> tuple[float, float]:
        """
        Transform a normalised gaze point through a 3 × 3 homography matrix.

        Uses :func:`cv2.perspectiveTransform` which is numerically robust
        (handles the homogeneous division internally).

        Args:
            gx:     Normalised gaze X in [0, 1].
            gy:     Normalised gaze Y in [0, 1].
            matrix: 3 × 3 perspective transform matrix (float64).

        Returns:
            ``(screen_x, screen_y)`` in pixel space — not yet clamped.
        """
        # perspectiveTransform expects shape (1, N, 2).
        pts = np.array([[[gx, gy]]], dtype=np.float64)
        result = cv2.perspectiveTransform(pts, matrix)  # → (1, 1, 2)
        return float(result[0, 0, 0]), float(result[0, 0, 1])


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Quick integration test: constructs a GazeMapper with a synthetic identity
    calibration profile and feeds it a sequence of fake EyeData instances.

    Run with:
        python core/gaze.py
    """
    import math as _math

    print("=== GazeMapper + KalmanSmoother integration test ===\n")

    SW, SH = 1920, 1080

    # Identity homography for a unit square → screen.
    src = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    dst = np.array([[0, 0], [SW, 0], [SW, SH], [0, SH]], dtype=np.float32)
    H, _ = cv2.findHomography(src, dst)

    profile = CalibrationProfile(
        screen_width=SW,
        screen_height=SH,
        mapping_matrix=H.astype(np.float64),
    )
    profile.save("/tmp/test_calibration.json")
    loaded = CalibrationProfile.load("/tmp/test_calibration.json")

    mapper = GazeMapper(screen_width=SW, screen_height=SH)
    mapper.set_calibration(loaded)

    print(f"{'i':>4}  {'gx':>8}  {'gy':>8}  {'px':>6}  {'py':>6}")
    print("-" * 40)

    rng = np.random.default_rng(seed=0)
    for i in range(20):
        t = i / 20.0
        gx = 0.1 + 0.8 * _math.sin(_math.pi * t)
        gy = 0.1 + 0.8 * t
        # Inject noise
        gx += float(rng.normal(0, 0.01))
        gy += float(rng.normal(0, 0.01))
        gx = max(0.0, min(1.0, gx))
        gy = max(0.0, min(1.0, gy))

        fake = EyeData(
            left_iris_center=(gx - 0.005, gy),
            right_iris_center=(gx + 0.005, gy),
            left_ear=0.3,
            right_ear=0.3,
            face_detected=True,
        )
        result = mapper.map_gaze(fake)
        print(f"{i:>4}  {gx:>8.4f}  {gy:>8.4f}  {result[0]:>6}  {result[1]:>6}")

    # Test face_detected=False branch
    no_face = EyeData(face_detected=False)
    assert mapper.map_gaze(no_face) is None, "Expected None for no-face frame"
    print("\nNone returned for face_detected=False ✓")
    print("\nSmoke test complete.")
