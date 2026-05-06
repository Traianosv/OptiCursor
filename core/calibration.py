"""
core/calibration.py — Calibration Session & Profile Management
===============================================================
Manages the multi-point gaze calibration procedure for OptiCursor.

Workflow
--------
::

    CalibrationSession.start()
        │
        ▼  (for each calibration point)
    session.record_sample(iris_x, iris_y)   ← called once per frame
        │  (30 samples per point)
        ▼
    session.compute_mapping()
        │  cv2.findHomography(gaze_pts, screen_pts)
        ▼
    CalibrationProfile  (3×3 homography matrix)
        │
        ▼
    session.save_profile(path)

Cache policy
------------
If a saved profile already exists, was created within the last 7 days, AND
was generated for the same screen resolution as the current display, it is
returned directly without re-running calibration.  Call
:func:`load_or_run_calibration` from the application layer to get this
behaviour automatically.

Dependencies (external):
    - numpy          (array arithmetic)
    - opencv-python  (cv2.findHomography)

Dependencies (internal):
    - core.gaze  (CalibrationProfile — the shared data contract)
"""

from __future__ import annotations

import datetime
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from core.gaze import CalibrationProfile

# ---------------------------------------------------------------------------
# Module-level logger (stdlib — keeps this module self-contained)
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

# How many frames to collect per calibration point.
SAMPLES_PER_POINT: int = 30

# Maximum age (days) for a cached calibration profile to be considered valid.
PROFILE_MAX_AGE_DAYS: int = 7


# ---------------------------------------------------------------------------
# CalibrationSession
# ---------------------------------------------------------------------------

class CalibrationSession:
    """
    Stateful object that manages a single calibration run.

    The session drives the caller through each calibration target point,
    collecting ``SAMPLES_PER_POINT`` iris-position frames per point, then
    computing a perspective homography that maps iris space to screen pixels.

    Typical usage::

        session = CalibrationSession(
            screen_width=1920,
            screen_height=1080,
            calibration_points=[(0.1,0.1), (0.5,0.1), (0.9,0.1),
                                 (0.1,0.9), (0.5,0.5), (0.9,0.9)],
        )
        session.start()

        while not session.is_complete():
            tx, ty = session.current_target()
            # … display dot at (tx, ty) …
            iris_x, iris_y = <run detector on camera frame>
            session.record_sample(iris_x, iris_y)

        profile = session.compute_mapping()
        session.save_profile("calibration_profile.json")

    Args:
        screen_width:        Physical screen width in pixels.
        screen_height:       Physical screen height in pixels.
        calibration_points:  Normalised (x, y) target positions in [0, 1].
    """

    def __init__(
        self,
        screen_width:        int,
        screen_height:       int,
        calibration_points:  list[tuple[float, float]],
    ) -> None:
        self._sw = screen_width
        self._sh = screen_height
        self._targets = list(calibration_points)

        # Mutable state — reset by start().
        self._current_index: int = 0
        self._samples: list[list[tuple[float, float]]] = []
        self._profile: Optional[CalibrationProfile] = None

        log.info(
            "CalibrationSession created (%dx%d, %d points).",
            screen_width, screen_height, len(self._targets),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """
        Reset all internal state and prepare to collect from the first point.

        Call this before beginning a (re-)calibration run.
        """
        self._current_index = 0
        self._samples = [[] for _ in self._targets]
        self._profile = None
        log.info(
            "CalibrationSession started — collecting %d samples per point.",
            SAMPLES_PER_POINT,
        )

    # ------------------------------------------------------------------
    # Querying current state
    # ------------------------------------------------------------------

    def is_complete(self) -> bool:
        """
        Return ``True`` once every target point has been fully sampled.

        After this returns ``True``, call :meth:`compute_mapping` to
        obtain the :class:`~core.gaze.CalibrationProfile`.
        """
        return self._current_index >= len(self._targets)

    def current_target(self) -> tuple[int, int]:
        """
        Return the current calibration target in **screen pixels**.

        Returns:
            ``(pixel_x, pixel_y)`` corresponding to the normalised position
            of the active target point.

        Raises:
            RuntimeError: If called after all points have been collected
                          (i.e., :meth:`is_complete` is ``True``).
        """
        if self.is_complete():
            raise RuntimeError(
                "current_target() called after calibration is complete."
            )
        nx, ny = self._targets[self._current_index]
        return int(nx * self._sw), int(ny * self._sh)

    @property
    def current_index(self) -> int:
        """Zero-based index of the point currently being collected."""
        return self._current_index

    @property
    def total_points(self) -> int:
        """Total number of calibration target points."""
        return len(self._targets)

    @property
    def samples_collected(self) -> int:
        """Number of samples collected for the current active point."""
        if self.is_complete():
            return SAMPLES_PER_POINT
        return len(self._samples[self._current_index])

    @property
    def collection_progress(self) -> float:
        """
        Fraction of samples collected for the active point, in [0.0, 1.0].

        Useful for driving the animated shrinking ring in the UI.
        """
        return self.samples_collected / SAMPLES_PER_POINT

    # ------------------------------------------------------------------
    # Sample collection
    # ------------------------------------------------------------------

    def record_sample(self, iris_x: float, iris_y: float) -> bool:
        """
        Record one iris gaze sample for the current calibration target.

        Call this once per camera frame while the face is detected and the
        user is fixating the displayed target dot.

        Args:
            iris_x: Normalised X coordinate of the averaged iris centre [0, 1].
            iris_y: Normalised Y coordinate of the averaged iris centre [0, 1].

        Returns:
            ``True`` if this sample **completed** the current point (the
            session has already advanced to the next point).
            ``False`` while still collecting samples for the current point.
        """
        if self.is_complete():
            return False

        self._samples[self._current_index].append((iris_x, iris_y))
        n = len(self._samples[self._current_index])

        log.debug(
            "Point %d/%d — sample %d/%d recorded (%.3f, %.3f).",
            self._current_index + 1, len(self._targets),
            n, SAMPLES_PER_POINT, iris_x, iris_y,
        )

        if n >= SAMPLES_PER_POINT:
            log.info(
                "Point %d/%d fully sampled.",
                self._current_index + 1, len(self._targets),
            )
            self._current_index += 1
            return True

        return False

    # ------------------------------------------------------------------
    # Mapping computation
    # ------------------------------------------------------------------

    def compute_mapping(self) -> CalibrationProfile:
        """
        Compute the homography mapping from gaze space to screen space.

        Uses :func:`cv2.findHomography` with RANSAC outlier rejection to
        produce a robust 3 × 3 perspective transform matrix.

        Steps:

        1. Average the 30 samples per point → one representative gaze coord.
        2. Build ``src_points`` (averaged iris positions, normalised).
        3. Build ``dst_points`` (known screen pixel positions).
        4. Compute homography.

        Returns:
            A :class:`~core.gaze.CalibrationProfile` ready for use by
            :class:`~core.gaze.GazeMapper`.

        Raises:
            RuntimeError: If calibration is not yet complete or findHomography
                          fails to produce a valid matrix.
        """
        if not self.is_complete():
            raise RuntimeError(
                "Cannot compute mapping — calibration is not complete "
                f"({self._current_index}/{len(self._targets)} points sampled)."
            )

        # Average samples → one (gx, gy) per target.
        src_pts = np.array(
            [np.mean(s, axis=0) for s in self._samples],
            dtype=np.float32,
        )  # shape (N, 2)

        # Known pixel positions for each target.
        dst_pts = np.array(
            [(nx * self._sw, ny * self._sh) for nx, ny in self._targets],
            dtype=np.float32,
        )  # shape (N, 2)

        log.debug("Source gaze points:\n%s", src_pts)
        log.debug("Destination screen points:\n%s", dst_pts)

        # Reshape for findHomography: (N, 1, 2)
        H, mask = cv2.findHomography(
            src_pts.reshape(-1, 1, 2),
            dst_pts.reshape(-1, 1, 2),
            method=cv2.RANSAC,
            ransacReprojThreshold=8.0,
        )

        if H is None:
            raise RuntimeError(
                "cv2.findHomography returned None — calibration data is "
                "degenerate (all gaze points may be collinear or identical)."
            )

        inliers = int(mask.sum()) if mask is not None else len(src_pts)
        log.info(
            "Homography computed (%d/%d inliers):\n%s",
            inliers, len(src_pts), H,
        )

        self._profile = CalibrationProfile(
            screen_width   = self._sw,
            screen_height  = self._sh,
            mapping_matrix = H.astype(np.float64),
        )
        return self._profile

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_profile(self, path: str) -> None:
        """
        Save the computed :class:`~core.gaze.CalibrationProfile` to disk.

        Delegates to :meth:`CalibrationProfile.save`.

        Args:
            path: Destination JSON file path.

        Raises:
            RuntimeError: If :meth:`compute_mapping` has not been called yet.
        """
        if self._profile is None:
            raise RuntimeError(
                "save_profile() called before compute_mapping()."
            )
        self._profile.save(path)

    @classmethod
    def load_profile(cls, path: str) -> CalibrationProfile:
        """
        Load a :class:`~core.gaze.CalibrationProfile` from a JSON file.

        Delegates to :meth:`CalibrationProfile.load`.

        Args:
            path: Source JSON file path.

        Returns:
            A :class:`~core.gaze.CalibrationProfile` instance.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        return CalibrationProfile.load(path)


# ---------------------------------------------------------------------------
# Cache-aware profile loader
# ---------------------------------------------------------------------------

def load_or_prompt_calibration(
    path:          str,
    screen_width:  int,
    screen_height: int,
) -> Optional[CalibrationProfile]:
    """
    Return a cached :class:`~core.gaze.CalibrationProfile` if one exists,
    is less than :data:`PROFILE_MAX_AGE_DAYS` old, and was generated for
    the same screen resolution.  Otherwise return ``None`` to signal that
    the caller should run the calibration UI.

    Args:
        path:          Path to the JSON calibration profile.
        screen_width:  Current physical screen width.
        screen_height: Current physical screen height.

    Returns:
        A valid :class:`~core.gaze.CalibrationProfile`, or ``None`` if
        calibration needs to be (re-)run.
    """
    p = Path(path)
    if not p.exists():
        log.info("No calibration profile found at '%s' — need calibration.", path)
        return None

    try:
        profile = CalibrationProfile.load(path)
    except Exception as exc:
        log.warning("Failed to load calibration profile: %s — need recalibration.", exc)
        return None

    # ── Age check ──────────────────────────────────────────────────────
    try:
        created = datetime.datetime.fromisoformat(
            profile.created_at.rstrip("Z")
        ).replace(tzinfo=datetime.timezone.utc)
        age = datetime.datetime.now(datetime.timezone.utc) - created
        if age.days >= PROFILE_MAX_AGE_DAYS:
            log.info(
                "Calibration profile is %d days old (limit=%d) — need recalibration.",
                age.days, PROFILE_MAX_AGE_DAYS,
            )
            return None
    except (ValueError, AttributeError) as exc:
        log.warning("Cannot parse profile timestamp (%s) — need recalibration.", exc)
        return None

    # ── Resolution check ───────────────────────────────────────────────
    if profile.screen_width != screen_width or profile.screen_height != screen_height:
        log.info(
            "Screen resolution changed (%dx%d → %dx%d) — need recalibration.",
            profile.screen_width, profile.screen_height,
            screen_width, screen_height,
        )
        return None

    log.info(
        "Using cached calibration profile (age=%s, %dx%d).",
        age, profile.screen_width, profile.screen_height,
    )
    return profile
