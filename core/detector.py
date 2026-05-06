"""
core/detector.py — Facial Landmark & Iris Detection Module
===========================================================
Wraps Google MediaPipe FaceMesh to extract 478 facial landmarks per frame
(including refined iris landmarks) and returns structured :class:`EyeData`
for use by the gaze-estimation and blink-detection modules.

Performance target
------------------
:meth:`FaceDetector.process_frame` is designed to complete in < 10 ms on a
modern CPU, leaving headroom within the 50 ms total-latency budget.  Only
the specific landmark indices required for EAR and iris are accessed; no
extra NumPy allocations are made inside the hot path.

Privacy guarantee
-----------------
No frame data is written to disk.  The debug overlay method is gated behind
an explicit call from the developer — it is never invoked by the processing
pipeline automatically.

Dependencies (external):
    - mediapipe      (FaceMesh, 478-point refined model)
    - numpy          (distance computation)
    - opencv-python  (cv2 — BGR→RGB conversion and debug drawing)

Dependencies (internal):
    None — this module is intentionally self-contained.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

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

# ---------------------------------------------------------------------------
# MediaPipe landmark index constants
# ---------------------------------------------------------------------------

# Iris centres (only available when refine_landmarks=True).
#   Landmark 468 → right iris centre (MediaPipe's perspective = user's right)
#   Landmark 473 → left  iris centre (MediaPipe's perspective = user's left)
# Note: MediaPipe uses the camera's perspective, not the subject's.
_LEFT_IRIS_CENTER_IDX:  int = 473
_RIGHT_IRIS_CENTER_IDX: int = 468

# Six-point eye contour used by the EAR formula (Soukupová & Čech, 2016).
# Order: [p1(outer corner), p2(top-outer), p3(top-inner),
#         p4(inner corner), p5(bot-inner), p6(bot-outer)]
_LEFT_EYE_EAR_IDX:  list[int] = [362, 385, 387, 263, 373, 380]
_RIGHT_EYE_EAR_IDX: list[int] = [33,  160, 158, 133, 153, 144]

# Eyelid top / bottom points (single landmarks that best represent the
# vertical extremes of each eyelid opening).
_LEFT_EYELID_TOP_IDX:    int = 386   # upper-lid centre, left eye
_LEFT_EYELID_BOTTOM_IDX: int = 374   # lower-lid centre, left eye
_RIGHT_EYELID_TOP_IDX:    int = 159  # upper-lid centre, right eye
_RIGHT_EYELID_BOTTOM_IDX: int = 145  # lower-lid centre, right eye

# Debug overlay colour scheme (BGR).
_COLOUR_IRIS   = (0,   255, 255)   # yellow
_COLOUR_EYELID = (255, 128,   0)   # sky-blue
_COLOUR_EAR    = (0,   200,   0)   # green


# ---------------------------------------------------------------------------
# Public data contract
# ---------------------------------------------------------------------------

@dataclass
class EyeData:
    """
    Structured output produced by :class:`FaceDetector` for a single frame.

    All ``(x, y)`` coordinates are **normalised to [0.0, 1.0]** relative to
    the frame's width and height respectively.  Pixel coordinates are never
    stored here.

    Attributes:
        left_iris_center:    Normalised (x, y) of the left iris centre.
        right_iris_center:   Normalised (x, y) of the right iris centre.
        left_ear:            Eye Aspect Ratio for the left eye  (~0 closed,
                             ~0.35 open).
        right_ear:           Eye Aspect Ratio for the right eye.
        left_eyelid_top:     Normalised (x, y) of the left upper eyelid.
        left_eyelid_bottom:  Normalised (x, y) of the left lower eyelid.
        right_eyelid_top:    Normalised (x, y) of the right upper eyelid.
        right_eyelid_bottom: Normalised (x, y) of the right lower eyelid centre.
        face_detected:       True if a face was confidently found by MediaPipe.
        low_light:           True if the frame brightness is too low (< 40 mean).

    Derived Attributes:
        avg_ear: The arithmetic mean of ``left_ear`` and ``right_ear``.
    """

    left_iris_center:    tuple[float, float] = (0.0, 0.0)
    right_iris_center:   tuple[float, float] = (0.0, 0.0)
    left_ear:            float               = 0.0
    right_ear:           float               = 0.0
    left_eyelid_top:     tuple[float, float] = (0.0, 0.0)
    left_eyelid_bottom:  tuple[float, float] = (0.0, 0.0)
    right_eyelid_top:    tuple[float, float] = (0.0, 0.0)
    right_eyelid_bottom: tuple[float, float] = (0.0, 0.0)
    left_eye_inner:      tuple[float, float] = (0.0, 0.0)
    left_eye_outer:      tuple[float, float] = (0.0, 0.0)
    right_eye_inner:     tuple[float, float] = (0.0, 0.0)
    right_eye_outer:     tuple[float, float] = (0.0, 0.0)
    face_detected:       bool                = False
    low_light:           bool                = False

    @property
    def avg_ear(self) -> float:
        """Mean EAR across both eyes — convenience shortcut for blink logic."""
        return (self.left_ear + self.right_ear) * 0.5


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class FaceDetector:
    """
    Real-time facial landmark and iris detector backed by MediaPipe FaceMesh.

    Usage — explicit lifecycle::

        detector = FaceDetector()
        eye_data = detector.process_frame(bgr_frame)
        detector.close()

    Usage — context manager::

        with FaceDetector() as detector:
            eye_data = detector.process_frame(bgr_frame)

    Performance notes:

    * ``process_frame`` avoids list comprehensions over all 478 landmarks.
      Only the ~14 indices actually needed are accessed via direct attribute
      lookup on the MediaPipe ``NormalizedLandmark`` objects — the fastest
      path available in the Python binding.
    * The BGR→RGB conversion uses a *non-writeable* view to skip an internal
      MediaPipe copy.
    """

    def __init__(
        self,
        max_num_faces: int = 1,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """
        Initialise MediaPipe FaceMesh.

        Args:
            max_num_faces:            Maximum number of faces to detect.
                                      Keep at 1 for best performance.
            refine_landmarks:         Must be ``True`` to enable the 10 iris
                                      landmarks (indices 468–477).
            min_detection_confidence: Minimum confidence for face detection.
            min_tracking_confidence:  Minimum confidence for landmark tracking
                                      on subsequent frames.
        """
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._refine = refine_landmarks
        log.info(
            "FaceDetector initialised "
            "(max_faces=%d, refine=%s, det_conf=%.2f, trk_conf=%.2f).",
            max_num_faces, refine_landmarks,
            min_detection_confidence, min_tracking_confidence,
        )

    # ------------------------------------------------------------------
    # Context-manager protocol
    # ------------------------------------------------------------------

    def __enter__(self) -> "FaceDetector":
        return self

    def __exit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Optional[object],
    ) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Primary API
    # ------------------------------------------------------------------

    def process_frame(self, bgr_frame: np.ndarray) -> EyeData:
        """
        Run FaceMesh inference on one BGR frame and return structured eye data.

        Performance contract: this method should complete in < 10 ms on a
        modern CPU (measured excluding I/O).  All coordinate arithmetic uses
        direct float attribute access — no NumPy allocations in the hot path.

        Args:
            bgr_frame: ``numpy.ndarray`` of shape ``(H, W, 3)``, dtype uint8,
                       in OpenCV BGR colour order.  Not modified in place.

        Returns:
            :class:`EyeData` with ``face_detected=True`` and all fields
            populated if a face was found; otherwise ``EyeData()`` with
            ``face_detected=False`` and all coordinates ``(0.0, 0.0)``.
        """
        gray_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray_frame)
        is_low_light = bool(brightness < 40)

        # --- BGR → RGB ---------------------------------------------------
        # Setting writeable=False allows MediaPipe to skip an internal copy.
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        mp_result = self._face_mesh.process(rgb)
        rgb.flags.writeable = True           # restore (good citizenship)

        if not mp_result.multi_face_landmarks:
            log.debug("No face detected.")
            return EyeData(low_light=is_low_light)

        # Direct access to the first (and only) face's landmark list.
        lm = mp_result.multi_face_landmarks[0].landmark

        # --- Iris centres ------------------------------------------------
        li  = lm[_LEFT_IRIS_CENTER_IDX]
        ri  = lm[_RIGHT_IRIS_CENTER_IDX]
        
        # Handle glasses/glare case where MediaPipe outputs (0.0, 0.0) for iris
        if (li.x == 0.0 and li.y == 0.0) or (ri.x == 0.0 and ri.y == 0.0):
            log.warning("Iris detection failed — possible glare.")
            return EyeData(low_light=is_low_light)

        # --- Eyelid extremes --------------------------------------------
        lt  = lm[_LEFT_EYELID_TOP_IDX]
        lb  = lm[_LEFT_EYELID_BOTTOM_IDX]
        rt  = lm[_RIGHT_EYELID_TOP_IDX]
        rb  = lm[_RIGHT_EYELID_BOTTOM_IDX]

        # --- Eye corners ------------------------------------------------
        # Indices derived from EAR points: p1=outer, p4=inner
        li_c = lm[_LEFT_EYE_EAR_IDX[3]]  # inner corner (index 263)
        lo_c = lm[_LEFT_EYE_EAR_IDX[0]]  # outer corner (index 362)
        ri_c = lm[_RIGHT_EYE_EAR_IDX[3]] # inner corner (index 133)
        ro_c = lm[_RIGHT_EYE_EAR_IDX[0]] # outer corner (index 33)

        # --- EAR (private helper, no NumPy alloc) -----------------------
        left_ear  = self._calculate_ear(lm, _LEFT_EYE_EAR_IDX)
        right_ear = self._calculate_ear(lm, _RIGHT_EYE_EAR_IDX)

        eye_data = EyeData(
            left_iris_center    = (li.x, li.y),
            right_iris_center   = (ri.x, ri.y),
            left_ear            = left_ear,
            right_ear           = right_ear,
            left_eyelid_top     = (lt.x, lt.y),
            left_eyelid_bottom  = (lb.x, lb.y),
            right_eyelid_top    = (rt.x, rt.y),
            right_eyelid_bottom = (rb.x, rb.y),
            left_eye_inner      = (li_c.x, li_c.y),
            left_eye_outer      = (lo_c.x, lo_c.y),
            right_eye_inner     = (ri_c.x, ri_c.y),
            right_eye_outer     = (ro_c.x, ro_c.y),
            face_detected       = True,
            low_light           = is_low_light,
        )

        log.debug(
            "EyeData | L-iris=(%.3f,%.3f) R-iris=(%.3f,%.3f) "
            "L-EAR=%.3f R-EAR=%.3f",
            li.x, li.y, ri.x, ri.y, left_ear, right_ear,
        )
        return eye_data

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _calculate_ear(
        self,
        landmarks: object,
        eye_indices: list[int],
    ) -> float:
        """
        Compute the Eye Aspect Ratio for one eye (Soukupová & Čech, 2016).

        Formula::

            EAR = (‖p2–p6‖ + ‖p3–p5‖) / (2 · ‖p1–p4‖)

        where the six points are indexed as::

            p1 = eye_indices[0]  (outer corner)
            p2 = eye_indices[1]  (upper-outer)
            p3 = eye_indices[2]  (upper-inner)
            p4 = eye_indices[3]  (inner corner)
            p5 = eye_indices[4]  (lower-inner)
            p6 = eye_indices[5]  (lower-outer)

        All coordinates are normalised [0, 1]; the aspect ratio is
        dimensionless.  A fully open eye returns roughly 0.25–0.40; a
        blink dips below ~0.21.

        Args:
            landmarks:   The MediaPipe ``NormalizedLandmarkList.landmark``
                         sequence (attribute access only — no NumPy).
            eye_indices: Six integer landmark indices in the canonical order
                         described above.

        Returns:
            EAR float in [0.0, ~0.4].  Returns ``0.0`` if the horizontal
            distance (denominator) is zero to avoid division errors.
        """
        # Access only the 6 needed landmarks by direct index.
        p1 = landmarks[eye_indices[0]]
        p2 = landmarks[eye_indices[1]]
        p3 = landmarks[eye_indices[2]]
        p4 = landmarks[eye_indices[3]]
        p5 = landmarks[eye_indices[4]]
        p6 = landmarks[eye_indices[5]]

        # Vertical distances (numerator).
        A = math.hypot(p2.x - p6.x, p2.y - p6.y)  # ‖p2 – p6‖
        B = math.hypot(p3.x - p5.x, p3.y - p5.y)  # ‖p3 – p5‖

        # Horizontal distance (denominator).
        C = math.hypot(p1.x - p4.x, p1.y - p4.y)  # ‖p1 – p4‖

        if C < 1e-9:
            return 0.0

        return (A + B) / (2.0 * C)

    # ------------------------------------------------------------------
    # Debug overlay (development use only)
    # ------------------------------------------------------------------

    def draw_debug_overlay(
        self,
        bgr_frame: np.ndarray,
        eye_data: EyeData,
    ) -> np.ndarray:
        """
        Annotate a BGR frame with iris centres, eyelid points, and EAR values.

        This method is **only** intended for development and manual testing.
        It is never called by the production processing pipeline.

        Args:
            bgr_frame: Source BGR frame (will be drawn on in-place).
            eye_data:  Populated :class:`EyeData` from :meth:`process_frame`.

        Returns:
            The same ``bgr_frame`` array with overlays drawn (in-place
            modification for efficiency; callers that need the original should
            pass a ``.copy()``).
        """
        if not eye_data.face_detected:
            return bgr_frame

        h, w = bgr_frame.shape[:2]

        def to_px(norm: tuple[float, float]) -> tuple[int, int]:
            """Convert normalised (x, y) → pixel (col, row)."""
            return int(norm[0] * w), int(norm[1] * h)

        # --- Iris circles -----------------------------------------------
        lc = to_px(eye_data.left_iris_center)
        rc = to_px(eye_data.right_iris_center)
        cv2.circle(bgr_frame, lc, 4, _COLOUR_IRIS, -1)
        cv2.circle(bgr_frame, lc, 12, _COLOUR_IRIS, 1)
        cv2.circle(bgr_frame, rc, 4, _COLOUR_IRIS, -1)
        cv2.circle(bgr_frame, rc, 12, _COLOUR_IRIS, 1)

        # --- Eyelid points ----------------------------------------------
        for pt_norm in (
            eye_data.left_eyelid_top,
            eye_data.left_eyelid_bottom,
            eye_data.right_eyelid_top,
            eye_data.right_eyelid_bottom,
        ):
            cv2.circle(bgr_frame, to_px(pt_norm), 3, _COLOUR_EYELID, -1)

        # --- EAR text labels --------------------------------------------
        cv2.putText(
            bgr_frame,
            f"L-EAR: {eye_data.left_ear:.3f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            _COLOUR_EAR,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            bgr_frame,
            f"R-EAR: {eye_data.right_ear:.3f}",
            (10, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            _COLOUR_EAR,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            bgr_frame,
            f"Avg EAR: {eye_data.avg_ear:.3f}",
            (10, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            _COLOUR_EAR,
            2,
            cv2.LINE_AA,
        )

        return bgr_frame

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """
        Release MediaPipe FaceMesh resources.

        Safe to call multiple times.  After calling, :meth:`process_frame`
        should not be used.
        """
        try:
            self._face_mesh.close()
            log.info("FaceDetector closed.")
        except Exception as exc:
            log.warning("Exception while closing FaceDetector: %s", exc)


# ---------------------------------------------------------------------------
# Manual smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Interactive console test.

    Opens the default webcam (index 0), feeds frames into FaceDetector, and
    prints EAR values + iris centres to stdout at ~10 fps.  Press 'q' in the
    preview window or Ctrl-C in the terminal to quit.

    Run with:
        python core/detector.py
    """
    import sys
    import time

    CAMERA_INDEX = 0
    DISPLAY_FPS  = 10
    FRAME_DELAY  = 1.0 / DISPLAY_FPS

    print("=== OptiCursor — FaceDetector smoke test ===\n")
    print("Press 'q' in the preview window or Ctrl-C to quit.\n")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {CAMERA_INDEX}.")
        sys.exit(1)

    detector = FaceDetector(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cv2.namedWindow("FaceDetector Debug", cv2.WINDOW_NORMAL)
    frame_count = 0

    try:
        while True:
            t0 = time.perf_counter()

            ret, frame = cap.read()
            if not ret or frame is None:
                print("Frame read failed — retrying …")
                time.sleep(0.1)
                continue

            eye_data = detector.process_frame(frame)

            # --- Console output (every frame) ---------------------------
            if eye_data.face_detected:
                print(
                    f"[{frame_count:05d}]  "
                    f"L-iris=({eye_data.left_iris_center[0]:.3f}, "
                    f"{eye_data.left_iris_center[1]:.3f})  "
                    f"R-iris=({eye_data.right_iris_center[0]:.3f}, "
                    f"{eye_data.right_iris_center[1]:.3f})  "
                    f"L-EAR={eye_data.left_ear:.3f}  "
                    f"R-EAR={eye_data.right_ear:.3f}  "
                    f"Avg={eye_data.avg_ear:.3f}"
                )
            else:
                print(f"[{frame_count:05d}]  No face detected.")

            frame_count += 1

            # --- Visual preview with overlay ----------------------------
            annotated = detector.draw_debug_overlay(frame.copy(), eye_data)
            # Mirror for natural feel.
            cv2.imshow("FaceDetector Debug", cv2.flip(annotated, 1))

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\nUser requested quit.")
                break

            # Throttle to ~10 fps for readable console output.
            elapsed = time.perf_counter() - t0
            sleep_s = FRAME_DELAY - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()
        print("Smoke test complete.")
