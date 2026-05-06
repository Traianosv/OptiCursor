"""
core/camera.py — Camera Integration Module
==========================================
Provides :class:`CameraManager`, a self-contained OpenCV webcam wrapper for
OptiCursor.

Privacy guarantee
-----------------
No frame data is ever written to disk or sent over a network.  All numpy
arrays produced by this module are ephemeral in-memory buffers that are
discarded after each processing cycle.

Dependencies (external):
    - opencv-python  (cv2)
    - numpy          (np.ndarray)

Dependencies (internal):
    None — this module is intentionally free of other OptiCursor imports so
    that it can be tested in complete isolation.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Module-level logger
# ---------------------------------------------------------------------------
# We do NOT import utils.logger here to keep this module self-contained.
# A plain stdlib logger is perfectly sufficient for an isolated hardware
# module and avoids circular-import risk.
log = logging.getLogger(__name__)
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
                          datefmt="%Y-%m-%d %H:%M:%S")
    )
    log.addHandler(_handler)
    log.setLevel(logging.DEBUG)

# ---------------------------------------------------------------------------
# Preview constants (not tunable at runtime — fixed for the dashboard widget)
# ---------------------------------------------------------------------------
_PREVIEW_WIDTH: int = 320
_PREVIEW_HEIGHT: int = 180

# Maximum camera index probed by list_available_cameras().
_PROBE_RANGE: int = 10


class CameraManager:
    """
    Manages a single webcam capture session using OpenCV.

    The class separates *construction* from *connection*: creating an instance
    does not open any hardware resource.  Call :meth:`connect` (or use the
    context-manager protocol) to open the device.

    All frame data is kept strictly in-memory.  No pixels are persisted to
    disk or transmitted over any network interface.

    Example — explicit lifecycle::

        cam = CameraManager(camera_index=0, width=1280, height=720, fps=30)
        if cam.connect():
            ok, frame = cam.get_frame()   # full-res BGR array
            preview = cam.get_preview_frame()
        cam.disconnect()

    Example — context manager::

        with CameraManager() as cam:
            ok, frame = cam.get_frame()
    """

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        """
        Store configuration without opening any hardware resource.

        Args:
            camera_index: OS index of the webcam (0 = system default).
            width:        Requested capture width in pixels.
            height:       Requested capture height in pixels.
            fps:          Requested frames per second.
        """
        self._index: int = camera_index
        self._req_width: int = width
        self._req_height: int = height
        self._req_fps: int = fps
        self._cap: Optional[cv2.VideoCapture] = None
        log.debug(
            "CameraManager created (index=%d, %dx%d @ %d fps).",
            camera_index, width, height, fps,
        )

    # ------------------------------------------------------------------
    # Context manager protocol
    # ------------------------------------------------------------------

    def __enter__(self) -> "CameraManager":
        """Open the camera on entering a ``with`` block."""
        self.connect()
        return self

    def __exit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Optional[object],
    ) -> None:
        """Disconnect the camera on exiting a ``with`` block."""
        self.disconnect()

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """
        Open the webcam and apply the requested resolution and FPS settings.

        The driver may silently ignore the requested values; use the
        :attr:`resolution` property to read back what was actually set.

        Returns:
            ``True``  — camera opened and configured successfully.
            ``False`` — camera not found, already in use, or driver error.
        """
        log.info(
            "Connecting to camera index=%d (requested %dx%d @ %d fps) …",
            self._index, self._req_width, self._req_height, self._req_fps,
        )

        # Release any previously held capture before (re-)connecting.
        if self._cap is not None:
            self._cap.release()
            self._cap = None

        try:
            cap = cv2.VideoCapture(self._index)
        except Exception as exc:
            log.warning("Exception while opening camera %d: %s", self._index, exc)
            return False

        if not cap.isOpened():
            log.warning(
                "Camera index %d could not be opened. "
                "It may be absent or in use by another application.",
                self._index,
            )
            cap.release()
            return False

        # Apply requested settings; the driver may not honour them exactly.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self._req_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._req_height)
        cap.set(cv2.CAP_PROP_FPS,          self._req_fps)

        self._cap = cap
        actual_w, actual_h = self.resolution
        log.info(
            "Camera %d connected. Actual resolution: %dx%d.",
            self._index, actual_w, actual_h,
        )
        return True

    def disconnect(self) -> None:
        """
        Release the OpenCV VideoCapture and free the hardware resource.

        Safe to call even if the camera is already disconnected.
        """
        if self._cap is not None and self._cap.isOpened():
            self._cap.release()
            log.info("Camera %d disconnected.", self._index)
        else:
            log.debug("disconnect() called but camera was not open — no-op.")
        self._cap = None

    def is_connected(self) -> bool:
        """
        Return whether the camera is currently open and operational.

        Returns:
            ``True`` if the underlying :class:`cv2.VideoCapture` is open.
        """
        return self._cap is not None and self._cap.isOpened()

    # ------------------------------------------------------------------
    # Frame acquisition
    # ------------------------------------------------------------------

    def get_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        """
        Read one raw BGR frame from the webcam.

        The returned array is an ephemeral in-memory buffer.  Callers must
        process it immediately and must NOT write it to disk.

        Returns:
            A ``(success, frame)`` tuple where:

            * ``success`` — ``True`` if a valid frame was captured.
            * ``frame``   — ``numpy.ndarray`` of shape ``(H, W, 3)`` in BGR
              colour space, or ``None`` on failure.

        Notes:
            Returns ``(False, None)`` — rather than raising — on read timeout
            or driver errors so that the caller's loop can decide how to
            recover (retry, log, or abort).
        """
        if not self.is_connected():
            log.warning("get_frame() called while camera is not connected.")
            return False, None

        try:
            ret, frame = self._cap.read()  # type: ignore[union-attr]
        except Exception as exc:
            log.warning("Frame read raised an exception (timeout or driver error): %s", exc)
            return False, None

        if not ret or frame is None:
            log.warning(
                "Camera %d returned an empty frame (possible timeout or dropout).",
                self._index,
            )
            return False, None

        return True, frame

    def get_preview_frame(self) -> Optional[np.ndarray]:
        """
        Return a mirror-flipped, thumbnail-sized frame for the UI preview.

        This method is intended to be called by the UI thread.  It:

        1. Captures a full-resolution frame via :meth:`get_frame`.
        2. Applies :meth:`flip_frame` for a natural mirror orientation.
        3. Resizes to ``(320 × 180)`` to keep GUI rendering lightweight.

        The full-resolution frame from :meth:`get_frame` is what the detector
        pipeline should receive — never this downscaled preview.

        Returns:
            ``numpy.ndarray`` of shape ``(180, 320, 3)`` in BGR colour space,
            or ``None`` if the camera is not connected or a read failure occurs.
        """
        ok, frame = self.get_frame()
        if not ok or frame is None:
            return None

        flipped = CameraManager.flip_frame(frame)
        preview = cv2.resize(
            flipped,
            (_PREVIEW_WIDTH, _PREVIEW_HEIGHT),
            interpolation=cv2.INTER_LINEAR,
        )
        return preview

    # ------------------------------------------------------------------
    # Static utilities
    # ------------------------------------------------------------------

    @staticmethod
    def flip_frame(frame: np.ndarray) -> np.ndarray:
        """
        Mirror a frame horizontally so it behaves like a reflection.

        This transform makes the on-screen preview feel natural to the user
        (moving right appears to move right in the preview).

        Args:
            frame: BGR ``numpy.ndarray`` of shape ``(H, W, 3)``.

        Returns:
            Horizontally flipped ``numpy.ndarray`` of the same shape and dtype.
        """
        return cv2.flip(frame, 1)

    # ------------------------------------------------------------------
    # Camera discovery
    # ------------------------------------------------------------------

    @staticmethod
    def list_available_cameras() -> list[int]:
        """
        Probe OS camera indices 0–9 and return those that are accessible.

        Each candidate index is opened, immediately closed, and recorded if
        the open succeeded.  This is a blocking call; expect up to ~1–2 s on
        systems with many virtual devices.

        Returns:
            A list of integer camera indices (e.g. ``[0, 2]``) that can be
            passed to :class:`CameraManager`.  Empty list if none are found.
        """
        available: list[int] = []
        log.debug("Probing camera indices 0–%d …", _PROBE_RANGE - 1)

        for idx in range(_PROBE_RANGE):
            try:
                cap = cv2.VideoCapture(idx)
            except Exception as exc:
                log.debug("Index %d raised during probe: %s", idx, exc)
                continue

            if cap.isOpened():
                available.append(idx)
                log.debug("Camera index %d: available.", idx)
            else:
                log.debug("Camera index %d: not available.", idx)

            cap.release()

        log.info("Available cameras: %s", available)
        return available

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def resolution(self) -> tuple[int, int]:
        """
        Actual capture resolution as reported by the driver.

        The driver may not honour the width/height requested in
        :meth:`connect`, so this property reads the values back from the
        VideoCapture object.

        Returns:
            ``(width, height)`` in pixels, or ``(0, 0)`` if disconnected.
        """
        if self._cap is None:
            return 0, 0
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return w, h

    @property
    def actual_fps(self) -> float:
        """
        FPS as reported by the driver after :meth:`connect`.

        Returns:
            Float FPS value, or ``0.0`` if disconnected.
        """
        if self._cap is None:
            return 0.0
        return self._cap.get(cv2.CAP_PROP_FPS)

    @property
    def camera_index(self) -> int:
        """The OS index this manager was configured to use."""
        return self._index


# ---------------------------------------------------------------------------
# Manual smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Quick manual test: opens the default camera, prints the actual resolution,
    displays 100 mirror-flipped frames in a window, then disconnects cleanly.

    Run with:
        python core/camera.py
    """
    import sys

    print("=== OptiCursor — CameraManager smoke test ===\n")

    # 1. Discover available cameras.
    cameras = CameraManager.list_available_cameras()
    print(f"Available cameras: {cameras}")
    if not cameras:
        print("No cameras found. Exiting.")
        sys.exit(1)

    # 2. Connect to the default (index 0) camera.
    cam = CameraManager(camera_index=0, width=1280, height=720, fps=30)
    if not cam.connect():
        print("Failed to connect to camera 0. Exiting.")
        sys.exit(1)

    w, h = cam.resolution
    print(f"Actual resolution : {w} × {h}")
    print(f"Actual FPS        : {cam.actual_fps:.1f}")
    print("\nShowing 100 frames — press 'q' to quit early.\n")

    WINDOW = "OptiCursor — Camera Test (mirrored)"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    for frame_idx in range(100):
        ok, raw_frame = cam.get_frame()
        if not ok or raw_frame is None:
            print(f"Frame {frame_idx}: read failed, skipping.")
            time.sleep(0.033)
            continue

        # Show the mirrored full-res preview.
        display = CameraManager.flip_frame(raw_frame)
        cv2.imshow(WINDOW, display)

        # 'q' exits early.
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Early exit requested.")
            break

    cv2.destroyAllWindows()
    cam.disconnect()
    print("\nSmoke test complete.")
