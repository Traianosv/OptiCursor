"""
main.py — OptiCursor Application Entry Point
=============================================
Bootstraps the entire application:

  1. Configures the application-wide logger.
  2. Registers the global pause/resume hotkey via pynput.
  3. Starts the core processing loop in a daemon :class:`threading.Thread`.
  4. Launches the PyQt5 GUI dashboard on the main thread.

The processing loop:
  Camera → Detector → GazeMapper → GazeSmoother → pyautogui.moveTo
                                 ↘ BlinkDetector → pyautogui.click

Dependencies (external):
    - PyQt5       (QApplication — must run on the main thread)
    - pynput      (global hotkey listener)
    - pyautogui   (cursor movement)
    - opencv-python (frame capture)

Dependencies (internal):
    - config
    - utils.logger
    - core.camera
    - core.detector
    - core.gaze
    - core.blink
    - core.smoother
    - core.calibration
    - ui.dashboard
    - ui.settings
"""

from __future__ import annotations

import sys
import time
import threading
from pathlib import Path
import pyautogui
from PyQt5.QtWidgets import QApplication

# ── Environment configuration ──────────────────────────────────────────────
# Disable OpenCV's automatic camera permission prompt (crashes on background thread)
import os
os.environ["OPENCV_AVFOUNDATION_SKIP_AUTH"] = "1"

# ── Internal imports ───────────────────────────────────────────────────────
import config
from utils.logger import configure_logging, get_logger
from core.camera import CameraManager
from core.detector import FaceDetector
from core.gaze import GazeMapper, CalibrationProfile
from core.blink import BlinkDetector, ClickExecutor
from core.smoother import KalmanSmoother
from core.calibration import load_or_prompt_calibration
from ui.calibration_window import calibrate_if_needed
from ui.dashboard import MainDashboard

# Logging
# ---------------------------------------------------------------------------
configure_logging()
log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Global shared state
# ---------------------------------------------------------------------------
_calibrate_requested = threading.Event()
_settings_updated = threading.Event()

class MainController:
    """
    Core application controller orchestrating the camera, detector,
    and UI interactions via a dedicated background thread.
    """
    def __init__(self, dashboard: MainDashboard):
        self.dashboard = dashboard
        self.tracking_active = True
        self._app_running = True
        self._thread: Optional[threading.Thread] = None

        screen_w, screen_h = pyautogui.size()
        self.smoother = KalmanSmoother(process_noise=0.1, measurement_noise=1.0)
        self.blink_detector = BlinkDetector(
            ear_threshold    = config.EAR_BLINK_THRESHOLD,
            double_window_ms = config.DOUBLE_BLINK_WINDOW_MS,
            triple_window_ms = config.TRIPLE_BLINK_WINDOW_MS,
            min_blink_ms     = config.MIN_BLINK_DURATION_MS,
            max_blink_ms     = config.MAX_BLINK_DURATION_MS,
        )
        self.click_executor = ClickExecutor(failsafe=False)
        self.gaze_mapper = GazeMapper(
            screen_width=screen_w,
            screen_height=screen_h,
            smoother=self.smoother,
        )

        self.cam = CameraManager(
            camera_index=config.CAMERA_INDEX,
            width=config.FRAME_WIDTH,
            height=config.FRAME_HEIGHT,
            fps=config.TARGET_FPS,
        )
        self.detector = FaceDetector()
        
        # Load calibration
        profile = load_or_prompt_calibration(
            path=config.CALIBRATION_PROFILE_PATH,
            screen_width=screen_w,
            screen_height=screen_h,
        )
        if profile:
            self.gaze_mapper.set_calibration(profile)
        else:
            log.warning("No calibration profile available. Using uncalibrated mapping.")

    def run(self) -> None:
        """Main loop, runs in a daemon thread at 30fps."""
        log.info("Processing loop started.")
        
        if not self.cam.connect():
            log.error("Camera failed to open. Exiting processing loop.")
            self.dashboard.signals.error_occurred.emit("Camera not found or already in use.")
            return

        self.detector.__enter__() # initialize mediapipe
        
        try:
            fps_samples: list[float] = []
            consecutive_no_face = 0
            idle_mode = False

            while self._app_running:
                if _settings_updated.is_set():
                    self.blink_detector.ear_threshold = config.EAR_BLINK_THRESHOLD
                    self.blink_detector.double_window_ms = config.DOUBLE_BLINK_WINDOW_MS
                    self.blink_detector.triple_window_ms = config.TRIPLE_BLINK_WINDOW_MS
                    _settings_updated.clear()

                if _calibrate_requested.is_set():
                    _calibrate_requested.clear()
                    was_active = self.tracking_active
                    self.tracking_active = False
                    
                    self.cam.disconnect()
                    profile = calibrate_if_needed(
                        screen_width=self.gaze_mapper._sw,
                        screen_height=self.gaze_mapper._sh,
                        save_path=config.CALIBRATION_PROFILE_PATH,
                        show_preview=True,
                    )
                    if profile:
                        self.gaze_mapper.set_calibration(profile)
                    
                    self.cam.connect()
                    self.tracking_active = was_active
                    continue

                loop_start = time.perf_counter()

                ok, frame = self.cam.get_frame()
                if not ok or frame is None:
                    log.warning("Frame read failed — retrying.")
                    self.dashboard.signals.camera_status_changed.emit(False)
                    time.sleep(0.05)
                    continue
                    
                self.dashboard.signals.camera_status_changed.emit(True)
                
                if getattr(config, "SHOW_PREVIEW", True):
                    try:
                        self.dashboard.frame_queue.put_nowait(frame.copy())
                    except Exception:
                        pass # Drop frame if queue is full

                eye_data = self.detector.process_frame(frame)
                self.dashboard.signals.face_status_changed.emit(eye_data.face_detected)

                if eye_data.low_light:
                    self.dashboard.signals.low_light_warning.emit()

                if not eye_data.face_detected:
                    consecutive_no_face += 1
                    if consecutive_no_face > 90:
                        idle_mode = True
                else:
                    consecutive_no_face = 0
                    idle_mode = False

                if self.tracking_active and not idle_mode:
                    coords = self.gaze_mapper.map_gaze(eye_data)
                    self.dashboard.signals.offscreen_warning.emit(self.gaze_mapper.gaze_offscreen)
                    
                    if coords is not None:
                        px, py = coords
                        pyautogui.moveTo(px, py, duration=0)
                        blink_event = self.blink_detector.update(eye_data.avg_ear)
                        self.click_executor.execute(blink_event)
                    else:
                        self.blink_detector.reset()

                # FPS telemetry.
                elapsed = time.perf_counter() - loop_start
                target_fps = 10.0 if idle_mode else float(config.TARGET_FPS)
                frame_interval = 1.0 / target_fps
                
                fps_samples.append(1.0 / elapsed if elapsed > 0 else target_fps)
                if len(fps_samples) >= int(target_fps):
                    avg_fps = sum(fps_samples) / len(fps_samples)
                    self.dashboard.signals.fps_updated.emit(avg_fps)
                    fps_samples.clear()

                # Cap to target FPS.
                sleep_time = frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        except Exception as exc:
            log.exception("Unhandled error in processing loop: %s", exc)
            self.dashboard.signals.error_occurred.emit(str(exc))
        finally:
            self.cam.disconnect()
            self.detector.__exit__(None, None, None)

        log.info("Processing loop exited.")

    def pause(self) -> None:
        self.tracking_active = False

    def resume(self) -> None:
        self.tracking_active = True
        
    def stop(self) -> None:
        self._app_running = False

    def start_thread(self) -> None:
        self._thread = threading.Thread(
            target=self.run,
            name="OptiCursorProcessingLoop",
            daemon=True,
        )
        self._thread.start()
        log.info("Processing thread started (id=%d).", self._thread.ident)

    def join_thread(self) -> None:
        if self._thread:
            self._thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def launch() -> int:
    """
    Initialise all subsystems and start the application.

    Returns:
        Exit code (0 = success, non-zero = error).
    """
    log.info("OptiCursor starting up …")

    # Qt application (must be created on the main thread).
    qt_app = QApplication(sys.argv)
    # Important: Do not close app when window is closed, since it minimizes to tray
    qt_app.setQuitOnLastWindowClosed(False)
    qt_app.setApplicationName("OptiCursor")

    # Dashboard window.
    dashboard = MainDashboard()
    controller = MainController(dashboard)
    
    def _on_ui_status_changed(status: str) -> None:
        if status == "tracking":
            controller.resume()
        else:
            controller.pause()

    dashboard.signals.calibrate_requested.connect(_calibrate_requested.set)
    dashboard.signals.settings_updated.connect(_settings_updated.set)
    dashboard.signals.status_changed.connect(_on_ui_status_changed)
    dashboard.signals.app_quit.connect(controller.stop)
    dashboard.show()

    controller.start_thread()

    # Hand control to the Qt event loop (blocks until the application quits).
    exit_code = qt_app.exec_()

    # Shutdown.
    log.info("Application closing …")
    controller.stop()
    controller.join_thread()
    log.info("Shutdown complete.")
    return exit_code

if __name__ == "__main__":
    sys.exit(launch())
