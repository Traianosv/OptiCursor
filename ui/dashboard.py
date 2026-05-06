"""
ui/dashboard.py — Main GUI Dashboard
=====================================
Provides the primary application window using PyQt5. Features a minimalist,
dark-themed, accessibility-focused UI with:
  - Live camera preview (15 FPS via queue)
  - Status indicators (Camera, Face Detected, Tracking Active)
  - Control buttons (Settings, Calibrate, Pause/Resume)
  - System Tray integration with minimization and notifications
  - Global hotkey listener for pause/resume

Dependencies (external):
    - PyQt5
    - numpy
    - opencv-python
    - pynput

Dependencies (internal):
    - config
    - utils.logger
    - ui.settings
"""

from __future__ import annotations

import queue
import logging
import threading
from typing import Optional

import cv2
import numpy as np
from pynput import keyboard

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSystemTrayIcon, QMenu,
    QAction, QApplication, QStyle, QFrame
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QObject, QEvent
from PyQt5.QtGui import QFont, QColor, QPalette, QImage, QPixmap, QIcon

import config
from utils.logger import get_logger
from ui.settings import SettingsDialog

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Global Hotkey Listener Thread
# ---------------------------------------------------------------------------

class HotkeySignals(QObject):
    """Signals emitted by the hotkey listener."""
    toggle_tracking = pyqtSignal()


class HotkeyListenerThread(threading.Thread):
    """
    Daemon thread that listens for the global pause/resume hotkey and
    emits a Qt signal when pressed.
    """
    def __init__(self, signals: HotkeySignals) -> None:
        super().__init__(name="HotkeyListenerThread", daemon=True)
        self.signals = signals
        self._listener: Optional[keyboard.GlobalHotKeys] = None

    def run(self) -> None:
        def on_activate():
            self.signals.toggle_tracking.emit()

        try:
            hotkey_str = getattr(config, "PAUSE_HOTKEY", "<ctrl>+<alt>+p")
            self._listener = keyboard.GlobalHotKeys({hotkey_str: on_activate})
            self._listener.start()
            self._listener.join()
        except Exception as exc:
            log.error("Hotkey listener failed: %s", exc)

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()


# ---------------------------------------------------------------------------
# Dashboard Window
# ---------------------------------------------------------------------------

class TrackingSignals(QObject):
    """Signals used to communicate between the processing thread and the UI."""
    fps_updated = pyqtSignal(float)
    status_changed = pyqtSignal(str)   # "tracking" | "paused" | "stopped"
    error_occurred = pyqtSignal(str)
    
    # Internal UI updates
    camera_status_changed = pyqtSignal(bool)
    face_status_changed = pyqtSignal(bool)
    low_light_warning = pyqtSignal()
    offscreen_warning = pyqtSignal(bool)
    
    # UI -> Processing Loop
    calibrate_requested = pyqtSignal()
    settings_updated = pyqtSignal()
    app_quit = pyqtSignal()


class MainDashboard(QMainWindow):
    """
    Main minimalist dashboard window for OptiCursor.
    """
    def __init__(self) -> None:
        super().__init__()
        self.signals = TrackingSignals()
        
        # State
        self._is_tracking = True
        self._camera_ok = False
        self._face_ok = False
        self._show_camera = getattr(config, "SHOW_PREVIEW", True)
        
        # Communication queue for camera frames (from background loop)
        self.frame_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=2)
        
        self._setup_window()
        self._setup_ui()
        self._setup_tray()
        self._setup_hotkey()
        self._connect_signals()
        
        # Start the timer for updating the camera preview (~15fps)
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(66)
        self._preview_timer.timeout.connect(self._update_preview)
        self._preview_timer.start()
        
        log.info("MainDashboard initialized.")

    def _setup_window(self) -> None:
        self.setWindowTitle("OptiCursor")
        self.setFixedSize(420, 320)
        self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        self.setStyleSheet("""
            QMainWindow, QWidget#centralWidget {
                background-color: #1A1A2E;
                color: #E0E0E0;
                font-family: "Segoe UI", sans-serif;
            }
            QLabel { color: #E0E0E0; }
            QPushButton {
                background-color: #2D2D44;
                color: #E0E0E0;
                border: 1px solid #4A4A6A;
                border-radius: 4px;
                padding: 6px 12px;
            }
            QPushButton:hover {
                background-color: #3D3D5A;
                border: 1px solid #5A5A8A;
            }
            QPushButton:pressed {
                background-color: #1A1A2E;
            }
        """)

    def _setup_ui(self) -> None:
        central = QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)
        
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(15, 15, 15, 10)
        main_layout.setSpacing(10)
        
        # --- Camera Preview Area ---
        cam_layout = QVBoxLayout()
        cam_layout.setSpacing(5)
        
        self._cam_preview = QLabel()
        self._cam_preview.setFixedSize(320, 180)
        self._cam_preview.setAlignment(Qt.AlignCenter)
        self._cam_preview.setStyleSheet("background-color: #0F0F1A; border: 1px solid #2D2D44;")
        self._cam_preview.setText("Camera Off")
        
        self._toggle_cam_btn = QPushButton("Hide Camera" if self._show_camera else "Show Camera")
        self._toggle_cam_btn.setFixedWidth(120)
        self._toggle_cam_btn.clicked.connect(self._on_toggle_camera)
        
        cam_h_layout = QHBoxLayout()
        cam_h_layout.addStretch()
        cam_h_layout.addWidget(self._cam_preview)
        cam_h_layout.addStretch()
        
        btn_h_layout = QHBoxLayout()
        btn_h_layout.addStretch()
        btn_h_layout.addWidget(self._toggle_cam_btn)
        btn_h_layout.addStretch()
        
        cam_layout.addLayout(cam_h_layout)
        cam_layout.addLayout(btn_h_layout)
        main_layout.addLayout(cam_layout)
        
        # --- Status Panel ---
        status_layout = QHBoxLayout()
        status_layout.setSpacing(15)
        status_layout.setAlignment(Qt.AlignCenter)
        
        self._status_camera = self._create_status_indicator("Camera")
        self._status_face = self._create_status_indicator("Face Detected")
        self._status_tracking = self._create_status_indicator("Tracking Active")
        
        status_layout.addWidget(self._status_camera)
        status_layout.addWidget(self._status_face)
        status_layout.addWidget(self._status_tracking)
        main_layout.addLayout(status_layout)
        
        # --- Warnings ---
        self._warning_label = QLabel()
        self._warning_label.setStyleSheet("color: #e74c3c; font-weight: bold; font-size: 11px;")
        self._warning_label.setAlignment(Qt.AlignCenter)
        self._warning_label.hide()
        main_layout.addWidget(self._warning_label)
        
        # --- Button Row ---
        btn_row_layout = QHBoxLayout()
        btn_row_layout.setSpacing(10)
        
        self._settings_btn = QPushButton("⚙ Settings")
        self._calibrate_btn = QPushButton("🎯 Calibrate")
        self._pause_btn = QPushButton("⏸ Pause")
        
        btn_row_layout.addWidget(self._settings_btn)
        btn_row_layout.addWidget(self._calibrate_btn)
        btn_row_layout.addWidget(self._pause_btn)
        main_layout.addLayout(btn_row_layout)
        
        main_layout.addStretch()
        
        # --- Footer ---
        self._fps_label = QLabel("FPS: —")
        self._fps_label.setStyleSheet("color: #666666; font-size: 10px;")
        self._fps_label.setAlignment(Qt.AlignRight | Qt.AlignBottom)
        main_layout.addWidget(self._fps_label)
        
        # Set initial indicator states
        self._update_indicator(self._status_camera, False, "#e74c3c", "#2ecc71")
        self._update_indicator(self._status_face, False, "#f1c40f", "#2ecc71")
        self._update_indicator(self._status_tracking, True, "#888888", "#2ecc71")

    def _create_status_indicator(self, text: str) -> QLabel:
        lbl = QLabel(f"● {text}")
        lbl.setFont(QFont("Segoe UI", 10))
        return lbl

    def _update_indicator(self, label: QLabel, state: bool, color_false: str, color_true: str) -> None:
        color = color_true if state else color_false
        text = label.text()[1:] # strip old bullet
        label.setText(f"●{text}")
        label.setStyleSheet(f"color: {color};")

    def _setup_tray(self) -> None:
        self.tray_icon = QSystemTrayIcon(self)
        # Use a standard icon for simplicity, or provide a custom one
        icon = self.style().standardIcon(QStyle.SP_ComputerIcon)
        self.tray_icon.setIcon(icon)
        self.tray_icon.setToolTip("OptiCursor")
        
        tray_menu = QMenu()
        tray_menu.setStyleSheet("""
            QMenu { background-color: #1A1A2E; color: #E0E0E0; border: 1px solid #2D2D44; }
            QMenu::item:selected { background-color: #3D3D5A; }
        """)
        
        show_action = QAction("Show Dashboard", self)
        show_action.triggered.connect(self.showNormal)
        
        self.pause_action = QAction("Pause Tracking", self)
        self.pause_action.triggered.connect(self._on_pause_resume)
        
        calibrate_action = QAction("Recalibrate", self)
        calibrate_action.triggered.connect(self._on_calibrate)
        
        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self._quit_app)
        
        tray_menu.addAction(show_action)
        tray_menu.addAction(self.pause_action)
        tray_menu.addAction(calibrate_action)
        tray_menu.addSeparator()
        tray_menu.addAction(quit_action)
        
        self.tray_icon.setContextMenu(tray_menu)
        self.tray_icon.activated.connect(self._on_tray_activated)
        self.tray_icon.show()

    def _setup_hotkey(self) -> None:
        self.hotkey_signals = HotkeySignals()
        self.hotkey_signals.toggle_tracking.connect(self._on_pause_resume)
        self.hotkey_thread = HotkeyListenerThread(self.hotkey_signals)
        self.hotkey_thread.start()

    def _connect_signals(self) -> None:
        self.signals.fps_updated.connect(self._on_fps_updated)
        self.signals.status_changed.connect(self._on_status_changed)
        self.signals.camera_status_changed.connect(self._on_camera_status)
        self.signals.face_status_changed.connect(self._on_face_status)
        self.signals.low_light_warning.connect(self._on_low_light)
        self.signals.offscreen_warning.connect(self._on_offscreen)
        
        self._settings_btn.clicked.connect(self._on_settings)
        self._calibrate_btn.clicked.connect(self._on_calibrate)
        self._pause_btn.clicked.connect(self._on_pause_resume)

    # ------------------------------------------------------------------
    # Update loop for Camera Preview
    # ------------------------------------------------------------------
    def _update_preview(self) -> None:
        if not self._show_camera:
            return
            
        frame = None
        # Drain the queue to get the latest frame
        try:
            while True:
                frame = self.frame_queue.get_nowait()
        except queue.Empty:
            pass
            
        if frame is not None:
            # frame is expected to be BGR
            rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_img.shape
            bytes_per_line = ch * w
            qimg = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qimg)
            
            # Scale to preview area
            scaled = pixmap.scaled(
                self._cam_preview.width(), self._cam_preview.height(),
                Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self._cam_preview.setPixmap(scaled)

    # ------------------------------------------------------------------
    # Slot handlers
    # ------------------------------------------------------------------
    def _on_toggle_camera(self) -> None:
        self._show_camera = not self._show_camera
        if self._show_camera:
            self._toggle_cam_btn.setText("Hide Camera")
            self._cam_preview.setText("")
        else:
            self._toggle_cam_btn.setText("Show Camera")
            self._cam_preview.clear()
            self._cam_preview.setText("Camera Off")
            # drain queue
            try:
                while True: self.frame_queue.get_nowait()
            except queue.Empty:
                pass
        config.SHOW_PREVIEW = self._show_camera

    def _on_fps_updated(self, fps: float) -> None:
        self._fps_label.setText(f"{fps:.1f} fps")

    def _on_status_changed(self, status: str) -> None:
        if status == "tracking":
            self._is_tracking = True
            self._pause_btn.setText("⏸ Pause")
            self.pause_action.setText("Pause Tracking")
            self._update_indicator(self._status_tracking, True, "#888888", "#2ecc71")
            self.tray_icon.showMessage("OptiCursor", "Tracking Resumed", QSystemTrayIcon.Information, 2000)
        elif status == "paused":
            self._is_tracking = False
            self._pause_btn.setText("▶ Resume")
            self.pause_action.setText("Resume Tracking")
            self._update_indicator(self._status_tracking, False, "#888888", "#2ecc71")
            self.tray_icon.showMessage("OptiCursor", "Tracking Paused", QSystemTrayIcon.Information, 2000)

    def _on_camera_status(self, connected: bool) -> None:
        self._camera_ok = connected
        self._update_indicator(self._status_camera, connected, "#e74c3c", "#2ecc71")

    def _on_face_status(self, detected: bool) -> None:
        self._face_ok = detected
        self._update_indicator(self._status_face, detected, "#f1c40f", "#2ecc71")

    def _on_low_light(self) -> None:
        self._warning_label.setText("⚠ Low light — improve lighting for better tracking.")
        self._warning_label.show()
        QTimer.singleShot(2000, self._warning_label.hide)

    def _on_offscreen(self, offscreen: bool) -> None:
        if offscreen:
            self._status_tracking.setStyleSheet("color: #e67e22;")
            self._status_tracking.setText("● Off-Screen")
        else:
            self._update_indicator(self._status_tracking, self._is_tracking, "#888888", "#2ecc71")
            self._status_tracking.setText("● Tracking Active")

    def _on_pause_resume(self) -> None:
        if self._is_tracking:
            self.signals.status_changed.emit("paused")
        else:
            self.signals.status_changed.emit("tracking")

    def _on_calibrate(self) -> None:
        self.signals.calibrate_requested.emit()

    def _on_settings(self) -> None:
        # Pause while in settings
        was_tracking = self._is_tracking
        if was_tracking:
            self.signals.status_changed.emit("paused")
            
        dialog = SettingsDialog(parent=self)
        if dialog.exec_():
            self.signals.settings_updated.emit()
            # If hotkey changed, we need to restart the listener
            self.hotkey_thread.stop()
            self._setup_hotkey()
            
        if was_tracking:
            self.signals.status_changed.emit("tracking")

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.DoubleClick:
            self.showNormal()
            self.activateWindow()

    def closeEvent(self, event: QEvent) -> None:
        """Minimize to tray instead of quitting."""
        event.ignore()
        self.hide()
        self.tray_icon.showMessage("OptiCursor", "Minimized to system tray.", QSystemTrayIcon.Information, 2000)

    def _quit_app(self) -> None:
        """Fully exit the application."""
        self.hotkey_thread.stop()
        self.tray_icon.hide()
        self.signals.app_quit.emit()
        QApplication.quit()
