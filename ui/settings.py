"""
ui/settings.py — Settings Menu UI
===================================
A modal dialog that exposes editable versions of the most commonly tuned
configuration parameters. Integrates seamlessly with the dark minimalist
theme and directly modifies runtime constants upon saving.

Dependencies (external):
    - PyQt5
    - pynput (for hotkey capture)

Dependencies (internal):
    - config
    - utils.logger
    - core.camera (for list_available_cameras)
"""

from __future__ import annotations

import logging
from typing import Dict, Any

from PyQt5.QtWidgets import (
    QDialog, QFormLayout, QSlider, QSpinBox, QDoubleSpinBox,
    QDialogButtonBox, QLabel, QVBoxLayout, QHBoxLayout, QGroupBox,
    QComboBox, QCheckBox, QPushButton, QLineEdit, QApplication
)
from PyQt5.QtCore import Qt, pyqtSignal, QEvent
from PyQt5.QtGui import QFont, QKeyEvent

from pynput import keyboard

import config
from utils.logger import get_logger
from core.camera import CameraManager

log = get_logger(__name__)


class HotkeyGrabber(QDialog):
    """A small modal dialog to capture a new keyboard shortcut."""
    def __init__(self, parent=None):
        super().__init__(parent, Qt.FramelessWindowHint | Qt.Dialog)
        self.setFixedSize(300, 100)
        self.setStyleSheet("""
            QDialog {
                background-color: #2D2D44;
                border: 2px solid #5A5A8A;
                border-radius: 8px;
            }
            QLabel {
                color: #E0E0E0;
                font-family: "Segoe UI", sans-serif;
                font-size: 14px;
            }
        """)
        layout = QVBoxLayout(self)
        self.label = QLabel("Press any key combination...\n(e.g. Ctrl+Alt+P)\n\nPress ESC to cancel.")
        self.label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.label)
        
        self.captured_key: str = ""
        
        # We use pynput listener instead of Qt events for global key capture format
        self._listener = keyboard.Listener(on_press=self._on_press)
        self._listener.start()
        
        # Timeout safety
        self.startTimer(5000)
        
    def _on_press(self, key):
        # Format the key string to match pynput hotkey format
        try:
            if hasattr(key, 'char') and key.char is not None:
                char = key.char.lower()
                self.captured_key = f"<ctrl>+<alt>+{char}"
            else:
                return # Ignore modifier keys alone
        except Exception:
            return
            
        self._listener.stop()
        # Use QMetaObject.invokeMethod to safely call accept from the background thread
        from PyQt5.QtCore import QMetaObject, Qt, Q_ARG
        QMetaObject.invokeMethod(self, "accept", Qt.QueuedConnection)
        
    def keyPressEvent(self, a0: QKeyEvent) -> None:
        if a0.key() == Qt.Key_Escape:
            self._listener.stop()
            self.reject()
            
    def timerEvent(self, a0) -> None:
        self._listener.stop()
        self.reject()


class SettingsDialog(QDialog):
    """
    Modal settings dialog.

    Changes take effect immediately upon clicking **Save** by writing back
    into the ``config`` module's namespace.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.Dialog)
        self.setWindowTitle("Settings")
        self.setFixedSize(380, 560)
        self._apply_dark_theme()
        
        self._build_ui()
        self._load_current_values()
        log.info("SettingsDialog opened.")

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet("""
            QDialog {
                background-color: #1A1A2E;
                color: #E0E0E0;
                font-family: "Segoe UI", sans-serif;
            }
            QLabel { color: #E0E0E0; }
            QGroupBox {
                border: 1px solid #4A4A6A;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 15px;
                color: #A0A0C0;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 0 5px;
                left: 10px;
            }
            QComboBox, QLineEdit {
                background-color: #0F0F1A;
                color: #E0E0E0;
                border: 1px solid #2D2D44;
                border-radius: 4px;
                padding: 4px 8px;
            }
            QSlider::groove:horizontal {
                border: 1px solid #2D2D44;
                height: 6px;
                background: #0F0F1A;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #2ecc71;
                border: 1px solid #27ae60;
                width: 14px;
                margin: -4px 0;
                border-radius: 7px;
            }
            QCheckBox {
                color: #E0E0E0;
            }
            QCheckBox::indicator {
                width: 16px;
                height: 16px;
                border-radius: 3px;
                border: 1px solid #4A4A6A;
                background: #0F0F1A;
            }
            QCheckBox::indicator:checked {
                background: #2ecc71;
            }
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

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(12)
        root.setContentsMargins(20, 20, 20, 20)

        # -- A. Camera group --
        cam_group = QGroupBox("Camera")
        cam_layout = QVBoxLayout(cam_group)
        
        cam_h = QHBoxLayout()
        cam_h.addWidget(QLabel("Device:"))
        self._cam_combo = QComboBox()
        # Populate available cameras safely (could be slow, so we just add default if empty)
        try:
            available = CameraManager.list_available_cameras()
            if not available: available = [0]
        except Exception:
            available = [0]
            
        for i in available:
            self._cam_combo.addItem(f"Camera {i}", i)
        
        cam_h.addWidget(self._cam_combo)
        cam_layout.addLayout(cam_h)
        
        self._cam_info_lbl = QLabel(f"Resolution: {config.FRAME_WIDTH}x{config.FRAME_HEIGHT} @ {config.TARGET_FPS} FPS")
        self._cam_info_lbl.setStyleSheet("color: #888888; font-size: 11px;")
        cam_layout.addWidget(self._cam_info_lbl)
        root.addWidget(cam_group)

        # -- B. Tracking group --
        track_group = QGroupBox("Tracking")
        track_layout = QFormLayout(track_group)
        
        self._cursor_speed_slider, self._cursor_speed_lbl = self._create_slider(0.1, 1.0, 0.05, 100)
        track_layout.addRow("Cursor Speed:", self._make_slider_row(self._cursor_speed_slider, self._cursor_speed_lbl))
        
        self._smooth_slider, self._smooth_lbl = self._create_slider(0.01, 1.0, 0.01, 100)
        track_layout.addRow("Smoothing Intensity:", self._make_slider_row(self._smooth_slider, self._smooth_lbl))
        
        self._blink_sens_slider, self._blink_sens_lbl = self._create_slider(0.15, 0.35, 0.01, 100)
        track_layout.addRow("Blink Sensitivity:", self._make_slider_row(self._blink_sens_slider, self._blink_sens_lbl))
        
        root.addWidget(track_group)

        # -- C. Blink Timing group --
        timing_group = QGroupBox("Blink Timing")
        timing_layout = QFormLayout(timing_group)
        
        self._double_slider, self._double_lbl = self._create_slider(200, 1000, 10, 1)
        timing_layout.addRow("Double-Blink (ms):", self._make_slider_row(self._double_slider, self._double_lbl, "ms"))
        
        self._triple_slider, self._triple_lbl = self._create_slider(400, 1500, 10, 1)
        timing_layout.addRow("Triple-Blink (ms):", self._make_slider_row(self._triple_slider, self._triple_lbl, "ms"))
        
        root.addWidget(timing_group)

        # -- D. Hotkeys group --
        hotkey_group = QGroupBox("Hotkeys")
        hotkey_layout = QHBoxLayout(hotkey_group)
        
        self._hotkey_input = QLineEdit()
        self._hotkey_input.setReadOnly(True)
        hotkey_layout.addWidget(self._hotkey_input)
        
        self._set_hotkey_btn = QPushButton("Set Hotkey")
        self._set_hotkey_btn.clicked.connect(self._on_set_hotkey)
        hotkey_layout.addWidget(self._set_hotkey_btn)
        
        root.addWidget(hotkey_group)

        # -- E. Privacy group --
        privacy_group = QGroupBox("Privacy")
        privacy_layout = QVBoxLayout(privacy_group)
        
        self._preview_chk = QCheckBox("Show camera preview in dashboard")
        privacy_layout.addWidget(self._preview_chk)
        
        priv_info = QLabel("All processing is local. No data leaves your device.")
        priv_info.setStyleSheet("color: #888888; font-size: 11px;")
        privacy_layout.addWidget(priv_info)
        
        root.addWidget(privacy_group)

        root.addStretch()

        # -- F. Dialog buttons --
        btn_layout = QHBoxLayout()
        self._reset_btn = QPushButton("Reset to Defaults")
        self._reset_btn.setStyleSheet("background-color: #c0392b; border: none;")
        self._reset_btn.clicked.connect(self._on_reset)
        btn_layout.addWidget(self._reset_btn)
        
        btn_layout.addStretch()
        
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(self._cancel_btn)
        
        self._save_btn = QPushButton("Save")
        self._save_btn.setStyleSheet("background-color: #2ecc71; color: #111; font-weight: bold;")
        self._save_btn.clicked.connect(self._apply_and_accept)
        btn_layout.addWidget(self._save_btn)
        
        root.addLayout(btn_layout)

    def _create_slider(self, min_val: float, max_val: float, step: float, scale: int) -> tuple[QSlider, QLabel]:
        slider = QSlider(Qt.Horizontal)
        slider.setMinimum(int(min_val * scale))
        slider.setMaximum(int(max_val * scale))
        slider.setSingleStep(int(step * scale))
        lbl = QLabel()
        lbl.setFixedWidth(40)
        lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        return slider, lbl

    def _make_slider_row(self, slider: QSlider, lbl: QLabel, suffix: str = "") -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.addWidget(slider)
        layout.addWidget(lbl)
        
        def update_label(val):
            # Scale back
            scale = 100 if suffix == "" else 1
            real_val = val / scale
            if suffix:
                lbl.setText(f"{int(real_val)}{suffix}")
            else:
                lbl.setText(f"{real_val:.2f}")
                
        slider.valueChanged.connect(update_label)
        return layout

    def _on_set_hotkey(self) -> None:
        grabber = HotkeyGrabber(self)
        if grabber.exec_() == QDialog.Accepted and grabber.captured_key:
            self._hotkey_input.setText(grabber.captured_key)

    # ------------------------------------------------------------------
    # Data logic
    # ------------------------------------------------------------------

    def _load_current_values(self) -> None:
        # Camera
        idx = self._cam_combo.findData(config.CAMERA_INDEX)
        if idx >= 0: self._cam_combo.setCurrentIndex(idx)
        
        # Tracking
        self._cursor_speed_slider.setValue(int(getattr(config, "CURSOR_SPEED", 1.0) * 100))
        self._smooth_slider.setValue(int(config.SMOOTHING_FACTOR * 100))
        self._blink_sens_slider.setValue(int(config.EAR_BLINK_THRESHOLD * 100))
        
        # Timing
        self._double_slider.setValue(config.DOUBLE_BLINK_WINDOW_MS)
        self._triple_slider.setValue(config.TRIPLE_BLINK_WINDOW_MS)
        
        # Hotkeys
        self._hotkey_input.setText(getattr(config, "PAUSE_HOTKEY", "<ctrl>+<alt>+p"))
        
        # Privacy
        self._preview_chk.setChecked(getattr(config, "SHOW_PREVIEW", True))

    def _on_reset(self) -> None:
        """Reset to typical defaults."""
        self._cursor_speed_slider.setValue(int(1.0 * 100))
        self._smooth_slider.setValue(int(0.7 * 100))
        self._blink_sens_slider.setValue(int(0.21 * 100))
        self._double_slider.setValue(600)
        self._triple_slider.setValue(1000)
        self._hotkey_input.setText("<ctrl>+<alt>+p")
        self._preview_chk.setChecked(True)

    def _apply_and_accept(self) -> None:
        """Write widget values back into the config module and close."""
        config.CAMERA_INDEX = self._cam_combo.currentData()
        config.CURSOR_SPEED = self._cursor_speed_slider.value() / 100.0
        config.SMOOTHING_FACTOR = self._smooth_slider.value() / 100.0
        config.EAR_BLINK_THRESHOLD = self._blink_sens_slider.value() / 100.0
        config.DOUBLE_BLINK_WINDOW_MS = self._double_slider.value()
        config.TRIPLE_BLINK_WINDOW_MS = self._triple_slider.value()
        config.PAUSE_HOTKEY = self._hotkey_input.text()
        config.SHOW_PREVIEW = self._preview_chk.isChecked()

        log.info("Settings applied and saved to runtime config.")
        self.accept()
