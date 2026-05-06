# OptiCursor

OptiCursor is a real-time eye-tracking desktop application that controls your operating system's mouse cursor using a standard webcam. It translates iris gaze vectors into screen coordinates and maps blink patterns (double-blink, triple-blink) into mouse clicks.

## Privacy First
OptiCursor runs entirely locally on your machine. No video frames, gaze data, or telemetry logs are ever stored persistently or transmitted over the network. 

## Requirements
- Python 3.10+
- A standard webcam
- Good lighting (reduces noise and improves eye tracking precision)

## Installation

You can install dependencies and run the application via Make:

```bash
make install
make run
```

Or manually using pip:
```bash
pip install -r requirements.txt
python main.py
```

## Features
- **Gaze Tracking:** Control your mouse with your eyes.
- **Blink Gestures:** Double blink for left-click, triple blink for right-click.
- **False-Positive Prevention:** Built-in cooldowns to prevent accidental ghost clicks.
- **Idle Mode:** Intelligently drops frame rates when no face is detected to save CPU.
- **Low Light & Glare Detection:** Warns users when environmental conditions are poor.

## Building / Packaging
Use the provided Makefile targets to bundle OptiCursor for distribution using PyInstaller:

```bash
make package-macos
# or
make package-windows
```
