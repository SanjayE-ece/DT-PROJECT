# 🚦 Cyber-Traffic HUD: Real-Time AI Traffic Sign & Signal Analysis System

A high-performance, real-time Computer Vision and Deep Learning Heads-Up Display (HUD) application built in Python and OpenCV. Engineered with a cyberpunk aesthetic, the system detects, classifies, tracks, and visualizes traffic signs and signal states directly over live webcam feeds and autonomous driving video streams with ultra-low latency (<3ms per ROI).

---

## 🌟 Key Features & Capabilities

### 1. Live Webcam Feed & Structural Computer Vision Preprocessing
- **Live Camera Streaming (`cv2.VideoCapture`)**: Low-latency video capture with dynamic frame resizing and hardware management.
- **Fail-safe Synthetic Road Simulator**: If a physical webcam is unavailable or occupied, the system automatically activates a photorealistic synthetic autonomous vehicle dashcam feed featuring moving traffic signs and cycling traffic lights.
- **Multi-Spectral Color Saliency**: Segments road scenes across HSV color channels for regulatory red, warning yellow, mandatory blue, and signal green.
- **Adaptive Lighting Compensation (CLAHE)**: Contrast-Limited Adaptive Histogram Equalization normalizes illumination across overcast, direct sunlight, and night driving.
- **Contour & Geometric Filtering**: Computes perimeter circularity, aspect ratios, and polygon approximations (`cv2.approxPolyDP`) to identify octagons (Stop), inverted triangles (Yield), circles (Speed limits), and vertical rectangles (Traffic signals).
- **Non-Maximum Suppression (NMS)**: Eliminates redundant overlapping bounding boxes.

### 2. Custom Backend Inference Engine (`T-Sign Neural v2.4`)
- **Ultra-Low Latency Prediction**: Processes canonical 64x64 ROIs in **<3 ms** per candidate.
- **Multi-Class Recognition**:
  - `STOP SIGN`: Regulatory octagon identification with white glyph verification.
  - `YIELD`: Priority inverted triangle with red boundary and high-contrast interior.
  - `SPEED LIMIT (30, 50, 80 km/h)`: Circular regulatory ring with interior digit glyph density analysis.
  - `TRAFFIC LIGHT (RED, YELLOW, GREEN)`: 3-tier vertical spatial emitter analysis for active signal phase.
  - `PEDESTRIAN CROSSING`: Hazard diamond/square with pedestrian silhouette detection.
  - `NO ENTRY`: Prohibitory solid circle with central horizontal bar.
  - `MANDATORY TURN (RIGHT / LEFT)`: Directional arrow asymmetry analysis on blue circular bases.
- **Dynamic Confidence Calibration**: Yields calibrated probabilities (0% - 100%) and categorizes signs by regulatory priority.

### 3. Sleek Cyberpunk Heads-Up Display (HUD) Overlays
- **Glowing Multi-Layer Bounding Boxes**: Alpha-blended neon glow effects (`cv2.addWeighted`) with sharp technical corner brackets and center crosshairs.
- **Dynamic Visual Confidence Meter**: Segmented holographic progress bar with real-time percentage badge and color transitions (Green >85%, Cyan >70%, Yellow <70%).
- **Telemetry System Header**: Real-time rolling FPS counter, inference latency metric, frame dimensions, active AI model indicator, and millisecond timecode.
- **Mini Bearing Radar Widget**: Rotating scanner in the bottom-right corner plotting real-time bearings of detected road hazards.
- **Notification Toast System**: In-HUD notification banners for snapshot captures and mode switches.
- **Temporal Tracking & Smoothing (`TrafficSignTracker`)**: Exponential moving average (EMA) filter eliminates bounding box jitter and confidence flicker across consecutive frames.

---

## 🎮 Interactive Keyboard Controls

| Key | Action |
|:---:|:---|
| **`Q`** / **`ESC`** | **Quit**: Gracefully terminates video stream loop and releases camera hardware. |
| **`S`** | **Snapshot**: Captures and saves high-resolution screenshot with full HUD overlays to `screenshots/`. |
| **`H`** | **Toggle HUD**: Turns cyberpunk graphic elements on or off. |
| **`C`** | **Switch Feed**: Toggles between physical webcam and synthetic road simulation. |
| **`M`** | **Mask View**: Toggles structural edge detection and color saliency mask visualization. |

---

## 📂 Project Structure

```
c:\DT PROJECT\
├── hud/
│   ├── __init__.py
│   ├── config.py           # Futuristic color palettes, sign taxonomy, HUD constants
│   ├── detector.py         # CLAHE, HSV segmentation, Canny edge, contour geometry, NMS
│   ├── inference_engine.py # Custom backend inference engine with sub-3ms latency
│   ├── tracker.py          # Multi-target tracking & jitter smoothing
│   ├── hud_renderer.py     # Cyberpunk HUD graphics, glowing boxes, confidence meters, radar
│   └── camera_stream.py    # Webcam acquisition + synthetic road simulator
├── assets/                 # Benchmark test images and demo assets
├── screenshots/            # Directory where 'S' saves high-res captures
├── main.py                 # Main application loop
├── test_hud.py             # End-to-end automated verification script
├── run_hud.bat             # One-click Windows launcher
├── run_test.bat            # One-click test suite launcher
└── requirements.txt        # Python package dependencies
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Webcam (optional; simulated feed activates automatically if absent)

### Installation
```bash
pip install -r requirements.txt
```

### Running the HUD
Launch the application directly:
```bash
python main.py
```
Or with custom camera index and resolution:
```bash
python main.py --camera 0 --width 1280 --height 720
```
On Windows, you can also double-click:
```bash
run_hud.bat
```

### Running the Test Suite
Execute the automated test script to verify all 5 core modules:
```bash
python test_hud.py
```
Or run `run_test.bat`.
