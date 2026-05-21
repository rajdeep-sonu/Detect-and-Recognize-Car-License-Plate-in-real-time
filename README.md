# 👁 RoadEye — AI License Plate Recognition System

<div align="center">

![RoadEye Banner](static/logo.png)

**A real-time, AI-powered license plate detection and recognition web application built with OpenCV, Flask, and deep learning.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-black?style=flat-square&logo=flask)](https://flask.palletsprojects.com)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?style=flat-square&logo=opencv)](https://opencv.org)
[![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)](LICENSE)

</div>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Screenshots](#-screenshots)
- [Project Structure](#-project-structure)
- [How It Works](#-how-it-works)
- [Installation](#-installation)
- [Running the App](#-running-the-app)
- [Usage Guide](#-usage-guide)
- [API Reference](#-api-reference)
- [Configuration & Settings](#-configuration--settings)
- [Tech Stack](#-tech-stack)
- [Troubleshooting](#-troubleshooting)
- [Credits](#-credits)

---

## 🔭 Overview

**RoadEye** is a full-stack web application for detecting and recognizing vehicle license plates in real time. It processes live video streams, uploaded images, and uploaded video files — presenting results in a premium, responsive dark-mode dashboard.

> Originally based on the [ALPR_System](https://github.com/longphungtuan94/ALPR_System) by longphungtuan94, RoadEye has been fully refactored to:
> - **Remove the TensorFlow 1.x dependency** (incompatible with Python 3.9+)
> - **Use OpenCV DNN** (`cv2.dnn`) to load and run the frozen `.pb` model natively
> - **Add a modern Flask web server** with live MJPEG streaming and REST APIs
> - **Build a premium React-free dashboard** with real-time detections, history, and tunable parameters

---

## ✨ Features

### 🎯 Core Detection
- **Real-time video processing** with bounding boxes and OCR overlay drawn directly on frames
- **Single image analysis** — upload any car photo and get annotated results instantly
- **Custom video upload** — stream your own video file through the detection pipeline
- **Character-level OCR** using MobileNet v1 (0.5 depth, 128×128 input) via `cv2.dnn`
- **Confidence scores** per detected plate and per session

### 📊 Dashboard
- **Live detection side panel** — new plates appear with animation as they're found
- **Statistics cards** — total detections, last plate, average confidence, unique plate count
- **Searchable history table** — filter by plate text or timestamp, tagged by source
- **FPS counter** on the live video overlay
- **Export** detection history as **CSV** or **JSON**
- **Clear history** with one click

### ⚙️ Tunable Parameters (Live)
All parameters update the detection pipeline without restarting the server:
- Min / Max plate area
- Minimum character count
- Padding pixels around characters
- Solidity threshold
- Height ratio min/max for character candidates

### 🎨 Design
- Deep cosmic black background with **purple → blue → pink → orange** gradient accents
- Glassmorphism header and sidebars
- Radial ambient glows for depth
- Drag-and-drop upload zones with color-coded hover states
- XHR video upload with animated **purple→pink→orange** progress bar
- Fully **responsive** — desktop, tablet, and mobile (hamburger sidebar)

---

## 📸 Screenshots

> Open **http://127.0.0.1:5000** after running the server to see the live dashboard.

| Mode | Description |
|------|-------------|
| **📡 Live Stream** | Real-time video with plate detection overlays |
| **🖼 Upload Image** | Drag-and-drop image → annotated result + plate cards |
| **🎬 Upload Video** | Upload your own video → live stream with detection |

---

## 📁 Project Structure

```
RoadEye/
│
├── app.py                          # Flask backend — all routes, OCR, PlateFinder
│
├── model/
│   ├── binary_128_0.50_ver3.pb     # Frozen TensorFlow/MobileNet model (loaded via cv2.dnn)
│   └── binary_128_0.50_labels_ver2.txt  # Character labels: 0-9, A, C, E, F
│
├── templates/
│   └── index.html                  # Single-page dashboard (HTML + CSS + JS)
│
├── static/
│   └── logo.png                    # RoadEye logo / favicon
│
├── uploads/                        # Uploaded video files (auto-created)
│
├── test.MOV                        # Default bundled test video
│
└── README.md                       # This file
```

---

## 🧠 How It Works

### Pipeline Overview

```
Input (Video Frame / Image)
        │
        ▼
┌─────────────────────┐
│  GaussianBlur       │  Reduce noise
│  Grayscale          │
│  Sobel X Edge       │  Detect vertical edges (plate borders)
│  Otsu Threshold     │
│  Morphological Close│  Fill gaps horizontally
└────────┬────────────┘
         │ candidate contours
         ▼
┌─────────────────────┐
│  validateRatio()    │  Check aspect ratio (2.5–7), angle < 15°, area bounds
│  clean_plate()      │  Adaptive threshold + contour ratio check
│  segment_chars()    │  HSV Value channel → label connected components
│                     │  Filter by: aspect ratio, solidity, height ratio, width
└────────┬────────────┘
         │ character image patches
         ▼
┌─────────────────────┐
│  cv2.dnn            │  Load binary_128_0.50_ver3.pb (MobileNet v1)
│  blobFromImage()    │  Normalize [-0.5, 0.5], NCHW format (1, 3, 128, 128)
│  net.forward()      │  Softmax output → argmax → label character
└────────┬────────────┘
         │ recognized plate string + confidence
         ▼
┌─────────────────────┐
│  Flask /api/stream  │  Annotate frame, yield MJPEG
│  /api/detect_image  │  Return annotated image + JSON
│  /api/history       │  Serve detection log to frontend
└─────────────────────┘
```

### OCR Model Details

| Property | Value |
|----------|-------|
| Architecture | MobileNet v1 (depth multiplier 0.5) |
| Input size | 128 × 128 pixels |
| Input format | NCHW `(1, 3, 128, 128)`, normalized to `[-0.5, 0.5]` |
| Output | Softmax over 14 classes |
| Classes | `0 1 2 3 4 5 6 7 8 9 A C E F` |
| Loaded via | `cv2.dnn.readNetFromTensorflow()` |
| TensorFlow required | ❌ No |

> **Why no TensorFlow?** Python 3.9+ on Windows lacks pre-compiled TF 1.x wheels. OpenCV's built-in DNN module can load frozen `.pb` graphs directly — same model, zero TF dependency, ~10× less memory usage.

---

## 🛠 Installation

### Prerequisites

- **Python 3.9 – 3.14** (tested on 3.14.0)
- **pip** package manager
- **Git** (to clone)
- Windows / macOS / Linux

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/roadeye.git
cd roadeye
```

### 2. Install Dependencies

```bash
pip install flask flask-cors opencv-python imutils scikit-image numpy
```

All required packages:

| Package | Purpose |
|---------|---------|
| `flask` | Web server and routing |
| `flask-cors` | Cross-origin request support |
| `opencv-python` | Image processing + DNN inference |
| `imutils` | Image resizing utilities |
| `scikit-image` | Connected component labeling (`skimage.measure`) |
| `numpy` | Array operations |

> **Note:** `tensorflow` is **not required**. The model is loaded entirely via `cv2.dnn`.

### 3. Verify Model Files

Make sure these files exist:

```
model/binary_128_0.50_ver3.pb
model/binary_128_0.50_labels_ver2.txt
```

If missing, download from [ALPR_System](https://github.com/longphungtuan94/ALPR_System/tree/master/model).

---

## 🚀 Running the App

```bash
python app.py
```

Then open your browser at:

```
http://127.0.0.1:5000
```

### Optional Arguments

```bash
python app.py --host 0.0.0.0 --port 8080 --debug
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--host` | `0.0.0.0` | Bind address (use `0.0.0.0` for LAN access) |
| `--port` | `5000` | Server port |
| `--debug` | `False` | Enable Flask debug mode |

### LAN Access

To access RoadEye from another device on your network:

```
http://<your-local-ip>:5000
```

Find your local IP with:
```bash
# Windows
ipconfig

# macOS / Linux
ifconfig
```

---

## 📖 Usage Guide

### 📡 Live Stream Mode (default)

1. Open the app — the default `test.MOV` video streams automatically
2. License plates are detected and highlighted with neon bounding boxes
3. Recognized plates appear instantly in the right-side panel
4. The history table at the bottom logs every detection

### 🖼 Upload Image Mode

1. Click the **"Upload Image"** tab
2. Drag-and-drop a car image onto the drop zone, or click to browse
3. RoadEye runs plate detection + OCR and shows:
   - The **annotated image** with bounding boxes
   - **Plate cards** showing the recognized text and confidence score
4. Click **"← Analyze Another"** to process a new image

### 🎬 Upload Video Mode

1. Click the **"Upload Video"** tab
2. Drag-and-drop a video file (MP4, MOV, AVI, MKV, WMV — max 200 MB)
3. A **progress bar** tracks the upload
4. Once uploaded, the detection stream switches to your video automatically
5. Click **"🔄 Use Default Video"** to revert to `test.MOV`

### ⚙️ Adjusting Detection Settings

Use the left sidebar sliders to tune the pipeline:

| Setting | Effect |
|---------|--------|
| **Min/Max Plate Area** | Filters contours by pixel area — increase min to ignore small noise |
| **Min Characters** | Minimum characters required to accept a plate (default: 6) |
| **Pad Pixels** | Extra padding added around each character crop |
| **Min Solidity** | Filters out hollow/sparse character shapes |
| **Height Ratio Min/Max** | Character height relative to plate height (0.0–1.0) |

Click **⚡ Apply Settings** to push changes to the server. Click **↺ Reset Defaults** to restore original values.

### 📤 Exporting Data

- Click **⬇ CSV** or **⬇ JSON** in the header or sidebar
- The file includes: ID, plate text, confidence %, source, timestamp
- Plate thumbnail images are excluded from exports (text data only)

---

## 🌐 API Reference

All endpoints return JSON unless noted.

### `GET /`
Serves the main dashboard HTML.

---

### `GET /api/stream`
**MJPEG video stream** of processed frames with bounding boxes.

```
Content-Type: multipart/x-mixed-replace; boundary=frame
```

---

### `POST /api/upload_video`
Upload a video file to use as the stream source.

**Request:** `multipart/form-data` with field `video`

**Response:**
```json
{ "status": "ok", "filename": "my_video.mp4" }
```

---

### `POST /api/use_default_video`
Switch the stream back to the bundled `test.MOV`.

**Response:**
```json
{ "status": "ok" }
```

---

### `POST /api/detect_image`
Detect plates in a single uploaded image.

**Request:** `multipart/form-data` with field `image`

**Response:**
```json
{
  "annotated_b64": "<base64 JPEG of annotated image>",
  "detections": [
    {
      "id": 1,
      "plate": "ABC123",
      "conf": 87.4,
      "timestamp": "2026-05-21 04:10:00",
      "img_b64": "<base64 JPEG of cropped plate>",
      "source": "image"
    }
  ],
  "count": 1
}
```

---

### `GET /api/history?since=<n>`
Fetch detection history. `since` is the count of already-known entries (for polling).

**Response:**
```json
{
  "total": 42,
  "data": [ { "id": ..., "plate": ..., "conf": ..., "timestamp": ..., "img_b64": ..., "source": ... } ]
}
```

---

### `POST /api/history/clear`
Clear all stored detections.

**Response:** `{ "status": "ok" }`

---

### `GET /api/settings`
Get current detection parameters.

**Response:**
```json
{
  "min_area": 4100,
  "max_area": 15000,
  "add_pixel": 4,
  "min_chars": 6,
  "keep_aspect_ratio_max": 1.0,
  "keep_solidity_min": 0.15,
  "keep_height_min": 0.5,
  "keep_height_max": 0.95,
  "box_width_min": 14
}
```

---

### `POST /api/settings`
Update detection parameters at runtime.

**Request body (JSON):** Any subset of the settings keys above.

**Response:** `{ "status": "ok", "settings": { ... } }`

---

### `GET /api/export?format=csv|json`
Download all detections as a file.

| Format | Content-Type | Filename |
|--------|-------------|----------|
| `csv`  | `text/csv` | `detections.csv` |
| `json` | `application/json` | `detections.json` |

---

## ⚙️ Configuration & Settings

### Default Detection Parameters

```python
SETTINGS = {
    "min_area":             4100,   # Minimum plate contour area (px²)
    "max_area":            15000,   # Maximum plate contour area (px²)
    "add_pixel":               4,   # Padding around character crops
    "min_chars":               6,   # Minimum characters to accept a plate
    "keep_aspect_ratio_max": 1.0,   # Character aspect ratio filter (w/h < this)
    "keep_solidity_min":    0.15,   # Minimum character solidity
    "keep_height_min":      0.50,   # Min char height / plate height ratio
    "keep_height_max":      0.95,   # Max char height / plate height ratio
    "box_width_min":          14,   # Minimum character bounding box width (px)
}
```

### Upload Limits

| Setting | Value |
|---------|-------|
| Max upload size | 200 MB |
| Supported image formats | JPG, PNG, BMP, TIFF, WebP |
| Supported video formats | MP4, MOV, AVI, MKV, WMV |

---

## 🧰 Tech Stack

| Layer | Technology |
|-------|-----------|
| **Backend** | Python 3.9+, Flask 3.0, Flask-CORS |
| **Computer Vision** | OpenCV 4.x (`cv2.dnn`, `cv2.GaussianBlur`, Sobel, morphology) |
| **OCR Model** | MobileNet v1 frozen graph, loaded via `cv2.dnn.readNetFromTensorflow` |
| **Image Processing** | NumPy, scikit-image (`measure.label`), imutils |
| **Streaming** | Multipart MJPEG over HTTP (`multipart/x-mixed-replace`) |
| **Frontend** | Vanilla HTML5, CSS3, JavaScript (ES6+) — no framework |
| **Fonts** | Inter, JetBrains Mono (Google Fonts) |
| **Export** | Python `csv` / `json` modules |

---

## 🐛 Troubleshooting

### ❌ `Model file not found`
Make sure `model/binary_128_0.50_ver3.pb` and `model/binary_128_0.50_labels_ver2.txt` exist relative to `app.py`.

---

### ❌ `Error opening video file`
- The default `test.MOV` must be in the same folder as `app.py`
- For uploaded videos, check that the `uploads/` directory has write permissions

---

### ❌ Blank video stream / gray screen
- Another process may be using the video. Restart the server.
- Try a different browser tab — MJPEG streams don't support multiple simultaneous consumers.

---

### ❌ No plates detected on my image
- The model is trained on **Vietnamese license plates** (digits 0–9 and letters A, C, E, F)
- Try **lowering Min Plate Area** and **Min Characters** in the sidebar
- Ensure the image is clear and the plate is not too small/blurry

---

### ❌ `pip install` fails on Python 3.14
Some packages may need the latest versions. Run:
```bash
pip install --upgrade pip
pip install flask flask-cors opencv-python imutils scikit-image numpy
```

---

### ❌ Port 5000 already in use
```bash
python app.py --port 5001
```

---

## 🙏 Credits

| Resource | Author / Source |
|----------|----------------|
| **Original ALPR pipeline** | [longphungtuan94/ALPR_System](https://github.com/longphungtuan94/ALPR_System) |
| **MobileNet OCR model** | `binary_128_0.50_ver3.pb` from the ALPR_System repository |
| **OpenCV DNN module** | [opencv.org](https://opencv.org) |
| **Flask** | [flask.palletsprojects.com](https://flask.palletsprojects.com) |
| **Inter & JetBrains Mono fonts** | [Google Fonts](https://fonts.google.com) |
| **scikit-image** | [scikit-image.org](https://scikit-image.org) |

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

Made with 💜 · **RoadEye** — See every plate, every time.

</div>
