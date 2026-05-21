import argparse
import os
import base64
import threading
import time
import csv
import json
import re
from io import StringIO

import cv2
import numpy as np
from skimage import measure
import imutils
from flask import Flask, Response, render_template, request, jsonify, stream_with_context
from flask_cors import CORS
from werkzeug.utils import secure_filename

# ─────────────────────────────────────────────────────────────────────────────
# FLASK APP
# ─────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
CORS(app)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ACTIVE_VIDEO_PATH = None
ACTIVE_VIDEO_LOCK = threading.Lock()

DETECTION_HISTORY = []
HISTORY_LOCK      = threading.Lock()

# ─────────────────────────────────────────────────────────────────────────────
# VEHICLE PRESETS
# ─────────────────────────────────────────────────────────────────────────────

VEHICLE_PRESETS = {
    "universal": dict(
        min_area=2500,   max_area=60000,
        min_chars=4,     add_pixel=4,
        keep_aspect_ratio_max=2.5,
        keep_solidity_min=0.25,
        keep_height_min=0.35,  keep_height_max=0.97,
        box_width_min=10,
        plate_ratio_min=2.0,   plate_ratio_max=8.0,
        plate_angle_max=18,
        conf_threshold=0.45,   skip_frames=3,
    ),
    "car": dict(
        min_area=4100,   max_area=18000,
        min_chars=5,     add_pixel=4,
        keep_aspect_ratio_max=1.0,
        keep_solidity_min=0.30,
        keep_height_min=0.45,  keep_height_max=0.95,
        box_width_min=14,
        plate_ratio_min=2.5,   plate_ratio_max=7.0,
        plate_angle_max=15,
        conf_threshold=0.50,   skip_frames=3,
    ),
    "motorcycle": dict(
        min_area=900,    max_area=10000,
        min_chars=3,     add_pixel=4,
        keep_aspect_ratio_max=3.5,
        keep_solidity_min=0.20,
        keep_height_min=0.30,  keep_height_max=0.97,
        box_width_min=7,
        plate_ratio_min=1.5,   plate_ratio_max=6.0,
        plate_angle_max=20,
        conf_threshold=0.40,   skip_frames=3,
    ),
    "truck": dict(
        min_area=3500,   max_area=80000,
        min_chars=4,     add_pixel=6,
        keep_aspect_ratio_max=2.0,
        keep_solidity_min=0.25,
        keep_height_min=0.30,  keep_height_max=0.97,
        box_width_min=12,
        plate_ratio_min=2.0,   plate_ratio_max=9.0,
        plate_angle_max=20,
        conf_threshold=0.45,   skip_frames=3,
    ),
}

SETTINGS      = dict(VEHICLE_PRESETS["universal"])
SETTINGS_LOCK = threading.Lock()

MODEL_PATH  = os.path.join(os.path.dirname(__file__), "model", "binary_128_0.50_ver3.pb")
LABELS_PATH = os.path.join(os.path.dirname(__file__), "model", "binary_128_0.50_labels_ver2.txt")
VIDEO_PATH  = os.path.join(os.path.dirname(__file__), "test.MOV")

# ─────────────────────────────────────────────────────────────────────────────
# OCR — Tesseract with intelligent preprocessing + DNN fallback
# ─────────────────────────────────────────────────────────────────────────────

TESSERACT_AVAILABLE = False
OCR_BACKEND         = "dnn"

def _find_tesseract():
    import shutil
    for c in [
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Users\{}\AppData\Local\Programs\Tesseract-OCR\tesseract.exe".format(
            os.environ.get("USERNAME", "")),
    ]:
        if c and os.path.exists(c):
            return c
    return None

try:
    import pytesseract
    from PIL import Image as PILImage
    tpath = _find_tesseract()
    if tpath:
        pytesseract.pytesseract.tesseract_cmd = tpath
        # smoke test
        _t = PILImage.fromarray(np.ones((30, 100, 3), dtype=np.uint8) * 200)
        pytesseract.image_to_string(_t, config="--psm 7 -c tessedit_char_whitelist=AB0123")
        TESSERACT_AVAILABLE = True
        OCR_BACKEND = "tesseract"
        print(f"[INFO] Tesseract found: {tpath}")
    else:
        print("[INFO] pytesseract installed but binary not found — using DNN")
except Exception as e:
    print(f"[INFO] Tesseract not available ({e}) — using DNN")


# ── Plate text validator ────────────────────────────────────────────────────
_PLATE_RE = re.compile(r'^[A-Z0-9]{3,12}$')

def is_valid_plate(text: str) -> bool:
    """Accept only strings that look like real plate numbers."""
    text = text.strip().upper()
    if not _PLATE_RE.match(text):
        return False
    # Must have at least one digit
    if not any(c.isdigit() for c in text):
        return False
    # Must not be all digits (very unlikely to be a real plate everywhere)
    # — relaxed for truck/numeric-only plates
    return True


class UniversalOCR:
    # Tesseract configs to try in order
    _TESS_CONFIGS = [
        "--psm 7  --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        "--psm 8  --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        "--psm 13 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    ]

    def __init__(self, model_path, label_path):
        self.backend = OCR_BACKEND
        self.dnn_ok  = False
        self.labels  = []
        if os.path.exists(model_path) and os.path.exists(label_path):
            self.net = cv2.dnn.readNetFromTensorflow(model_path)
            with open(label_path) as f:
                self.labels = [l.strip() for l in f if l.strip()]
            self.dnn_ok = True
        print(f"[INFO] OCR: {self.get_backend_name()}")

    # ── Preprocessing helpers ───────────────────────────────────────────────
    @staticmethod
    def _preprocess_plate(plate_img):
        """Return a list of preprocessed grayscale images to try."""
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        # Upscale so each char is at least 32 px tall
        h, w = gray.shape
        scale = max(2.0, 64.0 / max(h, 1))
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)
        # CLAHE to boost local contrast
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)
        # Gentle denoise
        denoised = cv2.bilateralFilter(enhanced, 9, 60, 60)
        # Both polarities
        _, otsu = cv2.threshold(denoised, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        inv_otsu = cv2.bitwise_not(otsu)
        # Adaptive threshold (sometimes better for uneven lighting)
        adapt = cv2.adaptiveThreshold(denoised, 255,
                                      cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 15, 8)
        # Slight dilation to connect broken strokes
        kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        dilated = cv2.dilate(otsu, kern, iterations=1)
        return [otsu, inv_otsu, adapt, dilated]

    # ── Tesseract path ──────────────────────────────────────────────────────
    def _tess_recognize(self, plate_img):
        variants = self._preprocess_plate(plate_img)
        best_text, best_conf = "", 0.0

        for binary in variants:
            pil = PILImage.fromarray(binary)
            for cfg in self._TESS_CONFIGS:
                try:
                    data = pytesseract.image_to_data(
                        pil, config=cfg,
                        output_type=pytesseract.Output.DICT)
                    texts, confs = [], []
                    for i, raw in enumerate(data["text"]):
                        raw = re.sub(r"[^A-Z0-9]", "", raw.strip().upper())
                        c   = float(data["conf"][i])
                        if raw and c >= 25:          # per-word floor 25 %
                            texts.append(raw)
                            confs.append(c)
                    joined = "".join(texts)
                    avg    = (sum(confs) / len(confs) / 100.0) if confs else 0.0
                    if joined and avg > best_conf:
                        best_text, best_conf = joined, avg
                except Exception:
                    pass

        return best_text, best_conf

    # ── DNN path ────────────────────────────────────────────────────────────
    def _dnn_predict_char(self, img, size=128):
        r   = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
        f   = r.astype(np.float32) / 255.0 - 0.5
        blb = cv2.dnn.blobFromImage(f, 1.0, (size, size),
                                    swapRB=False, crop=False)
        self.net.setInput(blb)
        p   = self.net.forward().flatten()
        idx = int(np.argmax(p))
        return self.labels[idx], float(p[idx])

    def _dnn_recognize(self, char_images, size=128):
        text, confs = "", []
        for img in char_images:
            ch, c = self._dnn_predict_char(img, size)
            text += ch; confs.append(c)
        return text, (float(np.mean(confs)) if confs else 0.0)

    # ── Public API ──────────────────────────────────────────────────────────
    def recognize_plate(self, plate_img, char_images, size=128):
        if self.backend == "tesseract" and TESSERACT_AVAILABLE:
            text, conf = self._tess_recognize(plate_img)
            # Fall back to DNN if Tesseract returned nothing
            if not text and self.dnn_ok and char_images:
                text, conf = self._dnn_recognize(char_images, size)
        elif self.dnn_ok and char_images:
            text, conf = self._dnn_recognize(char_images, size)
        else:
            return "", 0.0

        # ── Gate by validity + confidence threshold ──────────────────────
        thr = float(SETTINGS.get("conf_threshold", 0.45))
        if not is_valid_plate(text):
            return "", 0.0
        if conf < thr:
            return "", 0.0
        return text, conf

    def get_backend_name(self):
        if self.backend == "tesseract" and TESSERACT_AVAILABLE:
            return "Tesseract 5 (Universal A–Z 0–9)"
        return "MobileNet DNN (0–9 A C E F)"


# ─────────────────────────────────────────────────────────────────────────────
# CHARACTER SEGMENTATION
# ─────────────────────────────────────────────────────────────────────────────

def sort_cont(contours):
    bbs = [cv2.boundingRect(c) for c in contours]
    (contours, _) = zip(*sorted(zip(contours, bbs), key=lambda x: x[1][0]))
    return contours


def segment_chars(plate_img, fixed_width=400):
    s = SETTINGS
    V = cv2.split(cv2.cvtColor(plate_img, cv2.COLOR_BGR2HSV))[2]
    thresh = cv2.adaptiveThreshold(V, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    thresh = cv2.bitwise_not(thresh)

    plate_img = imutils.resize(plate_img, width=fixed_width)
    thresh    = imutils.resize(thresh,    width=fixed_width)
    bgr       = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

    labels = measure.label(thresh, background=0)
    mask   = np.zeros(thresh.shape, dtype="uint8")

    for label in np.unique(labels):
        if label == 0:
            continue
        lm = np.zeros(thresh.shape, dtype="uint8")
        lm[labels == label] = 255
        cnts, _ = cv2.findContours(lm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c  = max(cnts, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(c)
        if bh == 0:
            continue
        ar  = bw / float(bh)
        sol = cv2.contourArea(c) / float(bw * bh)
        hr  = bh / float(plate_img.shape[0])
        if (ar < s["keep_aspect_ratio_max"]
                and sol > s["keep_solidity_min"]
                and s["keep_height_min"] < hr < s["keep_height_max"]
                and bw > s["box_width_min"]):
            cv2.drawContours(mask, [cv2.convexHull(c)], -1, 255, -1)

    cnts2, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts2:
        return None
    cnts2 = sort_cont(cnts2)
    ap = s["add_pixel"]
    chars = []
    for c in cnts2:
        x, y, w, h = cv2.boundingRect(c)
        y = max(0, y - ap)
        x = max(0, x - ap)
        chars.append(bgr[y: y + h + ap * 2, x: x + w + ap * 2])
    return chars if chars else None


# ─────────────────────────────────────────────────────────────────────────────
# PLATE FINDER
# ─────────────────────────────────────────────────────────────────────────────

class PlateFinder:
    def __init__(self):
        self.element = cv2.getStructuringElement(cv2.MORPH_RECT, (22, 3))

    def preprocess(self, img):
        blur  = cv2.GaussianBlur(img, (7, 7), 0)
        gray  = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
        sobel = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)
        _, thr = cv2.threshold(sobel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        morph = thr.copy()
        cv2.morphologyEx(thr, cv2.MORPH_CLOSE, self.element, dst=morph)
        return morph

    def _ratio_ok(self, area, w, h, strict=False):
        s = SETTINGS
        if h == 0 or w == 0:
            return False
        ratio = max(w / h, h / w)
        r_min = s["plate_ratio_min"] if strict else max(1.2, s["plate_ratio_min"] - 1.0)
        r_max = s["plate_ratio_max"] + (0 if strict else 2.0)
        return s["min_area"] <= area <= s["max_area"] and r_min <= ratio <= r_max

    def validateRatio(self, rect):
        (_, _), (width, height), angle = rect
        a = -angle if width > height else 90 + angle
        if a > SETTINGS["plate_angle_max"] or height == 0 or width == 0:
            return False
        return self._ratio_ok(width * height, width, height, strict=False)

    def clean_plate(self, plate):
        gray  = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        thr   = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 11, 2)
        cnts, _ = cv2.findContours(thr.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return plate, False, None
        areas = [cv2.contourArea(c) for c in cnts]
        idx   = int(np.argmax(areas))
        x, y, w, h = cv2.boundingRect(cnts[idx])
        if not self._ratio_ok(areas[idx], plate.shape[1], plate.shape[0], strict=True):
            return plate, False, None
        return plate, True, [x, y, w, h]

    def check_plate(self, img, contour):
        rect = cv2.minAreaRect(contour)
        if not self.validateRatio(rect):
            return None, None, None
        x, y, w, h = cv2.boundingRect(contour)
        crop = img[y: y + h, x: x + w]
        if crop.size == 0:
            return None, None, None
        clean, found, coords = self.clean_plate(crop)
        if found:
            chars = segment_chars(clean, 400)
            if chars is not None and len(chars) >= SETTINGS["min_chars"]:
                cx, cy = (coords[0] + x, coords[1] + y) if coords else (x, y)
                return clean, chars, (cx, cy, w, h)
        return None, None, None

    def find_possible_plates(self, img):
        plates, chars_list, areas = [], [], []
        processed = self.preprocess(img)
        cnts, _ = cv2.findContours(processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            plate, chars, coord = self.check_plate(img, c)
            if plate is not None:
                plates.append(plate)
                chars_list.append(chars)
                areas.append(coord)
        return plates, chars_list, areas


# ─────────────────────────────────────────────────────────────────────────────
# INITIALISE
# ─────────────────────────────────────────────────────────────────────────────

print("[INFO] Initialising …")
finder = PlateFinder()
ocr    = UniversalOCR(MODEL_PATH, LABELS_PATH)
print("[INFO] Ready.")


# ─────────────────────────────────────────────────────────────────────────────
# FRAME ANNOTATION
# ─────────────────────────────────────────────────────────────────────────────

def annotate_frame(frame, source="live"):
    plates, chars_list, areas = finder.find_possible_plates(frame)
    detected = []

    for i, plate_img in enumerate(plates):
        text, conf = ocr.recognize_plate(plate_img, chars_list[i])
        if not text:
            continue
        detected.append((text, conf, plate_img))

        coord = areas[i]
        if coord:
            cx, cy, pw, ph = coord
            # Draw neon box
            cv2.rectangle(frame, (cx, cy), (cx + pw, cy + ph), (155, 93, 229), 3)
            label = f"{text}  {conf * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(frame, (cx, cy - th - 14), (cx + tw + 8, cy), (80, 40, 160), -1)
            cv2.putText(frame, label, (cx + 4, cy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    return frame, detected


# ─────────────────────────────────────────────────────────────────────────────
# VIDEO STREAM
# ─────────────────────────────────────────────────────────────────────────────

def gen_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            frame_idx += 1
            skip = max(1, int(SETTINGS.get("skip_frames", 3)))

            if frame_idx % skip == 0:
                # Full detection pass
                annotated, detections = annotate_frame(frame.copy())
                if detections:
                    with HISTORY_LOCK:
                        for text, conf, plate_img in detections:
                            _, buf = cv2.imencode(".jpg", plate_img,
                                                  [cv2.IMWRITE_JPEG_QUALITY, 80])
                            DETECTION_HISTORY.append({
                                "id":        len(DETECTION_HISTORY) + 1,
                                "plate":     text,
                                "conf":      round(conf * 100, 1),
                                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "img_b64":   base64.b64encode(buf).decode(),
                                "source":    "live",
                            })
                out_frame = annotated
            else:
                out_frame = frame   # raw frame (no detection overhead)

            _, jpeg = cv2.imencode(".jpg", out_frame,
                                   [cv2.IMWRITE_JPEG_QUALITY, 72])
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + jpeg.tobytes() + b"\r\n")
    finally:
        cap.release()


# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stream")
def video_stream():
    with ACTIVE_VIDEO_LOCK:
        vpath = ACTIVE_VIDEO_PATH or VIDEO_PATH
    return Response(stream_with_context(gen_frames(vpath)),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/upload_video", methods=["POST"])
def upload_video():
    global ACTIVE_VIDEO_PATH
    if "video" not in request.files:
        return jsonify({"error": "No video file"}), 400
    f = request.files["video"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400
    fname    = secure_filename(f.filename)
    savepath = os.path.join(UPLOAD_FOLDER, fname)
    f.save(savepath)
    with ACTIVE_VIDEO_LOCK:
        ACTIVE_VIDEO_PATH = savepath
    return jsonify({"status": "ok", "filename": fname})


@app.route("/api/use_default_video", methods=["POST"])
def use_default_video():
    global ACTIVE_VIDEO_PATH
    with ACTIVE_VIDEO_LOCK:
        ACTIVE_VIDEO_PATH = VIDEO_PATH
    return jsonify({"status": "ok"})


@app.route("/api/detect_image", methods=["POST"])
def detect_image():
    if "image" not in request.files:
        return jsonify({"error": "No image file"}), 400
    buf   = np.frombuffer(request.files["image"].read(), dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Cannot decode image"}), 400

    annotated, detections = annotate_frame(frame.copy(), source="image")
    results = []
    with HISTORY_LOCK:
        for text, conf, plate_img in detections:
            _, pbuf = cv2.imencode(".jpg", plate_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            entry = {
                "id":        len(DETECTION_HISTORY) + 1,
                "plate":     text,
                "conf":      round(conf * 100, 1),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "img_b64":   base64.b64encode(pbuf).decode(),
                "source":    "image",
            }
            DETECTION_HISTORY.append(entry)
            results.append(entry)

    _, ann = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return jsonify({
        "annotated_b64": base64.b64encode(ann).decode(),
        "detections":    results,
        "count":         len(results),
    })


@app.route("/api/history")
def history():
    since = int(request.args.get("since", 0))
    with HISTORY_LOCK:
        data = DETECTION_HISTORY[since:]
    return jsonify({"total": len(DETECTION_HISTORY), "data": data})


@app.route("/api/history/clear", methods=["POST"])
def clear_history():
    with HISTORY_LOCK:
        DETECTION_HISTORY.clear()
    return jsonify({"status": "ok"})


@app.route("/api/settings", methods=["GET", "POST"])
def settings_route():
    global SETTINGS
    if request.method == "POST":
        updates = request.get_json(force=True) or {}
        with SETTINGS_LOCK:
            for k, v in updates.items():
                if k in SETTINGS:
                    SETTINGS[k] = type(SETTINGS[k])(v)
        return jsonify({"status": "ok", "settings": SETTINGS})
    return jsonify(SETTINGS)


@app.route("/api/preset/<name>", methods=["POST"])
def apply_preset(name):
    global SETTINGS
    if name not in VEHICLE_PRESETS:
        return jsonify({"error": f"Unknown preset '{name}'"}), 400
    with SETTINGS_LOCK:
        SETTINGS = dict(VEHICLE_PRESETS[name])
    return jsonify({"status": "ok", "preset": name, "settings": SETTINGS})


@app.route("/api/info")
def info():
    return jsonify({
        "ocr_backend":         ocr.get_backend_name(),
        "tesseract_available": TESSERACT_AVAILABLE,
        "presets":             list(VEHICLE_PRESETS.keys()),
        "current_settings":    SETTINGS,
    })


@app.route("/api/export")
def export():
    fmt = request.args.get("format", "csv")
    with HISTORY_LOCK:
        rows = list(DETECTION_HISTORY)
    if fmt == "json":
        clean = [{k: v for k, v in r.items() if k != "img_b64"} for r in rows]
        return Response(json.dumps(clean, indent=2), mimetype="application/json",
                        headers={"Content-Disposition": "attachment; filename=detections.json"})
    out = StringIO()
    w = csv.DictWriter(out, fieldnames=["id", "plate", "conf", "source", "timestamp"])
    w.writeheader()
    for r in rows:
        w.writerow({k: r[k] for k in ["id", "plate", "conf", "source", "timestamp"]})
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=detections.csv"})


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host",  default="0.0.0.0")
    parser.add_argument("--port",  type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args, _ = parser.parse_known_args()
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
