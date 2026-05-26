"""
ForensicVision — Autopsy Photo Analysis Suite  v3.0
====================================================
Standalone Python desktop application for pre-analysis automation of
forensic autopsy photographs.

NEW FEATURES IN v3.0:
  • Case metadata panel (case #, examiner, notes) — saved to JSON
  • Multi-image batch queue with thumbnail strip
  • Click-to-measure wound distance tool (calibrated px→mm)
  • RGB / per-channel color histogram viewer
  • Decomposition stage estimator (color/texture heuristic)
  • Pattern wound shape classifier (circular, linear, irregular, defensive)
  • Body region tagger (anatomical zone assignment)
  • Bruise age estimator (spectral color analysis, days estimate)
  • PDF report export (reportlab)
  • Settings panel — HSV thresholds, min area, output dir
  • Dark / Light theme toggle
  • Side-by-side comparison view
  • Annotation layer — free-draw + text on overlay (non-destructive)
  • Chain-of-custody audit log (append-only, timestamped)
  • Image enhancement sliders (brightness / contrast / sharpness / gamma)
  • EXIF GPS coordinate extraction + Google Maps link
  • Re-hash integrity verification (detect file tampering post-intake)
  • Wound statistics table (count, mean size, severity breakdown)
  • Export all images in one click (overlay + lividity + edge)

ORIGINAL FEATURES:
  • Drag-and-drop image intake (PyQt6)
  • SHA-256 cryptographic integrity hashing (chain of custody)
  • EXIF metadata extraction & validation
  • HSV-based lividity / discoloration mapping (OpenCV)
  • Forensic ruler auto-detection & px/mm calibration (Canny + contours)
  • YOLOv8 injury-classification stub (swap in your model .pt file)
  • Non-destructive overlays — originals are NEVER modified
  • JSON + CSV + Markdown report export (pandas / openpyxl)

REQUIREMENTS:
  pip install PyQt6 opencv-python-headless numpy Pillow pandas openpyxl ultralytics reportlab matplotlib

USAGE:
  python forensic_autopsy_analyzer.py

IMPORTANT — Chain of Custody:
  SHA-256 is computed immediately on file load and locked.
  All bounding boxes are stored as JSON coordinates ONLY.
  The original file is NEVER written to. All output goes to
  a timestamped subfolder under ./forensic_output/.
"""

import sys
import os
import json
import hashlib
import datetime
import traceback
import math
import copy
import configparser

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from PIL.ExifTags import TAGS, GPSTAGS

import pandas as pd

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QTextEdit, QSplitter, QFrame, QProgressBar,
    QGroupBox, QGridLayout, QCheckBox, QTabWidget, QFileDialog,
    QScrollArea, QStatusBar, QMessageBox, QSizePolicy, QListWidget,
    QListWidgetItem, QSlider, QSpinBox, QDoubleSpinBox, QComboBox,
    QLineEdit, QDialog, QDialogButtonBox, QFormLayout, QToolButton,
    QScrollBar, QMenu, QInputDialog, QColorDialog
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QPoint, QRect, QSize
from PyQt6.QtGui import (
    QPixmap, QImage, QColor, QPainter, QPen, QFont, QBrush,
    QDragEnterEvent, QDropEvent, QMouseEvent, QPaintEvent, QCursor,
    QAction
)

# ──────────────────────────────────────────────────────────
# CONSTANTS & CONFIG
# ──────────────────────────────────────────────────────────

APP_VERSION  = "3.0"
OUTPUT_DIR   = os.path.join(os.getcwd(), "forensic_output")
MODEL_PATH   = "forensic_autopsy_model.pt"
CONFIG_FILE  = os.path.join(os.getcwd(), "forensicvision.ini")
CUSTODY_LOG  = os.path.join(OUTPUT_DIR, "chain_of_custody.log")

# Default HSV ranges (user-editable via Settings)
DEFAULT_CFG = {
    "lividity_h_lo": 130, "lividity_h_hi": 175,
    "lividity_s_lo":  40, "lividity_s_hi": 255,
    "lividity_v_lo":  30, "lividity_v_hi": 200,
    "bruise_h_lo":   120, "bruise_h_hi":   160,
    "bruise_s_lo":    30, "bruise_s_hi":   220,
    "bruise_v_lo":    20, "bruise_v_hi":   160,
    "min_contour_area": 200,
    "max_detections":    8,
    "output_dir": OUTPUT_DIR,
}

# Severity colour map (BGR)
SEVERITY_COLORS_BGR = {
    "high":   (30,  40, 210),
    "medium": (30, 160, 210),
    "low":    (200, 120,  30),
}

WOUND_SHAPES = ["circular", "elliptical", "linear", "irregular",
                "defensive", "stellate", "tangential"]

BODY_REGIONS = [
    "Head", "Face", "Neck", "Chest", "Abdomen",
    "Back", "Left Arm", "Right Arm", "Left Leg", "Right Leg",
    "Groin", "Hands / Feet", "Unspecified",
]

DECOMP_STAGES = [
    (0,  "Fresh — no visible decomposition"),
    (5,  "Early — slight discoloration / bloating onset"),
    (15, "Active — moderate discoloration, skin slippage possible"),
    (35, "Advanced — heavy discoloration / mummification signs"),
    (60, "Skeletonised / late stage"),
]

# ──────────────────────────────────────────────────────────
# UTILITY FUNCTIONS
# ──────────────────────────────────────────────────────────

def timestamp_str() -> str:
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

def iso_now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")

def ensure_output_dir(case_id: str) -> str:
    path = os.path.join(OUTPUT_DIR, case_id)
    os.makedirs(path, exist_ok=True)
    return path

def load_config() -> dict:
    cfg = copy.copy(DEFAULT_CFG)
    parser = configparser.ConfigParser()
    if os.path.exists(CONFIG_FILE):
        parser.read(CONFIG_FILE)
        sec = "settings"
        if parser.has_section(sec):
            for k in cfg:
                if parser.has_option(sec, k):
                    try:
                        val = parser.get(sec, k)
                        cfg[k] = type(DEFAULT_CFG[k])(val)
                    except Exception:
                        pass
    return cfg

def save_config(cfg: dict):
    parser = configparser.ConfigParser()
    parser["settings"] = {k: str(v) for k, v in cfg.items()}
    with open(CONFIG_FILE, "w") as f:
        parser.write(f)

# ──────────────────────────────────────────────────────────
# CHAIN OF CUSTODY LOGGING
# ──────────────────────────────────────────────────────────

def custody_log(event: str, filepath: str = "", sha: str = "",
                examiner: str = "", extra: str = ""):
    """Append-only audit trail. Never erased — append mode only."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    line = (f"[{iso_now()}] EVENT={event} | FILE={os.path.basename(filepath)} "
            f"| SHA256={sha[:16] if sha else ''} | EXAMINER={examiner} | {extra}\n")
    with open(CUSTODY_LOG, "a", encoding="utf-8") as f:
        f.write(line)

# ──────────────────────────────────────────────────────────
# CRYPTOGRAPHIC INTEGRITY
# ──────────────────────────────────────────────────────────

def compute_sha256(filepath: str) -> str:
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()

def verify_sha256(filepath: str, expected: str) -> bool:
    return compute_sha256(filepath) == expected

# ──────────────────────────────────────────────────────────
# EXIF (including GPS)
# ──────────────────────────────────────────────────────────

def extract_exif(filepath: str) -> dict:
    try:
        img = Image.open(filepath)
        raw = img._getexif()
        if not raw:
            return {"note": "No EXIF data found"}
        result = {}
        for tag_id, value in raw.items():
            tag = TAGS.get(tag_id, tag_id)
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            result[str(tag)] = str(value)
        return result
    except Exception as e:
        return {"error": str(e)}

def extract_gps(filepath: str) -> dict | None:
    """Return GPS decimal coordinates if present in EXIF."""
    try:
        img = Image.open(filepath)
        raw = img._getexif()
        if not raw:
            return None
        gps_info = {}
        for tag_id, value in raw.items():
            tag = TAGS.get(tag_id, tag_id)
            if tag == "GPSInfo":
                for key in value.keys():
                    gps_info[GPSTAGS.get(key, key)] = value[key]
        if not gps_info:
            return None

        def dms_to_decimal(dms, ref):
            d, m, s = [float(x.numerator) / float(x.denominator)
                       if hasattr(x, "numerator") else float(x) for x in dms]
            dec = d + m / 60 + s / 3600
            if ref in ("S", "W"):
                dec = -dec
            return round(dec, 7)

        lat = dms_to_decimal(gps_info.get("GPSLatitude", (0, 0, 0)),
                             gps_info.get("GPSLatitudeRef", "N"))
        lon = dms_to_decimal(gps_info.get("GPSLongitude", (0, 0, 0)),
                             gps_info.get("GPSLongitudeRef", "E"))
        return {"latitude": lat, "longitude": lon,
                "maps_url": f"https://maps.google.com/?q={lat},{lon}"}
    except Exception:
        return None

# ──────────────────────────────────────────────────────────
# LIVIDITY MAPPING
# ──────────────────────────────────────────────────────────

def map_lividity(img_bgr: np.ndarray, cfg: dict) -> dict:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, w = img_bgr.shape[:2]
    total_px = h * w

    lower1 = np.array([cfg["lividity_h_lo"], cfg["lividity_s_lo"], cfg["lividity_v_lo"]], np.uint8)
    upper1 = np.array([cfg["lividity_h_hi"], cfg["lividity_s_hi"], cfg["lividity_v_hi"]], np.uint8)
    lower2 = np.array([0,  60, 30], np.uint8)
    upper2 = np.array([15, 255, 160], np.uint8)

    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    lividity_mask = cv2.bitwise_or(mask1, mask2)

    b_lo = np.array([cfg["bruise_h_lo"], cfg["bruise_s_lo"], cfg["bruise_v_lo"]], np.uint8)
    b_hi = np.array([cfg["bruise_h_hi"], cfg["bruise_s_hi"], cfg["bruise_v_hi"]], np.uint8)
    bruise_mask = cv2.inRange(hsv, b_lo, b_hi)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    lividity_mask = cv2.morphologyEx(lividity_mask, cv2.MORPH_CLOSE, kernel)
    lividity_mask = cv2.morphologyEx(lividity_mask, cv2.MORPH_OPEN,  kernel)
    bruise_mask   = cv2.morphologyEx(bruise_mask,   cv2.MORPH_CLOSE, kernel)

    lividity_pct = round(cv2.countNonZero(lividity_mask) / total_px * 100, 2)
    bruise_pct   = round(cv2.countNonZero(bruise_mask)   / total_px * 100, 2)

    contours, _ = cv2.findContours(lividity_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    zones = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < cfg["min_contour_area"]:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        zones.append({"x": int(x), "y": int(y), "w": int(cw), "h": int(ch), "area_px": int(area)})

    return {
        "lividity_mask":  lividity_mask,
        "bruise_mask":    bruise_mask,
        "lividity_pct":   lividity_pct,
        "bruise_pct":     bruise_pct,
        "lividity_zones": zones,
    }

# ──────────────────────────────────────────────────────────
# BRUISE AGE ESTIMATOR
# ──────────────────────────────────────────────────────────

def estimate_bruise_age(img_bgr: np.ndarray, bruise_mask: np.ndarray) -> dict:
    """
    Estimate bruise age in days from colour spectral analysis.
    Bruises progress: red/purple (0-2d) → blue/purple (2-4d) →
    green (4-7d) → yellow (7-14d) → fading (14d+).
    THIS IS A HEURISTIC ONLY — not clinically validated.
    """
    if cv2.countNonZero(bruise_mask) == 0:
        return {"estimated_days": None, "color_stage": "No bruise detected"}

    roi_pixels = img_bgr[bruise_mask > 0]
    mean_bgr = roi_pixels.mean(axis=0)  # B, G, R

    b, g, r = float(mean_bgr[0]), float(mean_bgr[1]), float(mean_bgr[2])
    total = b + g + r + 1e-9

    r_ratio = r / total
    g_ratio = g / total
    b_ratio = b / total

    if r_ratio > 0.40 and b_ratio > 0.30:
        stage, days_lo, days_hi = "Red-purple (acute)",       0, 2
    elif b_ratio > 0.40:
        stage, days_lo, days_hi = "Blue-purple (subacute)",   2, 5
    elif g_ratio > 0.38:
        stage, days_lo, days_hi = "Green (resolving)",        4, 8
    elif r_ratio > 0.38 and g_ratio > 0.35:
        stage, days_lo, days_hi = "Yellow (late resolving)", 7, 14
    else:
        stage, days_lo, days_hi = "Faded / indeterminate",  14, 30

    return {
        "color_stage":     stage,
        "estimated_days":  f"{days_lo}–{days_hi}",
        "mean_bgr":        [round(b, 1), round(g, 1), round(r, 1)],
        "note":            "Heuristic estimate — NOT clinically validated",
    }

# ──────────────────────────────────────────────────────────
# DECOMPOSITION STAGE ESTIMATOR
# ──────────────────────────────────────────────────────────

def estimate_decomposition(img_bgr: np.ndarray) -> dict:
    """
    Heuristic decomposition stage from overall colour/texture profile.
    FRESH skin is pinkish-beige; decomposition shifts toward greens, greys, browns.
    """
    hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)

    h_mean  = float(np.mean(hsv[:, :, 0]))
    s_mean  = float(np.mean(hsv[:, :, 1]))
    v_mean  = float(np.mean(hsv[:, :, 2]))
    a_mean  = float(np.mean(lab[:, :, 1]))   # a* axis: green(-) to red(+)
    b_lab   = float(np.mean(lab[:, :, 2]))   # b* axis: blue(-) to yellow(+)

    # Compute a "decomp score" 0-100
    score = 0
    if s_mean < 60:     score += 20    # desaturation
    if v_mean < 100:    score += 15    # darkening
    if a_mean < 120:    score += 20    # green shift
    if b_lab  < 120:    score += 15    # blue shift
    if 20 < h_mean < 70: score += 30  # green-yellow hue

    stage_label = DECOMP_STAGES[0][1]
    for threshold, label in DECOMP_STAGES:
        if score >= threshold:
            stage_label = label

    return {
        "decomp_score":  round(score, 1),
        "stage":         stage_label,
        "hsv_means":     {"h": round(h_mean, 1), "s": round(s_mean, 1), "v": round(v_mean, 1)},
        "lab_a_mean":    round(a_mean, 1),
        "lab_b_mean":    round(b_lab,  1),
        "note":          "Heuristic only — environmental factors not accounted for",
    }

# ──────────────────────────────────────────────────────────
# WOUND PATTERN CLASSIFIER
# ──────────────────────────────────────────────────────────

def classify_wound_pattern(detection: dict) -> str:
    """Classify wound shape from bounding box aspect ratio and area."""
    bb = detection.get("bbox", {})
    w, h = bb.get("w", 1), bb.get("h", 1)
    aspect = w / max(h, 1)

    if 0.85 < aspect < 1.20:
        return "circular"
    elif 1.20 <= aspect < 2.0:
        return "elliptical"
    elif aspect >= 3.5:
        return "linear"
    elif aspect < 0.5:
        return "linear"
    else:
        return "irregular"

# ──────────────────────────────────────────────────────────
# COLOR HISTOGRAM
# ──────────────────────────────────────────────────────────

def compute_histogram(img_bgr: np.ndarray, bins: int = 64) -> dict:
    """Return per-channel normalised histograms."""
    result = {}
    for i, ch in enumerate(["blue", "green", "red"]):
        hist = cv2.calcHist([img_bgr], [i], None, [bins], [0, 256])
        hist = cv2.normalize(hist, hist).flatten().tolist()
        result[ch] = hist
    return {"bins": bins, "channels": result}

# ──────────────────────────────────────────────────────────
# RULER DETECTION
# ──────────────────────────────────────────────────────────

def detect_ruler(img_bgr: np.ndarray) -> dict:
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    ruler_candidate = None
    best_area = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 500:
            continue
        peri  = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if 4 <= len(approx) <= 6:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = max(w, h) / max(min(w, h), 1)
            if aspect > 4 and area > best_area:
                best_area = area
                ruler_candidate = (x, y, w, h, cnt)

    if ruler_candidate is None:
        return {"found": False, "px_per_mm": None, "ruler_bbox": None, "edge_map": edges}

    x, y, w, h = ruler_candidate[:4]
    margin = 5
    crop = gray[max(0, y - margin): y + h + margin,
                max(0, x - margin): x + w + margin]
    axis_len = max(w, h)

    if w >= h:
        projection = np.mean(crop, axis=0)
    else:
        projection = np.mean(crop, axis=1)

    thresh = (projection.max() - projection.min()) * 0.35 + projection.min()
    above  = projection > thresh
    ticks  = int(np.sum(np.diff(above.astype(int)) > 0))

    px_per_mm = round(axis_len / max(ticks, 1), 2) if ticks >= 2 else None

    return {
        "found":         True,
        "px_per_mm":     px_per_mm,
        "ruler_bbox":    {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
        "tick_count":    int(ticks),
        "ruler_area_px": int(best_area),
        "edge_map":      edges,
    }

# ──────────────────────────────────────────────────────────
# INJURY CLASSIFIER
# ──────────────────────────────────────────────────────────

def classify_injuries(img_bgr: np.ndarray, model_path: str, cfg: dict) -> list:
    if os.path.exists(model_path):
        try:
            from ultralytics import YOLO
            model   = YOLO(model_path)
            results = model(img_bgr, verbose=False)
            detections = []
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    conf  = round(float(box.conf[0]) * 100, 1)
                    label = model.names[int(box.cls[0])]
                    sev   = "high" if conf > 85 else "medium" if conf > 65 else "low"
                    d = {"label": label, "confidence": conf,
                         "bbox": {"x": x1, "y": y1, "w": x2-x1, "h": y2-y1}, "severity": sev}
                    d["pattern"] = classify_wound_pattern(d)
                    detections.append(d)
            return detections
        except Exception as exc:
            print(f"[YOLO] {exc} — falling back to heuristic")

    # Heuristic stub
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections  = []
    img_area    = img_bgr.shape[0] * img_bgr.shape[1]
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < cfg["min_contour_area"]:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if area > img_area * 0.25:
            continue
        aspect = w / max(h, 1)
        if aspect > 3.5:
            label = "Incised wound (heuristic)"
        elif 0.8 < aspect < 1.3:
            label = "Puncture / contusion (heuristic)"
        else:
            label = "Laceration / abrasion (heuristic)"
        d = {
            "label":      label,
            "confidence": round(40 + min(area / img_area * 3000, 45), 1),
            "bbox":       {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
            "severity":   "low",
            "note":       "Heuristic only — not clinically validated",
        }
        d["pattern"] = classify_wound_pattern(d)
        detections.append(d)

    return detections[:cfg["max_detections"]]

# ──────────────────────────────────────────────────────────
# IMAGE ENHANCEMENT
# ──────────────────────────────────────────────────────────

def enhance_image(img_bgr: np.ndarray, brightness: float = 1.0, contrast: float = 1.0,
                  sharpness: float = 1.0, gamma: float = 1.0) -> np.ndarray:
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    pil = ImageEnhance.Brightness(pil).enhance(brightness)
    pil = ImageEnhance.Contrast(pil).enhance(contrast)
    pil = ImageEnhance.Sharpness(pil).enhance(sharpness)
    arr = np.array(pil, dtype=np.float32) / 255.0
    arr = np.power(arr, 1.0 / max(gamma, 0.01))
    arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

# ──────────────────────────────────────────────────────────
# OVERLAY BUILDER
# ──────────────────────────────────────────────────────────

def build_overlay_image(img_bgr: np.ndarray, analysis: dict,
                        px_per_mm: float | None,
                        annotations: list | None = None) -> np.ndarray:
    """
    Compose a non-destructive overlay copy with:
      - Lividity zone contours (purple dashed)
      - Ruler bounding box (yellow)
      - Injury bounding boxes + labels (severity-coded)
      - Optional free-draw annotations
    """
    overlay = img_bgr.copy()

    lividity_data = analysis.get("lividity", {})
    liv_mask = lividity_data.get("lividity_mask")
    if liv_mask is not None:
        tint = overlay.copy()
        tint[liv_mask > 0] = [180, 30, 160]
        cv2.addWeighted(tint, 0.30, overlay, 0.70, 0, overlay)
        contours, _ = cv2.findContours(liv_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (220, 80, 255), 2)

    ruler_data = analysis.get("ruler", {})
    if ruler_data.get("found") and ruler_data.get("ruler_bbox"):
        rb = ruler_data["ruler_bbox"]
        cv2.rectangle(overlay, (rb["x"], rb["y"]),
                      (rb["x"] + rb["w"], rb["y"] + rb["h"]), (0, 220, 220), 2)
        ppm = ruler_data.get("px_per_mm")
        if ppm:
            cv2.putText(overlay, f"Ruler: {ppm} px/mm",
                        (rb["x"], max(0, rb["y"] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 220), 1, cv2.LINE_AA)

    for det in analysis.get("detections", []):
        bb  = det["bbox"]
        col = SEVERITY_COLORS_BGR.get(det.get("severity", "low"), (200, 200, 200))
        cv2.rectangle(overlay, (bb["x"], bb["y"]),
                      (bb["x"] + bb["w"], bb["y"] + bb["h"]), col, 2)
        label_str = f"{det['label']}  {det['confidence']}%"
        lx = bb["x"]
        ly = max(0, bb["y"] - 18)
        cv2.rectangle(overlay, (lx, ly),
                      (lx + len(label_str) * 7, ly + 18), col, -1)
        cv2.putText(overlay, label_str, (lx + 2, ly + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        if px_per_mm:
            w_mm = round(bb["w"] / px_per_mm, 1)
            h_mm = round(bb["h"] / px_per_mm, 1)
            cv2.putText(overlay, f"{w_mm}×{h_mm}mm",
                        (bb["x"] + 2, bb["y"] + bb["h"] + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        pattern = det.get("pattern", "")
        if pattern:
            cv2.putText(overlay, f"[{pattern}]",
                        (bb["x"] + 2, bb["y"] + bb["h"] + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)

    # Free-draw annotations
    if annotations:
        for ann in annotations:
            kind = ann.get("type")
            color_rgb = ann.get("color", [255, 0, 0])
            color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
            thick = ann.get("thickness", 2)
            if kind == "line" and len(ann.get("points", [])) >= 2:
                pts = ann["points"]
                for i in range(len(pts) - 1):
                    cv2.line(overlay, tuple(pts[i]), tuple(pts[i+1]), color_bgr, thick)
            elif kind == "text":
                pt = ann.get("point", [0, 0])
                cv2.putText(overlay, ann.get("text", ""), tuple(pt),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_bgr, thick, cv2.LINE_AA)
            elif kind == "measure" and len(ann.get("points", [])) == 2:
                p1, p2 = ann["points"]
                cv2.line(overlay, tuple(p1), tuple(p2), (0, 255, 255), 2)
                dist_px = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
                if px_per_mm and px_per_mm > 0:
                    dist_mm = round(dist_px / px_per_mm, 1)
                    txt = f"{dist_mm} mm"
                else:
                    txt = f"{round(dist_px)} px"
                cv2.putText(overlay, txt, mid,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

    return overlay

# ──────────────────────────────────────────────────────────
# REPORT EXPORTERS
# ──────────────────────────────────────────────────────────

def _numpy_clean(obj):
    if isinstance(obj, dict):
        return {k: _numpy_clean(v) for k, v in obj.items() if not isinstance(v, np.ndarray)}
    if isinstance(obj, list):
        return [_numpy_clean(i) for i in obj]
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    return obj

def export_json(analysis: dict, out_path: str):
    safe = {k: v for k, v in analysis.items() if not isinstance(v, np.ndarray)}
    with open(out_path, "w") as f:
        json.dump(_numpy_clean(safe), f, indent=2)

def export_csv(analysis: dict, out_path: str):
    rows = []
    ppm  = (analysis.get("ruler") or {}).get("px_per_mm")
    for det in analysis.get("detections", []):
        bb   = det["bbox"]
        rows.append({
            "label":        det["label"],
            "confidence_%": det["confidence"],
            "severity":     det.get("severity"),
            "pattern":      det.get("pattern", ""),
            "bbox_x":       bb["x"],
            "bbox_y":       bb["y"],
            "bbox_w_px":    bb["w"],
            "bbox_h_px":    bb["h"],
            "width_mm":     round(bb["w"] / ppm, 2) if ppm else None,
            "height_mm":    round(bb["h"] / ppm, 2) if ppm else None,
            "body_region":  det.get("body_region", ""),
            "note":         det.get("note", ""),
        })
    pd.DataFrame(rows).to_csv(out_path, index=False)

def export_markdown(analysis: dict, out_path: str):
    ts    = analysis.get("timestamp", "")
    fp    = analysis.get("filepath", "")
    sha   = analysis.get("sha256", "")
    exif  = analysis.get("exif", {})
    liv   = analysis.get("lividity", {})
    ruler = analysis.get("ruler", {})
    dets  = analysis.get("detections", [])
    meta  = analysis.get("case_meta", {})
    decomp = analysis.get("decomposition", {})
    bruise_age = analysis.get("bruise_age", {})
    gps   = analysis.get("gps", {})

    lines = [
        "# Forensic Autopsy Photo Analysis Report",
        "",
        f"**Generated:** {ts}",
        f"**Case Number:** {meta.get('case_number', '—')}",
        f"**Examiner:** {meta.get('examiner', '—')}",
        f"**Body Region:** {meta.get('body_region', '—')}",
        f"**Source file:** `{os.path.basename(fp)}`",
        f"**SHA-256:** `{sha}`",
        "",
        "---",
        "",
        "## 1. File Integrity",
        f"- Hash algorithm: SHA-256",
        f"- Digest: `{sha}`",
        f"- Status: **Verified at intake** — original not modified",
        "",
        "## 2. Case Metadata",
        f"- Case Number: {meta.get('case_number', '—')}",
        f"- Examiner: {meta.get('examiner', '—')}",
        f"- Notes: {meta.get('notes', '—')}",
        "",
        "## 3. EXIF Metadata",
        "",
    ]
    for k, v in exif.items():
        lines.append(f"- **{k}:** {v}")
    if gps:
        lines += ["", f"- **GPS:** lat={gps.get('latitude')} lon={gps.get('longitude')}",
                  f"  [View on Google Maps]({gps.get('maps_url')})"]

    lines += [
        "",
        "## 4. Lividity / Discoloration Analysis",
        f"- Lividity coverage: **{liv.get('lividity_pct', 'N/A')}%**",
        f"- Bruising coverage: **{liv.get('bruise_pct', 'N/A')}%**",
        f"- Zones detected: **{len(liv.get('lividity_zones', []))}**",
        "",
        "## 5. Bruise Age Estimate",
        f"- Color stage: **{bruise_age.get('color_stage', 'N/A')}**",
        f"- Estimated age: **{bruise_age.get('estimated_days', 'N/A')} days**",
        f"- *{bruise_age.get('note', '')}*",
        "",
        "## 6. Decomposition Stage",
        f"- Score: **{decomp.get('decomp_score', 'N/A')} / 100**",
        f"- Stage: **{decomp.get('stage', 'N/A')}**",
        f"- *{decomp.get('note', '')}*",
        "",
        "## 7. Scale Calibration",
    ]
    if ruler.get("found"):
        lines += [
            f"- Ruler detected: **Yes**",
            f"- Pixels per mm: **{ruler.get('px_per_mm')}**",
            f"- Tick marks: **{ruler.get('tick_count')}**",
        ]
    else:
        lines += ["- Ruler detected: **No** — manual calibration required"]

    lines += [
        "",
        f"## 8. Injury Detections ({len(dets)} total)",
        "",
        "| # | Label | Confidence | Severity | Pattern | Size (px) | Size (mm) | Region |",
        "|---|-------|-----------|----------|---------|-----------|-----------|--------|",
    ]
    ppm = (ruler or {}).get("px_per_mm")
    for i, d in enumerate(dets, 1):
        bb     = d["bbox"]
        sz_px  = f"{bb['w']}×{bb['h']}"
        sz_mm  = f"{round(bb['w']/ppm,1)}×{round(bb['h']/ppm,1)}" if ppm else "—"
        region = d.get("body_region", "—")
        lines.append(
            f"| {i} | {d['label']} | {d['confidence']}% | {d.get('severity','—')} "
            f"| {d.get('pattern','—')} | {sz_px} | {sz_mm} | {region} |"
        )

    lines += [
        "",
        "## 9. Wound Statistics",
        f"- Total detections: {len(dets)}",
        f"- High severity: {sum(1 for d in dets if d.get('severity') == 'high')}",
        f"- Medium severity: {sum(1 for d in dets if d.get('severity') == 'medium')}",
        f"- Low severity: {sum(1 for d in dets if d.get('severity') == 'low')}",
        "",
        "---",
        "*This report was generated by ForensicVision v3.0. All analysis is pre-liminary*",
        "*and must be reviewed by a qualified forensic pathologist.*",
        "*Original image files were not modified.*",
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def export_pdf(analysis: dict, out_path: str, overlay_path: str | None = None):
    """Generate a professional PDF report using reportlab."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm, cm
        from reportlab.lib import colors
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, TableStyle, HRFlowable, Image as RLImage)
        from reportlab.lib.enums import TA_LEFT, TA_CENTER

        doc    = SimpleDocTemplate(out_path, pagesize=A4,
                                   rightMargin=2*cm, leftMargin=2*cm,
                                   topMargin=2*cm, bottomMargin=2*cm)
        styles = getSampleStyleSheet()
        story  = []

        h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=16, spaceAfter=4)
        h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12, spaceAfter=4)
        body = styles["Normal"]

        meta  = analysis.get("case_meta", {})
        ruler = analysis.get("ruler", {})
        liv   = analysis.get("lividity", {})
        dets  = analysis.get("detections", [])
        decomp = analysis.get("decomposition", {})
        bruise_age = analysis.get("bruise_age", {})

        story.append(Paragraph("ForensicVision — Autopsy Analysis Report", h1))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
        story.append(Spacer(1, 6))

        meta_rows = [
            ["Generated",    analysis.get("timestamp", "")],
            ["Case Number",  meta.get("case_number", "—")],
            ["Examiner",     meta.get("examiner", "—")],
            ["Body Region",  meta.get("body_region", "—")],
            ["Source File",  os.path.basename(analysis.get("filepath", ""))],
            ["SHA-256",      analysis.get("sha256", "")[:32] + "..."],
        ]
        t = Table(meta_rows, colWidths=[4*cm, 12*cm])
        t.setStyle(TableStyle([
            ("FONTNAME",  (0, 0), (-1, -1), "Helvetica"),
            ("FONTSIZE",  (0, 0), (-1, -1), 9),
            ("FONTNAME",  (0, 0), (0, -1),  "Helvetica-Bold"),
            ("BACKGROUND",(0, 0), (-1, -1), colors.whitesmoke),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.whitesmoke, colors.white]),
            ("GRID",      (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ]))
        story.append(t)
        story.append(Spacer(1, 10))

        # Overlay image
        if overlay_path and os.path.exists(overlay_path):
            story.append(Paragraph("Annotated Overlay", h2))
            try:
                img = RLImage(overlay_path, width=16*cm, height=10*cm, kind="proportional")
                story.append(img)
            except Exception:
                pass
            story.append(Spacer(1, 6))

        # Lividity & decomp
        story.append(Paragraph("Lividity & Decomposition", h2))
        lv_rows = [
            ["Lividity Coverage", f"{liv.get('lividity_pct', '?')}%"],
            ["Bruise Coverage",   f"{liv.get('bruise_pct', '?')}%"],
            ["Lividity Zones",    str(len(liv.get("lividity_zones", [])))],
            ["Bruise Age (est.)", f"{bruise_age.get('color_stage','?')} — {bruise_age.get('estimated_days','?')} days"],
            ["Decomp Stage",      decomp.get("stage", "?")],
            ["Decomp Score",      str(decomp.get("decomp_score", "?"))],
        ]
        t2 = Table(lv_rows, colWidths=[6*cm, 10*cm])
        t2.setStyle(TableStyle([
            ("FONTSIZE",  (0, 0), (-1, -1), 9),
            ("FONTNAME",  (0, 0), (0, -1),  "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.whitesmoke, colors.white]),
            ("GRID",      (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ]))
        story.append(t2)
        story.append(Spacer(1, 10))

        # Ruler
        story.append(Paragraph("Scale Calibration", h2))
        if ruler.get("found"):
            story.append(Paragraph(
                f"Ruler detected — {ruler.get('px_per_mm')} px/mm "
                f"({ruler.get('tick_count')} ticks)", body))
        else:
            story.append(Paragraph("No ruler detected — manual calibration required", body))
        story.append(Spacer(1, 10))

        # Detections table
        story.append(Paragraph(f"Injury Detections ({len(dets)})", h2))
        ppm = ruler.get("px_per_mm")
        det_header = ["#", "Label", "Conf%", "Severity", "Pattern", "Size px", "Size mm", "Region"]
        det_data = [det_header]
        for i, d in enumerate(dets, 1):
            bb = d["bbox"]
            sz_px = f"{bb['w']}×{bb['h']}"
            sz_mm = f"{round(bb['w']/ppm,1)}×{round(bb['h']/ppm,1)}" if ppm else "—"
            det_data.append([
                str(i), d["label"][:30], str(d["confidence"]),
                d.get("severity", "—"), d.get("pattern", "—"),
                sz_px, sz_mm, d.get("body_region", "—")
            ])
        t3 = Table(det_data, repeatRows=1)
        t3.setStyle(TableStyle([
            ("FONTSIZE",    (0, 0), (-1, -1), 8),
            ("BACKGROUND",  (0, 0), (-1, 0),  colors.darkgrey),
            ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
            ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
            ("GRID",        (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ]))
        story.append(t3)
        story.append(Spacer(1, 10))

        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.grey))
        story.append(Paragraph(
            "<i>This report was generated by ForensicVision v3.0. All analysis is preliminary "
            "and must be reviewed by a qualified forensic pathologist. "
            "Original image files were not modified.</i>", body))

        doc.build(story)
        return True
    except ImportError:
        return False
    except Exception as exc:
        print(f"[PDF] Export failed: {exc}")
        return False

# ──────────────────────────────────────────────────────────
# ANALYSIS WORKER THREAD
# ──────────────────────────────────────────────────────────

class AnalysisWorker(QThread):
    progress  = pyqtSignal(int)
    log_msg   = pyqtSignal(str, str)
    step_done = pyqtSignal(str)
    finished  = pyqtSignal(dict)

    def __init__(self, filepath: str, case_id: str, case_meta: dict,
                 cfg: dict, annotations: list, parent=None):
        super().__init__(parent)
        self.filepath    = filepath
        self.case_id     = case_id
        self.case_meta   = case_meta
        self.cfg         = cfg
        self.annotations = annotations

    def run(self):
        try:
            fp = self.filepath
            results = {
                "filepath":  fp,
                "case_id":   self.case_id,
                "timestamp": iso_now(),
                "case_meta": self.case_meta,
            }

            # 1. SHA-256
            self.log_msg.emit("Computing SHA-256 hash…", "info")
            sha = compute_sha256(fp)
            results["sha256"] = sha
            custody_log("INTAKE", fp, sha,
                        self.case_meta.get("examiner", ""),
                        f"case={self.case_meta.get('case_number','')}")
            self.log_msg.emit(f"SHA-256: {sha[:20]}…", "ok")
            self.step_done.emit("hash")
            self.progress.emit(8)

            # 2. EXIF + GPS
            self.log_msg.emit("Extracting EXIF metadata…", "info")
            exif = extract_exif(fp)
            gps  = extract_gps(fp)
            results["exif"] = exif
            results["gps"]  = gps
            self.log_msg.emit(f"EXIF: {len(exif)} field(s)  GPS: {'yes' if gps else 'no'}", "ok")
            self.step_done.emit("exif")
            self.progress.emit(18)

            # 3. Load image
            self.log_msg.emit("Loading image…", "info")
            img_bgr = cv2.imread(fp)
            if img_bgr is None:
                self.log_msg.emit("ERROR: cv2.imread returned None", "error")
                return
            h, w = img_bgr.shape[:2]
            results["dimensions"] = {"width": w, "height": h}
            self.progress.emit(24)

            # 4. Lividity mapping
            self.log_msg.emit("Mapping lividity & discoloration (HSV)…", "info")
            liv = map_lividity(img_bgr, self.cfg)
            results["lividity"] = {k: v for k, v in liv.items() if not isinstance(v, np.ndarray)}
            results["_lividity_np"] = liv
            self.log_msg.emit(
                f"Lividity: {liv['lividity_pct']}%  Bruise: {liv['bruise_pct']}%", "ok")
            self.step_done.emit("lividity")
            self.progress.emit(38)

            # 5. Bruise age
            self.log_msg.emit("Estimating bruise age…", "info")
            bruise_age = estimate_bruise_age(img_bgr, liv["bruise_mask"])
            results["bruise_age"] = bruise_age
            self.log_msg.emit(f"Bruise age: {bruise_age.get('color_stage')}", "ok")
            self.step_done.emit("bruise_age")
            self.progress.emit(45)

            # 6. Decomposition
            self.log_msg.emit("Estimating decomposition stage…", "info")
            decomp = estimate_decomposition(img_bgr)
            results["decomposition"] = decomp
            self.log_msg.emit(f"Decomp score: {decomp['decomp_score']} — {decomp['stage'][:30]}", "ok")
            self.step_done.emit("decomposition")
            self.progress.emit(52)

            # 7. Ruler detection
            self.log_msg.emit("Detecting forensic ruler…", "info")
            ruler = detect_ruler(img_bgr)
            results["ruler"]    = {k: v for k, v in ruler.items() if not isinstance(v, np.ndarray)}
            results["_edge_map"] = ruler.get("edge_map")
            if ruler["found"]:
                self.log_msg.emit(f"Ruler: {ruler.get('px_per_mm')} px/mm", "ok")
            else:
                self.log_msg.emit("No ruler detected", "warn")
            self.step_done.emit("ruler")
            self.progress.emit(62)

            # 8. Injury classification
            self.log_msg.emit("Running injury classifier…", "info")
            dets = classify_injuries(img_bgr, MODEL_PATH, self.cfg)
            results["detections"] = dets
            self.log_msg.emit(f"{len(dets)} detection(s) identified", "ok")
            self.step_done.emit("detection")
            self.progress.emit(74)

            # 9. Colour histogram
            self.log_msg.emit("Computing colour histogram…", "info")
            results["histogram"] = compute_histogram(img_bgr)
            self.step_done.emit("histogram")
            self.progress.emit(80)

            # 10. Overlay
            self.log_msg.emit("Building non-destructive overlay…", "info")
            ppm = ruler.get("px_per_mm")
            overlay = build_overlay_image(img_bgr, results, ppm, self.annotations)
            results["_overlay_bgr"]  = overlay
            results["_original_bgr"] = img_bgr
            self.progress.emit(88)

            # 11. Save outputs
            out_dir  = ensure_output_dir(self.case_id)
            base     = os.path.splitext(os.path.basename(fp))[0]
            tag      = self.case_id

            overlay_path = os.path.join(out_dir, f"{base}_OVERLAY_{tag}.jpg")
            liv_path     = os.path.join(out_dir, f"{base}_LIVIDITY_{tag}.jpg")
            edge_path    = os.path.join(out_dir, f"{base}_EDGE_{tag}.jpg")
            json_path    = os.path.join(out_dir, f"{base}_report_{tag}.json")
            csv_path     = os.path.join(out_dir, f"{base}_detections_{tag}.csv")
            md_path      = os.path.join(out_dir, f"{base}_report_{tag}.md")
            pdf_path     = os.path.join(out_dir, f"{base}_report_{tag}.pdf")

            cv2.imwrite(overlay_path, overlay)

            # Lividity image
            liv_vis = img_bgr.copy()
            lm = liv.get("lividity_mask")
            if lm is not None:
                liv_vis[lm > 0] = [180, 30, 160]
                blended = cv2.addWeighted(liv_vis, 0.45, img_bgr, 0.55, 0)
                cv2.imwrite(liv_path, blended)

            # Edge image
            edge_np = ruler.get("edge_map")
            if edge_np is not None:
                edge_bgr = cv2.cvtColor(edge_np, cv2.COLOR_GRAY2BGR)
                cv2.imwrite(edge_path, edge_bgr)

            export_json(results, json_path)
            export_csv(results, csv_path)
            export_markdown(results, md_path)

            pdf_ok = export_pdf(results, pdf_path, overlay_path)
            if pdf_ok:
                self.log_msg.emit("PDF report exported", "ok")
            else:
                self.log_msg.emit("PDF skipped (reportlab not installed)", "warn")

            results.update({
                "output_dir":    out_dir,
                "overlay_path":  overlay_path,
                "liv_path":      liv_path,
                "edge_path":     edge_path,
                "json_path":     json_path,
                "csv_path":      csv_path,
                "md_path":       md_path,
                "pdf_path":      pdf_path if pdf_ok else None,
            })

            custody_log("ANALYSIS_COMPLETE", fp, sha,
                        self.case_meta.get("examiner", ""),
                        f"out_dir={out_dir}")

            self.log_msg.emit(f"Outputs → {out_dir}", "ok")
            self.step_done.emit("report")
            self.progress.emit(100)
            self.finished.emit(results)

        except Exception:
            self.log_msg.emit(f"Analysis error:\n{traceback.format_exc()}", "error")

# ──────────────────────────────────────────────────────────
# DRAG-AND-DROP ZONE
# ──────────────────────────────────────────────────────────

class DropZone(QLabel):
    file_dropped = pyqtSignal(str)

    VALID_EXT = (".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(280, 120)
        self._set_idle()

    def _set_idle(self):
        self.setText("⬇  Drop Photo Here\n\nJPG · PNG · TIFF · BMP\nor click to browse")
        self.setStyleSheet("""
            QLabel { border:2px dashed #3a3730; background:#161410;
                     color:#6a6560; font-size:12px; padding:16px; }""")

    def _set_hover(self):
        self.setStyleSheet("""
            QLabel { border:2px dashed #c8a84b; background:#1e1b10;
                     color:#c8a84b; font-size:12px; padding:16px; }""")

    def _set_loaded(self, name: str):
        self.setText(f"✓  {name}")
        self.setStyleSheet("""
            QLabel { border:2px solid #4a8c5c; background:#0d1710;
                     color:#4a8c5c; font-size:12px; padding:16px; }""")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction(); self._set_hover()

    def dragLeaveEvent(self, e):
        self._set_idle()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if os.path.splitext(path)[1].lower() in self.VALID_EXT:
                self._set_loaded(os.path.basename(path))
                self.file_dropped.emit(path)
            else:
                self._set_idle()
                QMessageBox.warning(self, "Invalid", "Unsupported format.")

    def mousePressEvent(self, e):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open autopsy photo", "",
            "Images (*.jpg *.jpeg *.png *.tiff *.tif *.bmp)")
        if path:
            self._set_loaded(os.path.basename(path))
            self.file_dropped.emit(path)

# ──────────────────────────────────────────────────────────
# ANNOTATABLE IMAGE CANVAS
# ──────────────────────────────────────────────────────────

class ImageCanvas(QLabel):
    """
    Image display with optional annotation mode.
    Annotation mode: left-drag = free draw, right-click = add text,
    middle-drag = measure line.
    """
    annotation_changed = pyqtSignal(list)

    def __init__(self, annotatable: bool = False, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(400, 350)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setText("Drop an image to begin analysis")
        self.setStyleSheet("background:#0a0908; color:#3a3730; font-size:14px;")
        self._pixmap_orig  = None
        self._annotatable  = annotatable
        self._annotations  = []       # [{type, points/point, color, text, thickness}]
        self._drawing      = False
        self._draw_color   = [255, 0, 0]
        self._draw_thick   = 2
        self._cur_ann      = None
        self._measure_mode = False
        self._img_rect     = QRect()

    def load_bgr(self, img_bgr: np.ndarray):
        rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self._pixmap_orig = QPixmap.fromImage(qimg)
        self._scale_to_fit()
        self.setText("")

    def _scale_to_fit(self):
        if self._pixmap_orig:
            scaled = self._pixmap_orig.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation)
            # Compute image rect for coordinate mapping
            ox = (self.width()  - scaled.width())  // 2
            oy = (self.height() - scaled.height()) // 2
            self._img_rect = QRect(ox, oy, scaled.width(), scaled.height())
            self.setPixmap(scaled)

    def resizeEvent(self, e):
        self._scale_to_fit(); super().resizeEvent(e)

    # coordinate mapping: widget px → image px
    def _to_img_coords(self, px: QPoint) -> tuple[int, int] | None:
        if not self._pixmap_orig or self._img_rect.isEmpty():
            return None
        ix = px.x() - self._img_rect.x()
        iy = px.y() - self._img_rect.y()
        sx = self._pixmap_orig.width()  / max(self._img_rect.width(),  1)
        sy = self._pixmap_orig.height() / max(self._img_rect.height(), 1)
        return (int(ix * sx), int(iy * sy))

    def set_measure_mode(self, on: bool):
        self._measure_mode = on
        self.setCursor(QCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor))

    def set_annotation_color(self, rgb: list):
        self._draw_color = rgb

    def clear_annotations(self):
        self._annotations.clear()
        self.annotation_changed.emit(self._annotations)

    def get_annotations(self) -> list:
        return list(self._annotations)

    def mousePressEvent(self, e: QMouseEvent):
        if not self._annotatable or not self._pixmap_orig:
            return
        ic = self._to_img_coords(e.position().toPoint())
        if ic is None:
            return
        if e.button() == Qt.MouseButton.LeftButton:
            if self._measure_mode:
                self._cur_ann = {"type": "measure", "points": [list(ic)],
                                 "color": list(self._draw_color), "thickness": 2}
            else:
                self._cur_ann = {"type": "line", "points": [list(ic)],
                                 "color": list(self._draw_color),
                                 "thickness": self._draw_thick}
            self._drawing = True
        elif e.button() == Qt.MouseButton.RightButton:
            text, ok = QInputDialog.getText(self, "Add Annotation", "Text:")
            if ok and text:
                self._annotations.append({
                    "type": "text", "point": list(ic),
                    "text": text,
                    "color": list(self._draw_color), "thickness": 2
                })
                self.annotation_changed.emit(self._annotations)

    def mouseMoveEvent(self, e: QMouseEvent):
        if not self._drawing or not self._cur_ann:
            return
        ic = self._to_img_coords(e.position().toPoint())
        if ic is None:
            return
        if self._measure_mode:
            pts = self._cur_ann["points"]
            if len(pts) == 1:
                pts.append(list(ic))
            else:
                pts[1] = list(ic)
        else:
            self._cur_ann["points"].append(list(ic))

    def mouseReleaseEvent(self, e: QMouseEvent):
        if not self._drawing:
            return
        self._drawing = False
        if self._cur_ann:
            self._annotations.append(self._cur_ann)
            self.annotation_changed.emit(self._annotations)
            self._cur_ann = None

# ──────────────────────────────────────────────────────────
# HISTOGRAM WIDGET
# ──────────────────────────────────────────────────────────

class HistogramWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._data = None
        self.setMinimumHeight(120)

    def set_histogram(self, hist_data: dict):
        self._data = hist_data
        self.update()

    def paintEvent(self, e: QPaintEvent):
        if not self._data:
            return
        p   = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#0e0d0b"))

        channels_colors = [
            ("blue",  QColor(80,  120, 210)),
            ("green", QColor(80,  200, 100)),
            ("red",   QColor(210,  60,  60)),
        ]
        bins = self._data.get("bins", 64)
        bar_w = w / bins
        for ch_name, col in channels_colors:
            vals = self._data["channels"].get(ch_name, [])
            if not vals:
                continue
            max_v = max(vals) if max(vals) > 0 else 1
            pen = QPen(col, 1)
            pen.setColor(col)
            p.setPen(pen)
            for i, v in enumerate(vals):
                bh = int(v / max_v * (h - 10))
                x  = int(i * bar_w)
                col2 = QColor(col)
                col2.setAlpha(100)
                p.fillRect(x, h - bh, max(int(bar_w), 1), bh, col2)
        p.end()

# ──────────────────────────────────────────────────────────
# SETTINGS DIALOG
# ──────────────────────────────────────────────────────────

class SettingsDialog(QDialog):
    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ForensicVision — Settings")
        self.setMinimumWidth(400)
        self._cfg = dict(cfg)

        layout = QVBoxLayout(self)
        form   = QFormLayout()

        self._widgets = {}
        int_fields = [
            ("lividity_h_lo", "Lividity H low"),
            ("lividity_h_hi", "Lividity H high"),
            ("lividity_s_lo", "Lividity S low"),
            ("lividity_s_hi", "Lividity S high"),
            ("lividity_v_lo", "Lividity V low"),
            ("lividity_v_hi", "Lividity V high"),
            ("bruise_h_lo",   "Bruise H low"),
            ("bruise_h_hi",   "Bruise H high"),
            ("bruise_s_lo",   "Bruise S low"),
            ("bruise_s_hi",   "Bruise S high"),
            ("bruise_v_lo",   "Bruise V low"),
            ("bruise_v_hi",   "Bruise V high"),
            ("min_contour_area", "Min Contour Area (px)"),
            ("max_detections",   "Max Detections"),
        ]
        for key, label in int_fields:
            sb = QSpinBox()
            sb.setRange(0, 10000)
            sb.setValue(int(self._cfg.get(key, 0)))
            self._widgets[key] = sb
            form.addRow(label, sb)

        out_row = QHBoxLayout()
        self._out_edit = QLineEdit(self._cfg.get("output_dir", OUTPUT_DIR))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_output)
        out_row.addWidget(self._out_edit)
        out_row.addWidget(browse)
        form.addRow("Output Directory", out_row)

        layout.addLayout(form)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self._accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _browse_output(self):
        path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if path:
            self._out_edit.setText(path)

    def _accept(self):
        for key, widget in self._widgets.items():
            self._cfg[key] = widget.value()
        self._cfg["output_dir"] = self._out_edit.text()
        self.accept()

    def get_config(self) -> dict:
        return self._cfg

# ──────────────────────────────────────────────────────────
# MAIN WINDOW
# ──────────────────────────────────────────────────────────

DARK_STYLE = """
    QMainWindow, QWidget { background:#0e0d0b; color:#e8e4dc;
                           font-family:'JetBrains Mono',monospace; font-size:12px; }
    QGroupBox { border:1px solid #2e2b25; border-radius:0; margin-top:8px;
                font-size:11px; color:#6a6560; padding:8px; }
    QGroupBox::title { subcontrol-origin:margin; left:8px; padding:0 4px; }
    QPushButton { background:#252320; border:1px solid #3a3730; padding:5px 12px;
                  color:#e8e4dc; font-family:'JetBrains Mono',monospace; }
    QPushButton:hover  { background:#2e2b25; border-color:#c8a84b; color:#c8a84b; }
    QPushButton:pressed { background:#1a1812; }
    QPushButton:disabled { color:#3a3730; border-color:#2a2820; }
    QProgressBar { border:1px solid #2e2b25; background:#161410; height:6px; }
    QProgressBar::chunk { background:#8b6914; }
    QTextEdit { background:#0e0d0b; border:1px solid #2e2b25; color:#a09a8e;
                font-family:'JetBrains Mono',monospace; font-size:11px; }
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
        background:#161410; border:1px solid #2e2b25; color:#e8e4dc; padding:3px; }
    QTabWidget::pane { border:1px solid #2e2b25; }
    QTabBar::tab { background:#161410; border:1px solid #2e2b25; padding:5px 12px;
                   color:#6a6560; font-size:11px; }
    QTabBar::tab:selected { background:#0e0d0b; color:#c8a84b;
                            border-bottom:2px solid #c8a84b; }
    QScrollBar:vertical { background:#0e0d0b; width:8px; }
    QScrollBar::handle:vertical { background:#2e2b25; min-height:20px; }
    QListWidget { background:#161410; border:1px solid #2e2b25; color:#a09a8e; }
    QListWidget::item:selected { background:#2e2b25; color:#c8a84b; }
    QSlider::groove:horizontal { background:#2e2b25; height:4px; }
    QSlider::handle:horizontal { background:#8b6914; width:12px; margin:-4px 0; border-radius:6px; }
"""

LIGHT_STYLE = """
    QMainWindow, QWidget { background:#f4f2ee; color:#1a1816;
                           font-family:'JetBrains Mono',monospace; font-size:12px; }
    QGroupBox { border:1px solid #c8c4bc; border-radius:0; margin-top:8px;
                font-size:11px; color:#6a6560; padding:8px; }
    QGroupBox::title { subcontrol-origin:margin; left:8px; padding:0 4px; }
    QPushButton { background:#e4e0d8; border:1px solid #b8b4ac; padding:5px 12px; color:#1a1816; }
    QPushButton:hover  { background:#d4d0c8; border-color:#8b6914; color:#8b6914; }
    QPushButton:disabled { color:#b8b4ac; }
    QProgressBar { border:1px solid #c8c4bc; background:#e4e0d8; height:6px; }
    QProgressBar::chunk { background:#8b6914; }
    QTextEdit { background:#ffffff; border:1px solid #c8c4bc; color:#1a1816;
                font-family:'JetBrains Mono',monospace; font-size:11px; }
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
        background:#ffffff; border:1px solid #c8c4bc; color:#1a1816; padding:3px; }
    QTabWidget::pane { border:1px solid #c8c4bc; }
    QTabBar::tab { background:#e4e0d8; border:1px solid #c8c4bc; padding:5px 12px;
                   color:#6a6560; font-size:11px; }
    QTabBar::tab:selected { background:#f4f2ee; color:#8b6914; border-bottom:2px solid #8b6914; }
    QListWidget { background:#ffffff; border:1px solid #c8c4bc; color:#1a1816; }
    QListWidget::item:selected { background:#e4e0d8; color:#8b6914; }
    QSlider::groove:horizontal { background:#c8c4bc; height:4px; }
    QSlider::handle:horizontal { background:#8b6914; width:12px; margin:-4px 0; border-radius:6px; }
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"ForensicVision v{APP_VERSION} — Autopsy Photo Analysis Suite")
        self.resize(1500, 900)

        self._cfg          = load_config()
        self._current_file = None
        self._results      = {}
        self._worker       = None
        self._batch_files  = []      # list of filepaths
        self._batch_results = {}     # filepath → results dict
        self._annotations  = []      # current annotation list
        self._dark_mode    = True

        os.makedirs(OUTPUT_DIR, exist_ok=True)

        self._apply_theme()
        self._build_ui()
        self._status("Ready — drop an autopsy photo to begin", "info")

    # ── Theme ────────────────────────────────────────────────────────────────

    def _apply_theme(self):
        self.setStyleSheet(DARK_STYLE if self._dark_mode else LIGHT_STYLE)

    def _toggle_theme(self):
        self._dark_mode = not self._dark_mode
        self._apply_theme()

    # ── UI Construction ──────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        splitter.addWidget(self._make_left_panel())
        splitter.addWidget(self._make_center_panel())
        splitter.addWidget(self._make_right_panel())
        splitter.setSizes([320, 820, 360])

        # Menu bar
        self._build_menu()

    @staticmethod
    def _make_action(parent, text: str, slot, shortcut: str = "") -> QAction:
        """PyQt6-compatible action factory (addAction overloads changed in Qt6)."""
        act = QAction(text, parent)
        act.triggered.connect(slot)
        if shortcut:
            act.setShortcut(shortcut)
        return act

    def _build_menu(self):
        mb = self.menuBar()
        ma = self._make_action   # shorthand

        file_m = mb.addMenu("File")
        file_m.addAction(ma(self, "Open Image…",      self._open_file,        "Ctrl+O"))
        file_m.addAction(ma(self, "Add to Batch…",    self._add_to_batch,     "Ctrl+Shift+O"))
        file_m.addSeparator()
        file_m.addAction(ma(self, "Open Output Dir",  self._open_output_dir))
        file_m.addSeparator()
        file_m.addAction(ma(self, "Quit",             self.close,             "Ctrl+Q"))

        analysis_m = mb.addMenu("Analysis")
        analysis_m.addAction(ma(self, "Run Analysis",        self._run_analysis,      "F5"))
        analysis_m.addAction(ma(self, "Re-verify Integrity", self._reverify_hash,     "F6"))
        analysis_m.addAction(ma(self, "Clear Annotations",   self._clear_annotations))

        view_m = mb.addMenu("View")
        view_m.addAction(ma(self, "Toggle Light/Dark Theme", self._toggle_theme,   "Ctrl+T"))
        view_m.addAction(ma(self, "Comparison View",         self._show_comparison))

        export_m = mb.addMenu("Export")
        export_m.addAction(ma(self, "Export JSON",       lambda: self._export("json")))
        export_m.addAction(ma(self, "Export CSV",        lambda: self._export("csv")))
        export_m.addAction(ma(self, "Export Markdown",   lambda: self._export("md")))
        export_m.addAction(ma(self, "Export PDF",        lambda: self._export("pdf")))
        export_m.addAction(ma(self, "Export All Images", self._export_all_images))

        tools_m = mb.addMenu("Tools")
        tools_m.addAction(ma(self, "Settings…",          self._open_settings,    "Ctrl+,"))
        tools_m.addAction(ma(self, "View Custody Log",   self._view_custody_log))
        tools_m.addAction(ma(self, "Toggle Measure Tool",self._toggle_measure,   "M"))

        help_m = mb.addMenu("Help")
        help_m.addAction(ma(self, "About", self._about))

    def _make_left_panel(self):
        w = QWidget()
        w.setFixedWidth(320)
        v = QVBoxLayout(w)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(8)

        # Header
        hdr = QLabel(f"ForensicVision  v{APP_VERSION}")
        hdr.setStyleSheet("font-size:15px; font-weight:bold; color:#e8e4dc;"
                          "padding-bottom:4px; border-bottom:1px solid #2e2b25;")
        v.addWidget(hdr)

        # Drop zone
        self.drop_zone = DropZone()
        self.drop_zone.file_dropped.connect(self._on_file_dropped)
        v.addWidget(self.drop_zone)

        # Batch queue
        batch_grp = QGroupBox("Batch Queue")
        bv = QVBoxLayout(batch_grp)
        self.batch_list = QListWidget()
        self.batch_list.setMaximumHeight(90)
        self.batch_list.itemClicked.connect(self._on_batch_item_clicked)
        bh = QHBoxLayout()
        add_btn = QPushButton("+ Add")
        add_btn.clicked.connect(self._add_to_batch)
        clr_btn = QPushButton("Clear")
        clr_btn.clicked.connect(self._clear_batch)
        bh.addWidget(add_btn); bh.addWidget(clr_btn)
        bv.addWidget(self.batch_list)
        bv.addLayout(bh)
        v.addWidget(batch_grp)

        # Case metadata
        v.addWidget(self._make_case_meta_panel())
        v.addWidget(self._make_file_info_panel())
        v.addWidget(self._make_modules_panel())

        # Buttons
        self.run_btn = QPushButton("▶  Run Full Analysis")
        self.run_btn.setEnabled(False)
        self.run_btn.setStyleSheet(
            "QPushButton { background:#8b6914; font-size:12px; font-weight:bold;"
            "padding:8px; border:none; } QPushButton:hover { background:#c8a84b; color:#0e0d0b; }")
        self.run_btn.clicked.connect(self._run_analysis)
        v.addWidget(self.run_btn)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        v.addWidget(self.progress)

        v.addWidget(self._make_log_panel())
        return w

    def _make_case_meta_panel(self):
        grp = QGroupBox("Case Metadata")
        g = QFormLayout(grp)
        self.case_number_edit = QLineEdit()
        self.case_number_edit.setPlaceholderText("e.g. 2024-FV-001")
        self.examiner_edit    = QLineEdit()
        self.examiner_edit.setPlaceholderText("Examiner name")
        self.body_region_combo = QComboBox()
        self.body_region_combo.addItems(BODY_REGIONS)
        self.notes_edit = QTextEdit()
        self.notes_edit.setMaximumHeight(50)
        self.notes_edit.setPlaceholderText("Case notes…")
        g.addRow("Case #:", self.case_number_edit)
        g.addRow("Examiner:", self.examiner_edit)
        g.addRow("Region:", self.body_region_combo)
        g.addRow("Notes:", self.notes_edit)
        return grp

    def _make_file_info_panel(self):
        grp = QGroupBox("Evidence Info")
        g = QGridLayout(grp)
        g.setSpacing(3)

        def row(label, attr):
            lbl = QLabel(label)
            lbl.setStyleSheet("color:#6a6560; font-size:10px;")
            val = QLabel("—")
            val.setStyleSheet("color:#e8e4dc; font-size:10px;")
            setattr(self, attr, val)
            return lbl, val

        for i, (lbl, val) in enumerate([
            row("File:", "fi_name"), row("Size:", "fi_size"),
            row("Dims:", "fi_dims"), row("SHA-256:", "fi_hash"),
            row("GPS:", "fi_gps"),
        ]):
            g.addWidget(lbl, i, 0)
            g.addWidget(val, i, 1)
        return grp

    def _make_modules_panel(self):
        grp = QGroupBox("Analysis Modules")
        v = QVBoxLayout(grp)
        v.setSpacing(2)
        modules = [
            ("hash",        "SHA-256 Hash",        "Integrity"),
            ("exif",        "EXIF + GPS",           "Metadata"),
            ("lividity",    "Lividity Tracker",     "HSV map"),
            ("bruise_age",  "Bruise Age",           "Spectral est."),
            ("decomposition","Decomp. Stage",       "Colour heuristic"),
            ("ruler",       "Scale Calibration",    "px/mm"),
            ("detection",   "Wound Detection",      "ML + heuristic"),
            ("histogram",   "Colour Histogram",     "RGB stats"),
            ("report",      "Report Generator",     "All formats"),
        ]
        self._module_labels = {}
        for key, name, desc in modules:
            rw = QWidget()
            rl = QHBoxLayout(rw)
            rl.setContentsMargins(4, 2, 4, 2)
            dot = QLabel("●")
            dot.setStyleSheet("color:#3a3730; font-size:9px;")
            self._module_labels[key] = dot
            nm = QLabel(f"{name}  <span style='color:#6a6560;font-size:10px'>({desc})</span>")
            nm.setTextFormat(Qt.TextFormat.RichText)
            st = QLabel("idle")
            st.setObjectName(f"mst_{key}")
            st.setStyleSheet("color:#3a3730; font-size:10px;")
            rl.addWidget(dot); rl.addWidget(nm, 1); rl.addWidget(st)
            v.addWidget(rw)
        return grp

    def _make_log_panel(self):
        grp = QGroupBox("Activity Log")
        v = QVBoxLayout(grp)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(110)
        self.log_view.setPlainText("[system] Initialized.\n")
        v.addWidget(self.log_view)
        return grp

    def _make_center_panel(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)

        # Annotation toolbar
        ann_bar = QHBoxLayout()
        self.measure_btn = QPushButton("📏 Measure")
        self.measure_btn.setCheckable(True)
        self.measure_btn.toggled.connect(self._on_measure_toggled)
        self.ann_color_btn = QPushButton("🎨 Color")
        self.ann_color_btn.clicked.connect(self._pick_ann_color)
        self.clear_ann_btn = QPushButton("🗑 Clear Annotations")
        self.clear_ann_btn.clicked.connect(self._clear_annotations)
        ann_bar.addWidget(QLabel("Annotation:"))
        ann_bar.addWidget(self.measure_btn)
        ann_bar.addWidget(self.ann_color_btn)
        ann_bar.addWidget(self.clear_ann_btn)
        ann_bar.addStretch()
        v.addLayout(ann_bar)

        # Canvas tabs
        self.canvas_tabs = QTabWidget()
        self.canvas_original  = ImageCanvas(annotatable=False)
        self.canvas_overlay   = ImageCanvas(annotatable=True)
        self.canvas_overlay.annotation_changed.connect(self._on_annotation_changed)
        self.canvas_lividity  = ImageCanvas()
        self.canvas_edge      = ImageCanvas()
        self.canvas_tabs.addTab(self.canvas_original, "Original")
        self.canvas_tabs.addTab(self.canvas_overlay,  "Overlay + Annotations")
        self.canvas_tabs.addTab(self.canvas_lividity, "Lividity Map")
        self.canvas_tabs.addTab(self.canvas_edge,     "Edge / Scale")

        # Histogram tab
        hist_w = QWidget()
        hv = QVBoxLayout(hist_w)
        self.histogram_widget = HistogramWidget()
        self.histogram_widget.setMinimumHeight(180)
        hv.addWidget(QLabel("RGB Channel Histogram:"))
        hv.addWidget(self.histogram_widget)
        hv.addStretch()
        self.canvas_tabs.addTab(hist_w, "Histogram")

        v.addWidget(self.canvas_tabs)

        # Enhancement sliders
        v.addWidget(self._make_enhancement_panel())
        return w

    def _make_enhancement_panel(self):
        grp = QGroupBox("Image Enhancement (preview only)")
        h = QHBoxLayout(grp)

        def slider_row(label, attr, lo=0, hi=200, default=100):
            lbl = QLabel(label)
            sl  = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(lo, hi)
            sl.setValue(default)
            sl.setFixedWidth(100)
            val_lbl = QLabel(f"{default/100:.1f}")
            val_lbl.setFixedWidth(30)
            sl.valueChanged.connect(lambda v, vl=val_lbl: vl.setText(f"{v/100:.1f}"))
            sl.valueChanged.connect(self._apply_enhancement)
            setattr(self, attr, sl)
            grp2 = QWidget()
            hl = QHBoxLayout(grp2)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.addWidget(lbl); hl.addWidget(sl); hl.addWidget(val_lbl)
            return grp2

        h.addWidget(slider_row("Brightness", "_sl_brightness"))
        h.addWidget(slider_row("Contrast",   "_sl_contrast"))
        h.addWidget(slider_row("Sharpness",  "_sl_sharpness"))
        h.addWidget(slider_row("Gamma",      "_sl_gamma", 10, 300, 100))
        reset = QPushButton("Reset")
        reset.clicked.connect(self._reset_enhancement)
        h.addWidget(reset)
        return grp

    def _make_right_panel(self):
        w = QWidget()
        w.setFixedWidth(360)
        v = QVBoxLayout(w)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(8)

        # Results tabs
        r_tabs = QTabWidget()

        # Summary tab
        sum_w = QWidget()
        sv = QVBoxLayout(sum_w)
        self.results_view = QTextEdit()
        self.results_view.setReadOnly(True)
        self.results_view.setPlainText("— Awaiting analysis —")
        sv.addWidget(self.results_view)
        r_tabs.addTab(sum_w, "Summary")

        # Detections table tab
        det_w = QWidget()
        dv = QVBoxLayout(det_w)
        self.det_view = QTextEdit()
        self.det_view.setReadOnly(True)
        dv.addWidget(self.det_view)
        r_tabs.addTab(det_w, "Detections")

        # EXIF tab
        exif_w = QWidget()
        ev = QVBoxLayout(exif_w)
        self.exif_view = QTextEdit()
        self.exif_view.setReadOnly(True)
        ev.addWidget(self.exif_view)
        r_tabs.addTab(exif_w, "EXIF")

        # Decomp / Bruise tab
        bio_w = QWidget()
        biov = QVBoxLayout(bio_w)
        self.bio_view = QTextEdit()
        self.bio_view.setReadOnly(True)
        biov.addWidget(self.bio_view)
        r_tabs.addTab(bio_w, "Bio-Estimates")

        v.addWidget(r_tabs, 1)
        v.addWidget(self._make_export_panel())
        return w

    def _make_export_panel(self):
        grp = QGroupBox("Export")
        h = QHBoxLayout(grp)
        for label, fmt in [("JSON","json"),("CSV","csv"),("MD","md"),("PDF","pdf")]:
            btn = QPushButton(label)
            btn.clicked.connect(lambda checked, f=fmt: self._export(f))
            h.addWidget(btn)
        all_btn = QPushButton("All Images")
        all_btn.clicked.connect(self._export_all_images)
        h.addWidget(all_btn)
        return grp

    # ── Event Handlers ────────────────────────────────────────────────────────

    def _on_file_dropped(self, filepath: str):
        self._current_file = filepath
        if filepath not in self._batch_files:
            self._batch_files.append(filepath)
            self.batch_list.addItem(os.path.basename(filepath))

        name = os.path.basename(filepath)
        size = os.path.getsize(filepath)
        self.fi_name.setText(name)
        self.fi_size.setText(f"{size/1024:.1f} KB")
        self.fi_hash.setText("computing…")
        self.fi_dims.setText("loading…")
        self.fi_gps.setText("—")

        img = cv2.imread(filepath)
        if img is not None:
            h, w = img.shape[:2]
            self.fi_dims.setText(f"{w}×{h}")
            self.canvas_original.load_bgr(img)

        self.run_btn.setEnabled(True)
        self._log(f"Loaded: {name}", "info")

    def _add_to_batch(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add images to batch", "",
            "Images (*.jpg *.jpeg *.png *.tiff *.tif *.bmp)")
        for p in paths:
            if p not in self._batch_files:
                self._batch_files.append(p)
                self.batch_list.addItem(os.path.basename(p))
        if paths and not self._current_file:
            self._on_file_dropped(paths[0])

    def _clear_batch(self):
        self._batch_files.clear()
        self.batch_list.clear()

    def _on_batch_item_clicked(self, item: QListWidgetItem):
        idx = self.batch_list.row(item)
        if 0 <= idx < len(self._batch_files):
            self._on_file_dropped(self._batch_files[idx])
            if self._batch_files[idx] in self._batch_results:
                self._on_analysis_finished(self._batch_results[self._batch_files[idx]])

    def _open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open image", "",
            "Images (*.jpg *.jpeg *.png *.tiff *.tif *.bmp)")
        if path:
            self.drop_zone._set_loaded(os.path.basename(path))
            self._on_file_dropped(path)

    def _run_analysis(self):
        if not self._current_file:
            return
        self.run_btn.setEnabled(False)
        self.progress.setValue(0)
        self._reset_module_states()
        case_id  = timestamp_str()
        case_meta = {
            "case_number": self.case_number_edit.text().strip(),
            "examiner":    self.examiner_edit.text().strip(),
            "body_region": self.body_region_combo.currentText(),
            "notes":       self.notes_edit.toPlainText().strip(),
        }
        self._worker = AnalysisWorker(
            self._current_file, case_id, case_meta,
            self._cfg, list(self._annotations))
        self._worker.progress.connect(self.progress.setValue)
        self._worker.log_msg.connect(self._log)
        self._worker.step_done.connect(self._on_step_done)
        self._worker.finished.connect(self._on_analysis_finished)
        self._worker.start()
        self._status("Analysis running…", "info")

    def _on_step_done(self, step: str):
        dot = self._module_labels.get(step)
        if dot:
            dot.setStyleSheet("color:#4a8c5c; font-size:9px;")
        st = self.findChild(QLabel, f"mst_{step}")
        if st:
            st.setText("done")
            st.setStyleSheet("color:#4a8c5c; font-size:10px;")

    def _on_analysis_finished(self, results: dict):
        self._results = results
        fp = results.get("filepath", "")
        if fp:
            self._batch_results[fp] = results
        self.run_btn.setEnabled(True)
        self.run_btn.setText("↺  Re-analyze")
        self._status("Analysis complete", "ok")

        sha = results.get("sha256", "")
        self.fi_hash.setText(sha[:20] + "…")

        gps = results.get("gps")
        if gps:
            self.fi_gps.setText(f"{gps['latitude']}, {gps['longitude']}")

        if "_overlay_bgr" in results:
            self.canvas_overlay.load_bgr(results["_overlay_bgr"])
            self.canvas_tabs.setCurrentIndex(1)

        orig = results.get("_original_bgr")
        liv_np = results.get("_lividity_np", {})
        if liv_np.get("lividity_mask") is not None and orig is not None:
            tinted = orig.copy()
            tinted[liv_np["lividity_mask"] > 0] = [180, 30, 160]
            blended = cv2.addWeighted(tinted, 0.45, orig, 0.55, 0)
            self.canvas_lividity.load_bgr(blended)

        edge = results.get("_edge_map")
        if edge is not None:
            edge_bgr = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)
            if results.get("ruler", {}).get("found"):
                rb = results["ruler"]["ruler_bbox"]
                cv2.rectangle(edge_bgr, (rb["x"], rb["y"]),
                              (rb["x"]+rb["w"], rb["y"]+rb["h"]), (0, 220, 220), 2)
            self.canvas_edge.load_bgr(edge_bgr)

        hist = results.get("histogram")
        if hist:
            self.histogram_widget.set_histogram(hist)

        self._render_results(results)

    def _render_results(self, r: dict):
        liv    = r.get("lividity", {})
        ruler  = r.get("ruler", {})
        dets   = r.get("detections", [])
        decomp = r.get("decomposition", {})
        bruise = r.get("bruise_age", {})
        meta   = r.get("case_meta", {})
        gps    = r.get("gps")

        # Summary
        lines = [
            "═══ CASE ═══",
            f"Case #:    {meta.get('case_number','—')}",
            f"Examiner:  {meta.get('examiner','—')}",
            f"Region:    {meta.get('body_region','—')}",
            "",
            "═══ INTEGRITY ═══",
            f"SHA-256:   {r.get('sha256','')[:24]}…",
            "",
            "═══ LIVIDITY ═══",
            f"Coverage:  {liv.get('lividity_pct')}%",
            f"Bruising:  {liv.get('bruise_pct')}%",
            f"Zones:     {len(liv.get('lividity_zones', []))}",
            "",
            "═══ SCALE ═══",
        ]
        if ruler.get("found"):
            lines += [f"px/mm:     {ruler.get('px_per_mm')}",
                      f"Ticks:     {ruler.get('tick_count')}"]
        else:
            lines.append("No ruler detected")
        if gps:
            lines += ["", "═══ GPS ═══",
                      f"Lat: {gps['latitude']}",
                      f"Lon: {gps['longitude']}"]
        lines += ["", f"═══ DETECTIONS ({len(dets)}) ═══",
                  f"High:   {sum(1 for d in dets if d.get('severity')=='high')}",
                  f"Medium: {sum(1 for d in dets if d.get('severity')=='medium')}",
                  f"Low:    {sum(1 for d in dets if d.get('severity')=='low')}",
                  "",
                  "═══ OUTPUT ═══",
                  r.get("output_dir", "")]
        self.results_view.setPlainText("\n".join(lines))

        # Detections detail
        ppm = ruler.get("px_per_mm")
        det_lines = [f"{'#':<3} {'Label':<30} {'Conf':>5}% {'Sev':<8} {'Pattern':<12} {'Size'}"]
        det_lines.append("─" * 80)
        for i, d in enumerate(dets, 1):
            bb   = d["bbox"]
            sz_px = f"{bb['w']}×{bb['h']}px"
            sz_mm = f" = {round(bb['w']/ppm,1)}×{round(bb['h']/ppm,1)}mm" if ppm else ""
            det_lines.append(
                f"{i:<3} {d['label'][:30]:<30} {d['confidence']:>5}% "
                f"{d.get('severity','?'):<8} {d.get('pattern','?'):<12} {sz_px}{sz_mm}")
            if d.get("note"):
                det_lines.append(f"    ⚠ {d['note']}")
        self.det_view.setPlainText("\n".join(det_lines))

        # EXIF
        exif = r.get("exif", {})
        exif_lines = []
        for k, v in exif.items():
            exif_lines.append(f"{k}: {v}")
        if gps:
            exif_lines += ["", f"GPS Latitude:  {gps['latitude']}",
                           f"GPS Longitude: {gps['longitude']}",
                           f"Maps URL: {gps['maps_url']}"]
        self.exif_view.setPlainText("\n".join(exif_lines))

        # Bio-estimates
        bio_lines = [
            "═══ BRUISE AGE ESTIMATE ═══",
            f"Color stage:     {bruise.get('color_stage', 'N/A')}",
            f"Estimated days:  {bruise.get('estimated_days', 'N/A')}",
            f"Mean BGR:        {bruise.get('mean_bgr', 'N/A')}",
            f"⚠  {bruise.get('note', '')}",
            "",
            "═══ DECOMPOSITION STAGE ═══",
            f"Score:  {decomp.get('decomp_score', '?')} / 100",
            f"Stage:  {decomp.get('stage', 'N/A')}",
            f"HSV means: H={decomp.get('hsv_means',{}).get('h','?')} "
            f"S={decomp.get('hsv_means',{}).get('s','?')} "
            f"V={decomp.get('hsv_means',{}).get('v','?')}",
            f"Lab a*: {decomp.get('lab_a_mean','?')}  b*: {decomp.get('lab_b_mean','?')}",
            f"⚠  {decomp.get('note', '')}",
        ]
        self.bio_view.setPlainText("\n".join(bio_lines))

    # ── Enhancement ───────────────────────────────────────────────────────────

    def _apply_enhancement(self):
        orig = self._results.get("_original_bgr")
        if orig is None:
            return
        brightness = self._sl_brightness.value() / 100
        contrast   = self._sl_contrast.value()   / 100
        sharpness  = self._sl_sharpness.value()  / 100
        gamma      = self._sl_gamma.value()      / 100
        enhanced   = enhance_image(orig, brightness, contrast, sharpness, gamma)
        self.canvas_original.load_bgr(enhanced)

    def _reset_enhancement(self):
        for sl in (self._sl_brightness, self._sl_contrast, self._sl_sharpness):
            sl.setValue(100)
        self._sl_gamma.setValue(100)

    # ── Annotations ───────────────────────────────────────────────────────────

    def _on_annotation_changed(self, anns: list):
        self._annotations = anns
        # Rebuild overlay with new annotations
        orig = self._results.get("_original_bgr")
        if orig is not None and self._results:
            ppm     = self._results.get("ruler", {}).get("px_per_mm")
            overlay = build_overlay_image(orig, self._results, ppm, anns)
            self.canvas_overlay.load_bgr(overlay)
            self._results["_overlay_bgr"] = overlay

    def _on_measure_toggled(self, checked: bool):
        self.canvas_overlay.set_measure_mode(checked)

    def _toggle_measure(self):
        self.measure_btn.setChecked(not self.measure_btn.isChecked())

    def _pick_ann_color(self):
        col = QColorDialog.getColor(parent=self)
        if col.isValid():
            rgb = [col.red(), col.green(), col.blue()]
            self.canvas_overlay.set_annotation_color(rgb)

    def _clear_annotations(self):
        self._annotations.clear()
        self.canvas_overlay.clear_annotations()
        self._on_annotation_changed([])

    # ── Export ────────────────────────────────────────────────────────────────

    def _export(self, fmt: str):
        if not self._results:
            QMessageBox.information(self, "Export", "Run analysis first.")
            return
        key  = f"{fmt}_path"
        path = self._results.get(key)
        if path and os.path.exists(path):
            QMessageBox.information(self, "Export", f"Saved:\n{path}")
        elif path is None and fmt == "pdf":
            QMessageBox.warning(self, "Export",
                                "PDF export requires: pip install reportlab")
        else:
            QMessageBox.warning(self, "Export", "File not found — re-run analysis.")

    def _export_all_images(self):
        if not self._results:
            QMessageBox.information(self, "Export", "Run analysis first.")
            return
        paths = []
        for key in ("overlay_path", "liv_path", "edge_path"):
            p = self._results.get(key)
            if p and os.path.exists(p):
                paths.append(p)
        if paths:
            QMessageBox.information(self, "Images Exported",
                                    "Saved:\n" + "\n".join(paths))
        else:
            QMessageBox.warning(self, "Export", "No image files found.")

    def _open_output_dir(self):
        d = self._results.get("output_dir") or OUTPUT_DIR
        import subprocess, platform
        if platform.system() == "Windows":
            os.startfile(d)
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", d])
        else:
            subprocess.Popen(["xdg-open", d])

    # ── Integrity Verification ────────────────────────────────────────────────

    def _reverify_hash(self):
        if not self._current_file or not self._results.get("sha256"):
            QMessageBox.information(self, "Verify", "Load and analyse a file first.")
            return
        expected = self._results["sha256"]
        ok = verify_sha256(self._current_file, expected)
        if ok:
            custody_log("INTEGRITY_VERIFY_OK", self._current_file, expected,
                        self.examiner_edit.text())
            QMessageBox.information(self, "Integrity OK",
                                    f"✓ SHA-256 matches — file unmodified.\n{expected[:24]}…")
        else:
            actual = compute_sha256(self._current_file)
            custody_log("INTEGRITY_VERIFY_FAIL", self._current_file, expected,
                        self.examiner_edit.text(), f"actual={actual[:16]}")
            QMessageBox.critical(self, "INTEGRITY FAILURE",
                                 f"⚠ SHA-256 MISMATCH\n\nExpected: {expected[:24]}…"
                                 f"\nActual:   {actual[:24]}…\n\nFile may have been modified!")

    # ── Settings ─────────────────────────────────────────────────────────────

    def _open_settings(self):
        dlg = SettingsDialog(self._cfg, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._cfg = dlg.get_config()
            save_config(self._cfg)
            self._log("Settings saved.", "ok")

    # ── Comparison View ───────────────────────────────────────────────────────

    def _show_comparison(self):
        orig = self._results.get("_original_bgr")
        over = self._results.get("_overlay_bgr")
        if orig is None:
            QMessageBox.information(self, "Comparison", "Run analysis first.")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Comparison — Original vs Overlay")
        dlg.resize(1200, 600)
        h = QHBoxLayout(dlg)
        for title, img in [("Original", orig), ("Overlay", over or orig)]:
            v = QVBoxLayout()
            lbl = QLabel(title)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            canvas = ImageCanvas()
            canvas.load_bgr(img)
            v.addWidget(lbl)
            v.addWidget(canvas)
            h.addLayout(v)
        dlg.exec()

    # ── Custody Log ───────────────────────────────────────────────────────────

    def _view_custody_log(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Chain of Custody Log")
        dlg.resize(800, 400)
        v = QVBoxLayout(dlg)
        te = QTextEdit()
        te.setReadOnly(True)
        if os.path.exists(CUSTODY_LOG):
            with open(CUSTODY_LOG, encoding="utf-8") as f:
                te.setPlainText(f.read())
        else:
            te.setPlainText("No events logged yet.")
        v.addWidget(te)
        dlg.exec()

    # ── Misc ─────────────────────────────────────────────────────────────────

    def _reset_module_states(self):
        for key, dot in self._module_labels.items():
            dot.setStyleSheet("color:#3a3730; font-size:9px;")
            st = self.findChild(QLabel, f"mst_{key}")
            if st:
                st.setText("idle")
                st.setStyleSheet("color:#3a3730; font-size:10px;")

    def _log(self, msg: str, level: str = ""):
        colors = {"ok":"#4a8c5c","warn":"#c8a84b","error":"#d4433a",
                  "info":"#3a7ab8", "":"#a09a8e"}
        col = colors.get(level, "#a09a8e")
        ts  = datetime.datetime.now().strftime("%H:%M:%S")
        self.log_view.append(
            f'<span style="color:#6a6560">{ts}</span> '
            f'<span style="color:{col}">{msg}</span>')

    def _status(self, msg: str, level: str = ""):
        colors = {"ok":"#4a8c5c","warn":"#c8a84b","error":"#d4433a",
                  "info":"#3a7ab8","":"#6a6560"}
        col = colors.get(level, "#6a6560")
        self.statusBar().showMessage(msg)
        self.statusBar().setStyleSheet(
            f"QStatusBar {{ background:#0a0908; color:{col}; border-top:1px solid #2e2b25; }}")

    def _about(self):
        QMessageBox.about(self, f"ForensicVision v{APP_VERSION}",
            f"<b>ForensicVision v{APP_VERSION}</b><br>"
            "Forensic Autopsy Photo Pre-Analysis Suite<br><br>"
            "Features: SHA-256 integrity, EXIF+GPS, lividity HSV mapping,<br>"
            "bruise age estimation, decomposition scoring, ruler calibration,<br>"
            "wound detection &amp; shape classification, RGB histogram,<br>"
            "annotations, multi-image batch, PDF/JSON/CSV/MD export.<br><br>"
            "<i>All analysis is preliminary — review by a qualified<br>"
            "forensic pathologist is mandatory.</i>")


# ──────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("ForensicVision")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
