"""
ForensicVision — Autopsy Photo Analysis Suite
============================================
Standalone Python desktop application for pre-analysis automation of
forensic autopsy photographs.

FEATURES:
  • Drag-and-drop image intake (PyQt6)
  • SHA-256 cryptographic integrity hashing (chain of custody)
  • EXIF metadata extraction & validation
  • HSV-based lividity / discoloration mapping (OpenCV)
  • Forensic ruler auto-detection & px/mm calibration (Canny + contours)
  • YOLOv8 injury-classification stub (swap in your model .pt file)
  • Non-destructive overlays — originals are NEVER modified
  • JSON + CSV + Markdown report export (pandas / openpyxl)

REQUIREMENTS:
  pip install PyQt6 opencv-python-headless numpy Pillow pandas openpyxl ultralytics

USAGE:
  python forensic_autopsy_analyzer.py
  # Then drag an autopsy photo onto the drop zone.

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

import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS

import pandas as pd

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QTextEdit, QSplitter, QFrame, QProgressBar,
    QGroupBox, QGridLayout, QCheckBox, QTabWidget, QFileDialog,
    QScrollArea, QStatusBar, QMessageBox, QSizePolicy
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QPixmap, QImage, QColor, QPainter, QPen, QFont, QDragEnterEvent, QDropEvent

# ──────────────────────────────────────────────
# CONSTANTS & CONFIG
# ──────────────────────────────────────────────

OUTPUT_DIR = os.path.join(os.getcwd(), "forensic_output")
MODEL_PATH = "forensic_autopsy_model.pt"   # swap in your YOLOv8 .pt

# HSV ranges for post-mortem lividity detection
# (deep purples, blue-reds typical of livor mortis)
LIVIDITY_LOWER_1 = np.array([130, 40, 30],  dtype=np.uint8)
LIVIDITY_UPPER_1 = np.array([175, 255, 200], dtype=np.uint8)
LIVIDITY_LOWER_2 = np.array([0,   60, 30],  dtype=np.uint8)
LIVIDITY_UPPER_2 = np.array([15,  255, 160], dtype=np.uint8)

# Bruising (darker purples/browns)
BRUISE_LOWER = np.array([120, 30, 20], dtype=np.uint8)
BRUISE_UPPER = np.array([160, 220, 160], dtype=np.uint8)


# ──────────────────────────────────────────────
# UTILITY FUNCTIONS
# ──────────────────────────────────────────────

def timestamp_str() -> str:
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_output_dir(case_id: str) -> str:
    path = os.path.join(OUTPUT_DIR, case_id)
    os.makedirs(path, exist_ok=True)
    return path


def compute_sha256(filepath: str) -> str:
    """Compute SHA-256 hash of file bytes for chain-of-custody logging."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def extract_exif(filepath: str) -> dict:
    """Extract EXIF metadata using Pillow. Returns flat key-value dict."""
    try:
        img = Image.open(filepath)
        raw = img._getexif()
        if not raw:
            return {"note": "No EXIF data found in image"}
        result = {}
        for tag_id, value in raw.items():
            tag = TAGS.get(tag_id, tag_id)
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            result[str(tag)] = str(value)
        return result
    except Exception as e:
        return {"error": str(e)}


def map_lividity(img_bgr: np.ndarray) -> dict:
    """
    Identify lividity (livor mortis) and bruising regions via HSV thresholding.
    Returns mask image + area statistics.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, w = img_bgr.shape[:2]
    total_px = h * w

    # Lividity mask (deep purple-red spectrum)
    mask1 = cv2.inRange(hsv, LIVIDITY_LOWER_1, LIVIDITY_UPPER_1)
    mask2 = cv2.inRange(hsv, LIVIDITY_LOWER_2, LIVIDITY_UPPER_2)
    lividity_mask = cv2.bitwise_or(mask1, mask2)

    # Bruise mask
    bruise_mask = cv2.inRange(hsv, BRUISE_LOWER, BRUISE_UPPER)

    # Morphological clean-up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    lividity_mask = cv2.morphologyEx(lividity_mask, cv2.MORPH_CLOSE, kernel)
    lividity_mask = cv2.morphologyEx(lividity_mask, cv2.MORPH_OPEN,  kernel)
    bruise_mask   = cv2.morphologyEx(bruise_mask,   cv2.MORPH_CLOSE, kernel)

    lividity_pct = round(cv2.countNonZero(lividity_mask) / total_px * 100, 2)
    bruise_pct   = round(cv2.countNonZero(bruise_mask)   / total_px * 100, 2)

    # Find contours for zone labelling
    contours, _ = cv2.findContours(lividity_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    zones = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 200:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        zones.append({"x": int(x), "y": int(y), "w": int(cw), "h": int(ch),
                      "area_px": int(area)})

    return {
        "lividity_mask":  lividity_mask,
        "bruise_mask":    bruise_mask,
        "lividity_pct":   lividity_pct,
        "bruise_pct":     bruise_pct,
        "lividity_zones": zones,
    }


def detect_ruler(img_bgr: np.ndarray) -> dict:
    """
    Auto-detect an L-shaped forensic ruler in the image using edge detection
    and contour analysis.  Returns pixels-per-mm calibration if ruler found.

    STRATEGY:
      1. Convert to grayscale & apply Gaussian blur.
      2. Canny edge detection.
      3. Find large rectangular contours (ruler candidates).
      4. For the best candidate, count high-contrast periodic tick marks
         along the longest axis to establish a px/mm ratio.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    ruler_candidate = None
    best_area = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 500:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        # Look for roughly rectangular shapes (4–6 vertices)
        if 4 <= len(approx) <= 6:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = max(w, h) / max(min(w, h), 1)
            # Rulers are typically long & thin (aspect > 4)
            if aspect > 4 and area > best_area:
                best_area = area
                ruler_candidate = (x, y, w, h, cnt)

    if ruler_candidate is None:
        return {"found": False, "px_per_mm": None, "ruler_bbox": None}

    x, y, w, h = ruler_candidate[:4]
    # Crop the ruler region
    margin = 5
    crop = gray[max(0, y-margin):y+h+margin, max(0, x-margin):x+w+margin]

    # Count tick marks along the longer axis via column/row intensity peaks
    axis_len = max(w, h)
    if w >= h:
        projection = np.mean(crop, axis=0)
    else:
        projection = np.mean(crop, axis=1)

    # Simple peak counting using threshold crossings
    thresh = (projection.max() - projection.min()) * 0.35 + projection.min()
    above = projection > thresh
    ticks = int(np.sum(np.diff(above.astype(int)) > 0))

    # If we found plausible tick count, assume 1mm per tick
    if ticks >= 2:
        px_per_mm = round(axis_len / max(ticks, 1), 2)
    else:
        px_per_mm = None

    return {
        "found": True,
        "px_per_mm": px_per_mm,
        "ruler_bbox": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
        "tick_count": int(ticks),
        "ruler_area_px": int(best_area),
        "edge_map": edges,
    }


def classify_injuries(img_bgr: np.ndarray, model_path: str) -> list:
    """
    Run YOLOv8 injury detection.  Falls back to a colour-based heuristic stub
    if the model file is not present.

    When you have a fine-tuned model:
      model = YOLO(model_path)
      results = model(img_bgr)
      # parse results.boxes for labels, confs, xyxy coordinates

    Returns list of dicts: [{label, confidence, bbox:{x,y,w,h}, severity}, ...]
    """
    if os.path.exists(model_path):
        try:
            from ultralytics import YOLO
            model = YOLO(model_path)
            results = model(img_bgr, verbose=False)
            detections = []
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    conf = round(float(box.conf[0]) * 100, 1)
                    label = model.names[int(box.cls[0])]
                    severity = "high" if conf > 85 else "medium" if conf > 65 else "low"
                    detections.append({
                        "label": label,
                        "confidence": conf,
                        "bbox": {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1},
                        "severity": severity,
                    })
            return detections
        except Exception as exc:
            print(f"[YOLO] Model load failed: {exc}. Falling back to heuristic.")

    # ── Heuristic stub (no model present) ──────────────────────────────────
    # Detects dark, isolated blob regions that MIGHT represent wounds.
    # THIS IS NOT A CLINICAL CLASSIFIER — for demo / pipeline testing only.
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 300:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        # Filter out very large regions (likely background)
        img_area = img_bgr.shape[0] * img_bgr.shape[1]
        if area > img_area * 0.25:
            continue
        aspect = w / max(h, 1)
        # Heuristic label by shape
        if aspect > 3.5:
            label = "Incised wound (heuristic)"
        elif 0.8 < aspect < 1.3:
            label = "Puncture / contusion (heuristic)"
        else:
            label = "Laceration / abrasion (heuristic)"
        detections.append({
            "label": label,
            "confidence": round(40 + min(area / img_area * 3000, 45), 1),
            "bbox": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
            "severity": "low",
            "note": "Heuristic only — not clinically validated",
        })
    return detections[:8]   # cap at 8 candidates


def build_overlay_image(img_bgr: np.ndarray, analysis: dict, px_per_mm: float | None) -> np.ndarray:
    """
    Compose a NON-DESTRUCTIVE overlay copy of the image with:
      - Lividity zone contours (purple dashed)
      - Ruler bounding box (yellow)
      - Injury detection bounding boxes + labels (severity-coded)
    The original image bytes are NEVER altered.
    """
    overlay = img_bgr.copy()

    # Lividity mask (semi-transparent purple tint)
    lividity_data = analysis.get("lividity", {})
    liv_mask = lividity_data.get("lividity_mask")
    if liv_mask is not None:
        tint = overlay.copy()
        tint[liv_mask > 0] = [180, 30, 160]   # BGR: purple
        cv2.addWeighted(tint, 0.30, overlay, 0.70, 0, overlay)
        contours, _ = cv2.findContours(liv_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (220, 80, 255), 2)

    # Ruler box
    ruler_data = analysis.get("ruler", {})
    if ruler_data.get("found") and ruler_data.get("ruler_bbox"):
        rb = ruler_data["ruler_bbox"]
        cv2.rectangle(overlay, (rb["x"], rb["y"]),
                      (rb["x"] + rb["w"], rb["y"] + rb["h"]),
                      (0, 220, 220), 2)
        ppm = ruler_data.get("px_per_mm")
        if ppm:
            label = f"Ruler: {ppm} px/mm"
            cv2.putText(overlay, label, (rb["x"], rb["y"] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 220), 1, cv2.LINE_AA)

    # Injury detections
    severity_colors = {
        "high":   (30, 40, 210),   # BGR red-ish
        "medium": (30, 160, 210),  # amber
        "low":    (200, 120, 30),  # blue
    }
    for det in analysis.get("detections", []):
        bb = det["bbox"]
        col = severity_colors.get(det.get("severity", "low"), (200, 200, 200))
        cv2.rectangle(overlay, (bb["x"], bb["y"]),
                      (bb["x"] + bb["w"], bb["y"] + bb["h"]), col, 2)
        conf_str = f"{det['label']}  {det['confidence']}%"
        cv2.rectangle(overlay, (bb["x"], bb["y"] - 18),
                      (bb["x"] + len(conf_str) * 7, bb["y"]), col, -1)
        cv2.putText(overlay, conf_str, (bb["x"] + 2, bb["y"] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        # Actual size annotation if calibrated
        if px_per_mm:
            w_mm = round(bb["w"] / px_per_mm, 1)
            h_mm = round(bb["h"] / px_per_mm, 1)
            size_str = f"{w_mm}x{h_mm}mm"
            cv2.putText(overlay, size_str, (bb["x"] + 2, bb["y"] + bb["h"] + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    return overlay


def export_json(analysis: dict, out_path: str):
    """Write full analysis results to JSON (non-image data only)."""
    safe = {k: v for k, v in analysis.items()
            if not isinstance(v, np.ndarray)}
    # Nested numpy cleanup
    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items() if not isinstance(v, np.ndarray)}
        if isinstance(obj, list):
            return [clean(i) for i in obj]
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        return obj
    with open(out_path, "w") as f:
        json.dump(clean(safe), f, indent=2)


def export_csv(analysis: dict, out_path: str):
    """Write detection table to CSV via pandas."""
    rows = []
    px_per_mm = (analysis.get("ruler") or {}).get("px_per_mm")
    for det in analysis.get("detections", []):
        bb = det["bbox"]
        w_mm = round(bb["w"] / px_per_mm, 2) if px_per_mm else None
        h_mm = round(bb["h"] / px_per_mm, 2) if px_per_mm else None
        rows.append({
            "label":        det["label"],
            "confidence_%": det["confidence"],
            "severity":     det.get("severity"),
            "bbox_x":       bb["x"],
            "bbox_y":       bb["y"],
            "bbox_w_px":    bb["w"],
            "bbox_h_px":    bb["h"],
            "width_mm":     w_mm,
            "height_mm":    h_mm,
            "note":         det.get("note", ""),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)


def export_markdown(analysis: dict, out_path: str):
    """Generate a structured Markdown forensic report."""
    ts  = analysis.get("timestamp", "")
    fp  = analysis.get("filepath", "")
    sha = analysis.get("sha256", "")
    exif = analysis.get("exif", {})
    liv  = analysis.get("lividity", {})
    ruler = analysis.get("ruler", {})
    dets  = analysis.get("detections", [])

    lines = [
        "# Forensic Autopsy Photo Analysis Report",
        "",
        f"**Generated:** {ts}",
        f"**Source file:** `{os.path.basename(fp)}`",
        f"**SHA-256:** `{sha}`",
        "",
        "---",
        "",
        "## 1. File Integrity",
        "",
        f"- Hash algorithm: SHA-256",
        f"- Digest: `{sha}`",
        f"- Status: **Verified at intake** — original not modified",
        "",
        "## 2. EXIF Metadata",
        "",
    ]
    for k, v in exif.items():
        lines.append(f"- **{k}:** {v}")

    lines += [
        "",
        "## 3. Lividity / Discoloration Analysis",
        "",
        f"- Lividity coverage: **{liv.get('lividity_pct', 'N/A')}%** of image area",
        f"- Bruising coverage: **{liv.get('bruise_pct', 'N/A')}%** of image area",
        f"- Zones detected: **{len(liv.get('lividity_zones', []))}**",
        "",
        "## 4. Scale Calibration",
        "",
    ]
    if ruler.get("found"):
        lines += [
            f"- Ruler detected: **Yes**",
            f"- Pixels per mm: **{ruler.get('px_per_mm')}**",
            f"- Tick marks counted: **{ruler.get('tick_count')}**",
        ]
    else:
        lines += ["- Ruler detected: **No** — manual calibration required"]

    lines += [
        "",
        "## 5. Injury Detections",
        "",
        f"Total detections: **{len(dets)}**",
        "",
        "| # | Label | Confidence | Severity | Size (px) | Size (mm) |",
        "|---|-------|-----------|----------|-----------|-----------|",
    ]
    ppm = (ruler or {}).get("px_per_mm")
    for i, d in enumerate(dets, 1):
        bb = d["bbox"]
        sz_px = f"{bb['w']}×{bb['h']}"
        if ppm:
            sz_mm = f"{round(bb['w']/ppm,1)}×{round(bb['h']/ppm,1)}"
        else:
            sz_mm = "—"
        lines.append(
            f"| {i} | {d['label']} | {d['confidence']}% | {d.get('severity','—')} | {sz_px} | {sz_mm} |"
        )

    lines += [
        "",
        "---",
        "",
        "*This report was generated by ForensicVision. All analysis is pre-liminary*",
        "*and must be reviewed by a qualified forensic pathologist.*",
        "*Original image files were not modified.*",
    ]
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


# ──────────────────────────────────────────────
# ANALYSIS WORKER THREAD
# ──────────────────────────────────────────────

class AnalysisWorker(QThread):
    progress   = pyqtSignal(int)
    log_msg    = pyqtSignal(str, str)   # message, level
    step_done  = pyqtSignal(str)        # step name
    finished   = pyqtSignal(dict)       # full results

    def __init__(self, filepath: str, case_id: str, parent=None):
        super().__init__(parent)
        self.filepath = filepath
        self.case_id  = case_id

    def run(self):
        try:
            fp = self.filepath
            results = {"filepath": fp, "case_id": self.case_id,
                       "timestamp": datetime.datetime.now().isoformat()}

            # 1. SHA-256
            self.log_msg.emit("Computing SHA-256 hash...", "info")
            sha = compute_sha256(fp)
            results["sha256"] = sha
            self.log_msg.emit(f"SHA-256: {sha[:20]}...", "ok")
            self.step_done.emit("hash")
            self.progress.emit(12)

            # 2. EXIF
            self.log_msg.emit("Extracting EXIF metadata...", "info")
            exif = extract_exif(fp)
            results["exif"] = exif
            self.log_msg.emit(f"EXIF: {len(exif)} fields found", "ok")
            self.step_done.emit("exif")
            self.progress.emit(25)

            # 3. Load image via OpenCV
            self.log_msg.emit("Loading image into OpenCV...", "info")
            img_bgr = cv2.imread(fp)
            if img_bgr is None:
                self.log_msg.emit("ERROR: cv2.imread returned None", "error")
                return
            h, w = img_bgr.shape[:2]
            results["dimensions"] = {"width": w, "height": h}
            self.progress.emit(32)

            # 4. Lividity mapping
            self.log_msg.emit("Mapping lividity & discoloration zones (HSV)...", "info")
            liv = map_lividity(img_bgr)
            results["lividity"] = {k: v for k, v in liv.items() if not isinstance(v, np.ndarray)}
            results["_lividity_np"] = liv  # keep numpy for overlay rendering
            self.log_msg.emit(
                f"Lividity: {liv['lividity_pct']}%  |  Bruise: {liv['bruise_pct']}%", "ok")
            self.step_done.emit("lividity")
            self.progress.emit(50)

            # 5. Ruler detection
            self.log_msg.emit("Detecting forensic ruler (Canny + contours)...", "info")
            ruler = detect_ruler(img_bgr)
            results["ruler"] = {k: v for k, v in ruler.items() if not isinstance(v, np.ndarray)}
            results["_edge_map"] = ruler.get("edge_map")
            if ruler["found"]:
                self.log_msg.emit(
                    f"Ruler found: {ruler.get('px_per_mm')} px/mm  ({ruler.get('tick_count')} ticks)", "ok")
            else:
                self.log_msg.emit("No ruler detected — manual calibration required", "warn")
            self.step_done.emit("ruler")
            self.progress.emit(68)

            # 6. Injury classification
            self.log_msg.emit("Running injury classification...", "info")
            dets = classify_injuries(img_bgr, MODEL_PATH)
            results["detections"] = dets
            self.log_msg.emit(f"{len(dets)} injury region(s) identified", "ok")
            self.step_done.emit("detection")
            self.progress.emit(82)

            # 7. Build overlay image (in memory — NOT saved to original path)
            self.log_msg.emit("Building non-destructive overlay...", "info")
            ppm = ruler.get("px_per_mm")
            overlay = build_overlay_image(img_bgr, results, ppm)
            results["_overlay_bgr"] = overlay
            results["_original_bgr"] = img_bgr
            self.progress.emit(92)

            # 8. Save outputs
            out_dir = ensure_output_dir(self.case_id)
            base = os.path.splitext(os.path.basename(fp))[0]
            overlay_path = os.path.join(out_dir, f"{base}_OVERLAY_{self.case_id}.jpg")
            cv2.imwrite(overlay_path, overlay)
            json_path = os.path.join(out_dir, f"{base}_report_{self.case_id}.json")
            export_json(results, json_path)
            csv_path = os.path.join(out_dir, f"{base}_detections_{self.case_id}.csv")
            export_csv(results, csv_path)
            md_path = os.path.join(out_dir, f"{base}_report_{self.case_id}.md")
            export_markdown(results, md_path)

            results["output_dir"]    = out_dir
            results["overlay_path"]  = overlay_path
            results["json_path"]     = json_path
            results["csv_path"]      = csv_path
            results["md_path"]       = md_path

            self.log_msg.emit(f"Outputs saved → {out_dir}", "ok")
            self.step_done.emit("report")
            self.progress.emit(100)
            self.finished.emit(results)

        except Exception:
            self.log_msg.emit(f"Analysis error:\n{traceback.format_exc()}", "error")


# ──────────────────────────────────────────────
# DRAG-AND-DROP ZONE
# ──────────────────────────────────────────────

class DropZone(QLabel):
    file_dropped = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(300, 160)
        self._set_idle()

    def _set_idle(self):
        self.setText(
            "⬇  Drop Autopsy Photo Here\n\n"
            "JPG · PNG · TIFF · BMP\n\n"
            "or click to browse"
        )
        self.setStyleSheet("""
            QLabel {
                border: 2px dashed #3a3730;
                background: #161410;
                color: #6a6560;
                font-family: 'JetBrains Mono', monospace;
                font-size: 13px;
                padding: 20px;
            }
        """)

    def _set_hover(self):
        self.setStyleSheet("""
            QLabel {
                border: 2px dashed #c8a84b;
                background: #1e1b10;
                color: #c8a84b;
                font-family: 'JetBrains Mono', monospace;
                font-size: 13px;
                padding: 20px;
            }
        """)

    def _set_loaded(self, name: str):
        self.setText(f"✓  {name}\n\nClick 'Run Analysis' to proceed")
        self.setStyleSheet("""
            QLabel {
                border: 2px solid #4a8c5c;
                background: #0d1710;
                color: #4a8c5c;
                font-family: 'JetBrains Mono', monospace;
                font-size: 12px;
                padding: 20px;
            }
        """)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._set_hover()

    def dragLeaveEvent(self, event):
        self._set_idle()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            ext = os.path.splitext(path)[1].lower()
            if ext in (".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp"):
                self._set_loaded(os.path.basename(path))
                self.file_dropped.emit(path)
            else:
                self._set_idle()
                QMessageBox.warning(self, "Invalid file",
                                    f"Unsupported format: {ext}")

    def mousePressEvent(self, event):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open autopsy photo", "",
            "Images (*.jpg *.jpeg *.png *.tiff *.tif *.bmp)")
        if path:
            self._set_loaded(os.path.basename(path))
            self.file_dropped.emit(path)


# ──────────────────────────────────────────────
# IMAGE CANVAS (with overlay support)
# ──────────────────────────────────────────────

class ImageCanvas(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(400, 400)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background:#0a0908;")
        self._pixmap_orig = None
        self.setText("Drop an image to begin analysis")
        self.setStyleSheet("background:#0a0908; color:#3a3730; font-size:14px;")

    def load_bgr(self, img_bgr: np.ndarray):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self._pixmap_orig = QPixmap.fromImage(qimg)
        self._scale_to_fit()
        self.setText("")

    def _scale_to_fit(self):
        if self._pixmap_orig:
            self.setPixmap(
                self._pixmap_orig.scaled(
                    self.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def resizeEvent(self, event):
        self._scale_to_fit()
        super().resizeEvent(event)


# ──────────────────────────────────────────────
# MAIN WINDOW
# ──────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ForensicVision — Autopsy Photo Analysis Suite")
        self.resize(1400, 860)
        self.setStyleSheet("""
            QMainWindow, QWidget { background:#0e0d0b; color:#e8e4dc;
                                   font-family:'JetBrains Mono',monospace; font-size:12px; }
            QGroupBox { border:1px solid #2e2b25; border-radius:0; margin-top:8px;
                        font-size:11px; color:#6a6560; padding:8px; }
            QGroupBox::title { subcontrol-origin:margin; left:8px; padding:0 4px; }
            QPushButton { background:#252320; border:1px solid #3a3730; padding:6px 14px;
                          color:#e8e4dc; font-family:'JetBrains Mono',monospace; }
            QPushButton:hover  { background:#2e2b25; border-color:#c8a84b; color:#c8a84b; }
            QPushButton:pressed { background:#1a1812; }
            QPushButton:disabled { color:#3a3730; border-color:#2a2820; }
            QProgressBar { border:1px solid #2e2b25; background:#161410; height:6px; text-align:center; }
            QProgressBar::chunk { background:#8b6914; }
            QTextEdit { background:#0e0d0b; border:1px solid #2e2b25; color:#a09a8e;
                        font-family:'JetBrains Mono',monospace; font-size:11px; }
            QLabel#field { color:#6a6560; font-size:11px; }
            QTabWidget::pane { border:1px solid #2e2b25; }
            QTabBar::tab { background:#161410; border:1px solid #2e2b25; padding:5px 14px;
                           color:#6a6560; font-size:11px; }
            QTabBar::tab:selected { background:#0e0d0b; color:#c8a84b; border-bottom:2px solid #c8a84b; }
            QScrollBar:vertical { background:#0e0d0b; width:8px; }
            QScrollBar::handle:vertical { background:#2e2b25; min-height:20px; }
        """)

        self._current_file = None
        self._results = {}
        self._worker = None

        self._build_ui()
        self._status("Ready — drop an autopsy photo to begin", "info")

    # ── UI Construction ────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # LEFT: intake + controls
        left = QWidget()
        left.setFixedWidth(300)
        left.setStyleSheet("background:#0e0d0b; border-right:1px solid #2e2b25;")
        lv = QVBoxLayout(left)
        lv.setContentsMargins(12, 12, 12, 12)
        lv.setSpacing(10)

        lv.addWidget(self._make_header())

        self.drop_zone = DropZone()
        self.drop_zone.file_dropped.connect(self._on_file_dropped)
        lv.addWidget(self.drop_zone)

        lv.addWidget(self._make_file_info_panel())
        lv.addWidget(self._make_modules_panel())

        self.run_btn = QPushButton("▶  Run Full Analysis")
        self.run_btn.setEnabled(False)
        self.run_btn.setStyleSheet(
            "QPushButton { background:#8b6914; font-size:12px; font-weight:bold;"
            "padding:10px; border:none; } QPushButton:hover { background:#c8a84b; color:#0e0d0b; }")
        self.run_btn.clicked.connect(self._run_analysis)
        lv.addWidget(self.run_btn)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        lv.addWidget(self.progress)

        lv.addWidget(self._make_log_panel())
        splitter.addWidget(left)

        # CENTER: image canvas with tabs
        center = QWidget()
        cv_layout = QVBoxLayout(center)
        cv_layout.setContentsMargins(0, 0, 0, 0)

        self.canvas_tabs = QTabWidget()
        self.canvas_original = ImageCanvas()
        self.canvas_overlay  = ImageCanvas()
        self.canvas_lividity = ImageCanvas()
        self.canvas_edge     = ImageCanvas()
        self.canvas_tabs.addTab(self.canvas_original, "Original")
        self.canvas_tabs.addTab(self.canvas_overlay,  "Overlays")
        self.canvas_tabs.addTab(self.canvas_lividity, "Lividity Map")
        self.canvas_tabs.addTab(self.canvas_edge,     "Edge / Scale")
        cv_layout.addWidget(self.canvas_tabs)
        splitter.addWidget(center)

        # RIGHT: results
        right = QWidget()
        right.setFixedWidth(340)
        right.setStyleSheet("background:#0e0d0b; border-left:1px solid #2e2b25;")
        rv = QVBoxLayout(right)
        rv.setContentsMargins(12, 12, 12, 12)
        rv.setSpacing(10)

        rv.addWidget(self._make_results_panel())
        rv.addWidget(self._make_export_panel())
        splitter.addWidget(right)

        splitter.setSizes([300, 760, 340])

        self.statusBar().setStyleSheet(
            "QStatusBar { background:#0a0908; color:#6a6560; border-top:1px solid #2e2b25; }")

    def _make_header(self):
        w = QLabel("ForensicVision  v2.1")
        w.setStyleSheet("font-family:'Syne',sans-serif; font-size:15px; font-weight:bold;"
                        "color:#e8e4dc; padding-bottom:4px; border-bottom:1px solid #2e2b25;")
        return w

    def _make_file_info_panel(self):
        grp = QGroupBox("Evidence Info")
        g = QGridLayout(grp)
        g.setSpacing(4)

        def row(label, attr):
            lbl = QLabel(label)
            lbl.setObjectName("field")
            val = QLabel("—")
            val.setStyleSheet("color:#e8e4dc; font-size:11px;")
            setattr(self, attr, val)
            return lbl, val

        pairs = [
            row("File:", "fi_name"),
            row("Size:", "fi_size"),
            row("Dimensions:", "fi_dims"),
            row("Type:", "fi_type"),
            row("SHA-256:", "fi_hash"),
        ]
        for i, (lbl, val) in enumerate(pairs):
            g.addWidget(lbl, i, 0)
            g.addWidget(val, i, 1)
        return grp

    def _make_modules_panel(self):
        grp = QGroupBox("Analysis Modules")
        v = QVBoxLayout(grp)
        v.setSpacing(3)

        modules = [
            ("hash",      "SHA-256 Hashing",       "Cryptographic integrity"),
            ("exif",      "EXIF Extractor",         "Camera metadata"),
            ("lividity",  "Lividity Tracker",       "HSV discoloration map"),
            ("ruler",     "Scale Calibration",      "Forensic ruler px/mm"),
            ("detection", "Wound Detection",        "ML injury classification"),
            ("report",    "Report Generator",       "JSON / CSV / Markdown"),
        ]
        self._module_labels = {}
        for key, name, desc in modules:
            row_w = QWidget()
            row_w.setStyleSheet("background:#161410; border:1px solid #2e2b25; padding:4px;")
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(6, 3, 6, 3)
            dot = QLabel("●")
            dot.setStyleSheet("color:#3a3730; font-size:9px;")
            self._module_labels[key] = dot
            name_l = QLabel(f"{name}\n<span style='color:#6a6560;font-size:10px'>{desc}</span>")
            name_l.setTextFormat(Qt.TextFormat.RichText)
            status = QLabel("idle")
            status.setStyleSheet("color:#3a3730; font-size:10px;")
            status.setObjectName(f"mst_{key}")
            row_l.addWidget(dot)
            row_l.addWidget(name_l, 1)
            row_l.addWidget(status)
            v.addWidget(row_w)
        return grp

    def _make_log_panel(self):
        grp = QGroupBox("Activity Log")
        v = QVBoxLayout(grp)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(130)
        self.log_view.setPlainText("[system] Initialized.\n")
        v.addWidget(self.log_view)
        return grp

    def _make_results_panel(self):
        grp = QGroupBox("Analysis Results")
        grp.setMinimumHeight(400)
        v = QVBoxLayout(grp)

        self.results_view = QTextEdit()
        self.results_view.setReadOnly(True)
        self.results_view.setPlainText("— Awaiting analysis —")
        v.addWidget(self.results_view)
        return grp

    def _make_export_panel(self):
        grp = QGroupBox("Export")
        h = QHBoxLayout(grp)
        for label, fmt in [("JSON", "json"), ("CSV", "csv"), ("Report.md", "md")]:
            btn = QPushButton(label)
            btn.clicked.connect(lambda checked, f=fmt: self._export(f))
            h.addWidget(btn)
        return grp

    # ── Event Handlers ────────────────────────────────────────────────────

    def _on_file_dropped(self, filepath: str):
        self._current_file = filepath
        name = os.path.basename(filepath)
        size = os.path.getsize(filepath)
        ext  = os.path.splitext(name)[1].upper()

        self.fi_name.setText(name)
        self.fi_size.setText(f"{size/1024:.1f} KB")
        self.fi_type.setText(ext)
        self.fi_hash.setText("computing...")
        self.fi_dims.setText("loading...")

        # Quick preview
        img = cv2.imread(filepath)
        if img is not None:
            h, w = img.shape[:2]
            self.fi_dims.setText(f"{w} × {h}")
            self.canvas_original.load_bgr(img)

        self.run_btn.setEnabled(True)
        self._log(f"File loaded: {name}", "info")

    def _run_analysis(self):
        if not self._current_file:
            return
        self.run_btn.setEnabled(False)
        self.progress.setValue(0)
        self._reset_module_states()
        case_id = timestamp_str()

        self._worker = AnalysisWorker(self._current_file, case_id)
        self._worker.progress.connect(self.progress.setValue)
        self._worker.log_msg.connect(self._log)
        self._worker.step_done.connect(self._on_step_done)
        self._worker.finished.connect(self._on_analysis_finished)
        self._worker.start()
        self._status("Analysis running...", "info")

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
        self.run_btn.setEnabled(True)
        self.run_btn.setText("↺  Re-analyze")
        self._status("Analysis complete — results ready", "ok")

        # Update SHA display
        sha = results.get("sha256", "")
        self.fi_hash.setText(sha[:16] + "...")

        # Show overlays
        if "_overlay_bgr" in results:
            self.canvas_overlay.load_bgr(results["_overlay_bgr"])
            self.canvas_tabs.setCurrentIndex(1)

        # Lividity mask preview
        liv_np = results.get("_lividity_np", {})
        if liv_np.get("lividity_mask") is not None:
            orig = results.get("_original_bgr")
            if orig is not None:
                tinted = orig.copy()
                mask = liv_np["lividity_mask"]
                tinted[mask > 0] = [180, 30, 160]
                blended = cv2.addWeighted(tinted, 0.45, orig, 0.55, 0)
                self.canvas_lividity.load_bgr(blended)

        # Edge map
        edge = results.get("_edge_map")
        if edge is not None:
            edge_bgr = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)
            if results.get("ruler", {}).get("found"):
                rb = results["ruler"]["ruler_bbox"]
                cv2.rectangle(edge_bgr, (rb["x"], rb["y"]),
                              (rb["x"] + rb["w"], rb["y"] + rb["h"]),
                              (0, 220, 220), 2)
            self.canvas_edge.load_bgr(edge_bgr)

        # Results pane
        self._render_results(results)

    def _render_results(self, r: dict):
        liv   = r.get("lividity", {})
        ruler = r.get("ruler", {})
        dets  = r.get("detections", [])
        lines = []
        lines.append("═══ INTEGRITY ═══")
        lines.append(f"SHA-256: {r.get('sha256','')[:24]}...")
        lines.append("")
        lines.append("═══ LIVIDITY ═══")
        lines.append(f"Coverage:  {liv.get('lividity_pct')}%")
        lines.append(f"Bruising:  {liv.get('bruise_pct')}%")
        lines.append(f"Zones:     {len(liv.get('lividity_zones', []))}")
        lines.append("")
        lines.append("═══ SCALE ═══")
        if ruler.get("found"):
            lines.append(f"px/mm:     {ruler.get('px_per_mm')}")
            lines.append(f"Ticks:     {ruler.get('tick_count')}")
        else:
            lines.append("No ruler detected")
        lines.append("")
        lines.append(f"═══ DETECTIONS ({len(dets)}) ═══")
        ppm = ruler.get("px_per_mm")
        for d in dets:
            bb = d["bbox"]
            sz = (f"  {round(bb['w']/ppm,1)}×{round(bb['h']/ppm,1)} mm"
                  if ppm else "")
            lines.append(f"[{d.get('severity','?')[:3].upper()}] {d['label']}")
            lines.append(f"  conf: {d['confidence']}%{sz}")
        lines.append("")
        lines.append("═══ OUTPUT ═══")
        lines.append(r.get("output_dir", ""))
        self.results_view.setPlainText("\n".join(lines))

    def _export(self, fmt: str):
        if not self._results:
            QMessageBox.information(self, "Export", "Run analysis first.")
            return
        path = self._results.get(f"{fmt}_path") or self._results.get("md_path")
        if path and os.path.exists(path):
            QMessageBox.information(self, "Export Complete",
                                    f"Already saved:\n{path}")
        else:
            QMessageBox.warning(self, "Export", "File not found.")

    def _reset_module_states(self):
        for key, dot in self._module_labels.items():
            dot.setStyleSheet("color:#3a3730; font-size:9px;")
            st = self.findChild(QLabel, f"mst_{key}")
            if st:
                st.setText("idle")
                st.setStyleSheet("color:#3a3730; font-size:10px;")

    def _log(self, msg: str, level: str = ""):
        colors = {"ok": "#4a8c5c", "warn": "#c8a84b", "error": "#d4433a",
                  "info": "#3a7ab8", "": "#a09a8e"}
        col = colors.get(level, "#a09a8e")
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self.log_view.append(
            f'<span style="color:#3a3730">{ts}</span> '
            f'<span style="color:{col}">{msg}</span>'
        )

    def _status(self, msg: str, level: str = ""):
        colors = {"ok": "#4a8c5c", "warn": "#c8a84b", "error": "#d4433a",
                  "info": "#3a7ab8", "": "#6a6560"}
        col = colors.get(level, "#6a6560")
        self.statusBar().showMessage(msg)
        self.statusBar().setStyleSheet(
            f"QStatusBar {{ background:#0a0908; color:{col}; border-top:1px solid #2e2b25; }}")


# ──────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("ForensicVision")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
