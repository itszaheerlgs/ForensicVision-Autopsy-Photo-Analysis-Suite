# ForensicVision — Autopsy Photo Analysis Suite

ForensicVision is a standalone, production-grade Python desktop application engineered for the pre-analysis automation, triage, and digital preservation of forensic autopsy photographs. Built utilizing a modern, decoupled asynchronous thread architecture via `PyQt6` and powered by high-performance computer vision algorithms (`OpenCV`, `NumPy`, `Pillow`), it provides forensic pathologists and medical examiners with an efficient toolkit to accelerate case intake workflows while maintaining absolute chain-of-custody compliance.

---

## ⚠️ Critical Forensic Notice & Guardrails

* **Rigid Chain of Custody Validation:** Immediately upon loading, a SHA-256 cryptographic signature is generated from the raw binary stream of the image file and permanently locked into the UI layer. Any external tampering, file corruption, or modifications made to the source image post-intake will break the verification loop.
* **Non-Destructive Engineering (Write-Protected Processing):** The software enforces strict read-only operations on source files. The original evidentiary image file is **never modified, written to, or altered**. All bounding boxes, pixel grids, and localized color layers are calculated entirely in transient memory and outputted as independent vector coordinates or detached overlay images[cite: 1].
* **Pre-Clinical Scope Limitation:** This software functions strictly as a digital triage and pre-analysis optimization tool[cite: 1]. Detections, measurements, and surface estimations are algorithmic approximations and **must be clinically reviewed, interpreted, and validated by a qualified forensic pathologist or medical expert** before inclusion in a final autopsy report.

---

## Technical Deep-Dive & Features

### 1. Seamless Drag-and-Drop Evidence Intake
* Designed with a highly reactive, customized interactive drop zone component utilizing native `PyQt6` event handling[cite: 1].
* Supports industry-standard clinical formats: `JPG` / `JPEG`, `PNG`, `TIFF` / `TIF`, and `BMP`[cite: 1].
* Features click-to-browse manual file selection dialog fallback using native system explorer backends[cite: 1].

### 2. Multi-Spectral Automated Scale Calibration (`px/mm`)
* Features a custom computer vision pipeline to automate real-world dimension mapping.
* Leverages a combination of Gaussian blurring and Canny edge detection to isolate large rectangular structural shapes matching the geometry of standard L-shaped forensic scales.
* Analyzes row/column pixel intensity projections along the ruler’s longest structural axis to automatically identify high-contrast, periodic tick marks.
* Calculates a dynamic **Pixels-per-Millimeter (`px/mm`) ratio** based on tick spacing, allowing the application to translate arbitrary image bounding boxes into real-world dimensions (millimeters) automatically.

### 3. Color Space Segmentation & Lividity Mapping
* Automatically transforms standard digital image matrices from BGR into the HSV (Hue, Saturation, Value) color space to achieve illumination-independent color segmentation.
* Utilizes dual-band threshold configurations tailored specifically to isolate the deep purple, blue-red hue profiles typical of post-mortem lividity (*livor mortis*) and localized subcutaneous bruising[cite: 1].
* Applies morphological cleanup operations (Elliptical Kernel `MORPH_CLOSE` followed by `MORPH_OPEN`) to discard background noise, clothing artifacts, or skin blemishes.
* Evaluates total contour areas to output the precise percentage of surface area affected by discoloration and tags geometric coordinate clusters representing independent lividity zones.

### 4. Machine Learning Inference Pipeline with Heuristic Fallbacks
* **YOLOv8 Core Integration:** Ready to run native deep-learning inferencing via the `ultralytics` framework[cite: 1]. If model weights are present, it dynamically parses class names, confidence thresholds, and spatial bounding configurations to detect injuries.
* **Morphological Heuristic Fallback:** If machine learning weights are not deployed locally, the engine automatically defaults to a structural contour analysis script. It extracts isolated dark blob topologies from a binary inverse threshold of a grayscale representation of the image. It classifies potential injuries based on structural aspect ratios:
  * High aspect ratios ($\text{Aspect} > 3.5$) are flagged as potential incised wounds.
  * Uniform circular profiles ($0.8 < \text{Aspect} < 1.3$) are flagged as potential punctures or contusions.
  * Varied shapes are generalized as lacerations or abrasions.

### 5. Asynchronous Worker Architecture
* Employs a custom `QThread` subclass (`AnalysisWorker`) to completely decouple the computer vision computations from the graphical user interface.
* Keeps the UI layer entirely responsive (allowing window resizing, logging view updates, and tab switching) while heavy operations run concurrently in the background.
* Implements precise thread-safe signals (`pyqtSignal`) to transmit milestone updates, step confirmations, log messages, and final structured dictionary objects back to the main UI loop.

---

## Folder Architecture & Case Deliverables

The application enforces zero-footprint storage on the input source directory[cite: 1]. Case outputs are cleanly compartmentalized inside timestamped folders under `./forensic_output/<CASE_ID_TIMESTAMP>/`[cite: 1]. 

Every execution produces four independent audit deliverables:

```text
forensic_output/
└── 20260526_153000/
    ├── photo_name_OVERLAY_20260526_153000.jpg   # Main graphic report
    ├── photo_name_report_20260526_153000.json   # Machine-parseable tree
    ├── photo_name_detections_20260526_153000.csv # Tabular metric logs
    └── photo_name_report_20260526_153000.md      # Human-readable document
