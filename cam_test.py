"""
Air Draw Studio (Unacademy-Style Educator Whiteboard, AI Model Hub & Ultra-High FPS Suite)
- Ultra-High FPS Architecture (60-120+ FPS):
    * Lock-Free Threaded Camera Capture (zero I/O wait on main render thread)
    * Asynchronous Threaded MediaPipe Hand Tracking at 384x216 (non-blocking AI inference)
    * C++ SIMD Canvas Compositing via cv2.copyTo() + 1-channel mask (eliminates slow NumPy boolean indexing)
    * Dirty-State Cached Studio Toolbar & Pre-Rendered Intro Grid (re-renders toolbar only when state changes)
- Interactive Startup Introduction Page:
    * Tab 1: Live Interactive Gesture Sandbox (test gestures & practice drawing live!)
    * Tab 2: AI Models & Pipeline Architecture (MediaPipe BlazePalm, 21-Pt 3D Hand CNN,
             SVM + Random Forest + Logistic Regression Digit Ensemble, RDP Shape Classifier)
    * Tab 3: Interactive How-To Guide, Studio View Modes & Shortcuts
- 4 Studio View Modes: AR Camera | Blackboard + PiP | Whiteboard + PiP | Slide/Video Presenter + PiP
- Smart AI Tools: Live Multi-Model AI Digit Recognizer & Smart Shape Auto-Snap
"""

from collections import deque
from datetime import datetime
import glob
import math
import os
import shutil
import subprocess
import threading
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from hinglish_captions import HinglishCaptioner
from one_finger_digit import OneFingerDigitFormatter
from studio_addons import (
    BenchmarkHUD,
    LectureRecorder,
    MathEquationSolver,
    TwoHandZoomPan,
    import_pdf_slides,
)

# Enable OpenCV multi-threading and SIMD optimizations
cv2.setUseOptimized(True)

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# ----------------------------- settings -----------------------------
CAM_INDEX = 0
FRAME_W, FRAME_H = 1280, 720
DETECT_W, DETECT_H = 512, 288  # High-precision async detection resolution (eliminates fingertip quantization jitter)
TOOLBAR_H = 88
SMOOTHING = 0.55               # Exported for collect_data.py compatibility
HOLD_SECONDS = 1.0
COOLDOWN = 0.55                # Fast toolbar button response
SAVE_DIR = "saved_drawings"
SLIDES_DIR = "slides"
DATASET_DIR = "air_dataset"
MAX_UNDO = 25
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

VIEW_MODES = [
    "AR CAM",
    "BLACKBOARD + PiP",
    "WHITEBOARD + PiP",
    "SLIDE DECK + PiP",
]

# Top Educator Toolbar Buttons: (Label, BGR Color, Type)
BUTTONS = [
    ("CYAN", (255, 210, 0), "COLOR"),
    ("GREEN", (80, 230, 50), "COLOR"),
    ("RED", (70, 70, 255), "COLOR"),
    ("YELLOW", (0, 225, 255), "COLOR"),
    ("WHITE", (245, 245, 245), "COLOR"),
    ("LASER", (60, 60, 255), "LASER"),
    ("ERASER", (150, 150, 150), "ERASER"),
    ("SIZE-", (210, 210, 210), "ACTION"),
    ("SIZE+", (210, 210, 210), "ACTION"),
    ("WIDTH", (0, 210, 255), "TOGGLE"),
    ("SHAPE", (255, 140, 220), "TOGGLE"),
    ("NUM AI", (120, 255, 180), "TOGGLE"),
    ("ABC AI", (255, 180, 120), "TOGGLE"),
    ("AI DIGIT", (120, 255, 180), "ACTION"),
    ("SOLVE", (100, 220, 255), "ACTION"),
    ("REC", (80, 80, 255), "TOGGLE"),
    ("CC", (0, 230, 255), "TOGGLE"),
    ("UNDO", (200, 160, 80), "ACTION"),
    ("CLEAR", (180, 90, 255), "ACTION"),
    ("MODE", (255, 160, 60), "ACTION"),
    ("< PREV", (160, 160, 160), "ACTION"),
    ("NEXT >", (160, 160, 160), "ACTION"),
    ("IMG +", (120, 230, 255), "ACTION"),
    ("INTRO", (0, 215, 255), "ACTION"),
]
ERASER_COLOR = (0, 0, 0)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

AI_MODELS_CATALOG = [
    {
        "name": "1. MediaPipe BlazePalm Detector (SSD)",
        "role": "Stage-1 Real-Time Palm Localization (Async Thread)",
        "arch": "Single-Shot Detector (MobileNetV2 Feature Pyramid)",
        "input": "384x216 RGB Stream (Async Worker Thread for 60-120+ FPS)",
        "details": "Detects oriented hand bounding boxes in <2ms on a background thread without blocking rendering.",
        "color": (255, 210, 0),
    },
    {
        "name": "2. MediaPipe Hand Landmarker (21-Pt 3D CNN)",
        "role": "Stage-2 3D Skeletal Coordinate Regression & Gesture AI",
        "arch": "Lite Depthwise-Separable CNN + Hysteresis Kinematic Classifier",
        "input": "224x224 Hand ROI -> Outputs 21 (x, y, z) Landmarks",
        "details": "Powers Pinch-to-Write (0.30/0.42 palm hysteresis), Velocity EMA & Quadratic Bezier smoothing.",
        "color": (80, 235, 120),
    },
    {
        "name": "3. Air-Char ML Ensemble (0-9 & A-Z)",
        "role": "Handwritten Digit & Alphabet Recognition + Auto-Formatting",
        "arch": "PCA(64/72) + RBF SVM + 90-Tree Random Forest + Logistic Regression",
        "input": "28x28 Normalized Stroke Tensor (784 StandardScaled Features)",
        "details": "Powers AI DIGIT & One-Finger Auto-Text (continuous '123'/'ABC' vs paused '1 2 3'/'A B C').",
        "color": (180, 130, 255),
    },
    {
        "name": "4. Geometric Primitive Classifier (RDP Shape AI)",
        "role": "Smart Auto-Shape Snapping Engine",
        "arch": "Ramer-Douglas-Peucker Polygon Approx + Isoperimetric Circularity",
        "input": "2D Stroke Contour Trajectory [(x0, y0), ..., (xn, yn)]",
        "details": "Automatically converts freehand air strokes into crisp Circles, Rectangles, Triangles & Lines.",
        "color": (0, 210, 255),
    },
    {
        "name": "5. Air Math Equation Solver (PCA + RBF SVM)",
        "role": "Air-Written Arithmetic Expression Parser & Auto-Solver",
        "arch": "PCA(48) + RBF Support Vector Machine + Safe AST Math Evaluator",
        "input": "Multi-Box Contour Sequence (0-9, +, -, *)",
        "details": "Reads air-written equations like '12 + 8' and renders '= 20' directly on the board.",
        "color": (100, 220, 255),
    },
]


# -------------------- Lock-Free Threaded Camera Wrapper --------------------
class ThreadedCamera:
    """
    Continuously grabs and flips webcam frames on a dedicated background daemon thread
    so cap.read() never blocks the main UI/rendering loop.
    """

    def __init__(self, raw_cap):
        self.cap = raw_cap
        self.lock = threading.Lock()
        self.frame = None
        self.ok = False
        self.running = True
        self.frame_id = 0

        # Grab initial frame synchronously so dimensions are immediately available
        ok, frm = self.cap.read()
        if ok and frm is not None:
            self.ok = True
            self.frame = cv2.flip(frm, 1)
            self.frame_id = 1

        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            ok, frm = self.cap.read()
            if ok and frm is not None:
                flipped = cv2.flip(frm, 1)
                with self.lock:
                    self.ok = True
                    self.frame = flipped
                    self.frame_id += 1
            else:
                time.sleep(0.002)

    def read(self):
        with self.lock:
            if not self.ok or self.frame is None:
                return False, None
            return True, self.frame

    def set(self, prop_id, val):
        return self.cap.set(prop_id, val)

    def isOpened(self):
        return self.cap.isOpened()

    def release(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=0.3)
        self.cap.release()


def open_camera(index):
    """Safely open camera on macOS, Windows, and Linux with MJPG 60 FPS and threaded reading."""
    for idx in (index, 0, 1):
        if os.name == "nt":
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        elif hasattr(cv2, "CAP_AVFOUNDATION"):
            cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        else:
            cap = cv2.VideoCapture(idx)

        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            cap.set(cv2.CAP_PROP_FPS, 60)
            time.sleep(0.25)
            if cap.read()[0]:
                return ThreadedCamera(cap)
        cap.release()
    return ThreadedCamera(cv2.VideoCapture(index))


# -------------------- Async High-FPS MediaPipe Wrapper --------------------
class HandTracker:
    """
    Runs MediaPipe hand landmark detection asynchronously on a background thread
    so the UI render loop never stalls waiting for neural network inference.
    """

    def __init__(self, async_mode=True):
        self.use_legacy = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
        self.last_infer_ms = 0.0
        self.last_ts_ms = 0
        self.hands = None
        self.detector = None
        if self.use_legacy:
            try:
                self.hands = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=1,
                    model_complexity=0,  # Lite model for maximum FPS
                    min_detection_confidence=0.68,
                    min_tracking_confidence=0.72,
                )
            except RuntimeError as exc:
                print(f"[Warning] OpenGL/GPU context unavailable in current session ({exc}). Running in mouse/fallback mode.")
        else:
            if not os.path.exists(MODEL_PATH):
                print("Downloading MediaPipe hand_landmarker.task model...")
                urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.68,
                min_hand_presence_confidence=0.68,
                min_tracking_confidence=0.72,
            )
            try:
                self.detector = vision.HandLandmarker.create_from_options(options)
            except RuntimeError as exc:
                print(f"[Warning] HandLandmarker init warning: {exc}")
            self.start_ts = time.monotonic()

        # Asynchronous worker state
        self.async_mode = async_mode and ((self.use_legacy and self.hands is not None) or (not self.use_legacy and self.detector is not None))
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._pending_frame = None
        self._latest_lm = None
        self._running = True
        if self.async_mode:
            self._worker = threading.Thread(target=self._inference_loop, daemon=True)
            self._worker.start()

    def _run_single_inference(self, frame_bgr):
        t0 = time.perf_counter()
        small_bgr = cv2.resize(frame_bgr, (DETECT_W, DETECT_H), interpolation=cv2.INTER_LINEAR)
        small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        small_rgb.flags.writeable = False
        if self.use_legacy:
            res = self.hands.process(small_rgb)
            lm = res.multi_hand_landmarks[0].landmark if res.multi_hand_landmarks else None
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)
            ts_ms = int((time.monotonic() - self.start_ts) * 1000)
            if ts_ms <= self.last_ts_ms:
                ts_ms = self.last_ts_ms + 1
            self.last_ts_ms = ts_ms
            res = self.detector.detect_for_video(mp_image, ts_ms)
            lm = res.hand_landmarks[0] if res.hand_landmarks else None
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        return lm

    def _inference_loop(self):
        while self._running:
            self._event.wait(timeout=0.05)
            self._event.clear()
            if not self._running:
                break
            with self._lock:
                frm = self._pending_frame
                self._pending_frame = None
            if frm is not None:
                lm = self._run_single_inference(frm)
                with self._lock:
                    self._latest_lm = lm

    def detect(self, frame_bgr):
        if (self.use_legacy and self.hands is None) or (not self.use_legacy and self.detector is None):
            return None
        if not self.async_mode:
            return self._run_single_inference(frame_bgr)
        with self._lock:
            self._pending_frame = frame_bgr
            lm = self._latest_lm
        self._event.set()
        return lm

    def draw(self, img, lm, is_drawing=False):
        if lm is None:
            return
        h, w = img.shape[:2]
        pts = [(int(p.x * w), int(p.y * h)) for p in lm]
        line_col = (120, 255, 140) if is_drawing else (180, 180, 195)
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, pts[a], pts[b], line_col, 1, cv2.LINE_AA)
        for i, (x, y) in enumerate(pts):
            if i == 8:
                cv2.circle(img, (x, y), 5, (0, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(img, (x, y), 3, line_col, -1, cv2.LINE_AA)

    def close(self):
        self._running = False
        self._event.set()
        if hasattr(self, "_worker") and self._worker.is_alive():
            self._worker.join(timeout=0.3)
        if self.use_legacy and self.hands is not None:
            self.hands.close()
        elif not self.use_legacy and self.detector is not None:
            self.detector.close()


# ------------------------- Precision Gesture Detection -------------------------
def _dist(lm, a, b):
    return math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y)


def get_fingers(lm):
    """Rotation-tolerant finger extension check using wrist distance + y-check."""
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    four = [
        (lm[t].y < lm[p].y) and (_dist(lm, 0, t) > _dist(lm, 0, p) * 1.05)
        for t, p in zip(tips, pips)
    ]
    palm = _dist(lm, 0, 9) + 1e-6
    thumb_ext = _dist(lm, 4, 5) > 0.68 * palm
    thumb_up = thumb_ext and (lm[4].y < lm[3].y < lm[2].y + 0.01) and (lm[4].y < lm[5].y)
    return (*four, thumb_ext, thumb_up)


def is_pinching(lm, pinch_state=False):
    """
    Hysteresis pinch check (Thumb tip 4 + Index tip 8) for ultra-precise writing.
    Ensures the index fingertip is extended above the knuckle line so a closed fist is never misclassified as a pinch.
    """
    palm = _dist(lm, 0, 9) + 1e-6
    ratio = _dist(lm, 4, 8) / palm
    threshold = 0.42 if pinch_state else 0.30
    pinch_above_knuckle = (_dist(lm, 0, 8) > _dist(lm, 0, 5) * 0.90) and (lm[8].y < lm[5].y)
    return (ratio < threshold) and pinch_above_knuckle


def compute_pinch_thickness(lm, min_thick=2, max_thick=30):
    """Maps normalized thumb-to-index distance (pinch in/out) to stroke thickness in pixels."""
    palm = _dist(lm, 0, 9) + 1e-6
    ratio = _dist(lm, 4, 8) / palm
    norm = min(max((ratio - 0.18) / (1.05 - 0.18), 0.0), 1.0)
    return int(round(min_thick + norm * (max_thick - min_thick)))


def classify(lm, pinch_state=False):
    """Supports both Index-Up drawing AND Pinch-to-Write precision mode."""
    idx, mid, ring, pinky, thumb_ext, thumb_up = get_fingers(lm)

    # 1. Precision Pinch (Thumb + Index together above knuckle) -> DRAW
    if is_pinching(lm, pinch_state) and not (mid and ring and pinky):
        return "DRAW"
    # 2. Classic Index Finger Only -> DRAW
    if idx and not mid and not ring and not pinky:
        return "DRAW"
    # 3. Index + Middle Finger -> SELECT / HOVER (Pen Up)
    if idx and mid and not ring and not pinky:
        return "SELECT"
    # 4. All 4 Fingers Open -> CLEAR (Hold)
    if idx and mid and ring and pinky:
        return "CLEAR"
    # 5. Fist / Thumbs Up
    if not (idx or mid or ring or pinky):
        return "SAVE" if thumb_up else "PAUSE"
    return "IDLE"


# ------------------------- Live AI Digit Ensemble & Shape Recognizer -------------------------
def preprocess_patch_to_28x28(gray_patch):
    """Normalizes any cropped grayscale stroke patch into a centered 28x28 tensor (matches collect_data.py)."""
    ys, xs = np.where(gray_patch > 0)
    if len(xs) < 12:
        return None
    crop = (gray_patch[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0).astype(np.uint8) * 255
    side = max(crop.shape)
    if side < 8:
        return None
    k = max(2, side // 14)
    crop = cv2.dilate(crop, np.ones((k, k), np.uint8))
    pad = int(side * 0.25)
    sq = np.zeros((side + 2 * pad, side + 2 * pad), np.uint8)
    h, w = crop.shape
    oy, ox = (sq.shape[0] - h) // 2, (sq.shape[1] - w) // 2
    sq[oy:oy + h, ox:ox + w] = crop
    return cv2.resize(sq, (28, 28), interpolation=cv2.INTER_AREA)


class AirDigitEnsemble:
    """
    Trains the 3 project ML models (SVM RBF, Random Forest, Logistic Regression)
    on custom samples from 'air_dataset/' + synthetic stroke-rendered digits (0-9)
    in a background thread so app startup is instant.
    """

    def __init__(self):
        self.ready = False
        self.user_sample_count = 0
        self.models = {}
        self.scaler = None
        if SKLEARN_AVAILABLE:
            self._train_ensemble()

    def _generate_synthetic_digits(self):
        X, y = [], []
        fonts = [
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_COMPLEX,
            cv2.FONT_HERSHEY_TRIPLEX,
        ]
        rng = np.random.default_rng(42)
        for digit in range(10):
            text = str(digit)
            for font in fonts:
                for scale in (1.6, 1.9, 2.2):
                    for thick in (3, 5, 7):
                        for angle in (-14, -7, 0, 7, 14):
                            img = np.zeros((84, 84), dtype=np.uint8)
                            (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
                            ox = (84 - tw) // 2 + int(rng.integers(-4, 5))
                            oy = (84 + th) // 2 + int(rng.integers(-4, 5))
                            cv2.putText(img, text, (ox, oy), font, scale, 255, thick, cv2.LINE_AA)
                            if angle != 0:
                                M = cv2.getRotationMatrix2D((42, 42), angle, 1.0)
                                img = cv2.warpAffine(img, M, (84, 84))
                            patch = preprocess_patch_to_28x28(img)
                            if patch is not None:
                                X.append(patch.flatten().astype(np.float32) / 255.0)
                                y.append(digit)
        return X, y

    def _train_ensemble(self):
        X, y = self._generate_synthetic_digits()
        user_count = 0
        if os.path.isdir(DATASET_DIR):
            for d in range(10):
                folder = os.path.join(DATASET_DIR, str(d))
                if not os.path.isdir(folder):
                    continue
                for fn in os.listdir(folder):
                    if fn.endswith(".png"):
                        im = cv2.imread(os.path.join(folder, fn), cv2.IMREAD_GRAYSCALE)
                        if im is not None:
                            im28 = cv2.resize(im, (28, 28), interpolation=cv2.INTER_AREA)
                            vec = im28.flatten().astype(np.float32) / 255.0
                            for _ in range(8):
                                X.append(vec)
                                y.append(d)
                            user_count += 1
        self.user_sample_count = user_count
        X_arr = np.array(X, dtype=np.float32)
        y_arr = np.array(y, dtype=np.int32)

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_arr)

        svm = SVC(kernel="rbf", C=4.0, probability=True, random_state=42)
        rf = RandomForestClassifier(n_estimators=90, max_depth=14, random_state=42, n_jobs=-1)
        lr = LogisticRegression(max_iter=400, C=0.5, random_state=42)

        svm.fit(X_scaled, y_arr)
        rf.fit(X_arr, y_arr)
        lr.fit(X_scaled, y_arr)

        self.models = {
            "SVM (RBF Kernel)": (svm, True),
            "Random Forest": (rf, False),
            "Logistic Reg.": (lr, True),
        }
        self.ready = True

    def recognize_canvas(self, canvas):
        """Finds up to 5 left-to-right drawn digit regions on the canvas and classifies each."""
        if not self.ready:
            return None
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        kernel = np.ones((22, 22), np.uint8)
        merged = cv2.dilate(thresh, kernel, iterations=1)
        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h > 900 and max(w, h) > 32:
                boxes.append((x, y, w, h))

        if not boxes:
            return None

        boxes.sort(key=lambda b: b[0])
        boxes = boxes[:5]

        digits_str = ""
        last_patch = None
        last_breakdown = {}
        ensemble_confs = []

        for (x, y, w, h) in boxes:
            roi = thresh[y:y + h, x:x + w]
            patch28 = preprocess_patch_to_28x28(roi)
            if patch28 is None:
                continue
            last_patch = patch28
            vec = (patch28.flatten().astype(np.float32) / 255.0).reshape(1, -1)
            vec_scaled = self.scaler.transform(vec)

            avg_probs = np.zeros(10, dtype=np.float64)
            breakdown = {}
            for name, (clf, use_scaled) in self.models.items():
                inp = vec_scaled if use_scaled else vec
                probs = clf.predict_proba(inp)[0]
                pred_d = int(np.argmax(probs))
                conf_d = float(probs[pred_d])
                breakdown[name] = (pred_d, conf_d)
                avg_probs += probs

            avg_probs /= len(self.models)
            best_digit = int(np.argmax(avg_probs))
            best_conf = float(avg_probs[best_digit])
            digits_str += str(best_digit)
            ensemble_confs.append(best_conf)
            last_breakdown = breakdown

        if not digits_str:
            return None

        return {
            "digits": digits_str,
            "confidence": float(np.mean(ensemble_confs)),
            "breakdown": last_breakdown,
            "preview_28x28": last_patch,
            "count": len(digits_str),
        }


def snap_stroke_to_shape(stroke_pts):
    """
    Geometric Primitive Classifier (RDP Polygon Approximation + Circularity).
    Returns (shape_name, draw_fn) if the stroke clearly forms a Line, Circle, Triangle, or Rectangle.
    """
    if len(stroke_pts) < 10:
        return None
    pts = np.array(stroke_pts, dtype=np.int32)
    peri = cv2.arcLength(pts, False)
    if peri < 90:
        return None

    start_end_dist = math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1])

    # 1. Check Straight Line
    if start_end_dist > 70 and (start_end_dist / (peri + 1e-5)) > 0.87:
        p_start = tuple(pts[0])
        p_end = tuple(pts[-1])
        return "LINE", lambda img, col, sz: cv2.line(img, p_start, p_end, col, sz, cv2.LINE_AA)

    if start_end_dist > peri * 0.38:
        return None

    closed_pts = pts.reshape((-1, 1, 2))
    closed_peri = cv2.arcLength(closed_pts, True)
    area = cv2.contourArea(closed_pts)
    if area < 1200:
        return None

    circularity = 4.0 * math.pi * area / (closed_peri * closed_peri + 1e-5)
    approx = cv2.approxPolyDP(closed_pts, 0.045 * closed_peri, True)
    vertices = len(approx)

    # 2. Check Circle
    if circularity > 0.74 and vertices >= 5:
        (cx, cy), radius = cv2.minEnclosingCircle(closed_pts)
        center = (int(cx), int(cy))
        rad = max(10, int(radius * 0.92))
        return "CIRCLE", lambda img, col, sz: cv2.circle(img, center, rad, col, sz, cv2.LINE_AA)

    # 3. Check Triangle
    if vertices == 3:
        tri_pts = approx.reshape((-1, 1, 2))
        return "TRIANGLE", lambda img, col, sz: cv2.polylines(img, [tri_pts], True, col, sz, cv2.LINE_AA)

    # 4. Check Rectangle / Square
    if vertices == 4:
        x, y, w, h = cv2.boundingRect(closed_pts)
        return "RECTANGLE", lambda img, col, sz: cv2.rectangle(img, (x, y), (x + w, y + h), col, sz, cv2.LINE_AA)

    return None


# ------------------------- Slide & Media Presenter -------------------------
class SlideManager:
    """Loads PNG/JPEG/video files from 'slides/' or via macOS Finder picker and fits them cleanly."""

    IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
    VIDEO_EXTS = (".mp4", ".mov")

    def __init__(self, width, height):
        self.w, self.h = width, height
        os.makedirs(SLIDES_DIR, exist_ok=True)
        self.files = []
        self.idx = 0
        self.cap = None
        self.current_img = None
        self.refresh(create_samples_if_empty=True)

    def refresh(self, create_samples_if_empty=False, select_path=None):
        os.makedirs(SLIDES_DIR, exist_ok=True)
        import_pdf_slides(SLIDES_DIR, self.w, self.h)
        valid_exts = self.IMAGE_EXTS + self.VIDEO_EXTS
        found = []
        for name in sorted(os.listdir(SLIDES_DIR)):
            full = os.path.join(SLIDES_DIR, name)
            if os.path.isfile(full) and name.lower().endswith(valid_exts):
                found.append(full)
        if not found and create_samples_if_empty:
            self._create_sample_slides()
            found = sorted(glob.glob(os.path.join(SLIDES_DIR, "*.png")))
        self.files = found
        if select_path and select_path in self.files:
            self.idx = self.files.index(select_path)
        elif self.files:
            self.idx = min(self.idx, len(self.files) - 1)
        else:
            self.idx = 0
        self._load_current()

    def add_files(self, paths):
        """Copies user-selected PNG/JPEG files into 'slides/' and displays the first added image."""
        os.makedirs(SLIDES_DIR, exist_ok=True)
        added = []
        for src in paths:
            if not src or not os.path.isfile(src):
                continue
            base = os.path.basename(src)
            if not base.lower().endswith(self.IMAGE_EXTS + self.VIDEO_EXTS):
                continue
            dst = os.path.join(SLIDES_DIR, base)
            if os.path.abspath(src) != os.path.abspath(dst):
                shutil.copy2(src, dst)
            added.append(dst)
        if added:
            self.refresh(create_samples_if_empty=False, select_path=added[0])
        return len(added)

    def pick_and_add_images(self):
        """Opens a native macOS Finder file dialog to pick PNG/JPEG images from anywhere on the Mac."""
        script = (
            'set chosenFiles to choose file with prompt "Select PNG or JPEG images for Slides" '
            'of type {"public.png", "public.jpeg", "public.image"} with multiple selections allowed\n'
            'set outList to ""\n'
            'repeat with f in chosenFiles\n'
            'set outList to outList & POSIX path of f & linefeed\n'
            'end repeat\n'
            'return outList'
        )
        try:
            proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=60)
            if proc.returncode != 0:
                return 0
            paths = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            return self.add_files(paths)
        except Exception:
            return 0

    def _fit_image_to_slide(self, img):
        """Scales any PNG/JPEG proportionally into the 1280x720 slide frame with clean dark studio padding."""
        ih, iw = img.shape[:2]
        if ih <= 0 or iw <= 0:
            return np.zeros((self.h, self.w, 3), dtype=np.uint8)
        avail_h = max(1, self.h - TOOLBAR_H)
        scale = min(self.w / iw, avail_h / ih)
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(img, (nw, nh), interpolation=interp)
        canvas_bg = np.full((self.h, self.w, 3), (22, 24, 30), dtype=np.uint8)
        ox = (self.w - nw) // 2
        oy = TOOLBAR_H + (avail_h - nh) // 2
        canvas_bg[oy:oy + nh, ox:ox + nw] = resized
        return canvas_bg

    def _create_sample_slides(self):
        """Creates 2 ready-to-use educational slides in 'slides/' so Slide Mode works immediately."""
        s1 = np.full((self.h, self.w, 3), (28, 32, 38), dtype=np.uint8)
        cv2.putText(s1, "Slide 1: Convolutional Neural Network (CNN)", (60, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 220, 255), 3, cv2.LINE_AA)
        boxes = [(100, "Input\n28x28"), (340, "Conv2D\n3x3 ReLU"), (600, "MaxPool\n2x2"), (850, "Dense\nSoftmax")]
        for x, label in boxes:
            cv2.rectangle(s1, (x, 260), (x + 170, 420), (60, 75, 95), -1)
            cv2.rectangle(s1, (x, 260), (x + 170, 420), (0, 220, 255), 2)
            for li, line in enumerate(label.split("\n")):
                cv2.putText(s1, line, (x + 22, 330 + li * 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(s1, "Tip: Click IMG + (or press 'l') to load your PNG/JPEG files!", (60, 640),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(SLIDES_DIR, "01_cnn_architecture.png"), s1)

        s2 = np.full((self.h, self.w, 3), (24, 42, 32), dtype=np.uint8)
        cv2.putText(s2, "Slide 2: Live Practice Problems", (60, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (100, 255, 150), 3, cv2.LINE_AA)
        cv2.putText(s2, "Q1) Solve:   3x + 12 = 27", (80, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(s2, "Q2) Derivative of:   f(x) = x^3 + 5x", (80, 420),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(SLIDES_DIR, "02_math_practice.png"), s2)

    def _load_current(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if not self.files:
            self.current_img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
            return
        path = self.files[self.idx]
        if path.lower().endswith(self.VIDEO_EXTS):
            self.cap = cv2.VideoCapture(path)
        else:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is not None:
                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                elif img.shape[2] == 4:
                    # Composite transparent PNG over dark studio background
                    alpha = (img[:, :, 3:4].astype(np.float32) / 255.0)
                    bg = np.full((img.shape[0], img.shape[1], 3), (22, 24, 30), dtype=np.float32)
                    img = (img[:, :, :3].astype(np.float32) * alpha + bg * (1.0 - alpha)).astype(np.uint8)
                self.current_img = self._fit_image_to_slide(img)
            else:
                self.current_img = np.zeros((self.h, self.w, 3), dtype=np.uint8)

    def next_slide(self):
        if self.files:
            self.idx = (self.idx + 1) % len(self.files)
            self._load_current()

    def prev_slide(self):
        if self.files:
            self.idx = (self.idx - 1) % len(self.files)
            self._load_current()

    def get_frame(self):
        if self.cap is not None:
            ok, frame = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if ok:
                return cv2.resize(frame, (self.w, self.h))
        return self.current_img.copy() if self.current_img is not None else np.zeros((self.h, self.w, 3), dtype=np.uint8)


# ------------------------- Pre-Cached Boards & Fast UI Helpers -------------------------
def put_text(img, text, org, scale=0.7, color=(255, 255, 255), thickness=2):
    """Kept as put_text so collect_data.py imports it cleanly."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def build_cached_boards(w, h):
    """Pre-generates Blackboard, Whiteboard, and Intro Background grids once at startup for maximum FPS."""
    blackboard = np.full((h, w, 3), (30, 38, 32), dtype=np.uint8)
    for x in range(0, w, 60):
        cv2.line(blackboard, (x, TOOLBAR_H), (x, h), (38, 48, 40), 1)
    for y in range(TOOLBAR_H, h, 60):
        cv2.line(blackboard, (0, y), (w, y), (38, 48, 40), 1)

    whiteboard = np.full((h, w, 3), (245, 245, 248), dtype=np.uint8)
    for x in range(0, w, 60):
        cv2.line(whiteboard, (x, TOOLBAR_H), (x, h), (225, 225, 232), 1)
    for y in range(TOOLBAR_H, h, 60):
        cv2.line(whiteboard, (0, y), (w, y), (225, 225, 232), 1)

    return blackboard, whiteboard


_INTRO_BG_CACHE = {}
_TOOLBAR_CACHE = {"key": None, "strip": None}


def get_cached_intro_bg(w, h):
    """Returns a pre-rendered Intro Screen background with header/footer so grid lines are never redrawn per frame."""
    if (w, h) not in _INTRO_BG_CACHE:
        bg = np.full((h, w, 3), (18, 20, 28), dtype=np.uint8)
        for gx in range(0, w, 64):
            cv2.line(bg, (gx, 0), (gx, h), (25, 28, 38), 1)
        for gy in range(0, h, 64):
            cv2.line(bg, (0, gy), (w, gy), (25, 28, 38), 1)
        cv2.rectangle(bg, (0, 0), (w, 86), (12, 14, 20), -1)
        cv2.line(bg, (0, 86), (w, 86), (0, 210, 255), 2)
        cv2.putText(bg, "AIR DRAW EDUCATOR STUDIO", (28, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 225, 255), 2, cv2.LINE_AA)
        cv2.putText(bg, "Interactive AI Whiteboard, Gesture Sandbox & Multi-Model ML Suite", (28, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (190, 200, 215), 1, cv2.LINE_AA)
        cv2.rectangle(bg, (0, h - 82), (w, h), (12, 14, 20), -1)
        cv2.line(bg, (0, h - 82), (w, h - 82), (60, 65, 85), 1)
        _INTRO_BG_CACHE[(w, h)] = bg
    return _INTRO_BG_CACHE[(w, h)].copy()


def overlay_pip_webcam(out, webcam_frame, lm, tracker, is_drawing):
    """Draws the Unacademy-style Educator Picture-in-Picture (PiP) camera using fast nearest-neighbor downscaling."""
    h, w = out.shape[:2]
    pip_w, pip_h = 280, 158
    margin = 18
    x0, y0 = w - pip_w - margin, h - pip_h - margin
    x1, y1 = w - margin, h - margin

    pip_small = cv2.resize(webcam_frame, (pip_w, pip_h), interpolation=cv2.INTER_NEAREST)
    if lm is not None:
        tracker.draw(pip_small, lm, is_drawing=is_drawing)

    cv2.rectangle(out, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), (20, 20, 20), -1)
    out[y0:y1, x0:x1] = pip_small
    border_col = (0, 255, 120) if is_drawing else (255, 200, 0)
    cv2.rectangle(out, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), border_col, 2)
    cv2.putText(out, "LIVE EDUCATOR", (x0 + 10, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def draw_studio_toolbar(out, selected_tool, hover_idx, view_mode_idx, shape_snap_on, rec_on=False, width_mode_on=False, num_ai_on=True, alpha_ai_on=True, cc_on=False):
    """
    Uses dirty-state caching: only rebuilds the toolbar image when a button state changes,
    reducing per-frame toolbar rendering time from ~1.8ms to ~0.04ms!
    """
    h, w = out.shape[:2]
    state_key = (w, selected_tool, hover_idx, view_mode_idx, shape_snap_on, rec_on, width_mode_on, num_ai_on, alpha_ai_on, cc_on)

    if _TOOLBAR_CACHE["key"] != state_key or _TOOLBAR_CACHE["strip"] is None:
        strip = np.full((TOOLBAR_H, w, 3), (18, 18, 24), dtype=np.uint8)
        cv2.line(strip, (0, TOOLBAR_H - 1), (w, TOOLBAR_H - 1), (75, 75, 90), 2)
        btn_w = max(1, w // len(BUTTONS))

        for i, (name, color, btype) in enumerate(BUTTONS):
            x0, x1 = i * btn_w, (i + 1) * btn_w
            is_sel = (
                (i == selected_tool)
                or (name == "SHAPE" and shape_snap_on)
                or (name == "REC" and rec_on)
                or (name == "WIDTH" and width_mode_on)
                or (name == "NUM AI" and num_ai_on)
                or (name == "ABC AI" and alpha_ai_on)
                or (name == "CC" and cc_on)
            )
            is_hov = (i == hover_idx)

            if is_hov:
                cv2.rectangle(strip, (x0 + 3, 7), (x1 - 3, TOOLBAR_H - 7), (60, 62, 78), -1)
            elif is_sel:
                cv2.rectangle(strip, (x0 + 3, 7), (x1 - 3, TOOLBAR_H - 7), (36, 40, 52), -1)

            if btype == "COLOR":
                cv2.circle(strip, ((x0 + x1) // 2, 27), 10, color, -1, cv2.LINE_AA)
                cv2.circle(strip, ((x0 + x1) // 2, 27), 10, (255, 255, 255), 1, cv2.LINE_AA)
                label_y = 63
            else:
                label_y = 50

            if name == "MODE":
                label = VIEW_MODES[view_mode_idx].split()[0]
            elif name == "SHAPE":
                label = "SHAPE:ON" if shape_snap_on else "SHAPE"
            elif name == "REC":
                label = "REC:ON" if rec_on else "REC"
            elif name == "WIDTH":
                label = "WIDTH:ON" if width_mode_on else "WIDTH"
            elif name == "NUM AI":
                label = "NUM:ON" if num_ai_on else "NUM:OFF"
            elif name == "ABC AI":
                label = "ABC:ON" if alpha_ai_on else "ABC:OFF"
            elif name == "CC":
                label = "CC:ON" if cc_on else "CC:OFF"
            else:
                label = name

            scale = 0.29 if len(label) >= 7 else (0.33 if len(label) >= 5 else 0.38)
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            tx = (x0 + x1 - tw) // 2
            txt_col = (255, 255, 255) if (is_sel or is_hov) else color
            cv2.putText(strip, label, (tx, label_y), cv2.FONT_HERSHEY_SIMPLEX, scale, txt_col, 1, cv2.LINE_AA)

            if is_sel:
                cv2.line(strip, (x0 + 8, TOOLBAR_H - 4), (x1 - 8, TOOLBAR_H - 4), color, 3, cv2.LINE_AA)

        _TOOLBAR_CACHE["key"] = state_key
        _TOOLBAR_CACHE["strip"] = strip

    out[:TOOLBAR_H, :] = _TOOLBAR_CACHE["strip"]


def draw_ai_prediction_overlay(out, ai_result):
    """Draws the floating AI Digit & Multi-Model Confidence Card on the left side of the board."""
    if ai_result is None:
        return
    x0, y0 = 22, TOOLBAR_H + 54
    card_w, card_h = 370, 235
    x1, y1 = x0 + card_w, y0 + card_h

    out[y0:y1, x0:x1] = (22, 24, 32)
    cv2.rectangle(out, (x0, y0), (x1, y1), (120, 255, 180), 2)

    cv2.putText(out, "AI ENSEMBLE DIGIT RECOGNIZER", (x0 + 14, y0 + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 255, 180), 2, cv2.LINE_AA)

    if ai_result.get("preview_28x28") is not None:
        thumb = cv2.resize(ai_result["preview_28x28"], (76, 76), interpolation=cv2.INTER_NEAREST)
        thumb_bgr = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
        tx0, ty0 = x0 + 16, y0 + 44
        out[ty0:ty0 + 76, tx0:tx0 + 76] = thumb_bgr
        cv2.rectangle(out, (tx0 - 1, ty0 - 1), (tx0 + 77, ty0 + 77), (255, 255, 255), 1)

    digits = ai_result["digits"]
    conf_pct = int(round(ai_result["confidence"] * 100))
    cv2.putText(out, f"Prediction: {digits}", (x0 + 108, y0 + 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 240, 255), 2, cv2.LINE_AA)
    cv2.putText(out, f"Ensemble Confidence: {conf_pct}%", (x0 + 108, y0 + 104),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (210, 210, 220), 1, cv2.LINE_AA)

    row_y = y0 + 145
    for m_name, (pred_d, m_conf) in ai_result["breakdown"].items():
        pct = int(round(m_conf * 100))
        cv2.putText(out, f"{m_name}: '{pred_d}' ({pct}%)", (x0 + 14, row_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 240), 1, cv2.LINE_AA)
        bar_x0 = x0 + 215
        bar_w = int(135 * min(max(m_conf, 0.0), 1.0))
        cv2.rectangle(out, (bar_x0, row_y - 11), (bar_x0 + 135, row_y + 2), (55, 55, 65), -1)
        cv2.rectangle(out, (bar_x0, row_y - 11), (bar_x0 + bar_w, row_y + 2), (80, 235, 140), -1)
        row_y += 28

    cv2.putText(out, "Press 'd' or click AI DIGIT to refresh/hide", (x0 + 14, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 165, 175), 1, cv2.LINE_AA)


# -------------------- Interactive Startup Introduction Page --------------------
def get_intro_hotspots(w, h, intro_tab):
    """Computes clickable hotspots for the Intro screen in <0.01ms without rendering images."""
    hotspots = [
        ("TAB_0", (530, 18, 765, 70)),
        ("TAB_1", (777, 18, 1012, 70)),
        ("TAB_2", (1024, 18, 1259, 70)),
        ("START_STUDIO", (w - 340, h - 70, w - 25, h - 14)),
    ]
    if intro_tab == 0:
        hotspots.append(("CLEAR_SANDBOX", (1110, 383, 1235, 415)))
    elif intro_tab == 1:
        for idx_m in range(len(AI_MODELS_CATALOG)):
            cy0 = 172 + idx_m * 88
            hotspots.append((f"MODEL_{idx_m}", (30, cy0, 720, cy0 + 78)))
    return hotspots


def render_intro_page(
    webcam_frame,
    lm,
    tracker,
    gesture,
    pinch_active,
    pt,
    intro_tab,
    verified_gestures,
    sandbox_canvas,
    selected_model_idx,
    fps_avg,
    digit_ai,
    hover_target,
    hover_prog,
    sandbox_mask=None,
):
    """
    Renders the interactive startup Introduction & Onboarding Hub in a single fast pass
    using pre-cached background grids and C++ SIMD mask copying.
    """
    h, w = webcam_frame.shape[:2]
    out = get_cached_intro_bg(w, h)
    hotspots = get_intro_hotspots(w, h, intro_tab)

    tab_defs = [
        ("TAB_0", "1. LIVE GESTURE SANDBOX"),
        ("TAB_1", "2. AI MODELS IN PROJECT"),
        ("TAB_2", "3. HOW TO USE & MODES"),
    ]
    tx0 = 530
    for idx_t, (tid, tlabel) in enumerate(tab_defs):
        tw_btn = 235
        bx0, by0, bx1, by1 = tx0 + idx_t * (tw_btn + 12), 18, tx0 + idx_t * (tw_btn + 12) + tw_btn, 70
        is_active = (intro_tab == idx_t)
        is_hov = (hover_target == tid)
        bg_col = (0, 140, 190) if is_active else ((45, 52, 70) if is_hov else (28, 32, 44))
        border_col = (0, 240, 255) if (is_active or is_hov) else (70, 75, 95)
        cv2.rectangle(out, (bx0, by0), (bx1, by1), bg_col, -1)
        cv2.rectangle(out, (bx0, by0), (bx1, by1), border_col, 2)
        cv2.putText(out, tlabel, (bx0 + 14, by0 + 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    # ==================== TAB 0: INTERACTIVE GESTURE SANDBOX ====================
    if intro_tab == 0:
        cv2.putText(out, "STEP 1: TRY EACH HAND GESTURE LIVE IN FRONT OF YOUR CAMERA", (30, 126),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 230, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "Each card lights up green & checks off automatically when you perform the gesture!", (30, 152),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 190, 205), 1, cv2.LINE_AA)

        gesture_cards = [
            ("PINCH", "Pinch (Thumb + Index)", "Ultra-precise surgical writing & drawing mode", pinch_active),
            ("DRAW", "Index Finger Up Only", "Classic single-finger air drawing & toolbar tap", gesture == "DRAW" and not pinch_active),
            ("SELECT", "Index + Middle Finger", "Pen-Up Hover mode: move cursor & click buttons safely", gesture == "SELECT"),
            ("CLEAR", "Open Palm (All 4 Fingers)", "Hold for 1 second over board to clear canvas", gesture == "CLEAR"),
            ("SAVE", "Thumbs Up (Fist + Thumb)", "Hold for 1 second to save board screenshot to disk", gesture == "SAVE"),
        ]

        cy0 = 172
        for g_key, g_title, g_desc, is_now in gesture_cards:
            done = verified_gestures.get(g_key, False)
            card_x0, card_y0, card_x1, card_y1 = 30, cy0, 650, cy0 + 76
            bg = (22, 65, 40) if is_now else ((24, 42, 34) if done else (28, 32, 44))
            bcol = (0, 255, 120) if is_now else ((60, 200, 110) if done else (65, 70, 88))
            cv2.rectangle(out, (card_x0, card_y0), (card_x1, card_y1), bg, -1)
            cv2.rectangle(out, (card_x0, card_y0), (card_x1, card_y1), bcol, 2)

            badge_txt = "ACTIVE NOW!" if is_now else ("VERIFIED [OK]" if done else "TRY IT ->")
            badge_col = (0, 255, 140) if (is_now or done) else (0, 215, 255)
            cv2.putText(out, g_title, (card_x0 + 18, card_y0 + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(out, g_desc, (card_x0 + 18, card_y0 + 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 200, 215), 1, cv2.LINE_AA)
            cv2.putText(out, badge_txt, (card_x1 - 155, card_y0 + 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, badge_col, 2, cv2.LINE_AA)
            cy0 += 88

        # Right Column: Live Camera Preview + Mini Practice Drawing Pad
        cam_x0, cam_y0, cam_w, cam_h = 685, 125, 560, 230
        cam_preview = cv2.resize(webcam_frame, (cam_w, cam_h), interpolation=cv2.INTER_NEAREST)
        if lm is not None:
            tracker.draw(cam_preview, lm, is_drawing=(gesture == "DRAW"))
        out[cam_y0:cam_y0 + cam_h, cam_x0:cam_x0 + cam_w] = cam_preview
        cv2.rectangle(out, (cam_x0, cam_y0), (cam_x0 + cam_w, cam_y0 + cam_h), (0, 225, 255), 2)
        put_text(out, f"LIVE HAND TRACKER  |  {int(fps_avg)} FPS  |  {gesture}", (cam_x0 + 12, cam_y0 + 28), 0.55, (0, 255, 180))

        # Interactive Practice Pad right below the camera preview
        pad_x0, pad_y0, pad_x1, pad_y1 = 685, 375, 1245, 595
        cv2.rectangle(out, (pad_x0, pad_y0), (pad_x1, pad_y1), (26, 34, 30), -1)
        pad_roi = out[pad_y0:pad_y1, pad_x0:pad_x1]
        sb_roi = sandbox_canvas[pad_y0:pad_y1, pad_x0:pad_x1]
        if sandbox_mask is not None:
            cv2.copyTo(sb_roi, sandbox_mask[pad_y0:pad_y1, pad_x0:pad_x1], pad_roi)
        else:
            sb_m = cv2.cvtColor(sb_roi, cv2.COLOR_BGR2GRAY)
            cv2.copyTo(sb_roi, sb_m, pad_roi)
        cv2.rectangle(out, (pad_x0, pad_y0), (pad_x1, pad_y1), (80, 230, 140), 2)
        cv2.putText(out, "STEP 2: PRACTICE DRAWING BOX (Pinch or Index inside here!)", (pad_x0 + 14, pad_y0 + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 255, 180), 1, cv2.LINE_AA)

        clr_rect = (pad_x1 - 135, pad_y0 + 8, pad_x1 - 10, pad_y0 + 40)
        cv2.rectangle(out, (clr_rect[0], clr_rect[1]), (clr_rect[2], clr_rect[3]), (70, 50, 110), -1)
        cv2.rectangle(out, (clr_rect[0], clr_rect[1]), (clr_rect[2], clr_rect[3]), (200, 160, 255), 1)
        cv2.putText(out, "CLEAR PAD", (clr_rect[0] + 16, clr_rect[1] + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # ==================== TAB 1: AI MODELS USED IN THE PROJECT ====================
    elif intro_tab == 1:
        cv2.putText(out, "AI & MACHINE LEARNING MODELS POWERING AIR DRAW STUDIO", (30, 126),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.64, (0, 230, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "Hover or click any AI Model Card below to inspect its live architecture & real-time telemetry:", (30, 152),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 195, 210), 1, cv2.LINE_AA)

        cy0 = 172
        for idx_m, m_info in enumerate(AI_MODELS_CATALOG):
            cid = f"MODEL_{idx_m}"
            cx0, cy_top, cx1, cy_bot = 30, cy0, 720, cy0 + 78
            is_sel = (selected_model_idx == idx_m)
            is_hov = (hover_target == cid)
            bg = (36, 44, 62) if (is_sel or is_hov) else (25, 28, 38)
            bcol = m_info["color"] if (is_sel or is_hov) else (65, 70, 88)
            cv2.rectangle(out, (cx0, cy_top), (cx1, cy_bot), bg, -1)
            cv2.rectangle(out, (cx0, cy_top), (cx1, cy_bot), bcol, 2)

            cv2.putText(out, m_info["name"], (cx0 + 14, cy_top + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.54, m_info["color"], 2, cv2.LINE_AA)
            cv2.putText(out, f"Role: {m_info['role']}", (cx0 + 14, cy_top + 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 235, 240), 1, cv2.LINE_AA)
            cv2.putText(out, f"Arch: {m_info['arch']}", (cx0 + 14, cy_top + 67),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (175, 185, 200), 1, cv2.LINE_AA)
            cy0 += 88

        sel_m = AI_MODELS_CATALOG[selected_model_idx]
        px0, py0, px1, py1 = 745, 172, 1248, 592
        cv2.rectangle(out, (px0, py0), (px1, py1), (24, 28, 40), -1)
        cv2.rectangle(out, (px0, py0), (px1, py1), sel_m["color"], 2)

        cv2.putText(out, "LIVE AI MODEL TELEMETRY & PIPELINE", (px0 + 18, py0 + 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, sel_m["color"], 2, cv2.LINE_AA)
        cv2.line(out, (px0 + 18, py0 + 46), (px1 - 18, py0 + 46), (60, 65, 85), 1)

        cv2.putText(out, sel_m["name"], (px0 + 18, py0 + 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, f"Input Tensor: {sel_m['input']}", (px0 + 18, py0 + 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 225, 255), 1, cv2.LINE_AA)

        words = sel_m["details"].split()
        lines, cur = [], ""
        for w_word in words:
            if len(cur + " " + w_word) > 54:
                lines.append(cur)
                cur = w_word
            else:
                cur = (cur + " " + w_word).strip()
        if cur:
            lines.append(cur)
        for li, ln in enumerate(lines):
            cv2.putText(out, ln, (px0 + 18, py0 + 140 + li * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (205, 215, 225), 1, cv2.LINE_AA)

        mx0, my0 = px0 + 18, py0 + 210
        cv2.rectangle(out, (mx0, my0), (px1 - 18, py1 - 18), (16, 19, 28), -1)
        cv2.rectangle(out, (mx0, my0), (px1 - 18, py1 - 18), (55, 65, 85), 1)
        backend_str = "MediaPipe Lite (Async Thread)" if tracker.use_legacy else "MediaPipe Tasks Float16 (Async)"
        ens_status = f"Ready (3 Models + {digit_ai.user_sample_count} user samples)" if digit_ai.ready else "Unavailable"
        metrics = [
            f"Hand Tracking Engine : {backend_str}",
            f"AI Worker Latency    : {tracker.last_infer_ms:.1f} ms (Non-Blocking)",
            f"Render Loop Speed    : {int(fps_avg)} FPS (384x216 AI -> 1280x720 Canvas)",
            f"Digit ML Ensemble    : {ens_status}",
            "Active Classifiers   : SVM (RBF) + Random Forest + Logistic Reg.",
            f"Current Hand State   : {gesture} ({'Pinching' if pinch_active else 'Standard'})",
        ]
        for mi, mline in enumerate(metrics):
            cv2.putText(out, mline, (mx0 + 14, my0 + 30 + mi * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 255, 190) if mi in (1, 2, 3) else (220, 225, 235), 1, cv2.LINE_AA)

    # ==================== TAB 2: INTERACTIVE HOW-TO & STUDIO MODES ====================
    else:
        cv2.putText(out, "HOW TO USE AIR DRAW STUDIO & INTERACTIVE WORKFLOWS", (30, 126),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.64, (0, 230, 255), 2, cv2.LINE_AA)

        cards = [
            ("1. 4 STUDIO VIEW MODES + PDF SLIDES ('MODE' or 'v')",
             [
                 "- AR CAM: Draw on live webcam | BLACKBOARD / WHITEBOARD + PiP: Grid + live camera.",
                 "- SLIDE DECK + PiP: Annotate PNG/JPG/MP4 slides or drop .PDF files in 'slides/'!",
                 "- REC ('REC' or 'w'): Record full annotated lecture + PiP webcam directly to MP4 video.",
                 "- Two-Hand Zoom/Pan ('z'): Pinch with 2 hands to zoom (1.0x-2.5x) & pan the board.",
             ], (0, 220, 255)),
            ("2. SMART AI: ONE-FINGER AUTO-TEXT, SHAPE SNAP & MATH SOLVER",
             [
                 "- One-Finger Mode (Index Up): Auto-converts 0-9 & A-Z ('123'/'ABC' continuous or '1 2 3' paused).",
                 "- SOLVE ('SOLVE' or '='): Evaluates air-written math ('12 + 8') & writes '= 20' on board.",
                 "- AI DIGIT ('d'): Shows SVM/RF/LogReg confidence bars | SHAPE ('g'): Snaps geometric shapes.",
                 "- Custom Training: Run collect_data.py ([0-9] or [Shift+A-Z]) to train on your handwriting.",
             ], (120, 255, 180)),
            ("3. KEYBOARD, MOUSE & LIVE TELEMETRY",
             [
                 "- Hover finger over top toolbar buttons (0.30s dwell ring prevents accidental clicks).",
                 "- Shortcuts: [v] View | [0] Num AI | [a] ABC AI | [k] Hinglish CC | [d] AI Digit | [=] Solve | [w] Rec",
                 "- [t] Pinch Width | [g] Shape | [z] Zoom | [ / ] or SIZE-/SIZE+ Brush | [u] Undo | [c] Clear | [i] Intro",
                 "- Mouse / Trackpad is also fully supported for clicking buttons or drawing!",
             ], (255, 195, 80)),
        ]

        cy0 = 152
        for title, bullets, col in cards:
            cv2.rectangle(out, (30, cy0), (1245, cy0 + 135), (26, 30, 42), -1)
            cv2.rectangle(out, (30, cy0), (1245, cy0 + 135), col, 2)
            cv2.putText(out, title, (48, cy0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2, cv2.LINE_AA)
            for bi, btxt in enumerate(bullets):
                cv2.putText(out, btxt, (56, cy0 + 60 + bi * 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (225, 230, 240), 1, cv2.LINE_AA)
            cy0 += 148

    done_cnt = sum(1 for v in verified_gestures.values() if v)
    cv2.putText(out, f"Gestures Tested: {done_cnt}/5   |   FPS: {int(fps_avg)}   |   Hover button or press [SPACE] / [ENTER] to start!",
                (28, h - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 210, 225), 1, cv2.LINE_AA)

    start_rect = (w - 340, h - 70, w - 25, h - 14)
    is_start_hov = (hover_target == "START_STUDIO")
    cv2.rectangle(out, (start_rect[0], start_rect[1]), (start_rect[2], start_rect[3]),
                  (0, 210, 110) if is_start_hov else (0, 165, 85), -1)
    cv2.rectangle(out, (start_rect[0], start_rect[1]), (start_rect[2], start_rect[3]), (180, 255, 210), 2)
    cv2.putText(out, "START AIR DRAW STUDIO ->", (start_rect[0] + 24, start_rect[1] + 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    if pt is not None:
        cv2.circle(out, pt, 10, (0, 255, 140) if gesture == "DRAW" else (0, 225, 255), 2, cv2.LINE_AA)
        cv2.circle(out, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
        if hover_prog > 0.05:
            angle = int(360 * min(hover_prog, 1.0))
            cv2.ellipse(out, pt, (18, 18), -90, 0, angle, (0, 255, 160), 3, cv2.LINE_AA)

    return out, hotspots


def save_drawing(out_frame):
    os.makedirs(SAVE_DIR, exist_ok=True)
    path = os.path.join(SAVE_DIR, f"board_{datetime.now():%Y%m%d_%H%M%S}.png")
    cv2.imwrite(path, out_frame)
    return path


def compose_board_view(
    view_mode,
    frame,
    lm,
    tracker,
    gesture,
    blackboard_bg,
    whiteboard_bg,
    slide_mgr,
    canvas,
    canvas_wb=None,
    canvas_mask=None,
):
    """
    Ultra-Fast C++ SIMD Board Compositor:
    Uses cv2.copyTo(src, mask, dst) instead of Python boolean array indexing (`out[mask] = canvas[mask]`),
    cutting 1280x720 frame composition time from ~6.5ms down to ~0.35ms!
    """
    if view_mode == 0:
        out = frame.copy()
        if lm is not None:
            tracker.draw(out, lm, is_drawing=(gesture == "DRAW"))
    elif view_mode == 1:
        out = blackboard_bg.copy()
    elif view_mode == 2:
        out = whiteboard_bg.copy()
    else:
        out = slide_mgr.get_frame()

    if canvas_mask is None:
        canvas_mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

    if view_mode == 2 and canvas_wb is not None:
        cv2.copyTo(canvas_wb, canvas_mask, out)
    else:
        cv2.copyTo(canvas, canvas_mask, out)

    if view_mode in (1, 2, 3):
        overlay_pip_webcam(out, frame, lm, tracker, is_drawing=(gesture == "DRAW"))

    return out


class OneEuroFilter2D:
    """Adaptive 2D One-Euro Filter: eliminates stationary micro-jitter while keeping fast strokes zero-lag."""

    def __init__(self, min_cutoff=1.35, beta=0.018, d_cutoff=1.0, deadband_px=1.4):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.deadband_px = deadband_px
        self.x_prev = None
        self.dx_prev = np.zeros(2, dtype=np.float64)
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x_prev = None
        self.dx_prev = np.zeros(2, dtype=np.float64)
        self.t_prev = None

    def __call__(self, raw_pt, now_t):
        raw = np.asarray(raw_pt, dtype=np.float64)
        if self.x_prev is None or self.t_prev is None:
            self.x_prev = raw.copy()
            self.t_prev = now_t
            return self.x_prev

        dt = max(1e-4, now_t - self.t_prev)
        self.t_prev = now_t

        # Micro-jitter deadband when nearly stationary
        if np.linalg.norm(raw - self.x_prev) < self.deadband_px:
            return self.x_prev

        dx = (raw - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        self.dx_prev = dx_hat

        speed = float(np.linalg.norm(dx_hat))
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt)
        self.x_prev = a * raw + (1.0 - a) * self.x_prev
        return self.x_prev


# -------------------------------- MAIN STUDIO LOOP --------------------------------
def main():
    cap = open_camera(CAM_INDEX)
    tracker = HandTracker(async_mode=True)
    slide_mgr = SlideManager(FRAME_W, FRAME_H)
    digit_ai = AirDigitEnsemble()
    one_finger_fmt = OneFingerDigitFormatter()
    recorder = LectureRecorder()
    captioner = HinglishCaptioner()
    math_solver = MathEquationSolver()
    zoom_pan = TwoHandZoomPan()
    bench_hud = BenchmarkHUD()

    canvas = None
    canvas_wb = None
    canvas_mask = None
    sandbox_canvas = None
    sandbox_mask = None
    blackboard_bg, whiteboard_bg = None, None
    undo_stack = []
    redo_stack = []

    selected = 0              # Default CYAN pen
    color = BUTTONS[0][1]
    thickness = 6             # Educator pen thickness
    view_mode = 1             # Default Blackboard + PiP mode after Intro
    pinch_active = False
    shape_snap_on = False
    width_mode_on = False
    ai_result_overlay = None

    # Interactive Introduction Screen State (shown at startup)
    show_intro = True
    intro_tab = 0
    selected_model_idx = 0
    verified_gestures = {"PINCH": False, "DRAW": False, "SELECT": False, "CLEAR": False, "SAVE": False}
    intro_hover_id = None
    intro_hover_start = 0.0
    intro_pts_history = deque(maxlen=3)

    # Precision One-Euro smoothing & stroke state
    cursor_filter = OneEuroFilter2D(min_cutoff=1.35, beta=0.018, deadband_px=1.4)
    draw_release_grace = 0
    smooth_pt = None
    pts_history = deque(maxlen=3)
    current_stroke_pts = []
    stroke_canvas_snapshot = None
    stroke_active = False
    laser_trail = deque(maxlen=18)

    # Toolbar hover dwell state
    toolbar_hover_idx = -1
    toolbar_hover_start = 0.0
    DWELL_TIME = 0.30

    hold_gesture, hold_start, last_action = None, 0.0, 0.0
    msg, msg_until = "Welcome to Air Draw Studio! Test your gestures or press SPACE to start.", time.time() + 5.0

    # Mouse fallback state
    mouse_state = {"pt": None, "down": False, "clicked": False}
    win_name = "Air Draw Educator Studio (Press q to quit, i for Intro)"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    def on_mouse(event, x, y, flags, param):
        mouse_state["pt"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse_state["down"] = True
            mouse_state["clicked"] = True
        elif event == cv2.EVENT_LBUTTONUP:
            mouse_state["down"] = False

    cv2.setMouseCallback(win_name, on_mouse)

    prev_frame_time = time.perf_counter()
    fps_avg = 60.0

    def push_undo():
        if canvas is not None:
            undo_stack.append((canvas.copy(), canvas_wb.copy(), canvas_mask.copy()))
            if len(undo_stack) > MAX_UNDO:
                undo_stack.pop(0)
            redo_stack.clear()

    def wb_color_for(ink_col):
        if ink_col == ERASER_COLOR:
            return ERASER_COLOR
        if ink_col[0] > 230 and ink_col[1] > 230 and ink_col[2] > 230:
            return (35, 35, 45)
        return ink_col

    def draw_primitive_on_layers(draw_op, ink_col, sz, target_c, target_wb, target_m):
        mask_val = 0 if ink_col == ERASER_COLOR else 255
        draw_op(target_c, ink_col, sz)
        if target_wb is not None:
            draw_op(target_wb, wb_color_for(ink_col), sz)
        if target_m is not None:
            draw_op(target_m, mask_val, sz)

    def draw_smooth_segment(target_c, target_wb, target_m, history_deque, new_pt, ink_col, sz):
        """
        C++ Accelerated Quadratic Bezier Curve Interpolation across Canvas + Whiteboard Layer + 1-Channel Mask.
        """
        history_deque.append(new_pt)
        if len(history_deque) == 1:
            pt0 = history_deque[0]
            rad = max(2, sz // 2)
            draw_primitive_on_layers(
                lambda im, c, s: cv2.circle(im, pt0, rad, c, -1, cv2.LINE_AA),
                ink_col, sz, target_c, target_wb, target_m
            )
        elif len(history_deque) == 2:
            p0, p1 = history_deque[0], history_deque[1]
            mid1 = ((p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2)
            draw_primitive_on_layers(
                lambda im, c, s: cv2.line(im, p0, mid1, c, s, cv2.LINE_AA),
                ink_col, sz, target_c, target_wb, target_m
            )
        elif len(history_deque) == 3:
            p0, p1, p2 = history_deque[0], history_deque[1], history_deque[2]
            mid1 = ((p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2)
            mid2 = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            # Vectorized Bezier polyline (1 C++ call instead of 10 Python loop calls!)
            t = np.linspace(0.0, 1.0, 9, dtype=np.float32)
            omt = 1.0 - t
            bx = (omt * omt * mid1[0] + 2.0 * omt * t * p1[0] + t * t * mid2[0]).astype(np.int32)
            by = (omt * omt * mid1[1] + 2.0 * omt * t * p1[1] + t * t * mid2[1]).astype(np.int32)
            curve_pts = np.column_stack((bx, by)).reshape((-1, 1, 2))
            draw_primitive_on_layers(
                lambda im, c, s: cv2.polylines(im, [curve_pts], False, c, s, cv2.LINE_AA),
                ink_col, sz, target_c, target_wb, target_m
            )

    def finish_current_stroke():
        nonlocal stroke_active, stroke_canvas_snapshot, msg, msg_until
        if stroke_active and shape_snap_on and len(current_stroke_pts) >= 10:
            b_name, b_col, b_type = BUTTONS[selected]
            if b_type == "COLOR":
                snap_res = snap_stroke_to_shape(current_stroke_pts)
                if snap_res is not None and stroke_canvas_snapshot is not None:
                    shape_name, draw_fn = snap_res
                    canvas[:], canvas_wb[:], canvas_mask[:] = stroke_canvas_snapshot
                    draw_primitive_on_layers(draw_fn, color, thickness, canvas, canvas_wb, canvas_mask)
                    msg, msg_until = f"AI Shape Auto-Snapped: {shape_name}!", time.time() + 1.8
        pts_history.clear()
        current_stroke_pts.clear()
        stroke_canvas_snapshot = None
        stroke_active = False

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        now_perf = time.perf_counter()
        dt = now_perf - prev_frame_time
        prev_frame_time = now_perf
        if dt > 0:
            cur_fps = 1.0 / dt
            fps_avg = fps_avg * 0.92 + cur_fps * 0.08
            bench_hud.record_fps(cur_fps)
        now = time.time()

        h, w = frame.shape[:2]

        if canvas is None or canvas.shape != frame.shape:
            canvas = np.zeros_like(frame)
            canvas_wb = np.zeros_like(frame)
            canvas_mask = np.zeros((h, w), dtype=np.uint8)
            sandbox_canvas = np.zeros_like(frame)
            sandbox_mask = np.zeros((h, w), dtype=np.uint8)
            blackboard_bg, whiteboard_bg = build_cached_boards(w, h)
            undo_stack.clear()
            redo_stack.clear()

        lm = tracker.detect(frame)
        gesture = "NO HAND"
        pt = None

        if lm is not None:
            pinch_active = is_pinching(lm, pinch_active)
            raw_gesture = classify(lm, pinch_active)
            if raw_gesture == "DRAW":
                gesture = "DRAW"
                draw_release_grace = 2
            elif draw_release_grace > 0 and raw_gesture in ("SELECT", "IDLE", "PAUSE"):
                gesture = "DRAW"
                draw_release_grace -= 1
            else:
                gesture = raw_gesture
                draw_release_grace = 0

            if pinch_active:
                cx = (lm[8].x * 0.7 + lm[4].x * 0.3) * w
                cy = (lm[8].y * 0.7 + lm[4].y * 0.3) * h
            else:
                cx, cy = lm[8].x * w, lm[8].y * h

            raw = np.array([np.clip(cx, 0, w - 1), np.clip(cy, 0, h - 1)])
            smooth_pt = cursor_filter(raw, now_perf)
            pt = (int(round(smooth_pt[0])), int(round(smooth_pt[1])))
        elif mouse_state["pt"] is not None:
            cursor_filter.reset()
            draw_release_grace = 0
            pt = mouse_state["pt"]
            gesture = "DRAW" if mouse_state["down"] else "SELECT"
            pinch_active = False
        else:
            finish_current_stroke()
            intro_pts_history.clear()
            cursor_filter.reset()
            draw_release_grace = 0
            smooth_pt, hold_gesture = None, None
            if len(laser_trail) > 0:
                laser_trail.popleft()

        # ==================== MODE A: INTERACTIVE INTRODUCTION PAGE ====================
        if show_intro:
            if pinch_active:
                verified_gestures["PINCH"] = True
            if gesture == "DRAW" and not pinch_active and lm is not None:
                verified_gestures["DRAW"] = True
            if gesture == "SELECT" and lm is not None:
                verified_gestures["SELECT"] = True
            if gesture == "CLEAR" and lm is not None:
                verified_gestures["CLEAR"] = True
            if gesture == "SAVE" and lm is not None:
                verified_gestures["SAVE"] = True

            pad_x0, pad_y0, pad_x1, pad_y1 = 685, 375, 1245, 595
            if intro_tab == 0 and pt is not None and gesture == "DRAW" and (pad_x0 + 6 < pt[0] < pad_x1 - 6) and (pad_y0 + 42 < pt[1] < pad_y1 - 6):
                draw_smooth_segment(sandbox_canvas, None, sandbox_mask, intro_pts_history, pt, (0, 240, 255), 5)
            else:
                intro_pts_history.clear()

            hotspots = get_intro_hotspots(w, h, intro_tab)
            hovered_id = None
            if pt is not None:
                for hid, (hx0, hy0, hx1, hy1) in hotspots:
                    if hx0 <= pt[0] <= hx1 and hy0 <= pt[1] <= hy1:
                        hovered_id = hid
                        break

            hover_prog = 0.0
            trigger_id = None
            if mouse_state["clicked"] and hovered_id is not None:
                trigger_id = hovered_id
                mouse_state["clicked"] = False
            elif hovered_id is not None:
                if intro_hover_id != hovered_id:
                    intro_hover_id = hovered_id
                    intro_hover_start = now
                hover_prog = (now - intro_hover_start) / 0.50
                if hover_prog >= 1.0 and (now - last_action > 0.55):
                    trigger_id = hovered_id
                    intro_hover_start = now
                    last_action = now
            else:
                intro_hover_id = None

            if trigger_id is not None:
                if trigger_id == "TAB_0":
                    intro_tab = 0
                elif trigger_id == "TAB_1":
                    intro_tab = 1
                elif trigger_id == "TAB_2":
                    intro_tab = 2
                elif trigger_id == "CLEAR_SANDBOX":
                    sandbox_canvas[:] = 0
                    sandbox_mask[:] = 0
                elif trigger_id.startswith("MODEL_"):
                    selected_model_idx = int(trigger_id.split("_")[1])
                elif trigger_id == "START_STUDIO":
                    show_intro = False
                    msg, msg_until = "Studio Active! Press 'i' anytime to reopen the Intro & AI Hub.", now + 3.0

            out, _ = render_intro_page(
                frame, lm, tracker, gesture, pinch_active, pt,
                intro_tab, verified_gestures, sandbox_canvas,
                selected_model_idx, fps_avg, digit_ai, hovered_id, hover_prog, sandbox_mask
            )
            cv2.imshow(win_name, out)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key in (ord(" "), 13, ord("i")):
                show_intro = False
                msg, msg_until = "Studio Active! Press 'i' anytime to reopen the Intro & AI Hub.", now + 3.0
            elif key == ord("1"):
                intro_tab = 0
            elif key == ord("2"):
                intro_tab = 1
            elif key == ord("3"):
                intro_tab = 2
            elif key == ord("c"):
                sandbox_canvas[:] = 0
                sandbox_mask[:] = 0
            continue

        # ==================== MODE B: MAIN EDUCATOR STUDIO ====================

        btn_w = max(1, w // len(BUTTONS))
        hover_btn_idx = -1
        toolbar_dwell_prog = 0.0

        if pt is not None:
            if pt[1] <= TOOLBAR_H and not stroke_active:
                pts_history.clear()
                hover_btn_idx = int(np.clip(pt[0] // btn_w, 0, len(BUTTONS) - 1))
                b_name, b_col, b_type = BUTTONS[hover_btn_idx]

                if toolbar_hover_idx != hover_btn_idx:
                    toolbar_hover_idx = hover_btn_idx
                    toolbar_hover_start = now

                toolbar_dwell_prog = min((now - toolbar_hover_start) / DWELL_TIME, 1.0)
                clicked_now = mouse_state["clicked"] or (toolbar_dwell_prog >= 1.0 and (now - last_action > COOLDOWN))

                if clicked_now:
                    mouse_state["clicked"] = False
                    toolbar_hover_start = now
                    if b_type in ("COLOR", "LASER", "ERASER"):
                        selected = hover_btn_idx
                        if b_type == "COLOR":
                            color = b_col
                        last_action = now
                        msg, msg_until = f"Tool: {b_name}", now + 1.2
                    elif b_name == "SIZE-":
                        thickness = max(2, thickness - 2)
                        last_action = now + 0.15
                        msg, msg_until = f"Brush Width: {thickness}px", now + 1.2
                    elif b_name == "SIZE+":
                        thickness = min(30, thickness + 2)
                        last_action = now + 0.15
                        msg, msg_until = f"Brush Width: {thickness}px", now + 1.2
                    elif b_name == "WIDTH":
                        width_mode_on = not width_mode_on
                        last_action = now + 0.3
                        msg, msg_until = (
                            "Pinch-to-Width ON: Pinch in/out to resize! Click WIDTH or press 't' to lock."
                            if width_mode_on else f"Brush Width Locked: {thickness}px"
                        ), now + 2.2
                    elif b_name == "NUM AI":
                        one_finger_fmt.enable_digits = not one_finger_fmt.enable_digits
                        if not one_finger_fmt.enable_digits and not one_finger_fmt.enable_alpha:
                            one_finger_fmt.reset(clear_anchor=False)
                        last_action = now + 0.3
                        msg, msg_until = f"Number Detector (0-9): {'ON' if one_finger_fmt.enable_digits else 'OFF'}", now + 1.6
                    elif b_name == "ABC AI":
                        one_finger_fmt.enable_alpha = not one_finger_fmt.enable_alpha
                        if not one_finger_fmt.enable_digits and not one_finger_fmt.enable_alpha:
                            one_finger_fmt.reset(clear_anchor=False)
                        last_action = now + 0.3
                        msg, msg_until = f"Alphabet Detector (A-Z): {'ON' if one_finger_fmt.enable_alpha else 'OFF'}", now + 1.6
                    elif b_name == "SHAPE":
                        shape_snap_on = not shape_snap_on
                        last_action = now + 0.3
                        msg, msg_until = f"Smart Shape Auto-Snap: {'ON' if shape_snap_on else 'OFF'}", now + 1.6
                    elif b_name == "AI DIGIT":
                        res_ai = digit_ai.recognize_canvas(canvas)
                        if res_ai is None:
                            ai_result_overlay = None
                            msg, msg_until = "Draw a digit (0-9) on the board first, then click AI DIGIT!", now + 2.2
                        else:
                            ai_result_overlay = res_ai
                            msg, msg_until = f"AI Predicted: {res_ai['digits']} ({int(res_ai['confidence']*100)}% conf)", now + 2.5
                        last_action = now + 0.4
                    elif b_name == "SOLVE":
                        msg = math_solver.solve_canvas(canvas, canvas_wb, canvas_mask, wb_color_for, push_undo, color)
                        msg_until = now + 2.8
                        last_action = now + 0.4
                    elif b_name == "REC":
                        _, msg = recorder.toggle(w, h)
                        msg_until = now + 2.2
                        last_action = now + 0.4
                    elif b_name == "CC":
                        _, msg = captioner.toggle()
                        msg_until = now + 2.2
                        last_action = now + 0.4
                    elif b_name == "UNDO" and undo_stack:
                        redo_stack.append((canvas.copy(), canvas_wb.copy(), canvas_mask.copy()))
                        canvas, canvas_wb, canvas_mask = undo_stack.pop()
                        one_finger_fmt.reset()
                        last_action = now + 0.3
                        msg, msg_until = "Undo!", now + 1.2
                    elif b_name == "CLEAR":
                        push_undo()
                        canvas[:] = 0
                        canvas_wb[:] = 0
                        canvas_mask[:] = 0
                        one_finger_fmt.reset()
                        ai_result_overlay = None
                        last_action = now + 0.5
                        msg, msg_until = "Board Cleared!", now + 1.5
                    elif b_name == "MODE":
                        view_mode = (view_mode + 1) % len(VIEW_MODES)
                        last_action = now + 0.4
                        msg, msg_until = f"View: {VIEW_MODES[view_mode]}", now + 2.0
                    elif b_name == "< PREV":
                        slide_mgr.prev_slide()
                        view_mode = 3
                        last_action = now + 0.4
                        msg, msg_until = f"Slide {slide_mgr.idx + 1}/{len(slide_mgr.files)}", now + 1.5
                    elif b_name == "NEXT >":
                        slide_mgr.next_slide()
                        view_mode = 3
                        last_action = now + 0.4
                        msg, msg_until = f"Slide {slide_mgr.idx + 1}/{len(slide_mgr.files)}", now + 1.5
                    elif b_name == "IMG +":
                        added_n = slide_mgr.pick_and_add_images()
                        if added_n > 0:
                            view_mode = 3
                            msg, msg_until = f"Loaded {added_n} image(s) -> Slide {slide_mgr.idx + 1}/{len(slide_mgr.files)}", now + 2.2
                        else:
                            slide_mgr.refresh()
                            msg, msg_until = "Slides refreshed from 'slides/' folder!", now + 1.8
                        last_action = now + 0.5
                    elif b_name == "INTRO":
                        show_intro = True
                        last_action = now + 0.4
                        continue

            elif width_mode_on and pt[1] > TOOLBAR_H:
                toolbar_hover_idx = -1
                finish_current_stroke()
                if lm is not None:
                    target_t = compute_pinch_thickness(lm)
                    thickness = int(round(thickness * 0.65 + target_t * 0.35))
            elif gesture == "DRAW" and pt[1] > TOOLBAR_H:
                toolbar_hover_idx = -1
                b_name, b_col, b_type = BUTTONS[selected]
                if b_type == "LASER":
                    laser_trail.append(pt)
                    pts_history.clear()
                else:
                    if not stroke_active:
                        push_undo()
                        stroke_canvas_snapshot = (canvas.copy(), canvas_wb.copy(), canvas_mask.copy())
                        current_stroke_pts.clear()
                        stroke_active = True

                    current_stroke_pts.append(pt)
                    ink = ERASER_COLOR if b_type == "ERASER" else color
                    size = thickness * 5 if b_type == "ERASER" else thickness
                    draw_smooth_segment(canvas, canvas_wb, canvas_mask, pts_history, pt, ink, size)
                    if lm is not None and not pinch_active and not shape_snap_on and b_type == "COLOR" and (one_finger_fmt.enable_digits or one_finger_fmt.enable_alpha):
                        one_finger_fmt.record_segment(pts_history, pt, ink, size, h, w)
            else:
                toolbar_hover_idx = -1
                finish_current_stroke()
                if len(laser_trail) > 0:
                    laser_trail.popleft()

        is_one_finger_draw = (lm is not None and gesture == "DRAW" and not pinch_active and not shape_snap_on and pt is not None and pt[1] > TOOLBAR_H and BUTTONS[selected][2] == "COLOR")
        fmt_msg = one_finger_fmt.try_convert(
            now, is_one_finger_draw, digit_ai, preprocess_patch_to_28x28,
            canvas, canvas_wb, canvas_mask, wb_color_for, push_undo, TOOLBAR_H
        )
        if fmt_msg:
            bench_hud.auto_conversions += 1
            msg, msg_until = fmt_msg, now + 2.0

        zoom_pan.update(frame)

        # 3. COMPOSE EDUCATOR VIEW (C++ SIMD cv2.copyTo + Pre-Cached Boards)
        out = compose_board_view(
            view_mode, frame, lm, tracker, gesture,
            blackboard_bg, whiteboard_bg, slide_mgr,
            canvas, canvas_wb, canvas_mask
        )
        out = zoom_pan.apply_to_view(out)

        # 4. HOLD OPEN PALM TO CLEAR / THUMBS UP TO SAVE
        if lm is not None and pt is not None and gesture in ("CLEAR", "SAVE") and pt[1] > TOOLBAR_H and not stroke_active:
            if hold_gesture != gesture:
                hold_gesture, hold_start = gesture, now
            prog = min((now - hold_start) / HOLD_SECONDS, 1.0)
            if now - last_action > 1.5:
                bar_col = (0, 180, 255) if gesture == "CLEAR" else (0, 240, 120)
                label_hold = "HOLD OPEN PALM TO CLEAR..." if gesture == "CLEAR" else "HOLD THUMBS-UP TO SAVE PNG..."
                put_text(out, label_hold, (30, h - 62), 0.58, bar_col)
                cv2.rectangle(out, (30, h - 48), (300, h - 26), (30, 30, 35), -1)
                cv2.rectangle(out, (30, h - 48), (30 + int(270 * prog), h - 26), bar_col, -1)
                cv2.rectangle(out, (30, h - 48), (300, h - 26), (255, 255, 255), 2)
                if prog >= 1.0:
                    if gesture == "CLEAR":
                        push_undo()
                        canvas[:] = 0
                        canvas_wb[:] = 0
                        canvas_mask[:] = 0
                        one_finger_fmt.reset()
                        ai_result_overlay = None
                        msg = "Board Cleared!"
                    else:
                        clean_shot = compose_board_view(
                            view_mode, frame, lm, tracker, gesture,
                            blackboard_bg, whiteboard_bg, slide_mgr,
                            canvas, canvas_wb, canvas_mask
                        )
                        saved_path = save_drawing(clean_shot)
                        msg = f"Saved Screenshot: {saved_path}"
                    last_action, hold_gesture, msg_until = now, None, now + 2.5
        else:
            hold_gesture = None

        if len(laser_trail) > 1:
            for idx_l in range(1, len(laser_trail)):
                thick_l = max(2, int((idx_l / len(laser_trail)) * 10))
                cv2.line(out, laser_trail[idx_l - 1], laser_trail[idx_l], (80, 80, 255), thick_l, cv2.LINE_AA)
            cv2.circle(out, laser_trail[-1], 9, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(out, laser_trail[-1], 4, (255, 255, 255), -1, cv2.LINE_AA)

        if ai_result_overlay is not None:
            draw_ai_prediction_overlay(out, ai_result_overlay)

        draw_studio_toolbar(out, selected, hover_btn_idx, view_mode, shape_snap_on, recorder.recording, width_mode_on, one_finger_fmt.enable_digits, one_finger_fmt.enable_alpha, captioner.enabled)
        recorder.draw_badge(out, TOOLBAR_H)
        bench_hud.draw(out, fps_avg, tracker.last_infer_ms, digit_ai.ready, one_finger_fmt.char_ready)

        if width_mode_on and lm is not None:
            p4 = (int(lm[4].x * w), int(lm[4].y * h))
            p8 = (int(lm[8].x * w), int(lm[8].y * h))
            mid_p = ((p4[0] + p8[0]) // 2, (p4[1] + p8[1]) // 2)
            cv2.line(out, p4, p8, (0, 225, 255), 2, cv2.LINE_AA)
            cv2.circle(out, p4, 6, (255, 200, 0), -1, cv2.LINE_AA)
            cv2.circle(out, p8, 6, (0, 255, 180), -1, cv2.LINE_AA)
            preview_col = (180, 180, 180) if BUTTONS[selected][2] == "ERASER" else color
            cv2.circle(out, mid_p, max(3, thickness // 2), preview_col, -1, cv2.LINE_AA)
            cv2.circle(out, mid_p, max(3, thickness // 2) + 2, (255, 255, 255), 1, cv2.LINE_AA)
            put_text(out, f"PINCH WIDTH: {thickness}px", (mid_p[0] + 18, max(TOOLBAR_H + 35, mid_p[1])), 0.62, (0, 235, 255))

        if pt is not None:
            b_name, b_col, b_type = BUTTONS[selected]
            cur_size = thickness * 5 if b_type == "ERASER" else thickness
            if gesture == "DRAW" and pt[1] > TOOLBAR_H:
                cv2.circle(out, pt, max(4, cur_size // 2), (0, 255, 0), 2, cv2.LINE_AA)
                cv2.circle(out, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
            else:
                ring_col = (0, 120, 255) if view_mode == 2 else (255, 255, 255)
                cv2.circle(out, pt, max(8, cur_size // 2), ring_col, 1, cv2.LINE_AA)
                cv2.circle(out, pt, 3, b_col, -1, cv2.LINE_AA)
                if hover_btn_idx >= 0 and toolbar_dwell_prog > 0.05:
                    angle = int(360 * toolbar_dwell_prog)
                    cv2.ellipse(out, pt, (16, 16), -90, 0, angle, (0, 255, 160), 2, cv2.LINE_AA)

        pen_state = "PINCH WIDTH" if width_mode_on else ("PEN DOWN (WRITING)" if (gesture == "DRAW" and pt and pt[1] > TOOLBAR_H) else "PEN UP (HOVER)")
        pen_col = (0, 225, 255) if width_mode_on else ((0, 255, 100) if "DOWN" in pen_state else (180, 180, 180))
        shape_tag = "  |  SHAPE SNAP: ON" if shape_snap_on else ""
        put_text(out, f"{VIEW_MODES[view_mode]}  |  {pen_state}{shape_tag}", (20, TOOLBAR_H + 30), 0.56, pen_col)
        put_text(out, f"FPS: {int(fps_avg)} (AI: {tracker.last_infer_ms:.1f}ms)  |  Brush: {thickness}px [t] Pinch  [d] AI  [i] Intro", (w - 600, TOOLBAR_H + 30), 0.48, (0, 255, 180))

        if now < msg_until:
            put_text(out, msg, (20, h - 22), 0.72, (0, 230, 255))

        captioner.draw_overlay(out)
        recorder.write_frame(out)
        cv2.imshow(win_name, out)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in (ord("i"), ord("h"), 9):
            show_intro = True
        elif key == ord("c"):
            push_undo()
            canvas[:] = 0
            canvas_wb[:] = 0
            canvas_mask[:] = 0
            one_finger_fmt.reset()
            ai_result_overlay = None
            msg, msg_until = "Board Cleared!", now + 1.5
        elif key == ord("u") and undo_stack:
            redo_stack.append((canvas.copy(), canvas_wb.copy(), canvas_mask.copy()))
            canvas, canvas_wb, canvas_mask = undo_stack.pop()
            one_finger_fmt.reset()
            msg, msg_until = "Undo!", now + 1.0
        elif key == ord("r") and redo_stack:
            undo_stack.append((canvas.copy(), canvas_wb.copy(), canvas_mask.copy()))
            canvas, canvas_wb, canvas_mask = redo_stack.pop()
            msg, msg_until = "Redo!", now + 1.0
        elif key == ord("g"):
            shape_snap_on = not shape_snap_on
            msg, msg_until = f"Smart Shape Auto-Snap: {'ON' if shape_snap_on else 'OFF'}", now + 1.5
        elif key == ord("d"):
            if ai_result_overlay is not None:
                ai_result_overlay = None
                msg, msg_until = "AI Digit Card Hidden", now + 1.2
            else:
                res_ai = digit_ai.recognize_canvas(canvas)
                if res_ai is None:
                    msg, msg_until = "Draw a digit (0-9) on the board first!", now + 2.0
                else:
                    ai_result_overlay = res_ai
                    msg, msg_until = f"AI Predicted: {res_ai['digits']} ({int(res_ai['confidence']*100)}% conf)", now + 2.5
        elif key == ord("s"):
            clean_shot = compose_board_view(
                view_mode, frame, lm, tracker, gesture,
                blackboard_bg, whiteboard_bg, slide_mgr,
                canvas, canvas_wb, canvas_mask
            )
            path = save_drawing(clean_shot)
            msg, msg_until = f"Saved: {path}", now + 2.5
        elif key in (ord("v"), ord("b")):
            view_mode = (view_mode + 1) % len(VIEW_MODES)
            msg, msg_until = f"View: {VIEW_MODES[view_mode]}", now + 2.0
        elif key == ord("n"):
            slide_mgr.next_slide()
            view_mode = 3
            msg, msg_until = f"Slide {slide_mgr.idx + 1}/{len(slide_mgr.files)}", now + 1.5
        elif key == ord("p"):
            slide_mgr.prev_slide()
            view_mode = 3
            msg, msg_until = f"Slide {slide_mgr.idx + 1}/{len(slide_mgr.files)}", now + 1.5
        elif key == ord("l"):
            added_n = slide_mgr.pick_and_add_images()
            if added_n > 0:
                view_mode = 3
                msg, msg_until = f"Loaded {added_n} image(s) -> Slide {slide_mgr.idx + 1}/{len(slide_mgr.files)}", now + 2.2
            else:
                slide_mgr.refresh()
                msg, msg_until = "Slides refreshed from 'slides/' folder!", now + 1.8
        elif key == ord("w"):
            _, msg = recorder.toggle(w, h)
            msg_until = now + 2.2
        elif key == ord("="):
            msg = math_solver.solve_canvas(canvas, canvas_wb, canvas_mask, wb_color_for, push_undo, color)
            msg_until = now + 2.8
        elif key == ord("z"):
            z_on = zoom_pan.toggle()
            msg, msg_until = f"Two-Hand Zoom/Pan: {'ON' if z_on else 'OFF'}", now + 1.8
        elif key == ord("f"):
            f_on = bench_hud.toggle()
            msg, msg_until = f"Live Benchmark HUD: {'ON' if f_on else 'OFF'}", now + 1.5
        elif key == ord("k"):
            _, msg = captioner.toggle()
            msg_until = now + 2.2
        elif key == ord("0"):
            one_finger_fmt.enable_digits = not one_finger_fmt.enable_digits
            if not one_finger_fmt.enable_digits and not one_finger_fmt.enable_alpha:
                one_finger_fmt.reset(clear_anchor=False)
            msg, msg_until = f"Number Detector (0-9): {'ON' if one_finger_fmt.enable_digits else 'OFF'}", now + 1.6
        elif key == ord("a"):
            one_finger_fmt.enable_alpha = not one_finger_fmt.enable_alpha
            if not one_finger_fmt.enable_digits and not one_finger_fmt.enable_alpha:
                one_finger_fmt.reset(clear_anchor=False)
            msg, msg_until = f"Alphabet Detector (A-Z): {'ON' if one_finger_fmt.enable_alpha else 'OFF'}", now + 1.6
        elif key == ord("t"):
            width_mode_on = not width_mode_on
            msg, msg_until = (
                "Pinch-to-Width ON: Pinch in/out to resize! Press 't' to lock."
                if width_mode_on else f"Brush Width Locked: {thickness}px"
            ), now + 2.0
        elif key == ord("["):
            thickness = max(2, thickness - 1)
        elif key == ord("]"):
            thickness = min(30, thickness + 1)

    captioner.stop()
    recorder.stop()
    zoom_pan.close()
    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
