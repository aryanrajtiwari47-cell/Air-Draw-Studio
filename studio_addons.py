"""
Modular Studio Add-Ons for Air Draw Educator Studio (studio_addons.py)
----------------------------------------------------------------------
All add-ons are self-contained and optional so core cam_test.py stays fast and safe:
  1. LectureRecorder      : Record full annotated board + PiP webcam sessions to MP4 ('REC' / 'w' key)
  2. import_pdf_slides    : Auto-convert PDF files in 'slides/' into PNG slides on macOS/Python
  3. MathEquationSolver   : Recognize air-drawn math expressions (0-9, +, -, *, /) and write '= answer' ('SOLVE' / '=' key)
  4. TwoHandZoomPan       : Optional 2-hand pinch zoom (1.0x-2.5x) & pan ('z' key, lazy-loaded)
  5. BenchmarkHUD         : Live FPS, AI latency & model telemetry overlay ('f' key)
"""

from datetime import datetime
import math
import os
import re
import subprocess
import threading
import time

import cv2
import mediapipe as mp
import numpy as np

try:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False


# -------------------- 1. Lecture Video Recorder (MP4) --------------------
class LectureRecorder:
    def __init__(self, out_dir="saved_recordings", fps=30.0):
        self.out_dir = out_dir
        self.fps = fps
        self.recording = False
        self.writer = None
        self.out_path = None
        self.start_time = 0.0
        self.frame_count = 0

    def toggle(self, w, h):
        if not self.recording:
            os.makedirs(self.out_dir, exist_ok=True)
            self.out_path = os.path.join(self.out_dir, f"lecture_{datetime.now():%Y%m%d_%H%M%S}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(self.out_path, fourcc, self.fps, (w, h))
            if not self.writer.isOpened():
                self.writer = None
                return False, "Could not start MP4 recorder"
            self.recording = True
            self.start_time = time.time()
            self.frame_count = 0
            return True, f"Recording started: {self.out_path}"
        else:
            self.stop()
            return False, f"Saved Lecture Video: {self.out_path}"

    def write_frame(self, frame_bgr):
        if self.recording and self.writer is not None:
            self.writer.write(frame_bgr)
            self.frame_count += 1

    def draw_badge(self, out, toolbar_h=88):
        if not self.recording:
            return
        elapsed = int(time.time() - self.start_time)
        mm, ss = divmod(elapsed, 60)
        bx0, by0 = 20, toolbar_h + 44
        cv2.rectangle(out, (bx0, by0), (bx0 + 135, by0 + 28), (25, 25, 35), -1)
        cv2.rectangle(out, (bx0, by0), (bx0 + 135, by0 + 28), (60, 60, 255), 1)
        if int(time.time() * 2) % 2 == 0:
            cv2.circle(out, (bx0 + 16, by0 + 14), 6, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(out, f"REC {mm:02d}:{ss:02d}", (bx0 + 30, by0 + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    def stop(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.recording = False


# -------------------- 2. PDF Slide Auto-Loader --------------------
def import_pdf_slides(slides_dir, width, height):
    """
    Converts any .pdf files dropped into `slides_dir` into PNG slide images
    if they haven't been extracted yet. Uses PyMuPDF (fitz) if installed,
    or macOS native `sips` / `qlmanage` with zero extra dependencies.
    """
    if not os.path.isdir(slides_dir):
        return 0
    created = 0
    for fn in sorted(os.listdir(slides_dir)):
        if not fn.lower().endswith(".pdf"):
            continue
        pdf_path = os.path.join(slides_dir, fn)
        stem = os.path.splitext(fn)[0]
        marker_png = os.path.join(slides_dir, f"{stem}_page_01.png")
        if os.path.exists(marker_png):
            continue

        # Method A: PyMuPDF (multi-page)
        try:
            import fitz  # type: ignore
            doc = fitz.open(pdf_path)
            for idx, page in enumerate(doc, start=1):
                pix = page.get_pixmap(dpi=150)
                out_png = os.path.join(slides_dir, f"{stem}_page_{idx:02d}.png")
                pix.save(out_png)
                created += 1
            doc.close()
            continue
        except Exception:
            pass

        # Method B: macOS native `sips` fallback
        try:
            subprocess.run(
                ["sips", "-s", "format", "png", pdf_path, "--out", marker_png],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            if os.path.exists(marker_png):
                created += 1
        except Exception:
            pass
    return created


# -------------------- 3. Air-Written Math Equation Solver --------------------
MATH_CLASSES = [str(d) for d in range(10)] + ["+", "-", "*"]


class MathEquationSolver:
    """
    Lightweight add-on classifier for digits (0-9) + operators (+, -, *)
    that parses air-drawn arithmetic expressions and renders '= <result>' cleanly on the board.
    """

    def __init__(self, async_train=True):
        self.ready = False
        self.scaler = None
        self.pca = None
        self.svm = None
        if SKLEARN_OK:
            if async_train:
                threading.Thread(target=self._train, daemon=True).start()
            else:
                self._train()

    @staticmethod
    def _prep_28x28(gray_patch):
        ys, xs = np.where(gray_patch > 0)
        if len(xs) < 10:
            return None
        crop = (gray_patch[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0).astype(np.uint8) * 255
        side = max(crop.shape)
        if side < 6:
            return None
        k = max(2, side // 14)
        crop = cv2.dilate(crop, np.ones((k, k), np.uint8))
        pad = int(side * 0.25)
        sq = np.zeros((side + 2 * pad, side + 2 * pad), np.uint8)
        h, w = crop.shape
        oy, ox = (sq.shape[0] - h) // 2, (sq.shape[1] - w) // 2
        sq[oy:oy + h, ox:ox + w] = crop
        return cv2.resize(sq, (28, 28), interpolation=cv2.INTER_AREA)

    def _train(self):
        X, y = [], []
        fonts = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX]
        rng = np.random.default_rng(7)
        for cls_idx, sym in enumerate(MATH_CLASSES):
            for font in fonts:
                for scale in (1.5, 1.9, 2.2):
                    for thick in (3, 5, 7):
                        for angle in (-10, 0, 10):
                            img = np.zeros((84, 84), dtype=np.uint8)
                            (tw, th), _ = cv2.getTextSize(sym, font, scale, thick)
                            ox = (84 - tw) // 2 + int(rng.integers(-3, 4))
                            oy = (84 + th) // 2 + int(rng.integers(-3, 4))
                            cv2.putText(img, sym, (ox, oy), font, scale, 255, thick, cv2.LINE_AA)
                            if angle != 0:
                                M = cv2.getRotationMatrix2D((42, 42), angle, 1.0)
                                img = cv2.warpAffine(img, M, (84, 84))
                            p = self._prep_28x28(img)
                            if p is not None:
                                X.append(p.flatten().astype(np.float32) / 255.0)
                                y.append(cls_idx)

        X_arr = np.array(X, dtype=np.float32)
        y_arr = np.array(y, dtype=np.int32)
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X_arr)
        pca = PCA(n_components=48, random_state=42)
        X_pca = pca.fit_transform(X_sc)
        svm = SVC(kernel="rbf", C=5.0, probability=True, random_state=42)
        svm.fit(X_pca, y_arr)

        self.scaler = scaler
        self.pca = pca
        self.svm = svm
        self.ready = True

    @staticmethod
    def _safe_eval_expr(expr_str):
        """Evaluates simple integer arithmetic like '12+8' or '9*4' safely without arbitrary eval."""
        cleaned = expr_str.replace(" ", "")
        m = re.fullmatch(r"(\d+)([+\-*])(\d+)", cleaned)
        if not m:
            return None
        a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        return None

    def solve_canvas(self, canvas, canvas_wb, canvas_mask, wb_color_fn, push_undo_fn, active_color=(120, 255, 180)):
        """Recognizes a math expression on the canvas and appends '= <result>' to the right."""
        if not self.ready:
            return "Math Solver still warming up..."
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        kernel = np.ones((14, 10), np.uint8)
        merged = cv2.dilate(thresh, kernel, iterations=1)
        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h > 400 and max(w, h) > 22:
                boxes.append((x, y, w, h))
        if len(boxes) < 3:
            return "Write an expression like '12 + 8' first, then click SOLVE!"

        boxes.sort(key=lambda b: b[0])
        boxes = boxes[:10]

        expr = ""
        for (x, y, w, h) in boxes:
            # Fast geometric check for '-' (very wide, very short)
            if w > 2.2 * max(h, 1) and h < 42:
                expr += "-"
                continue
            roi = thresh[y:y + h, x:x + w]
            p28 = self._prep_28x28(roi)
            if p28 is None:
                continue
            vec = (p28.flatten().astype(np.float32) / 255.0).reshape(1, -1)
            vec_pca = self.pca.transform(self.scaler.transform(vec))
            probs = self.svm.predict_proba(vec_pca)[0]
            expr += MATH_CLASSES[int(np.argmax(probs))]

        ans = self._safe_eval_expr(expr)
        if ans is None:
            return f"Detected '{expr}' (write format: A + B, A - B, or A * B)"

        push_undo_fn()
        last_x, last_y, last_w, last_h = boxes[-1]
        med_h = int(np.median([b[3] for b in boxes]))
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = max(1.1, min(120, max(44, med_h)) / 22.0)
        thick = max(3, int(round(font_scale * 1.8)))
        ans_text = f"= {ans}"
        tx = min(canvas.shape[1] - 180, last_x + last_w + 22)
        ty = int(np.median([b[1] + b[3] for b in boxes]))

        wb_col = wb_color_fn(active_color)
        cv2.putText(canvas, ans_text, (tx, ty), font, font_scale, active_color, thick, cv2.LINE_AA)
        if canvas_wb is not None:
            cv2.putText(canvas_wb, ans_text, (tx, ty), font, font_scale, wb_col, thick, cv2.LINE_AA)
        if canvas_mask is not None:
            cv2.putText(canvas_mask, ans_text, (tx, ty), font, font_scale, 255, thick, cv2.LINE_AA)

        return f"Solved: {expr} = {ans}"


# -------------------- 4. Two-Hand Zoom & Pan (Optional Toggle) --------------------
class TwoHandZoomPan:
    """
    Lazy-loaded 2-hand zoom & pan add-on ('z' key).
    When OFF (default), consumes 0 CPU/FPS. When ON, pinching both hands zooms/pans the board view.
    """

    def __init__(self):
        self.active = False
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.prev_dist = None
        self.prev_mid = None
        self.hands2 = None

    def toggle(self):
        self.active = not self.active
        self.prev_dist = None
        self.prev_mid = None
        if not self.active:
            self.zoom = 1.0
            self.pan_x = 0.0
            self.pan_y = 0.0
        elif self.hands2 is None and hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            try:
                self.hands2 = mp.solutions.hands.Hands(
                    max_num_hands=2,
                    model_complexity=0,
                    min_detection_confidence=0.60,
                    min_tracking_confidence=0.60,
                )
            except Exception:
                self.hands2 = None
        return self.active

    def update(self, frame_bgr):
        if not self.active or self.hands2 is None:
            return
        small = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_NEAREST)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        res = self.hands2.process(rgb)
        if not res.multi_hand_landmarks or len(res.multi_hand_landmarks) < 2:
            self.prev_dist = None
            self.prev_mid = None
            return

        h, w = frame_bgr.shape[:2]
        lm1 = res.multi_hand_landmarks[0].landmark
        lm2 = res.multi_hand_landmarks[1].landmark
        p1 = (lm1[8].x * w, lm1[8].y * h)
        p2 = (lm2[8].x * w, lm2[8].y * h)
        dist = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        mid = ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)

        if self.prev_dist is not None and self.prev_dist > 20:
            scale_delta = dist / self.prev_dist
            self.zoom = float(np.clip(self.zoom * scale_delta, 1.0, 2.5))
            if self.zoom > 1.02 and self.prev_mid is not None:
                self.pan_x = float(np.clip(self.pan_x + (mid[0] - self.prev_mid[0]), -w * 0.35, w * 0.35))
                self.pan_y = float(np.clip(self.pan_y + (mid[1] - self.prev_mid[1]), -h * 0.35, h * 0.35))
            else:
                self.pan_x, self.pan_y = 0.0, 0.0

        self.prev_dist = dist
        self.prev_mid = mid

    def apply_to_view(self, out_bgr):
        if not self.active or self.zoom <= 1.02:
            return out_bgr
        h, w = out_bgr.shape[:2]
        cx, cy = w * 0.5, h * 0.5
        M = np.array([
            [self.zoom, 0.0, (1.0 - self.zoom) * cx + self.pan_x],
            [0.0, self.zoom, (1.0 - self.zoom) * cy + self.pan_y],
        ], dtype=np.float32)
        return cv2.warpAffine(out_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def close(self):
        if self.hands2 is not None:
            self.hands2.close()


# -------------------- 5. Live Performance & Model Benchmark HUD --------------------
class BenchmarkHUD:
    """Toggleable live telemetry overlay ('f' key) for presentation demos."""

    def __init__(self):
        self.visible = False
        self.min_fps = 999.0
        self.max_fps = 0.0
        self.auto_conversions = 0

    def toggle(self):
        self.visible = not self.visible
        if self.visible:
            self.min_fps = 999.0
            self.max_fps = 0.0
        return self.visible

    def record_fps(self, fps_val):
        if 1.0 < fps_val < 1000.0:
            self.min_fps = min(self.min_fps, fps_val)
            self.max_fps = max(self.max_fps, fps_val)

    def draw(self, out, fps_avg, infer_ms, digit_ready, char_ready):
        if not self.visible:
            return
        h, w = out.shape[:2]
        x0, y0 = w - 340, 130
        x1, y1 = w - 20, 295
        cv2.rectangle(out, (x0, y0), (x1, y1), (18, 20, 28), -1)
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 225, 255), 1)

        lines = [
            "LIVE BENCHMARK TELEMETRY [f]",
            f"Avg FPS      : {int(fps_avg)} FPS",
            f"Min / Max FPS: {int(min(self.min_fps, fps_avg))} / {int(max(self.max_fps, fps_avg))}",
            f"MediaPipe AI : {infer_ms:.1f} ms (Async)",
            f"Digit ML     : {'Ready' if digit_ready else 'Loading'}",
            f"A-Z + 0-9 ML : {'Ready' if char_ready else 'Loading'}",
            f"Auto-Formatted: {self.auto_conversions} times",
        ]
        for idx, txt in enumerate(lines):
            col = (0, 225, 255) if idx == 0 else (180, 255, 200)
            cv2.putText(out, txt, (x0 + 12, y0 + 22 + idx * 21),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
