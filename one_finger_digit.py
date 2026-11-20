"""
One-Finger Digit & Alphabet Auto-Formatter (one_finger_digit.py)
----------------------------------------------------------------
- Monitors strokes drawn strictly in One-Finger Index Mode (`gesture == "DRAW" and not pinch_active`).
- Recognizes drawn Digits (0-9) AND Alphabets (A-Z) using a dedicated 36-class ML Ensemble
  (PCA + RBF SVM + Random Forest + Logistic Regression) trained in a background thread.
- Replaces rough hand strokes with crisp, properly typeset characters in the same color & position.
- Preserves spacing & line alignment:
    * Continuous writing (short pauses, close spacing) -> one clean line without gaps (e.g. "123", "ABC")
    * Stopping in between (pausing between chars)     -> aligned on the same line with spaces (e.g. "1 2 3", "A B C")
"""

import os
import threading
import time
import cv2
import numpy as np

try:
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

CHAR_CLASSES = [str(d) for d in range(10)] + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
DATASET_DIR = "air_dataset"


class OneFingerDigitFormatter:
    def __init__(self, settle_seconds=0.85, min_confidence=0.38, async_train=True):
        self.settle_seconds = settle_seconds
        self.min_confidence = min_confidence
        self.enable_digits = True
        self.enable_alpha = True

        self.pending_canvas = None
        self.pending_mask = None
        self.protected_mask = None
        self.has_pending = False
        self.last_draw_time = 0.0
        self.last_color = (255, 210, 0)

        # Tracks the last rendered line so characters drawn after stopping align on the same line with spaces
        self.last_anchor = None  # dict: end_x, baseline_y, y_center, char_h, font_scale, thick, time

        # Dedicated 36-class (0-9 + A-Z) ML Ensemble
        self.char_ready = False
        self.char_scaler = None
        self.char_pca = None
        self.char_models = {}
        self._preprocess_fn = None

        if SKLEARN_AVAILABLE:
            if async_train:
                t = threading.Thread(target=self._train_char_ensemble, daemon=True)
                t.start()
            else:
                self._train_char_ensemble()

    @staticmethod
    def _preprocess_28x28(gray_patch):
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

    def _train_char_ensemble(self):
        X, y = [], []
        fonts = [
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_COMPLEX,
        ]
        rng = np.random.default_rng(42)
        for cls_idx, ch in enumerate(CHAR_CLASSES):
            for font in fonts:
                for scale in (1.55, 1.9, 2.25):
                    for thick in (3, 5, 7):
                        for angle in (-12, 0, 12):
                            img = np.zeros((84, 84), dtype=np.uint8)
                            (tw, th), _ = cv2.getTextSize(ch, font, scale, thick)
                            ox = (84 - tw) // 2 + int(rng.integers(-3, 4))
                            oy = (84 + th) // 2 + int(rng.integers(-3, 4))
                            cv2.putText(img, ch, (ox, oy), font, scale, 255, thick, cv2.LINE_AA)
                            if angle != 0:
                                M = cv2.getRotationMatrix2D((42, 42), angle, 1.0)
                                img = cv2.warpAffine(img, M, (84, 84))
                            patch = self._preprocess_28x28(img)
                            if patch is not None:
                                X.append(patch.flatten().astype(np.float32) / 255.0)
                                y.append(cls_idx)

        # Include user-collected digit (0-9) and alphabet (A-Z) samples from air_dataset/ if present
        if os.path.isdir(DATASET_DIR):
            for cls_idx, ch in enumerate(CHAR_CLASSES):
                folder = os.path.join(DATASET_DIR, ch)
                if not os.path.isdir(folder):
                    continue
                for fn in os.listdir(folder):
                    if fn.endswith(".png"):
                        im = cv2.imread(os.path.join(folder, fn), cv2.IMREAD_GRAYSCALE)
                        if im is not None:
                            im28 = cv2.resize(im, (28, 28), interpolation=cv2.INTER_AREA)
                            vec = im28.flatten().astype(np.float32) / 255.0
                            for _ in range(5):
                                X.append(vec)
                                y.append(cls_idx)

        X_arr = np.array(X, dtype=np.float32)
        y_arr = np.array(y, dtype=np.int32)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_arr)
        pca = PCA(n_components=64, random_state=42)
        X_pca = pca.fit_transform(X_scaled)

        svm = SVC(kernel="rbf", C=5.0, probability=True, random_state=42)
        rf = RandomForestClassifier(n_estimators=90, max_depth=16, random_state=42, n_jobs=-1)
        lr = LogisticRegression(max_iter=350, C=0.6, random_state=42)

        svm.fit(X_pca, y_arr)
        rf.fit(X_arr, y_arr)
        lr.fit(X_pca, y_arr)

        self.char_scaler = scaler
        self.char_pca = pca
        self.char_models = {
            "SVM": (svm, True),
            "RF": (rf, False),
            "LR": (lr, True),
        }
        self.char_ready = True

    def reset(self, clear_anchor=True):
        if self.pending_canvas is not None:
            self.pending_canvas[:] = 0
        if self.pending_mask is not None:
            self.pending_mask[:] = 0
        self.has_pending = False
        self.last_draw_time = 0.0
        if clear_anchor:
            self.last_anchor = None
            if self.protected_mask is not None:
                self.protected_mask[:] = 0

    def ensure_shape(self, h, w):
        if self.pending_canvas is None or self.pending_canvas.shape[:2] != (h, w):
            self.pending_canvas = np.zeros((h, w, 3), dtype=np.uint8)
            self.pending_mask = np.zeros((h, w), dtype=np.uint8)
            self.protected_mask = np.zeros((h, w), dtype=np.uint8)
            self.has_pending = False
            self.last_anchor = None

    def record_segment(self, history_deque, new_pt, ink_col, sz, h, w):
        """Mirrors the current one-finger Bezier stroke onto the pending buffer."""
        self.ensure_shape(h, w)
        self.last_color = ink_col
        self.last_draw_time = time.time()
        self.has_pending = True

        n = len(history_deque)
        if n == 1:
            pt0 = history_deque[0]
            rad = max(2, sz // 2)
            cv2.circle(self.pending_canvas, pt0, rad, ink_col, -1, cv2.LINE_AA)
            cv2.circle(self.pending_mask, pt0, rad, 255, -1, cv2.LINE_AA)
        elif n == 2:
            p0, p1 = history_deque[0], history_deque[1]
            mid1 = ((p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2)
            cv2.line(self.pending_canvas, p0, mid1, ink_col, sz, cv2.LINE_AA)
            cv2.line(self.pending_mask, p0, mid1, 255, sz, cv2.LINE_AA)
        elif n >= 3:
            p0, p1, p2 = history_deque[0], history_deque[1], history_deque[2]
            mid1 = ((p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2)
            mid2 = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            t = np.linspace(0.0, 1.0, 9, dtype=np.float32)
            omt = 1.0 - t
            bx = (omt * omt * mid1[0] + 2.0 * omt * t * p1[0] + t * t * mid2[0]).astype(np.int32)
            by = (omt * omt * mid1[1] + 2.0 * omt * t * p1[1] + t * t * mid2[1]).astype(np.int32)
            curve_pts = np.column_stack((bx, by)).reshape((-1, 1, 2))
            cv2.polylines(self.pending_canvas, [curve_pts], False, ink_col, sz, cv2.LINE_AA)
            cv2.polylines(self.pending_mask, [curve_pts], False, 255, sz, cv2.LINE_AA)

    def _extract_char_boxes(self, thresh):
        """Segments individual digits/letters while merging multi-stroke parts (e.g. A, E, H, T, 4, 5)."""
        kernel = np.ones((18, 12), np.uint8)
        merged = cv2.dilate(thresh, kernel, iterations=1)
        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw_boxes = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h > 650 and max(w, h) > 28 and w < 3.2 * max(h, 1):
                raw_boxes.append([x, y, w, h])
        if not raw_boxes:
            return []

        raw_boxes.sort(key=lambda b: b[0])
        merged_boxes = [raw_boxes[0]]
        for bx, by, bw, bh in raw_boxes[1:]:
            px, py, pw, ph = merged_boxes[-1]
            horiz_overlap = min(px + pw, bx + bw) - max(px, bx)
            vert_gap = max(0, max(py, by) - min(py + ph, by + bh))
            if horiz_overlap > 0.30 * min(pw, bw) and vert_gap < 0.45 * max(ph, bh):
                nx = min(px, bx)
                ny = min(py, by)
                nx2 = max(px + pw, bx + bw)
                ny2 = max(py + ph, by + bh)
                merged_boxes[-1] = [nx, ny, nx2 - nx, ny2 - ny]
            else:
                merged_boxes.append([bx, by, bw, bh])
        return [tuple(b) for b in merged_boxes[:10]]

    def _classify_pending(self, digit_ai, preprocess_fn):
        if self.pending_canvas is None:
            return None
        gray = cv2.cvtColor(self.pending_canvas, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        boxes = self._extract_char_boxes(thresh)
        if not boxes:
            return None

        use_36 = self.char_ready
        if not use_36 and not digit_ai.ready:
            return None
        if not self.enable_digits and not self.enable_alpha:
            return None
        if not use_36 and not self.enable_digits:
            return None

        items = []
        for (x, y, w, h) in boxes:
            roi = thresh[y:y + h, x:x + w]
            patch28 = preprocess_fn(roi)
            if patch28 is None:
                continue
            vec = (patch28.flatten().astype(np.float32) / 255.0).reshape(1, -1)

            if use_36:
                vec_pca = self.char_pca.transform(self.char_scaler.transform(vec))
                avg_probs = np.zeros(len(CHAR_CLASSES), dtype=np.float64)
                for _, (clf, use_pca) in self.char_models.items():
                    inp = vec_pca if use_pca else vec
                    avg_probs += clf.predict_proba(inp)[0]
                avg_probs /= len(self.char_models)

                if self.enable_digits and not self.enable_alpha:
                    sub = avg_probs[:10]
                    best_idx = int(np.argmax(sub))
                    best_ch = CHAR_CLASSES[best_idx]
                    best_conf = float(sub[best_idx] / (np.sum(sub) + 1e-9))
                elif self.enable_alpha and not self.enable_digits:
                    sub = avg_probs[10:]
                    best_idx = 10 + int(np.argmax(sub))
                    best_ch = CHAR_CLASSES[best_idx]
                    best_conf = float(sub[best_idx - 10] / (np.sum(sub) + 1e-9))
                else:
                    best_idx = int(np.argmax(avg_probs))
                    best_ch = CHAR_CLASSES[best_idx]
                    best_conf = float(avg_probs[best_idx])
                items.append({"char": best_ch, "conf": best_conf, "probs": avg_probs, "box": (x, y, w, h)})
            else:
                vec_scaled = digit_ai.scaler.transform(vec)
                avg_probs = np.zeros(10, dtype=np.float64)
                for _, (clf, use_scaled) in digit_ai.models.items():
                    inp = vec_scaled if use_scaled else vec
                    avg_probs += clf.predict_proba(inp)[0]
                avg_probs /= len(digit_ai.models)
                best_d = int(np.argmax(avg_probs))
                best_conf = float(avg_probs[best_d])
                items.append({"char": str(best_d), "conf": best_conf, "probs": avg_probs, "box": (x, y, w, h)})

        if not items:
            return None

        # Context-aware disambiguation for look-alike pairs (0/O, 1/I, 2/Z, 5/S, 8/B)
        if use_36 and self.enable_digits and self.enable_alpha and len(items) >= 2:
            alpha_votes = sum(1 for it in items if it["char"].isalpha())
            digit_votes = sum(1 for it in items if it["char"].isdigit())
            swap_to_alpha = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B"}
            swap_to_digit = {"O": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8"}
            if alpha_votes > digit_votes:
                for it in items:
                    if it["char"] in swap_to_alpha:
                        alt = swap_to_alpha[it["char"]]
                        alt_idx = CHAR_CLASSES.index(alt)
                        if it["probs"][alt_idx] > 0.18:
                            it["char"] = alt
            elif digit_votes > alpha_votes:
                for it in items:
                    if it["char"] in swap_to_digit:
                        alt = swap_to_digit[it["char"]]
                        alt_idx = CHAR_CLASSES.index(alt)
                        if it["probs"][alt_idx] > 0.18:
                            it["char"] = alt

        avg_conf = float(np.mean([it["conf"] for it in items]))
        if avg_conf < self.min_confidence:
            return None
        return items, avg_conf

    def try_convert(self, now, is_drawing_one_finger, digit_ai, preprocess_fn, canvas, canvas_wb, canvas_mask, wb_color_fn, push_undo_fn, toolbar_h=88):
        """
        Checks if the user has paused after drawing with one finger.
        If settled, recognizes the digit(s)/letter(s), erases the rough stroke(s), and renders clean characters
        either continuously ("123" / "ABC") or spaced ("1 2 3" / "A B C") if they stopped in between.
        """
        if (not self.enable_digits and not self.enable_alpha) or not self.has_pending or is_drawing_one_finger:
            return None
        if (now - self.last_draw_time) < self.settle_seconds:
            return None

        res = self._classify_pending(digit_ai, preprocess_fn)
        if res is None:
            self.reset(clear_anchor=False)
            return None

        items, avg_conf = res
        push_undo_fn()

        # Erase ONLY the pending one-finger strokes (never erase previously formatted characters!)
        erase_kernel = np.ones((7, 7), np.uint8)
        erase_mask = cv2.dilate(self.pending_mask, erase_kernel, iterations=1)
        if self.protected_mask is not None:
            erase_mask = cv2.bitwise_and(erase_mask, cv2.bitwise_not(self.protected_mask))
        erase_bool = erase_mask > 0
        canvas[erase_bool] = 0
        if canvas_wb is not None:
            canvas_wb[erase_bool] = 0
        if canvas_mask is not None:
            canvas_mask[erase_bool] = 0

        # Compute baseline & font metrics
        first_x, first_y, first_w, first_h = items[0]["box"]
        med_h = int(np.median([it["box"][3] for it in items]))
        med_w = int(np.median([it["box"][2] for it in items]))
        y_center = first_y + first_h * 0.5

        font = cv2.FONT_HERSHEY_DUPLEX
        same_line_as_prev = False
        if self.last_anchor is not None:
            anc = self.last_anchor
            on_same_row = abs(y_center - anc["y_center"]) < max(45, anc["char_h"] * 0.85)
            to_the_right = first_x > (anc["end_x"] - anc["char_h"] * 0.8)
            not_too_far = (first_x - anc["end_x"]) < max(280, anc["char_h"] * 4.5)
            if on_same_row and to_the_right and not_too_far:
                same_line_as_prev = True

        if same_line_as_prev:
            font_scale = self.last_anchor["font_scale"]
            thick = self.last_anchor["thick"]
            baseline_y = self.last_anchor["baseline_y"]
            char_h = self.last_anchor["char_h"]
            space_w = max(16, int(cv2.getTextSize("A", font, font_scale, thick)[0][0] * 0.45))
            cur_x = self.last_anchor["end_x"] + space_w
        else:
            target_h = max(42, min(140, med_h))
            font_scale = max(1.1, target_h / 22.0)
            thick = max(3, int(round(font_scale * 1.8)))
            (_, th), _ = cv2.getTextSize("A", font, font_scale, thick)
            char_h = th
            baseline_y = max(toolbar_h + th + 12, int(np.median([it["box"][1] + it["box"][3] for it in items])))
            cur_x = first_x

        rendered_text = ""
        col = self.last_color
        wb_col = wb_color_fn(col)
        ref_w = cv2.getTextSize("A", font, font_scale, thick)[0][0]
        tight_gap = max(4, int(ref_w * 0.14))
        space_gap = max(18, int(ref_w * 0.48))

        for idx, it in enumerate(items):
            ch_str = it["char"]
            if idx > 0:
                prev_bx, _, prev_bw, _ = items[idx - 1]["box"]
                bx = it["box"][0]
                spatial_gap = bx - (prev_bx + prev_bw)
                if spatial_gap > max(36, med_w * 0.85):
                    cur_x += space_gap
                    rendered_text += " "
                else:
                    cur_x += tight_gap
            rendered_text += ch_str

            (cw, _), _ = cv2.getTextSize(ch_str, font, font_scale, thick)
            if cur_x + cw > canvas.shape[1] - 20:
                break
            cv2.putText(canvas, ch_str, (cur_x, baseline_y), font, font_scale, col, thick, cv2.LINE_AA)
            if canvas_wb is not None:
                cv2.putText(canvas_wb, ch_str, (cur_x, baseline_y), font, font_scale, wb_col, thick, cv2.LINE_AA)
            if canvas_mask is not None:
                cv2.putText(canvas_mask, ch_str, (cur_x, baseline_y), font, font_scale, 255, thick, cv2.LINE_AA)
            if self.protected_mask is not None:
                cv2.putText(self.protected_mask, ch_str, (cur_x, baseline_y), font, font_scale, 255, thick, cv2.LINE_AA)
            cur_x += cw

        self.last_anchor = {
            "end_x": cur_x,
            "baseline_y": baseline_y,
            "y_center": baseline_y - char_h * 0.5,
            "char_h": char_h,
            "font_scale": font_scale,
            "thick": thick,
            "time": now,
        }
        self.reset(clear_anchor=False)
        return f"Auto-Text: '{rendered_text}' ({int(avg_conf * 100)}%)"
