"""
Step 1: Custom Dataset Collector for Air Draw (Digits 0-9 & Alphabets A-Z)
- Uses ThreadedCamera & Async HandTracker from cam_test.py for ultra-smooth 60+ FPS drawing
- Draw a digit (0-9) or uppercase letter (A-Z) in the air using Index Finger or Precision Pinch.
- Hover over the top-right CLEAR button (or press 'c') to clear, or press 'u' to Undo last stroke.
- Press [0-9] or [Shift + A-Z] on the keyboard to trigger the Confirmation Screen:
    * Shows 28x28 normalized tensor preview + Live AI Ensemble prediction
    * Hold THUMBS UP (1 sec) or press 'y'   -> Confirm & Save to dataset
    * Hold THUMBS DOWN (1 sec) or press 'n' -> Cancel & Discard
"""

import math
import os
import time
import cv2
import numpy as np
from cam_test import (
    AirDigitEnsemble,
    HandTracker,
    SMOOTHING,
    get_fingers,
    is_pinching,
    open_camera,
    put_text,
)

DATASET_DIR = "air_dataset"
IMG_SIZE = 28
HOLD_CONFIRM_SECS = 1.0


# ------------------- Extended Gesture Detection (with Thumbs Down & Pinch) -------------------
def _dist(lm, a, b):
    return math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y)


def classify_collector_gesture(lm, pinch_state=False):
    """Detects DRAW (Index or Pinch), SELECT, CLEAR, THUMBS_UP, THUMBS_DOWN, and PAUSE."""
    idx, mid, ring, pinky, thumb_ext, thumb_up = get_fingers(lm)

    palm = _dist(lm, 0, 9) + 1e-6
    thumb_ext_loose = _dist(lm, 4, 5) > 0.65 * palm
    thumb_down = thumb_ext_loose and (lm[4].y > lm[3].y > lm[2].y) and (lm[4].y > lm[0].y + 0.05)

    fingers_folded = not (idx or mid or ring or pinky)

    if fingers_folded:
        if thumb_up:
            return "THUMBS_UP"
        if thumb_down:
            return "THUMBS_DOWN"
        return "PAUSE"

    if is_pinching(lm, pinch_state) and not (mid and ring and pinky):
        return "DRAW"
    if idx and not mid and not ring and not pinky:
        return "DRAW"
    if idx and mid and not ring and not pinky:
        return "SELECT"
    if idx and mid and ring and pinky:
        return "CLEAR"
    return "IDLE"


# ------------------- Image Processing & Dataset Helpers -------------------
def crop_to_28x28(canvas):
    """Crops the drawn stroke, thickens it slightly, pads it to a square, and resizes to 28x28."""
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > 0)
    if len(xs) < 30:
        return None
    crop = (gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0).astype(np.uint8) * 255
    side = max(crop.shape)
    k = max(3, side // 12)
    crop = cv2.dilate(crop, np.ones((k, k), np.uint8))
    pad = int(side * 0.25)
    sq = np.zeros((side + 2 * pad, side + 2 * pad), np.uint8)
    h, w = crop.shape
    oy, ox = (sq.shape[0] - h) // 2, (sq.shape[1] - w) // 2
    sq[oy:oy + h, ox:ox + w] = crop
    return cv2.resize(sq, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def get_counts():
    counts = {}
    for d in [str(i) for i in range(10)] + [chr(c) for c in range(ord("A"), ord("Z") + 1)]:
        folder = os.path.join(DATASET_DIR, d)
        os.makedirs(folder, exist_ok=True)
        counts[d] = len([f for f in os.listdir(folder) if f.endswith(".png")])
    return counts


def draw_confirmation_modal(out, pending_digit, preview_28x28, gesture, hold_progress, ai_pred_str=""):
    """Draws the semi-transparent confirmation dialog with a 28x28 preview & progress bar."""
    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2
    card_w, card_h = 640, 410
    x0, y0 = cx - card_w // 2, cy - card_h // 2
    x1, y1 = cx + card_w // 2, cy + card_h // 2

    cv2.rectangle(out, (x0, y0), (x1, y1), (32, 34, 42), -1)
    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 255), 3)

    put_text(out, f"Save this drawing as '{pending_digit}'?", (x0 + 45, y0 + 48), 0.88, (0, 255, 255))

    preview_big = cv2.resize(preview_28x28, (140, 140), interpolation=cv2.INTER_NEAREST)
    preview_bgr = cv2.cvtColor(preview_big, cv2.COLOR_GRAY2BGR)
    px, py = cx - 70, y0 + 75
    out[py:py + 140, px:px + 140] = preview_bgr
    cv2.rectangle(out, (px - 2, py - 2), (px + 142, py + 142), (255, 255, 255), 2)

    if ai_pred_str:
        put_text(out, ai_pred_str, (x0 + 130, y0 + 245), 0.60, (120, 255, 180))

    put_text(out, "THUMBS UP   (or press 'y')  -->  CONFIRM & SAVE", (x0 + 55, y0 + 285), 0.66, (0, 255, 100))
    put_text(out, "THUMBS DOWN (or press 'n')  -->  CANCEL & CLEAR", (x0 + 55, y0 + 320), 0.66, (80, 80, 255))
    put_text(out, f"Detected Gesture: {gesture}", (x0 + 180, y0 + 355), 0.63, (220, 220, 220))

    if hold_progress > 0:
        bar_col = (0, 255, 0) if gesture == "THUMBS_UP" else (0, 0, 255)
        bar_x0, bar_y0 = x0 + 65, y0 + 372
        bar_w = int(510 * hold_progress)
        cv2.rectangle(out, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + 16), bar_col, -1)
        cv2.rectangle(out, (bar_x0, bar_y0), (bar_x0 + 510, bar_y0 + 16), (255, 255, 255), 2)


# -------------------------------- Main Loop --------------------------------
def main():
    cap = open_camera(0)
    tracker = HandTracker(async_mode=True)
    digit_ai = AirDigitEnsemble()

    canvas = None
    canvas_mask = None
    undo_stack = []
    prev_pt, smooth_pt = None, None
    pinch_active = False
    stroke_active = False
    counts = get_counts()
    msg, msg_until = "Draw a digit, then press 0-9 to review & save! ('u' = Undo)", time.time() + 5.0

    confirm_mode = False
    pending_digit = None
    pending_sample = None
    pending_ai_str = ""

    hold_gesture = None
    hold_start = 0.0
    last_action = 0.0
    prev_t = time.perf_counter()
    fps_avg = 60.0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        now_p = time.perf_counter()
        dt = now_p - prev_t
        prev_t = now_p
        if dt > 0:
            fps_avg = fps_avg * 0.92 + (1.0 / dt) * 0.08

        # Note: ThreadedCamera already flips frames horizontally, only flip if using raw VideoCapture
        if not hasattr(cap, "frame_id"):
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        if canvas is None or canvas.shape != frame.shape:
            canvas = np.zeros_like(frame)
            canvas_mask = np.zeros((h, w), dtype=np.uint8)
            undo_stack.clear()

        clear_btn_rect = (w - 220, 10, w - 20, 75)

        now = time.time()
        lm = tracker.detect(frame)
        gesture = "NO HAND"
        pt = None

        if lm is not None:
            pinch_active = is_pinching(lm, pinch_active)
            gesture = classify_collector_gesture(lm, pinch_active)
            if pinch_active:
                raw_x = np.clip((lm[8].x * 0.7 + lm[4].x * 0.3) * w, 0, w - 1)
                raw_y = np.clip((lm[8].y * 0.7 + lm[4].y * 0.3) * h, 0, h - 1)
            else:
                raw_x = np.clip(lm[8].x * w, 0, w - 1)
                raw_y = np.clip(lm[8].y * h, 0, h - 1)
            raw = np.array([raw_x, raw_y])
            smooth_pt = raw if smooth_pt is None else smooth_pt * SMOOTHING + raw * (1 - SMOOTHING)
            pt = (int(smooth_pt[0]), int(smooth_pt[1]))
        else:
            prev_pt, smooth_pt = None, None
            stroke_active = False
            hold_gesture = None

        # ==================== MODE 1: NORMAL DRAWING MODE ====================
        if not confirm_mode:
            if lm is not None and pt is not None:
                bx0, by0, bx1, by1 = clear_btn_rect

                if not stroke_active and bx0 <= pt[0] <= bx1 and by0 <= pt[1] <= by1:
                    if now - last_action > 1.0:
                        undo_stack.append((canvas.copy(), canvas_mask.copy()))
                        canvas[:] = 0
                        canvas_mask[:] = 0
                        last_action = now
                        msg, msg_until = "Canvas Cleared!", now + 1.5

                elif gesture == "DRAW" and pt[1] > 85:
                    if not stroke_active:
                        undo_stack.append((canvas.copy(), canvas_mask.copy()))
                        if len(undo_stack) > 15:
                            undo_stack.pop(0)
                        stroke_active = True
                    if prev_pt is None:
                        prev_pt = pt
                    cv2.line(canvas, prev_pt, pt, (0, 255, 255), 10, cv2.LINE_AA)
                    cv2.line(canvas_mask, prev_pt, pt, 255, 10, cv2.LINE_AA)
                    prev_pt = pt
                else:
                    prev_pt = None
                    stroke_active = False

                if gesture == "CLEAR" and (now - last_action > 1.5) and not stroke_active:
                    if hold_gesture != "CLEAR":
                        hold_gesture, hold_start = "CLEAR", now
                    progress = min((now - hold_start) / HOLD_CONFIRM_SECS, 1.0)
                    if progress >= 1.0:
                        undo_stack.append((canvas.copy(), canvas_mask.copy()))
                        canvas[:] = 0
                        canvas_mask[:] = 0
                        last_action = now
                        hold_gesture = None
                        msg, msg_until = "Canvas Cleared!", now + 1.5
                else:
                    hold_gesture = None

        # ==================== MODE 2: CONFIRMATION DIALOG MODE ====================
        else:
            prev_pt = None
            stroke_active = False
            hold_progress = 0.0
            if gesture in ("THUMBS_UP", "THUMBS_DOWN") and (now - last_action > 1.0):
                if hold_gesture != gesture:
                    hold_gesture, hold_start = gesture, now
                hold_progress = min((now - hold_start) / HOLD_CONFIRM_SECS, 1.0)

                if hold_progress >= 1.0:
                    if gesture == "THUMBS_UP":
                        folder = os.path.join(DATASET_DIR, pending_digit)
                        fname = f"sample_{int(time.time() * 1000)}.png"
                        cv2.imwrite(os.path.join(folder, fname), pending_sample)
                        counts[pending_digit] = counts.get(pending_digit, 0) + 1
                        msg = f"CONFIRMED! Saved '{pending_digit}' (Total: {counts[pending_digit]})"
                    else:
                        msg = f"CANCELLED! Discarded '{pending_digit}'"

                    canvas[:] = 0
                    canvas_mask[:] = 0
                    confirm_mode = False
                    pending_digit, pending_sample = None, None
                    hold_gesture = None
                    last_action = now
                    msg_until = now + 2.5
            else:
                hold_gesture = None

        # ==================== COMPOSE UI (FAST C++ SIMD COPY) ====================
        out = frame.copy()
        if lm is not None:
            tracker.draw(out, lm, is_drawing=(gesture == "DRAW"))
        cv2.copyTo(canvas, canvas_mask, out)

        if not confirm_mode and hold_gesture == "CLEAR":
            progress = min((now - hold_start) / HOLD_CONFIRM_SECS, 1.0)
            cv2.rectangle(out, (20, h - 40), (20 + int(280 * progress), h - 20), (0, 165, 255), -1)
            cv2.rectangle(out, (20, h - 40), (300, h - 20), (255, 255, 255), 2)

        cv2.rectangle(out, (0, 0), (w, 85), (30, 30, 30), -1)
        count_str = " | ".join([f"{d}:{counts.get(str(d), 0)}" for d in range(10)])
        alpha_total = sum(counts.get(chr(c), 0) for c in range(ord("A"), ord("Z") + 1))
        put_text(out, f"Draw -> [0-9] or [Shift+A-Z] | [u] Undo | [c] Clear | FPS: {int(fps_avg)}", (15, 32), 0.58, (0, 255, 255))
        put_text(out, f"Digits -> {count_str}  |  A-Z:{alpha_total}", (15, 68), 0.56, (255, 255, 255))

        bx0, by0, bx1, by1 = clear_btn_rect
        cv2.rectangle(out, (bx0, by0), (bx1, by1), (120, 0, 120), -1)
        cv2.rectangle(out, (bx0, by0), (bx1, by1), (255, 255, 255), 2)
        put_text(out, "CLEAR", (bx0 + 52, by0 + 43), 0.85, (255, 255, 255))

        if pt is not None and not confirm_mode:
            cv2.circle(out, pt, 10, (0, 255, 255), -1 if gesture == "DRAW" else 2)

        put_text(out, f"Gesture: {gesture}", (15, 120), 0.75, (255, 255, 255))

        if confirm_mode and pending_sample is not None:
            prog = 0.0
            if hold_gesture in ("THUMBS_UP", "THUMBS_DOWN"):
                prog = min((now - hold_start) / HOLD_CONFIRM_SECS, 1.0)
            draw_confirmation_modal(out, pending_digit, pending_sample, gesture, prog, pending_ai_str)

        if now < msg_until:
            put_text(out, msg, (15, h - 25), 0.8, (0, 255, 120))

        cv2.imshow("Dataset Collector (Press q to quit)", out)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif not confirm_mode:
            if key == ord("c"):
                undo_stack.append((canvas.copy(), canvas_mask.copy()))
                canvas[:] = 0
                canvas_mask[:] = 0
                msg, msg_until = "Canvas Cleared!", now + 1.5
            elif key == ord("u") and undo_stack:
                canvas, canvas_mask = undo_stack.pop()
                msg, msg_until = "Undo Last Stroke!", now + 1.2
            elif (ord("0") <= key <= ord("9")) or (ord("A") <= key <= ord("Z")):
                digit = chr(key)
                sample = crop_to_28x28(canvas)
                if sample is None:
                    msg, msg_until = "Draw something larger first before pressing a key!", now + 2.0
                else:
                    confirm_mode = True
                    pending_digit = digit
                    pending_sample = sample
                    res_ai = digit_ai.recognize_canvas(canvas) if digit.isdigit() else None
                    if res_ai is not None:
                        pending_ai_str = f"Live AI Ensemble sees: '{res_ai['digits']}' ({int(res_ai['confidence']*100)}% conf)"
                    else:
                        pending_ai_str = ""
                    hold_gesture = None
                    last_action = now
        else:
            if key == ord("y"):
                folder = os.path.join(DATASET_DIR, pending_digit)
                fname = f"sample_{int(time.time() * 1000)}.png"
                cv2.imwrite(os.path.join(folder, fname), pending_sample)
                counts[pending_digit] = counts.get(pending_digit, 0) + 1
                canvas[:] = 0
                canvas_mask[:] = 0
                confirm_mode = False
                msg, msg_until = f"CONFIRMED! Saved '{pending_digit}'", now + 2.0
            elif key in (ord("n"), ord("c"), 27):
                canvas[:] = 0
                canvas_mask[:] = 0
                confirm_mode = False
                msg, msg_until = f"CANCELLED! Discarded '{pending_digit}'", now + 2.0

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
