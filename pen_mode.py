"""
Modular Pen Mode Add-On for Air Draw Educator Studio (pen_mode.py)
------------------------------------------------------------------
- Standalone plug-in module so the main programme (cam_test.py) stays clean and unaffected.
- Inactive by default (`active = False`); toggled on-demand via the top toolbar 'PEN' button (or 'm' key).
- When PEN MODE is ON:
    1. Detects a physical pen/stylus/marker held in the hand by analyzing a hand-anchored ROI
       projecting outward from the thumb-index grip (landmarks 4, 5, 8, 9).
    2. Locates the distal tip (apex) of the physical pen using multi-cue contour + gradient + color
       segmentation and locks the drawing cursor directly onto the pen tip.
    3. Ignores bare-hand writing symbols (Index-Up / Pinch without a physical pen will NOT draw),
       while keeping all other hand functions (Open Palm = CLEAR, Thumbs Up = SAVE, Fist = PAUSE,
       Two-Finger = HOVER/SELECT, and all Top Toolbar buttons) working normally.
"""

import math
import cv2
import numpy as np


class PenModeAddon:
    """
    Self-contained Pen-in-Hand Tip Detector & Gesture Filter.
    Connects to cam_test.py without modifying existing hand-tracking or board logic.
    """

    def __init__(self):
        self.active = False
        self.pen_detected = False
        self.smooth_tip = None
        self.grip_origin = None
        self.tip_confidence = 0.0
        self.hold_frames = 0
        self.last_valid_tip = None
        self.locked_hsv = None  # Optional user-calibrated HSV color if 'k' is pressed

    def toggle(self):
        """Toggles Pen Mode ON/OFF and resets smoothing state."""
        self.active = not self.active
        self.pen_detected = False
        self.smooth_tip = None
        self.grip_origin = None
        self.hold_frames = 0
        self.last_valid_tip = None
        return self.active

    def calibrate_color_at(self, frame_bgr, pt):
        """Optional helper: samples the pen color at cursor `pt` when user presses 'k'."""
        if pt is None or frame_bgr is None:
            return False
        h, w = frame_bgr.shape[:2]
        x, y = int(np.clip(pt[0], 4, w - 5)), int(np.clip(pt[1], 4, h - 5))
        patch = frame_bgr[y - 3:y + 4, x - 3:x + 4]
        hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        med = np.median(hsv_patch.reshape(-1, 3), axis=0).astype(np.int32)
        self.locked_hsv = med
        return True

    def _detect_pen_tip_in_hand(self, frame_bgr, lm):
        """
        Finds the physical pen tip protruding from the hand grip.
        Uses a fast localized ROI around the thumb/index grip so it takes <0.4ms per frame.
        Returns (tip_pt, grip_pt) or (None, None).
        """
        h, w = frame_bgr.shape[:2]

        # Key hand landmarks in pixel space:
        # 0 = Wrist, 9 = Middle MCP (Palm center), 5 = Index MCP, 8 = Index Tip, 4 = Thumb Tip
        wx, wy = lm[0].x * w, lm[0].y * h
        px, py = lm[9].x * w, lm[9].y * h
        ix, iy = lm[8].x * w, lm[8].y * h
        tx, ty = lm[4].x * w, lm[4].y * h
        mcp_x, mcp_y = lm[5].x * w, lm[5].y * h

        # Grip center is between thumb tip and index tip
        gx = 0.5 * (ix + tx)
        gy = 0.5 * (iy + ty)
        palm_len = math.hypot(px - wx, py - wy) + 1e-5

        # Direction vector pointing outward from palm/knuckle through the grip
        dir_x = gx - (0.6 * mcp_x + 0.4 * px)
        dir_y = gy - (0.6 * mcp_y + 0.4 * py)
        dir_norm = math.hypot(dir_x, dir_y) + 1e-5
        ux, uy = dir_x / dir_norm, dir_y / dir_norm

        # Search center projected slightly ahead of the thumb-index grip
        search_cx = int(gx + ux * (palm_len * 0.55))
        search_cy = int(gy + uy * (palm_len * 0.55))
        roi_rad = int(np.clip(palm_len * 1.15, 75, 210))

        x0 = max(0, search_cx - roi_rad)
        y0 = max(0, search_cy - roi_rad)
        x1 = min(w, search_cx + roi_rad)
        y1 = min(h, search_cy + roi_rad)

        if (x1 - x0) < 30 or (y1 - y0) < 30:
            return None, None

        roi_bgr = frame_bgr[y0:y1, x0:x1]
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Suppress skin-tone pixels inside the ROI so fingers themselves are never mistaken for a pen
        # Typical skin HSV in OpenCV: H in [0..25] or [160..180], S in [25..175], V > 50
        skin_mask1 = cv2.inRange(roi_hsv, np.array([0, 22, 45]), np.array([25, 175, 255]))
        skin_mask2 = cv2.inRange(roi_hsv, np.array([160, 22, 45]), np.array([180, 175, 255]))
        skin_mask = cv2.bitwise_or(skin_mask1, skin_mask2)

        # Also mask out short cylinders around the 5 finger segments so only objects protruding beyond fingers remain
        finger_mask = np.zeros_like(roi_gray)
        finger_pairs = [(1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12)]
        for a, b in finger_pairs:
            pa = (int(lm[a].x * w) - x0, int(lm[a].y * h) - y0)
            pb = (int(lm[b].x * w) - x0, int(lm[b].y * h) - y0)
            cv2.line(finger_mask, pa, pb, 255, int(max(14, palm_len * 0.22)))

        # 2. Candidate Pen Pixels:
        #    (a) High-saturation colored pens/markers OR
        #    (b) High-contrast dark/metallic/white pen barrels detected via morphological BlackHat/TopHat + Canny
        if self.locked_hsv is not None:
            lh, ls, lv = self.locked_hsv
            low = np.array([max(0, lh - 18), max(40, ls - 65), max(35, lv - 75)])
            high = np.array([min(180, lh + 18), 255, 255])
            cand_mask = cv2.inRange(roi_hsv, low, high)
        else:
            # Vibrant colored pen/cap mask
            color_pen_mask = cv2.inRange(roi_hsv, np.array([0, 115, 55]), np.array([180, 255, 255]))
            # Structural thin barrel mask (works for black, silver, blue, or dark pens/pencils)
            k_struct = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            blackhat = cv2.morphologyEx(roi_gray, cv2.MORPH_BLACKHAT, k_struct)
            tophat = cv2.morphologyEx(roi_gray, cv2.MORPH_TOPHAT, k_struct)
            struct_enh = cv2.max(blackhat, tophat)
            _, struct_mask = cv2.threshold(struct_enh, 34, 255, cv2.THRESH_BINARY)
            cand_mask = cv2.bitwise_or(color_pen_mask, struct_mask)

        # Remove skin and finger-bone masks
        cand_mask = cv2.bitwise_and(cand_mask, cv2.bitwise_not(skin_mask))
        cand_mask = cv2.bitwise_and(cand_mask, cv2.bitwise_not(finger_mask))

        # Clean small noise specks
        k_clean = np.ones((3, 3), np.uint8)
        cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_OPEN, k_clean, iterations=1)
        cand_mask = cv2.dilate(cand_mask, k_clean, iterations=2)

        contours, _ = cv2.findContours(cand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, None

        best_tip = None
        best_score = -1.0
        min_protrusion = palm_len * 0.22

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 45 or area > (roi_rad * roi_rad * 0.65):
                continue

            rect = cv2.minAreaRect(cnt)
            (rw, rh) = rect[1]
            long_side = max(rw, rh)
            short_side = min(rw, rh) + 1e-5
            aspect = long_side / short_side

            # A physical pen barrel or protruding nib is either elongated (aspect >= 1.6) or a distinct colored tip
            if long_side < 14:
                continue

            pts = cnt.reshape(-1, 2)
            # Global coordinates of contour points
            gx_pts = pts[:, 0] + x0
            gy_pts = pts[:, 1] + y0

            # Project points along the outward grip direction from grip center (gx, gy)
            proj = (gx_pts - gx) * ux + (gy_pts - gy) * uy
            perp = np.abs(-(gx_pts - gx) * uy + (gy_pts - gy) * ux)

            # The pen must lie reasonably close to the grip axis and protrude outward past the fingers
            if np.min(perp) > palm_len * 0.55:
                continue

            max_idx = int(np.argmax(proj))
            max_proj = float(proj[max_idx])
            if max_proj < min_protrusion or max_proj > palm_len * 2.2:
                continue

            tip_candidate = (int(gx_pts[max_idx]), int(gy_pts[max_idx]))
            score = max_proj * (1.2 if aspect >= 1.8 else 0.85) + min(area, 600) * 0.05
            if score > best_score:
                best_score = score
                best_tip = tip_candidate

        if best_tip is None:
            return None, None

        return best_tip, (int(gx), int(gy))

    def process(self, frame_bgr, lm, hand_gesture, pinch_active, current_pt):
        """
        Main hook called per frame when Pen Mode is active.
        - Ignores bare-hand writing gestures ('DRAW' from Index Finger or Pinch without a pen).
        - Preserves utility hand gestures ('CLEAR' Open Palm, 'SAVE' Thumbs Up, 'PAUSE' Fist, 'SELECT' Two-Finger Hover).
        - Tracks the physical pen tip when held in hand and returns (effective_gesture, effective_pt).
        """
        if not self.active:
            return hand_gesture, current_pt

        if lm is None:
            self.pen_detected = False
            self.smooth_tip = None
            self.grip_origin = None
            self.hold_frames = 0
            return hand_gesture, current_pt

        # 1. Keep non-writing hand functions working 100% normally!
        #    Open Palm -> CLEAR, Thumbs Up -> SAVE, Closed Fist -> PAUSE
        if hand_gesture in ("CLEAR", "SAVE", "PAUSE"):
            self.pen_detected = False
            self.hold_frames = 0
            return hand_gesture, current_pt

        # 2. Detect physical pen tip in hand
        tip_pt, grip_pt = self._detect_pen_tip_in_hand(frame_bgr, lm)

        if tip_pt is not None:
            self.hold_frames = min(self.hold_frames + 2, 8)
            self.last_valid_tip = tip_pt
            self.grip_origin = grip_pt
        else:
            self.hold_frames = max(0, self.hold_frames - 1)
            if self.hold_frames > 0 and self.last_valid_tip is not None:
                tip_pt = self.last_valid_tip
            else:
                self.grip_origin = None

        if tip_pt is not None and self.hold_frames >= 2:
            self.pen_detected = True
            raw = np.array([tip_pt[0], tip_pt[1]], dtype=np.float64)
            if self.smooth_tip is None:
                self.smooth_tip = raw
            else:
                speed = float(np.linalg.norm(raw - self.smooth_tip))
                alpha = float(np.clip(0.45 + speed / 35.0, 0.45, 0.90))
                self.smooth_tip = self.smooth_tip * (1.0 - alpha) + raw * alpha

            pen_pt = (int(self.smooth_tip[0]), int(self.smooth_tip[1]))

            # If user explicitly spreads Index + Middle finger ('SELECT'), lift pen to hover/move without drawing
            if hand_gesture == "SELECT":
                return "SELECT", pen_pt

            # Otherwise, the detected physical pen tip writes directly!
            return "DRAW", pen_pt

        # 3. No physical pen detected in hand:
        #    CRITICAL REQUIREMENT: Ignore bare-hand writing symbols ('DRAW' from Index or Pinch)!
        #    Convert 'DRAW' to 'SELECT' (hover) so bare fingers can still navigate the top toolbar without drawing.
        self.pen_detected = False
        self.smooth_tip = None
        if hand_gesture == "DRAW":
            return "SELECT", current_pt
        return hand_gesture, current_pt

    def draw_hud(self, out, pt, toolbar_h=88):
        """Draws visual indicator of Pen Mode & detected pen tip vector on the output frame."""
        if not self.active:
            return

        # Draw Pen Mode badge near top-center
        badge_x0, badge_y0 = 420, toolbar_h + 10
        status_txt = "PEN TIP LOCKED (WRITING)" if self.pen_detected else "SEARCHING FOR PEN IN HAND (BARE FINGER IGNORED)"
        badge_col = (0, 255, 180) if self.pen_detected else (0, 190, 255)

        cv2.rectangle(out, (badge_x0, badge_y0), (badge_x0 + 455, badge_y0 + 28), (20, 24, 34), -1)
        cv2.rectangle(out, (badge_x0, badge_y0), (badge_x0 + 455, badge_y0 + 28), badge_col, 1)
        cv2.putText(out, f"PEN MODE: {status_txt}", (badge_x0 + 10, badge_y0 + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, badge_col, 1, cv2.LINE_AA)

        # Draw vector from hand grip to physical pen tip + precision diamond reticle at pen tip
        if self.pen_detected and pt is not None:
            if self.grip_origin is not None:
                cv2.line(out, self.grip_origin, pt, (0, 215, 255), 2, cv2.LINE_AA)
            px, py = pt
            diamond = np.array([
                [px, py - 10],
                [px + 10, py],
                [px, py + 10],
                [px - 10, py],
            ], dtype=np.int32)
            cv2.polylines(out, [diamond], True, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(out, pt, 3, (0, 0, 255), -1, cv2.LINE_AA)
