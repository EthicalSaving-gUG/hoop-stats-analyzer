"""
rim_detector.py
===============
Detects basketball rims/hoops in video frames using computer vision.

Uses a combination of:
  1. Backboard-anchored main-rim verification (edge-split white backboard + dark shooter
     square + red-orange rim beneath) to reject LED scoreboards, wooden walls, and
     small side-wall practice hoops.
  2. Orange/red color contour + Hough circle fallback for synthetic or dark gyms.
  3. Position smoothing across frames (exponential moving average) with confidence
     decay for panning cameras.
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple
from .primitives import Rim, Point2D


class RimDetector:
    """
    Detects basketball rims in video frames using backboard + color + shape analysis.

    The detector maintains a running smoothed position for each rim (left/right)
    to handle frames where the rim is occluded or temporarily out of view.
    """

    def __init__(self, frame_w: int, frame_h: int, smoothing: float = 0.3):
        """
        frame_w, frame_h: video dimensions
        smoothing: EMA factor (0 = no update, 1 = instant update)
        """
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.smoothing = smoothing

        self.min_rim_radius = max(int(frame_w * 0.008), 8)
        self.max_rim_radius = max(int(frame_w * 0.05), 40)

        # Orange/red rim HSV ranges
        self.rim_hsv_lower1 = np.array([0, 80, 80])
        self.rim_hsv_upper1 = np.array([20, 255, 255])
        self.rim_hsv_lower2 = np.array([160, 80, 80])
        self.rim_hsv_upper2 = np.array([180, 255, 255])

        self._left_rim: Optional[Rim] = None
        self._right_rim: Optional[Rim] = None
        self._left_confidence = 0.0
        self._right_confidence = 0.0
        self._left_last_seen = -1
        self._right_last_seen = -1
        self._detection_count = 0

    def detect(self, frame: np.ndarray) -> List[Rim]:
        """
        Detect rims in a single frame.
        Returns a list of Rim primitives (typically 0-2).
        Updates internal smoothed positions.
        """
        candidates = self._find_backboard_anchored_rims(frame)
        if not candidates:
            candidates = self._find_rim_candidates(frame)
        self._update_smoothed(candidates)
        self._detection_count += 1

        result = []
        if self._left_rim is not None:
            result.append(self._left_rim)
        if self._right_rim is not None:
            result.append(self._right_rim)
        return result

    def get_rims(self) -> List[Rim]:
        """Return current best-estimate rim positions."""
        result = []
        if self._left_rim:
            result.append(self._left_rim)
        if self._right_rim:
            result.append(self._right_rim)
        return result

    def get_active_rims(self, min_confidence: float = 0.35, max_stale_calls: int = 5) -> List[Tuple[int, Rim]]:
        """
        Returns [(basket_idx, Rim)] for rims actively visible or recently seen in
        a panning camera, preventing stale opposite-side rims from hijacking focus.
        """
        active = []
        if self._left_rim is not None and self._left_confidence >= min_confidence:
            if self._left_last_seen < 0 or (self._detection_count - self._left_last_seen) <= max_stale_calls:
                active.append((0, self._left_rim))
        if self._right_rim is not None and self._right_confidence >= min_confidence:
            if self._right_last_seen < 0 or (self._detection_count - self._right_last_seen) <= max_stale_calls:
                active.append((1, self._right_rim))
        return active

    # ── Backboard-anchored main-court rim detection ──────────────────────

    def _find_backboard_anchored_rims(self, frame: np.ndarray) -> List[Tuple[float, float, float]]:
        """
        Detects bright rectangular backboards with dark border/shooter's box and
        verifies a red-orange rim beneath the bottom center. Filters out LED
        scoreboards, warm wooden walls, and small side-wall practice hoops.
        """
        if frame is None or frame.size == 0 or self.frame_h < 60 or self.frame_w < 60:
            return []

        upper_h = int(self.frame_h * 0.48)
        roi = frame[:upper_h, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Pure red-orange mask (excludes warm tan/yellow wood walls H=14..25)
        m1 = cv2.inRange(hsv, np.array([0, 110, 65]), np.array([12, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([164, 110, 65]), np.array([180, 255, 255]))
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        rim_mask = cv2.morphologyEx(m1 | m2, cv2.MORPH_CLOSE, k3, iterations=1)

        edges = cv2.Canny(gray, 50, 140)
        edges_d = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        not_edges = cv2.bitwise_not(edges_d)

        min_area = (self.frame_w * self.frame_h) * 0.0018
        max_area = (self.frame_w * self.frame_h) * 0.05
        scored = []
        seen = []

        for v_min in (165, 138):
            white_mask = cv2.inRange(hsv, np.array([0, 0, v_min]), np.array([180, 68, 255]))
            white_split = cv2.bitwise_and(white_mask, not_edges)
            white_split = cv2.morphologyEx(white_split, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
            contours, _ = cv2.findContours(white_split, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area or area > max_area:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                if y < 3 or h < 20 or w < 34:
                    continue
                rect = cv2.minAreaRect(cnt)
                rw, rh = rect[1]
                if rw < 1 or rh < 1:
                    continue
                long_s, short_s = max(rw, rh), min(rw, rh)
                aspect = long_s / short_s
                if not (1.1 <= aspect <= 2.35):
                    continue
                rot_fill = area / max(1.0, rw * rh)
                if rot_fill < 0.55:
                    continue

                pad = 4
                pg = gray[max(0, y - pad):min(upper_h, y + h + pad), max(0, x - pad):min(self.frame_w, x + w + pad)]
                if pg.size == 0 or float(np.mean(pg < 95)) < 0.04:
                    continue

                rx1 = max(0, x + int(w * 0.15))
                rx2 = min(self.frame_w, x + int(w * 0.85))
                ry1 = max(0, y + int(h * 0.55))
                ry2 = min(upper_h, y + int(h * 1.40))
                patch = rim_mask[ry1:ry2, rx1:rx2]
                if patch.size == 0:
                    continue
                ys, xs = np.where(patch > 0)
                if len(xs) < 10:
                    continue

                rcx = float(rx1 + np.median(xs))
                # If a red gym wall is behind the backboard (>500 red px), bias toward top iron ring
                if len(xs) > 500:
                    rcy = float(ry1 + np.percentile(ys, 25))
                else:
                    rcy = float(ry1 + np.median(ys))

                if any(abs(rcx - sx) < 35 and abs(rcy - sy) < 35 for sx, sy in seen):
                    continue
                seen.append((rcx, rcy))
                rim_r = float(max(12.0, min(42.0, long_s * 0.20)))
                score = area * rot_fill * min(3.0, len(xs) / 30.0)
                scored.append((score, rcx, rcy, rim_r))

        if not scored:
            return []

        scored.sort(key=lambda item: item[0], reverse=True)
        return [(cx, cy, r) for _, cx, cy, r in scored[:2]]

    # ── Legacy / dark-background contour + Hough pipeline ────────────────

    def _find_rim_candidates(self, frame: np.ndarray) -> List[Tuple[float, float, float]]:
        """
        Find potential rim circles in the frame using color + shape.
        Returns list of (cx, cy, radius) tuples.
        """
        is_dark_synthetic = float(np.mean(frame)) < 60.0
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if is_dark_synthetic:
            mask1 = cv2.inRange(hsv, self.rim_hsv_lower1, self.rim_hsv_upper1)
            mask2 = cv2.inRange(hsv, self.rim_hsv_lower2, self.rim_hsv_upper2)
            min_y = 0.0
            max_y = self.frame_h * 0.70
            min_r = self.min_rim_radius
            gray_img = None
        else:
            # On lit gym frames, avoid matching warm wood floors/shoes or small wall practice hoops/LED clocks
            mask1 = cv2.inRange(hsv, np.array([0, 125, 75]), np.array([13, 255, 255]))
            mask2 = cv2.inRange(hsv, np.array([164, 125, 75]), np.array([180, 255, 255]))
            min_y = self.frame_h * 0.11
            max_y = self.frame_h * 0.32
            min_r = max(self.min_rim_radius, int(self.frame_w * 0.010))
            gray_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = mask1 | mask2

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 200 or area > (self.frame_w * self.frame_h) * 0.05:
                continue

            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            if radius < min_r or radius > self.max_rim_radius:
                continue

            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            if circularity < 0.2:
                continue

            if cy < min_y or cy > max_y:
                continue

            if gray_img is not None:
                # Reject LED scoreboards/shot clocks inside dark bezels: real rims sit below bright backboards
                ay1 = max(0, int(cy - radius * 2.5))
                ay2 = max(ay1 + 1, int(cy - radius * 0.25))
                ax1 = max(0, int(cx - radius * 1.4))
                ax2 = min(self.frame_w, max(ax1 + 1, int(cx + radius * 1.4)))
                above_patch = gray_img[ay1:ay2, ax1:ax2]
                if above_patch.size > 0:
                    if float(np.mean(above_patch)) < 125.0 or float(np.mean(above_patch < 65)) > 0.40:
                        continue

            candidates.append((float(cx), float(cy), float(radius)))

        if len(candidates) < 2 and is_dark_synthetic:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Only run Hough fallback when scene is non-uniform (avoids work on blank frames)
            if float(gray.std()) > 5.0:
                blur = cv2.GaussianBlur(gray, (9, 9), 2)
                search_regions = [
                    (0, int(self.frame_w * 0.3), 0, int(self.frame_h * 0.6)),
                    (int(self.frame_w * 0.7), self.frame_w, 0, int(self.frame_h * 0.6)),
                ]
                for x1, x2, y1, y2 in search_regions:
                    roi = blur[y1:y2, x1:x2]
                    if roi.size == 0:
                        continue
                    circles = cv2.HoughCircles(
                        roi, cv2.HOUGH_GRADIENT, dp=1.5,
                        minDist=50,
                        param1=100, param2=40,
                        minRadius=self.min_rim_radius,
                        maxRadius=self.max_rim_radius,
                    )
                    if circles is not None:
                        for circle in circles[0]:
                            cx, cy, r = circle
                            cx += x1
                            cy += y1
                            is_new = True
                            for ex_cx, ex_cy, _ in candidates:
                                if abs(cx - ex_cx) < 30 and abs(cy - ex_cy) < 30:
                                    is_new = False
                                    break
                            if is_new:
                                candidates.append((float(cx), float(cy), float(r)))

        return candidates

    def _update_smoothed(self, candidates: List[Tuple[float, float, float]]):
        """Assign candidates to left/right rim and update EMA positions."""
        mid_x = self.frame_w / 2

        left_candidates = [(cx, cy, r) for cx, cy, r in candidates if cx < mid_x]
        right_candidates = [(cx, cy, r) for cx, cy, r in candidates if cx >= mid_x]

        if left_candidates:
            best_left = min(left_candidates, key=lambda c: c[0])
            self._smooth_rim("left", best_left)
            self._left_last_seen = self._detection_count
        else:
            self._left_confidence *= 0.90

        if right_candidates:
            best_right = max(right_candidates, key=lambda c: c[0])
            self._smooth_rim("right", best_right)
            self._right_last_seen = self._detection_count
        else:
            self._right_confidence *= 0.90

    def _smooth_rim(self, side: str, detection: Tuple[float, float, float]):
        """Apply exponential moving average to rim position."""
        cx, cy, r = detection
        alpha = self.smoothing

        if side == "left":
            if self._left_rim is None or self._left_confidence < 0.25:
                self._left_rim = Rim(center=Point2D(cx, cy), radius=r)
                self._left_confidence = 1.0
            else:
                # Jump reset if camera panned > 120px from previous rim
                if abs(self._left_rim.center.x - cx) > 120 or abs(self._left_rim.center.y - cy) > 80:
                    new_cx, new_cy, new_r = cx, cy, r
                else:
                    new_cx = self._left_rim.center.x * (1 - alpha) + cx * alpha
                    new_cy = self._left_rim.center.y * (1 - alpha) + cy * alpha
                    new_r = self._left_rim.radius * (1 - alpha) + r * alpha
                self._left_rim = Rim(center=Point2D(new_cx, new_cy), radius=new_r)
                self._left_confidence = min(1.0, self._left_confidence + 0.15)
        else:
            if self._right_rim is None or self._right_confidence < 0.25:
                self._right_rim = Rim(center=Point2D(cx, cy), radius=r)
                self._right_confidence = 1.0
            else:
                if abs(self._right_rim.center.x - cx) > 120 or abs(self._right_rim.center.y - cy) > 80:
                    new_cx, new_cy, new_r = cx, cy, r
                else:
                    new_cx = self._right_rim.center.x * (1 - alpha) + cx * alpha
                    new_cy = self._right_rim.center.y * (1 - alpha) + cy * alpha
                    new_r = self._right_rim.radius * (1 - alpha) + r * alpha
                self._right_rim = Rim(center=Point2D(new_cx, new_cy), radius=new_r)
                self._right_confidence = min(1.0, self._right_confidence + 0.15)

    @property
    def confidence(self) -> Tuple[float, float]:
        """Return (left_confidence, right_confidence)."""
        return (self._left_confidence, self._right_confidence)

    @property
    def detected(self) -> bool:
        """True if at least one rim has been detected."""
        return self._left_rim is not None or self._right_rim is not None
