"""
Real-time Image Preprocessing, Multi-Spectral Color Extraction, and ROI Localization
Supports all traffic sign color palettes: Red, Yellow, Blue, Green, Orange, and High-Contrast Structures.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Any
from hud.config import (
    MIN_CONTOUR_AREA,
    MAX_CONTOUR_AREA,
    NMS_IOU_THRESHOLD
)


class TrafficSignDetector:
    """
    High-speed multi-stage computer vision detector:
    1. Illumination normalization with CLAHE in LAB space
    2. Multi-spectral dual-space color segmentation (HSV + normalized RGB) for:
       - RED (Stop signs, Speed limit borders, Yield borders, No Entry)
       - YELLOW / AMBER (Warning signs, Caution diamonds, Yield cores)
       - BLUE (Mandatory direction signs, Roundabouts, Pedestrian crossings, Parking)
       - GREEN (Traffic light go, Highway navigation guides)
       - ORANGE (Roadwork and construction zone signs)
    3. Structural geometry analysis (circularity, polygon DP vertex approximation, aspect ratio)
    4. Non-Maximum Suppression (NMS) for clean ROI localization
    """

    def __init__(self):
        # CLAHE for dynamic lighting compensation
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self.morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self.morph_close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def preprocess_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Preprocesses frame into grayscale CLAHE enhanced image and color-saliency masks.
        Returns: (gray_enhanced, color_mask, salient_edges)
        """
        # Convert to LAB for luminance equalization
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_eq = self.clahe.apply(l)
        enhanced_bgr = cv2.cvtColor(cv2.merge((l_eq, a, b)), cv2.COLOR_LAB2BGR)
        gray = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2GRAY)

        # Multi-color masks
        masks = self._get_color_masks(frame)
        color_mask = masks["ALL"]

        # Canny edge detection on enhanced luminance
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 45, 150)
        salient_edges = cv2.bitwise_or(edges, color_mask)

        return gray, color_mask, salient_edges

    def _get_color_masks(self, frame: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extracts robust color masks combining HSV and RGB color spaces.
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        b_ch, g_ch, r_ch = cv2.split(frame.astype(np.float32))

        # 1. RED MASK (Wraps in HSV + verified in RGB)
        hsv_r1 = cv2.inRange(hsv, np.array([0, 45, 40]), np.array([14, 255, 255]))
        hsv_r2 = cv2.inRange(hsv, np.array([160, 45, 40]), np.array([180, 255, 255]))
        hsv_red = cv2.bitwise_or(hsv_r1, hsv_r2)
        rgb_red = ((r_ch > 80) & (r_ch > g_ch * 1.18) & (r_ch > b_ch * 1.18)).astype(np.uint8) * 255
        mask_red = cv2.bitwise_or(hsv_red, rgb_red)

        # 2. YELLOW / AMBER MASK
        hsv_yel = cv2.inRange(hsv, np.array([14, 70, 70]), np.array([36, 255, 255]))
        rgb_yel = ((r_ch > 100) & (g_ch > 90) & (b_ch < 100) & (abs(r_ch - g_ch) < 70)).astype(np.uint8) * 255
        mask_yellow = cv2.bitwise_or(hsv_yel, rgb_yel)

        # 3. BLUE MASK (Mandatory & Info signs)
        hsv_blu = cv2.inRange(hsv, np.array([96, 75, 50]), np.array([132, 255, 255]))
        rgb_blu = ((b_ch > 90) & (b_ch > r_ch * 1.20) & (b_ch > g_ch * 1.10)).astype(np.uint8) * 255
        mask_blue = cv2.bitwise_or(hsv_blu, rgb_blu)

        # 4. GREEN MASK (Traffic Light Green & Guide signs)
        hsv_grn = cv2.inRange(hsv, np.array([38, 70, 60]), np.array([88, 255, 255]))
        rgb_grn = ((g_ch > 90) & (g_ch > r_ch * 1.20) & (g_ch > b_ch * 1.10)).astype(np.uint8) * 255
        mask_green = cv2.bitwise_or(hsv_grn, rgb_grn)

        # 5. ORANGE MASK (Roadwork / Construction)
        hsv_org = cv2.inRange(hsv, np.array([8, 120, 90]), np.array([22, 255, 255]))
        rgb_org = ((r_ch > 140) & (g_ch > 60) & (g_ch < 150) & (b_ch < 70)).astype(np.uint8) * 255
        mask_orange = cv2.bitwise_or(hsv_org, rgb_org)

        # Combined color mask
        all_mask = cv2.bitwise_or(mask_red, mask_yellow)
        all_mask = cv2.bitwise_or(all_mask, mask_blue)
        all_mask = cv2.bitwise_or(all_mask, mask_green)
        all_mask = cv2.bitwise_or(all_mask, mask_orange)

        return {
            "RED": mask_red,
            "YELLOW": mask_yellow,
            "BLUE": mask_blue,
            "GREEN": mask_green,
            "ORANGE": mask_orange,
            "ALL": all_mask
        }

    def extract_rois(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Locates candidate traffic sign and signal ROIs using structural geometry and color analysis.
        """
        h_frame, w_frame = frame.shape[:2]
        masks = self._get_color_masks(frame)

        channels = [
            ("RED", masks["RED"]),
            ("BLUE", masks["BLUE"]),
            ("YELLOW", masks["YELLOW"]),
            ("GREEN", masks["GREEN"]),
            ("ORANGE", masks["ORANGE"]),
        ]

        candidate_boxes = []

        for color_hint, mask in channels:
            # Clean mask
            cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_kernel)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, self.morph_close_kernel)

            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < MIN_CONTOUR_AREA or area > MAX_CONTOUR_AREA:
                    continue

                x, y, w, h = cv2.boundingRect(cnt)
                if w < 36 or h < 36:
                    continue

                aspect_ratio = float(w) / float(h)
                # Traffic signs have aspect ratio between 0.45 and 2.2
                if not (0.42 <= aspect_ratio <= 2.35):
                    continue

                perimeter = cv2.arcLength(cnt, True)
                if perimeter == 0:
                    continue

                # Convexity filter (discards irregular room clutter / folds)
                hull = cv2.convexHull(cnt)
                hull_area = cv2.contourArea(hull)
                solidity = area / float(hull_area + 1e-5)
                if solidity < 0.50:
                    continue

                circularity = 4.0 * np.pi * (area / (perimeter * perimeter + 1e-5))
                epsilon = 0.032 * perimeter
                approx = cv2.approxPolyDP(cnt, epsilon, True)
                num_vertices = len(approx)

                # Determine structural shape category
                shape_hint = "UNKNOWN"
                if circularity > 0.62:
                    shape_hint = "CIRCLE"
                elif num_vertices == 3 or (0.68 <= aspect_ratio <= 1.35 and circularity < 0.60):
                    shape_hint = "TRIANGLE"
                elif num_vertices == 8 or (0.80 <= aspect_ratio <= 1.25 and circularity >= 0.65):
                    shape_hint = "OCTAGON"
                elif 0.80 <= aspect_ratio <= 1.25 and 0.50 <= circularity < 0.65:
                    shape_hint = "DIAMOND"
                elif aspect_ratio < 0.65:
                    shape_hint = "VERTICAL_BOX"

                # Standard bounding box with 8% context padding
                pad_x = int(w * 0.08)
                pad_y = int(h * 0.08)
                x1 = max(0, x - pad_x)
                y1 = max(0, y - pad_y)
                x2 = min(w_frame, x + w + pad_x)
                y2 = min(h_frame, y + h + pad_y)

                roi_img = frame[y1:y2, x1:x2]
                if roi_img.size == 0 or roi_img.shape[0] < 12 or roi_img.shape[1] < 12:
                    continue

                candidate_boxes.append({
                    "bbox": (x1, y1, x2 - x1, y2 - y1),
                    "area": area,
                    "aspect_ratio": aspect_ratio,
                    "circularity": circularity,
                    "shape_hint": shape_hint,
                    "color_hint": color_hint,
                    "roi": roi_img
                })

        # Apply Non-Maximum Suppression to remove redundant overlapping boxes
        return self._apply_nms(candidate_boxes, NMS_IOU_THRESHOLD)

    def _apply_nms(self, candidates: List[Dict[str, Any]], iou_threshold: float) -> List[Dict[str, Any]]:
        """
        Suppresses redundant overlapping bounding boxes.
        """
        if not candidates:
            return []

        # Sort by area descending
        candidates = sorted(candidates, key=lambda c: c["area"], reverse=True)
        picked = []

        while len(candidates) > 0:
            best = candidates.pop(0)
            picked.append(best)

            remaining = []
            for item in candidates:
                iou = self._calculate_iou(best["bbox"], item["bbox"])
                if iou < iou_threshold:
                    remaining.append(item)
            candidates = remaining

        return picked

    @staticmethod
    def _calculate_iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
        """
        Computes Intersection Over Union between two (x, y, w, h) bounding boxes.
        """
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
        yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

        interWidth = max(0, xB - xA)
        interHeight = max(0, yB - yA)
        interArea = interWidth * interHeight

        boxAArea = boxA[2] * boxA[3]
        boxBArea = boxB[2] * boxB[3]
        unionArea = float(boxAArea + boxBArea - interArea)

        if unionArea <= 0:
            return 0.0

        return interArea / unionArea
