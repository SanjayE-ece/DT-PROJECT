"""
Video Stream Handler with Live Webcam Acquisition and Dynamic Simulation Fallback
Supports live camera streaming via cv2.VideoCapture, video files, and photorealistic
synthetic road simulation when camera hardware is unavailable.
"""

import cv2
import numpy as np
import time
import math
from typing import Optional, Tuple
from hud.config import DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT


class SyntheticTrafficSimulator:
    """
    Generates a realistic simulated autonomous vehicle dashcam video feed
    featuring rendered traffic signs and traffic lights with realistic perspective,
    motion, and lighting.
    """

    def __init__(self, width: int = DEFAULT_FRAME_WIDTH, height: int = DEFAULT_FRAME_HEIGHT):
        self.width = width
        self.height = height
        self.frame_count = 0
        self.traffic_light_state = "RED"
        self.light_timer = 0

    def generate_frame(self) -> np.ndarray:
        """
        Synthesizes a realistic road driving frame with dynamic traffic signs.
        """
        self.frame_count += 1
        t = self.frame_count * 0.04
        w, h = self.width, self.height

        # Create sky and asphalt road background
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        # Sky gradient (realistic atmospheric gradient with natural saturation)
        for y in range(int(h * 0.52)):
            blend = y / (h * 0.52)
            r = int(115 + blend * 25)
            g = int(125 + blend * 25)
            b = int(140 + blend * 25)
            frame[y, :] = (b, g, r)

        # Distant urban skyline silhouettes
        horizon_y = int(h * 0.52)
        cv2.rectangle(frame, (0, horizon_y - 25), (w, horizon_y), (40, 35, 30), -1)

        # Asphalt Road (Perspective Trapezoid)
        road_pts = np.array([
            [int(w * 0.44), horizon_y],
            [int(w * 0.56), horizon_y],
            [int(w * 0.95), h],
            [int(w * 0.05), h]
        ], np.int32)
        cv2.fillPoly(frame, [road_pts], (42, 42, 44))

        # Lane markings (dashed centerline moving towards camera)
        dash_offset = int((self.frame_count * 9) % 80)
        for d in range(-80, h - horizon_y + 80, 75):
            curr_y = horizon_y + d + dash_offset
            if horizon_y < curr_y < h:
                scale = (curr_y - horizon_y) / float(h - horizon_y)
                lw = max(2, int(10 * scale))
                lh = max(6, int(35 * scale))
                cx = int(w * 0.50)
                cv2.rectangle(frame, (cx - lw // 2, curr_y), (cx + lw // 2, curr_y + lh), (220, 220, 220), -1)

        # Roadside barriers / curb
        cv2.line(frame, (int(w * 0.44), horizon_y), (int(w * 0.05), h), (200, 180, 50), 3)
        cv2.line(frame, (int(w * 0.56), horizon_y), (int(w * 0.95), h), (200, 180, 50), 3)

        # Update traffic light cycle (Red -> Green -> Yellow -> Red)
        self.light_timer += 1
        if self.light_timer < 100:
            self.traffic_light_state = "RED"
        elif self.light_timer < 200:
            self.traffic_light_state = "GREEN"
        elif self.light_timer < 250:
            self.traffic_light_state = "YELLOW"
        else:
            self.light_timer = 0

        # Draw roadside scenery and structures
        # 1. Traffic Light Gantry on Right side
        tl_x = int(w * 0.82)
        tl_y = int(h * 0.28)
        self._draw_traffic_light(frame, tl_x, tl_y, self.traffic_light_state)

        # 2. Approaching Traffic Signs (Oscillates or moves along road)
        phase = (self.frame_count % 360) / 360.0
        # Sign 1: STOP Sign on roadside pole (left side)
        stop_scale = 0.75 + 0.15 * math.sin(t * 0.8)
        self._draw_stop_sign(frame, int(w * 0.15), int(h * 0.42), size=int(105 * stop_scale))

        # Sign 2: SPEED LIMIT 50 or 80 sign (overhead / right lane)
        speed_scale = 0.85 + 0.10 * math.cos(t * 0.7)
        if (self.frame_count // 200) % 2 == 0:
            self._draw_speed_limit_sign(frame, int(w * 0.65), int(h * 0.32), 50, size=int(95 * speed_scale))
        else:
            self._draw_yield_sign(frame, int(w * 0.65), int(h * 0.34), size=int(100 * speed_scale))

        # Sign 3: Mandatory Turn Right sign
        if (self.frame_count // 180) % 3 == 0:
            self._draw_blue_turn_sign(frame, int(w * 0.35), int(h * 0.36), size=75)

        return frame

    def _draw_traffic_light(self, frame: np.ndarray, x: int, y: int, state: str):
        """Draws realistic 3-lamp vertical traffic light."""
        bw, bh = 48, 126
        # Pole
        cv2.line(frame, (x + bw // 2, y + bh), (x + bw // 2, y + bh + 140), (70, 70, 75), 6)
        # Housing box
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (22, 22, 26), -1)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (80, 80, 85), 2)

        lamp_r = 13
        cx = x + bw // 2
        cy1 = y + 23
        cy2 = y + bh // 2
        cy3 = y + bh - 23

        # Red lamp
        red_color = (30, 30, 255) if state == "RED" else (15, 15, 60)
        cv2.circle(frame, (cx, cy1), lamp_r, red_color, -1)
        if state == "RED":
            cv2.circle(frame, (cx, cy1), lamp_r + 4, (60, 60, 255), 2)

        # Yellow lamp
        yel_color = (0, 220, 255) if state == "YELLOW" else (0, 60, 70)
        cv2.circle(frame, (cx, cy2), lamp_r, yel_color, -1)
        if state == "YELLOW":
            cv2.circle(frame, (cx, cy2), lamp_r + 4, (0, 220, 255), 2)

        # Green lamp
        grn_color = (60, 255, 60) if state == "GREEN" else (15, 60, 15)
        cv2.circle(frame, (cx, cy3), lamp_r, grn_color, -1)
        if state == "GREEN":
            cv2.circle(frame, (cx, cy3), lamp_r + 4, (60, 255, 60), 2)

    def _draw_stop_sign(self, frame: np.ndarray, cx: int, cy: int, size: int = 90):
        """Draws realistic octagonal STOP sign."""
        # Pole
        cv2.line(frame, (cx, cy + size // 2), (cx, cy + size // 2 + 160), (120, 120, 125), 6)

        r = size // 2
        pts = []
        for i in range(8):
            angle = i * (2 * np.pi / 8) + (np.pi / 8)
            px = int(cx + r * np.cos(angle))
            py = int(cy + r * np.sin(angle))
            pts.append([px, py])
        poly = np.array(pts, np.int32)

        # Outer red octagon
        cv2.fillPoly(frame, [poly], (25, 25, 225))
        # White inner border
        r_inner = int(r * 0.90)
        inner_pts = []
        for i in range(8):
            angle = i * (2 * np.pi / 8) + (np.pi / 8)
            px = int(cx + r_inner * np.cos(angle))
            py = int(cy + r_inner * np.sin(angle))
            inner_pts.append([px, py])
        cv2.polylines(frame, [np.array(inner_pts, np.int32)], True, (245, 245, 245), 3)

        # STOP text
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = size / 115.0
        text = "STOP"
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, 2)
        cv2.putText(frame, text, (cx - tw // 2, cy + th // 2), font, font_scale, (255, 255, 255), 2, cv2.LINE_AA)

    def _draw_speed_limit_sign(self, frame: np.ndarray, cx: int, cy: int, speed: int = 50, size: int = 90):
        """Draws realistic circular speed limit sign with red border and black digits."""
        r = size // 2
        # Pole
        cv2.line(frame, (cx, cy + r), (cx, cy + r + 130), (120, 120, 125), 5)
        # Red outer circle
        cv2.circle(frame, (cx, cy), r, (25, 25, 225), -1)
        # White interior circle
        cv2.circle(frame, (cx, cy), int(r * 0.76), (245, 245, 245), -1)

        # Black digits
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = size / 95.0
        text = str(speed)
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, 3)
        cv2.putText(frame, text, (cx - tw // 2, cy + th // 2), font, font_scale, (15, 15, 15), 3, cv2.LINE_AA)

    def _draw_yield_sign(self, frame: np.ndarray, cx: int, cy: int, size: int = 95):
        """Draws realistic inverted triangular YIELD sign."""
        r = size // 2
        cv2.line(frame, (cx, cy + r), (cx, cy + r + 130), (120, 120, 125), 5)

        p1 = (cx - r, cy - int(r * 0.7))
        p2 = (cx + r, cy - int(r * 0.7))
        p3 = (cx, cy + r)
        outer_triangle = np.array([p1, p2, p3], np.int32)
        cv2.fillPoly(frame, [outer_triangle], (25, 25, 225))

        # Inner white/yellow triangle
        inner_r = int(r * 0.70)
        ip1 = (cx - inner_r, cy - int(inner_r * 0.65))
        ip2 = (cx + inner_r, cy - int(inner_r * 0.65))
        ip3 = (cx, cy + int(inner_r * 0.85))
        inner_triangle = np.array([ip1, ip2, ip3], np.int32)
        cv2.fillPoly(frame, [inner_triangle], (245, 245, 245))

    def _draw_blue_turn_sign(self, frame: np.ndarray, cx: int, cy: int, size: int = 75):
        """Draws mandatory blue circular sign with white arrow."""
        r = size // 2
        cv2.line(frame, (cx, cy + r), (cx, cy + r + 110), (120, 120, 125), 5)
        cv2.circle(frame, (cx, cy), r, (220, 75, 10), -1)  # Deep blue
        cv2.circle(frame, (cx, cy), int(r * 0.92), (255, 255, 255), 2)

        # Arrow points right
        arr_p1 = (cx - 14, cy)
        arr_p2 = (cx + 14, cy)
        cv2.arrowedLine(frame, arr_p1, arr_p2, (255, 255, 255), 4, tipLength=0.45)


class CameraStream:
    """
    Manages live camera capture or synthetic simulation fallback.
    """

    def __init__(self, camera_index: int = 0, target_width: int = DEFAULT_FRAME_WIDTH, target_height: int = DEFAULT_FRAME_HEIGHT):
        self.camera_index = camera_index
        self.target_width = target_width
        self.target_height = target_height

        self.cap: Optional[cv2.VideoCapture] = None
        self.is_synthetic = False
        self.simulator = SyntheticTrafficSimulator(target_width, target_height)

        self._init_camera()

    def _init_camera(self):
        """Attempts to open physical webcam; falls back to synthetic feed if unavailable."""
        print(f"[CameraStream] Probing camera index {self.camera_index}...")
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            if self.cap.isOpened():
                # Configure resolution
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)

                ret, test_frame = self.cap.read()
                if ret and test_frame is not None and test_frame.size > 0:
                    print(f"[CameraStream] Physical camera connected: {test_frame.shape[1]}x{test_frame.shape[0]}")
                    self.is_synthetic = False
                    return
        except Exception as e:
            print(f"[CameraStream] Camera probe exception: {e}")

        # Fallback to high-definition simulation
        print("[CameraStream] Physical webcam not available or occupied.")
        print("[CameraStream] Activating high-fidelity Synthetic Traffic Simulation stream.")
        if self.cap:
            self.cap.release()
            self.cap = None
        self.is_synthetic = True

    def toggle_source(self):
        """Toggles between physical webcam and synthetic simulation."""
        if self.is_synthetic:
            print("[CameraStream] Switching to physical webcam...")
            self.is_synthetic = False
            self._init_camera()
        else:
            print("[CameraStream] Switching to synthetic road simulator...")
            if self.cap:
                self.cap.release()
                self.cap = None
            self.is_synthetic = True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Retrieves next video frame.
        """
        if self.is_synthetic:
            frame = self.simulator.generate_frame()
            return True, frame

        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                # Resize if needed
                if frame.shape[1] != self.target_width or frame.shape[0] != self.target_height:
                    frame = cv2.resize(frame, (self.target_width, self.target_height))
                return True, frame

        # If live read failed, revert to synthetic
        self.is_synthetic = True
        return True, self.simulator.generate_frame()

    @property
    def source_label(self) -> str:
        return "SYNTHETIC SIMULATOR" if self.is_synthetic else f"CAM#{self.camera_index} LIVE"

    def release(self):
        """Releases video capture hardware."""
        if self.cap:
            self.cap.release()
            self.cap = None
        print("[CameraStream] Video capture released.")
