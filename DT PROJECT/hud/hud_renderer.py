"""
Cyberpunk-Style Futuristic HUD (Heads-Up Display) Renderer
Features:
- Alpha-blended neon glowing bounding boxes and corner tech brackets
- Dynamic segmented confidence meters with gradient coloring
- Holographic classification tags and actionable guidance badges
- System telemetry HUD: Real-time FPS, Model status, Resolution, Timecode, Radar
- High-res screenshot notifications and scanline overlays
"""

import cv2
import numpy as np
import time
import datetime
from typing import List, Dict, Any, Tuple, Optional
from hud.config import (
    COLOR_CYBER_CYAN,
    COLOR_CYBER_MAGENTA,
    COLOR_CYBER_YELLOW,
    COLOR_NEON_GREEN,
    COLOR_NEON_RED,
    COLOR_NEON_ORANGE,
    COLOR_TECH_DARK,
    COLOR_TECH_BORDER,
    COLOR_WHITE,
    COLOR_DIM_WHITE,
    RETICLE_CORNER_LENGTH,
    RETICLE_THICKNESS,
    SCANLINE_INTERVAL,
    SCANLINE_OPACITY,
    HUD_ALPHA_GLOW,
    HUD_ALPHA_PANEL,
)
from hud.tracker import TrackedTarget


class CyberHudRenderer:
    """
    Renders high-fidelity cyberpunk visual overlays on video frames.
    """

    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_tech = cv2.FONT_HERSHEY_DUPLEX
        self.notification_msg: Optional[str] = None
        self.notification_expiry: float = 0.0
        self.show_hud = True
        self.show_scanlines = True
        self.radar_angle = 0.0

    def trigger_notification(self, text: str, duration: float = 3.0):
        """
        Displays a glowing HUD notification banner for a specified duration.
        """
        self.notification_msg = text
        self.notification_expiry = time.time() + duration

    def render(
        self,
        frame: np.ndarray,
        targets: List[TrackedTarget],
        fps: float,
        latency_ms: float,
        model_name: str,
        feed_source_label: str = "WEBCAM LIVE"
    ) -> np.ndarray:
        """
        Renders full HUD overlays onto the frame.
        """
        if not self.show_hud:
            return frame

        h, w = frame.shape[:2]
        output = frame.copy()

        # 1. Subtle Cyber Scanlines & Vignette Grid
        if self.show_scanlines:
            output = self._draw_cyber_grid(output)

        # 2. Draw Detected Target Overlays (Glowing boxes, reticles, confidence meters)
        for target in targets:
            output = self._draw_target_hud(output, target)

        # 3. Draw Top Telemetry Bar
        output = self._draw_top_telemetry_bar(output, fps, latency_ms, model_name, feed_source_label)

        # 4. Draw Mini Compass / Bearing Radar (Bottom-Right)
        output = self._draw_radar_widget(output, targets)

        # 5. Draw Bottom Controls & Status Bar
        output = self._draw_bottom_status_bar(output, len(targets))

        # 6. Render Notification Banner (if active)
        if self.notification_msg and time.time() < self.notification_expiry:
            output = self._draw_notification_banner(output)

        return output

    def _draw_target_hud(self, frame: np.ndarray, target: TrackedTarget) -> np.ndarray:
        """
        Renders futuristic glowing bounding box, lock reticle, and dynamic confidence meter.
        """
        x, y, w, h = target.int_bbox
        color = target.color
        conf = target.smoothed_confidence
        h_frame, w_frame = frame.shape[:2]

        # Bound check
        x = max(10, min(x, w_frame - 20))
        y = max(20, min(y, h_frame - 20))
        w = max(20, min(w, w_frame - x - 5))
        h = max(20, min(h, h_frame - y - 5))

        # --- Glowing Outer Bounding Box (Multi-layer Alpha Blend) ---
        overlay = frame.copy()
        glow_radius = 5
        cv2.rectangle(
            overlay,
            (x - glow_radius, y - glow_radius),
            (x + w + glow_radius, y + h + glow_radius),
            color,
            3
        )
        # Inner sharp box
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 1)
        cv2.addWeighted(overlay, HUD_ALPHA_GLOW, frame, 1.0 - HUD_ALPHA_GLOW, 0, frame)

        # --- Cyberpunk Tech Corners (Brackets) ---
        c_len = min(RETICLE_CORNER_LENGTH, w // 3, h // 3)
        th = RETICLE_THICKNESS
        # Top-Left
        cv2.line(frame, (x, y), (x + c_len, y), color, th)
        cv2.line(frame, (x, y), (x, y + c_len), color, th)
        # Top-Right
        cv2.line(frame, (x + w, y), (x + w - c_len, y), color, th)
        cv2.line(frame, (x + w, y), (x + w, y + c_len), color, th)
        # Bottom-Left
        cv2.line(frame, (x, y + h), (x + c_len, y + h), color, th)
        cv2.line(frame, (x, y + h), (x, y + h - c_len), color, th)
        # Bottom-Right
        cv2.line(frame, (x + w, y + h), (x + w - c_len, y + h), color, th)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - c_len), color, th)

        # Center Reticle Crosshair
        cx, cy = x + w // 2, y + h // 2
        r_size = 6
        cv2.line(frame, (cx - r_size, cy), (cx + r_size, cy), color, 1)
        cv2.line(frame, (cx, cy - r_size), (cx, cy + r_size), color, 1)

        # --- Target Identification Card & Confidence Meter Panel ---
        panel_w = max(240, w + 40)
        panel_h = 70
        panel_x = x
        panel_y = y - panel_h - 10

        # Adjust panel positioning if near top or right edges
        if panel_y < 55:
            panel_y = y + h + 10
        if panel_x + panel_w > w_frame - 10:
            panel_x = w_frame - panel_w - 10

        # Draw semi-transparent dark tech backdrop
        p_overlay = frame.copy()
        cv2.rectangle(
            p_overlay,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + panel_h),
            COLOR_TECH_DARK,
            -1
        )
        # Glowing border around info panel
        cv2.rectangle(
            p_overlay,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + panel_h),
            color,
            1
        )
        cv2.addWeighted(p_overlay, HUD_ALPHA_PANEL, frame, 1.0 - HUD_ALPHA_PANEL, 0, frame)

        # Accent tech line on left edge of panel
        cv2.line(frame, (panel_x, panel_y), (panel_x, panel_y + panel_h), color, 3)

        # Class Label & Category
        title_text = f"{target.symbol} {target.label}"
        cv2.putText(frame, title_text, (panel_x + 10, panel_y + 20), self.font_tech, 0.52, COLOR_WHITE, 1, cv2.LINE_AA)

        category_text = f"[{target.category}] // {target.action}"
        cv2.putText(frame, category_text, (panel_x + 10, panel_y + 36), self.font, 0.38, color, 1, cv2.LINE_AA)

        # --- Dynamic Confidence Score Progress Meter ---
        bar_x = panel_x + 10
        bar_y = panel_y + 44
        bar_total_w = panel_w - 75
        bar_h = 10

        # Meter background trough
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_total_w, bar_y + bar_h), (40, 40, 40), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_total_w, bar_y + bar_h), COLOR_TECH_BORDER, 1)

        # Dynamic fill width based on confidence
        fill_w = int(bar_total_w * np.clip(conf, 0.0, 1.0))

        # Meter fill color coding (cyber green for >85%, cyan for >70%, yellow for <70%)
        if conf >= 0.85:
            meter_col = COLOR_NEON_GREEN
        elif conf >= 0.70:
            meter_col = COLOR_CYBER_CYAN
        else:
            meter_col = COLOR_CYBER_YELLOW

        if fill_w > 0:
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), meter_col, -1)

            # Segmented notch ticks on meter for cyber look
            num_segments = 8
            for seg in range(1, num_segments):
                seg_x = bar_x + int((bar_total_w / num_segments) * seg)
                cv2.line(frame, (seg_x, bar_y), (seg_x, bar_y + bar_h), (20, 20, 20), 1)

        # Percentage Text Badge
        pct_text = f"{conf * 100.0:.1f}%"
        cv2.putText(frame, pct_text, (bar_x + bar_total_w + 8, bar_y + 9), self.font_tech, 0.42, meter_col, 1, cv2.LINE_AA)

        # Bottom Sub-metrics (Track ID & Lock Duration)
        meta_str = f"TRK#{target.track_id:02d} | LOCK {target.lock_duration:.1f}s | {target.latency_ms:.1f}ms"
        cv2.putText(frame, meta_str, (panel_x + 10, panel_y + 64), self.font, 0.35, COLOR_DIM_WHITE, 1, cv2.LINE_AA)

        return frame

    def _draw_top_telemetry_bar(
        self,
        frame: np.ndarray,
        fps: float,
        latency_ms: float,
        model_name: str,
        feed_source_label: str
    ) -> np.ndarray:
        """
        Renders the top cyberpunk telemetry bar.
        """
        h_frame, w_frame = frame.shape[:2]
        bar_h = 42

        # Semi-transparent dark header overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w_frame, bar_h), COLOR_TECH_DARK, -1)
        # Glowing cyan boundary line
        cv2.line(overlay, (0, bar_h), (w_frame, bar_h), COLOR_CYBER_CYAN, 2)
        cv2.line(overlay, (0, bar_h + 3), (w_frame, bar_h + 3), COLOR_CYBER_MAGENTA, 1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        # Left: App Brand & Status
        brand_txt = "ANTIGRAVITY // CYBER-TRAFFIC HUD"
        cv2.putText(frame, brand_txt, (18, 22), self.font_tech, 0.58, COLOR_CYBER_CYAN, 1, cv2.LINE_AA)

        status_tag = f"LIVE // {feed_source_label}"
        cv2.circle(frame, (330, 18), 4, COLOR_NEON_GREEN, -1)
        cv2.putText(frame, status_tag, (342, 22), self.font, 0.40, COLOR_NEON_GREEN, 1, cv2.LINE_AA)

        # Center: Active Model & Latency
        model_tag = f"ENGINE: {model_name}"
        cv2.putText(frame, model_tag, (w_frame // 2 - 130, 22), self.font, 0.42, COLOR_WHITE, 1, cv2.LINE_AA)

        # Right: FPS Counter, Resolution, Timestamp
        fps_col = COLOR_NEON_GREEN if fps >= 25 else (COLOR_CYBER_YELLOW if fps >= 15 else COLOR_NEON_RED)
        fps_text = f"FPS: {fps:04.1f}"
        cv2.putText(frame, fps_text, (w_frame - 310, 22), self.font_tech, 0.52, fps_col, 1, cv2.LINE_AA)

        res_text = f"{w_frame}x{h_frame}"
        cv2.putText(frame, res_text, (w_frame - 200, 22), self.font, 0.42, COLOR_DIM_WHITE, 1, cv2.LINE_AA)

        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, now_str, (w_frame - 90, 22), self.font_tech, 0.48, COLOR_CYBER_YELLOW, 1, cv2.LINE_AA)

        return frame

    def _draw_radar_widget(self, frame: np.ndarray, targets: List[TrackedTarget]) -> np.ndarray:
        """
        Renders a glowing radar scanner in the bottom-right corner.
        """
        h_frame, w_frame = frame.shape[:2]
        center = (w_frame - 75, h_frame - 80)
        radius = 42

        # Dark circular background
        overlay = frame.copy()
        cv2.circle(overlay, center, radius, COLOR_TECH_DARK, -1)
        cv2.circle(overlay, center, radius, COLOR_CYBER_CYAN, 1)
        cv2.circle(overlay, center, radius // 2, COLOR_TECH_BORDER, 1)
        cv2.line(overlay, (center[0] - radius, center[1]), (center[0] + radius, center[1]), COLOR_TECH_BORDER, 1)
        cv2.line(overlay, (center[0], center[1] - radius), (center[0], center[1] + radius), COLOR_TECH_BORDER, 1)

        # Rotating scanner beam
        self.radar_angle = (self.radar_angle + 6.0) % 360.0
        rad = np.radians(self.radar_angle)
        beam_x = int(center[0] + radius * np.cos(rad))
        beam_y = int(center[1] + radius * np.sin(rad))
        cv2.line(overlay, center, (beam_x, beam_y), COLOR_NEON_GREEN, 1)

        cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)

        # Plot detected targets as blips on radar
        for target in targets:
            tx, ty, tw, th = target.int_bbox
            # Map target (tx, ty) relative to frame center to radar coordinates
            norm_x = (tx + tw // 2 - w_frame / 2.0) / (w_frame / 2.0)
            norm_y = (ty + th // 2 - h_frame / 2.0) / (h_frame / 2.0)

            blip_x = int(center[0] + norm_x * (radius - 8))
            blip_y = int(center[1] + norm_y * (radius - 8))
            cv2.circle(frame, (blip_x, blip_y), 3, target.color, -1)

        cv2.putText(frame, "RADAR", (center[0] - 18, center[1] + radius + 14), self.font, 0.32, COLOR_CYBER_CYAN, 1, cv2.LINE_AA)

        return frame

    def _draw_bottom_status_bar(self, frame: np.ndarray, target_count: int) -> np.ndarray:
        """
        Renders technical control bar and shortcuts at the bottom.
        """
        h_frame, w_frame = frame.shape[:2]
        bar_h = 32
        bar_y = h_frame - bar_h

        # Overlay panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, bar_y), (w_frame, h_frame), COLOR_TECH_DARK, -1)
        cv2.line(overlay, (0, bar_y), (w_frame, bar_y), COLOR_CYBER_MAGENTA, 1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        # Target lock counter
        target_str = f"LOCKS: {target_count:02d} ACTIVE"
        cv2.putText(frame, target_str, (18, h_frame - 11), self.font_tech, 0.42, COLOR_CYBER_YELLOW, 1, cv2.LINE_AA)

        # Controls reference guide
        controls = "[Q] QUIT  |  [S] SNAPSHOT  |  [H] TOGGLE HUD  |  [C] CAM/SIM SWITCH  |  [M] MASK VIEW"
        cv2.putText(frame, controls, (180, h_frame - 11), self.font, 0.38, COLOR_DIM_WHITE, 1, cv2.LINE_AA)

        # Antigravity badge
        cv2.putText(frame, "CORE // v2.4", (w_frame - 200, h_frame - 11), self.font, 0.35, COLOR_CYBER_CYAN, 1, cv2.LINE_AA)

        return frame

    def _draw_notification_banner(self, frame: np.ndarray) -> np.ndarray:
        """
        Renders a glowing notification pill at the top-center of the screen.
        """
        h_frame, w_frame = frame.shape[:2]
        text = self.notification_msg or ""

        (text_w, text_h), _ = cv2.getTextSize(text, self.font_tech, 0.52, 1)
        box_w = text_w + 50
        box_h = 38
        box_x = (w_frame - box_w) // 2
        box_y = 55

        overlay = frame.copy()
        cv2.rectangle(overlay, (box_x, box_y), (box_x + box_w, box_y + box_h), (10, 30, 20), -1)
        cv2.rectangle(overlay, (box_x, box_y), (box_x + box_w, box_y + box_h), COLOR_NEON_GREEN, 2)
        cv2.addWeighted(overlay, 0.90, frame, 0.10, 0, frame)

        # Checkmark icon / prefix
        cv2.circle(frame, (box_x + 20, box_y + box_h // 2), 5, COLOR_NEON_GREEN, -1)
        cv2.putText(
            frame,
            text,
            (box_x + 36, box_y + box_h // 2 + 5),
            self.font_tech,
            0.50,
            COLOR_WHITE,
            1,
            cv2.LINE_AA
        )

        return frame

    def _draw_cyber_grid(self, frame: np.ndarray) -> np.ndarray:
        """
        Applies subtle holographic horizontal scanline bands.
        """
        # Efficient vector scanline darkening
        frame[::SCANLINE_INTERVAL, :, :] = (frame[::SCANLINE_INTERVAL, :, :].astype(np.float32) * 0.90).astype(np.uint8)
        return frame
