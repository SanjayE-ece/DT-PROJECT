"""
Cyberpunk AI Traffic Sign & Signal Analysis Web Application & Localhost Prototype
Provides a real-time web streaming dashboard accessible from any browser at http://localhost:8080
Zero-dependency architecture powered by Python's built-in multi-threaded HTTP server.
"""

import os
import sys
import time
import json
import cv2
import threading
import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from urllib.parse import urlparse, parse_qs

from hud.camera_stream import CameraStream
from hud.detector import TrafficSignDetector
from hud.inference_engine import TrafficSignInferenceEngine
from hud.tracker import TrafficSignTracker
from hud.hud_renderer import CyberHudRenderer
from hud.config import SCREENSHOTS_DIR, DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Handles requests in separate threads for uninterrupted video streaming."""
    daemon_threads = True


class VideoPipeline:
    """Manages the background computer vision & HUD processing loop."""
    def __init__(self, camera_id: int = 0, width: int = DEFAULT_FRAME_WIDTH, height: int = DEFAULT_FRAME_HEIGHT):
        self.stream = CameraStream(camera_index=camera_id, target_width=width, target_height=height)
        self.detector = TrafficSignDetector()
        self.inference = TrafficSignInferenceEngine()
        self.tracker = TrafficSignTracker()
        self.renderer = CyberHudRenderer()

        self.width = width
        self.height = height
        self.show_mask_view = False

        self.lock = threading.Lock()
        self.latest_encoded_frame = None
        self.latest_telemetry = {}
        self.running = True

        self.worker_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.worker_thread.start()

    def _process_loop(self):
        fps_history = []
        prev_time = time.time()

        while self.running:
            ret, frame = self.stream.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            # 1. Structural Preprocessing & ROI Extraction
            t_det_start = time.perf_counter()
            candidates = self.detector.extract_rois(frame)

            # 2. Backend Inference
            active_detections = []
            for item in candidates:
                roi = item["roi"]
                shape_hint = item["shape_hint"]
                pred = self.inference.predict_roi(roi, shape_hint)
                if pred:
                    pred["bbox"] = item["bbox"]
                    active_detections.append(pred)

            latency_ms = (time.perf_counter() - t_det_start) * 1000.0

            # 3. Temporal Tracking & Smoothing
            active_tracks = self.tracker.update(active_detections)

            # 4. FPS Calculation
            curr_time = time.time()
            dt = curr_time - prev_time
            prev_time = curr_time
            instant_fps = (1.0 / dt) if dt > 0 else 30.0
            fps_history.append(instant_fps)
            if len(fps_history) > 15:
                fps_history.pop(0)
            avg_fps = sum(fps_history) / len(fps_history)

            # 5. Render HUD Overlays
            if self.show_mask_view:
                _, _, salient_edges = self.detector.preprocess_frame(frame)
                bgr_mask = cv2.cvtColor(salient_edges, cv2.COLOR_GRAY2BGR)
                display_frame = self.renderer.render(
                    bgr_mask,
                    active_tracks,
                    avg_fps,
                    latency_ms,
                    f"{self.inference.model_name} [MASK-VIEW]",
                    self.stream.source_label
                )
            else:
                display_frame = self.renderer.render(
                    frame,
                    active_tracks,
                    avg_fps,
                    latency_ms,
                    self.inference.model_name,
                    self.stream.source_label
                )

            # 6. Encode Frame to JPEG for Web Stream
            ret_enc, jpeg = cv2.imencode('.jpg', display_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ret_enc:
                with self.lock:
                    self.latest_encoded_frame = jpeg.tobytes()
                    self.latest_display_frame = display_frame
                    self.latest_telemetry = {
                        "fps": round(avg_fps, 1),
                        "latency_ms": round(latency_ms, 2),
                        "model": self.inference.model_name,
                        "source": self.stream.source_label,
                        "resolution": f"{self.width}x{self.height}",
                        "hud_active": self.renderer.show_hud,
                        "mask_view": self.show_mask_view,
                        "target_count": len(active_tracks),
                        "targets": [
                            {
                                "id": f"TRK#{t.track_id:02d}",
                                "label": t.label,
                                "category": t.category,
                                "confidence": round(t.smoothed_confidence * 100, 1),
                                "action": t.action,
                                "lock_duration": round(t.lock_duration, 1),
                                "box": t.int_bbox
                            }
                            for t in active_tracks
                        ]
                    }

            # Pace processing (~30-40 FPS)
            time.sleep(0.015)

    def capture_snapshot(self) -> str:
        with self.lock:
            if hasattr(self, 'latest_display_frame') and self.latest_display_frame is not None:
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
                filename = f"web_capture_{timestamp}.png"
                filepath = os.path.join(SCREENSHOTS_DIR, filename)
                cv2.imwrite(filepath, self.latest_display_frame)
                self.renderer.trigger_notification(f"SNAPSHOT SAVED: {filename}", duration=3.0)
                return filename
        return ""

    def toggle_feed(self) -> str:
        self.stream.toggle_source()
        self.renderer.trigger_notification(f"FEED: {self.stream.source_label}", duration=2.5)
        return self.stream.source_label

    def toggle_hud(self) -> bool:
        self.renderer.show_hud = not self.renderer.show_hud
        return self.renderer.show_hud

    def toggle_mask(self) -> bool:
        self.show_mask_view = not self.show_mask_view
        view_str = "STRUCTURAL MASK" if self.show_mask_view else "LIVE RGB"
        self.renderer.trigger_notification(f"VIEW: {view_str}", duration=2.0)
        return self.show_mask_view

    def stop(self):
        self.running = False
        if self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.0)
        self.stream.release()


# Global pipeline instance
pipeline: VideoPipeline = None


class CyberHudWebHandler(BaseHTTPRequestHandler):
    """HTTP request dispatcher."""

    def log_message(self, format, *args):
        # Silence routine request logging to keep console clean
        pass

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        # 1. Main Dashboard UI
        if path == "/" or path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_DASHBOARD.encode("utf-8"))

        # 2. MJPEG Video Feed
        elif path == "/video_feed":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            self.end_headers()

            while pipeline.running:
                with pipeline.lock:
                    frame_bytes = pipeline.latest_encoded_frame

                if frame_bytes is not None:
                    try:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                        self.wfile.write(frame_bytes)
                        self.wfile.write(b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        break
                time.sleep(0.03)

        # 3. Telemetry JSON API
        elif path == "/api/telemetry":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            with pipeline.lock:
                data = json.dumps(pipeline.latest_telemetry)
            self.wfile.write(data.encode("utf-8"))

        # 4. Interactive Action: Snapshot
        elif path == "/api/snapshot":
            filename = pipeline.capture_snapshot()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"success": True, "filename": filename}).encode("utf-8"))

        # 5. Interactive Action: Toggle Feed
        elif path == "/api/toggle_feed":
            source = pipeline.toggle_feed()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"success": True, "source": source}).encode("utf-8"))

        # 6. Interactive Action: Toggle HUD
        elif path == "/api/toggle_hud":
            status = pipeline.toggle_hud()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"success": True, "hud_active": status}).encode("utf-8"))

        # 7. Interactive Action: Toggle Mask
        elif path == "/api/toggle_mask":
            status = pipeline.toggle_mask()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"success": True, "mask_view": status}).encode("utf-8"))

        # 8. List Saved Screenshots
        elif path == "/api/screenshots":
            files = []
            if os.path.exists(SCREENSHOTS_DIR):
                for f in sorted(os.listdir(SCREENSHOTS_DIR), reverse=True):
                    if f.endswith(('.png', '.jpg')):
                        files.append(f)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"screenshots": files[:12]}).encode("utf-8"))

        # 9. Serve Screenshot Files
        elif path.startswith("/screenshots/"):
            filename = os.path.basename(path)
            filepath = os.path.join(SCREENSHOTS_DIR, filename)
            if os.path.exists(filepath):
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.end_headers()
                with open(filepath, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_response(404)
                self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()


HTML_DASHBOARD = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>CYBER-TRAFFIC HUD // AI Telemetry Dashboard</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Share+Tech+Mono&display=swap" rel="stylesheet">
  <style>
    :root {
      --cyan: #00F0FF;
      --magenta: #FF007F;
      --yellow: #FFE600;
      --green: #00FF66;
      --dark-bg: #07090E;
      --panel-bg: rgba(12, 17, 26, 0.88);
      --border-glow: rgba(0, 240, 255, 0.35);
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: var(--dark-bg);
      color: #E2E8F0;
      font-family: 'Share Tech Mono', monospace;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      overflow-x: hidden;
      background-image: 
        radial-gradient(circle at 50% 0%, rgba(0, 240, 255, 0.12) 0%, transparent 60%),
        linear-gradient(rgba(0,0,0,0.4) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0, 240, 255, 0.03) 1px, transparent 1px);
      background-size: 100% 100%, 20px 20px, 20px 20px;
    }
    header {
      background: rgba(10, 14, 22, 0.95);
      border-bottom: 2px solid var(--cyan);
      box-shadow: 0 0 20px rgba(0, 240, 255, 0.25);
      padding: 14px 28px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .brand {
      font-family: 'Orbitron', sans-serif;
      font-size: 20px;
      font-weight: 900;
      color: var(--cyan);
      letter-spacing: 2px;
      text-shadow: 0 0 10px rgba(0, 240, 255, 0.6);
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .badge-live {
      background: rgba(0, 255, 102, 0.15);
      border: 1px solid var(--green);
      color: var(--green);
      font-size: 11px;
      font-family: 'Share Tech Mono', monospace;
      padding: 4px 8px;
      border-radius: 4px;
      text-shadow: 0 0 8px var(--green);
      animation: pulse 2s infinite;
    }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }
    .header-stats {
      display: flex;
      gap: 24px;
      font-size: 13px;
    }
    .stat-pill {
      background: rgba(255, 255, 255, 0.04);
      padding: 4px 12px;
      border-radius: 4px;
      border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .stat-pill span { color: var(--cyan); font-weight: bold; }
    main {
      flex: 1;
      padding: 24px;
      max-width: 1540px;
      margin: 0 auto;
      width: 100%;
      display: grid;
      grid-template-columns: 1fr 380px;
      gap: 24px;
    }
    .video-card {
      background: var(--panel-bg);
      border: 1px solid var(--border-glow);
      border-radius: 8px;
      overflow: hidden;
      box-shadow: 0 0 30px rgba(0, 0, 0, 0.8), inset 0 0 15px rgba(0, 240, 255, 0.05);
      display: flex;
      flex-direction: column;
    }
    .card-header {
      padding: 12px 18px;
      background: rgba(0, 240, 255, 0.06);
      border-bottom: 1px solid rgba(0, 240, 255, 0.2);
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 13px;
      letter-spacing: 1px;
    }
    .video-viewport {
      position: relative;
      width: 100%;
      background: #000;
      display: flex;
      justify-content: center;
      align-items: center;
      min-height: 480px;
    }
    .video-viewport img {
      width: 100%;
      height: auto;
      display: block;
      object-fit: contain;
    }
    .controls-strip {
      padding: 16px 20px;
      background: rgba(10, 14, 22, 0.95);
      border-top: 1px solid rgba(255, 255, 255, 0.1);
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
    }
    .btn {
      background: rgba(0, 240, 255, 0.08);
      border: 1px solid var(--cyan);
      color: #fff;
      font-family: 'Share Tech Mono', monospace;
      font-size: 13px;
      padding: 9px 16px;
      border-radius: 4px;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 8px;
      transition: all 0.2s ease;
      letter-spacing: 0.5px;
    }
    .btn:hover {
      background: var(--cyan);
      color: #000;
      box-shadow: 0 0 15px var(--cyan);
      transform: translateY(-1px);
    }
    .btn-magenta { border-color: var(--magenta); background: rgba(255, 0, 127, 0.08); }
    .btn-magenta:hover { background: var(--magenta); box-shadow: 0 0 15px var(--magenta); color: #fff; }
    .btn-yellow { border-color: var(--yellow); background: rgba(255, 230, 0, 0.08); }
    .btn-yellow:hover { background: var(--yellow); box-shadow: 0 0 15px var(--yellow); color: #000; }
    .btn-green { border-color: var(--green); background: rgba(0, 255, 102, 0.08); }
    .btn-green:hover { background: var(--green); box-shadow: 0 0 15px var(--green); color: #000; }

    .sidebar {
      display: flex;
      flex-direction: column;
      gap: 20px;
    }
    .panel {
      background: var(--panel-bg);
      border: 1px solid var(--border-glow);
      border-radius: 8px;
      padding: 18px;
      box-shadow: 0 0 20px rgba(0, 0, 0, 0.5);
    }
    .panel-title {
      font-family: 'Orbitron', sans-serif;
      font-size: 13px;
      letter-spacing: 1.5px;
      color: var(--cyan);
      margin-bottom: 14px;
      display: flex;
      justify-content: space-between;
      border-bottom: 1px solid rgba(0, 240, 255, 0.2);
      padding-bottom: 8px;
    }
    .telemetry-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    .t-card {
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 4px;
      padding: 10px;
    }
    .t-label { font-size: 10px; color: #94A3B8; text-transform: uppercase; margin-bottom: 4px; }
    .t-value { font-size: 18px; font-weight: bold; color: var(--yellow); font-family: 'Orbitron', sans-serif; }
    .target-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
      max-height: 230px;
      overflow-y: auto;
    }
    .target-item {
      background: rgba(0, 240, 255, 0.04);
      border: 1px solid rgba(0, 240, 255, 0.2);
      border-left: 3px solid var(--magenta);
      padding: 8px 10px;
      border-radius: 4px;
      font-size: 12px;
    }
    .target-name { font-weight: bold; color: #fff; margin-bottom: 2px; }
    .target-meta { font-size: 11px; color: #94A3B8; display: flex; justify-content: space-between; }
    .meter-wrap {
      background: rgba(0,0,0,0.5);
      border-radius: 2px;
      height: 6px;
      width: 100%;
      margin-top: 5px;
      overflow: hidden;
    }
    .meter-bar {
      height: 100%;
      background: var(--green);
      transition: width 0.3s ease;
    }
    .gallery {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
      max-height: 160px;
      overflow-y: auto;
    }
    .gallery-img {
      width: 100%;
      aspect-ratio: 16/9;
      object-fit: cover;
      border-radius: 3px;
      border: 1px solid rgba(255,255,255,0.15);
      cursor: pointer;
      transition: all 0.2s;
    }
    .gallery-img:hover {
      border-color: var(--cyan);
      box-shadow: 0 0 10px var(--cyan);
      transform: scale(1.05);
    }
    .toast {
      position: fixed;
      bottom: 24px;
      right: 24px;
      background: rgba(10, 25, 20, 0.95);
      border: 1px solid var(--green);
      color: #fff;
      padding: 12px 20px;
      border-radius: 6px;
      box-shadow: 0 0 20px rgba(0, 255, 102, 0.4);
      display: none;
      z-index: 1000;
    }
    @media (max-width: 1080px) {
      main { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <polygon points="12 2 2 7 12 12 22 7 12 2"></polygon>
        <polyline points="2 17 12 22 22 17"></polyline>
        <polyline points="2 12 12 17 22 12"></polyline>
      </svg>
      ANTIGRAVITY // CYBER-TRAFFIC HUD
      <span class="badge-live">LIVE INFERENCE</span>
    </div>
    <div class="header-stats">
      <div class="stat-pill">ENGINE: <span id="hdr-engine">T-SIGN NEURAL v2.4</span></div>
      <div class="stat-pill">SOURCE: <span id="hdr-source">WEBCAM LIVE</span></div>
      <div class="stat-pill">FPS: <span id="hdr-fps">30.0</span></div>
    </div>
  </header>

  <main>
    <section class="video-card">
      <div class="card-header">
        <span>PRIMARY VIDEO HUD FEED // 1280x720</span>
        <span id="card-status" style="color: var(--green);">● INFERENCE NOMINAL</span>
      </div>
      <div class="video-viewport">
        <img id="stream-img" src="/video_feed" alt="Live Cyber HUD Stream">
      </div>
      <div class="controls-strip">
        <button class="btn btn-green" onclick="callApi('/api/snapshot', 'Snapshot Saved!')">
          📸 Take Snapshot [S]
        </button>
        <button class="btn btn-yellow" onclick="callApi('/api/toggle_feed', 'Video Source Switched!')">
          🔄 Switch Feed (Cam/Sim) [C]
        </button>
        <button class="btn" onclick="callApi('/api/toggle_hud', 'HUD Graphics Toggled!')">
          👁️ Toggle HUD [H]
        </button>
        <button class="btn btn-magenta" onclick="callApi('/api/toggle_mask', 'Structural Mask Toggled!')">
          🔬 Mask Inspection View [M]
        </button>
      </div>
    </section>

    <aside class="sidebar">
      <div class="panel">
        <div class="panel-title">SYSTEM TELEMETRY</div>
        <div class="telemetry-grid">
          <div class="t-card">
            <div class="t-label">Inference Latency</div>
            <div class="t-value" id="val-lat">0.5ms</div>
          </div>
          <div class="t-card">
            <div class="t-label">Rolling FPS</div>
            <div class="t-value" id="val-fps">32.4</div>
          </div>
          <div class="t-card">
            <div class="t-label">Locked Targets</div>
            <div class="t-value" id="val-targets">0</div>
          </div>
          <div class="t-card">
            <div class="t-label">Resolution</div>
            <div class="t-value" style="font-size:15px;" id="val-res">1280x720</div>
          </div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-title">
          <span>ACTIVE TARGETS</span>
          <span id="target-count-badge" style="color: var(--yellow);">0 DETECTED</span>
        </div>
        <div class="target-list" id="targets-container">
          <div style="color: #64748B; font-size: 12px; text-align: center; padding: 18px 0;">
            No traffic signs or signals currently in view
          </div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-title">
          <span>SAVED SNAPSHOTS</span>
          <a href="#" onclick="loadScreenshots(); return false;" style="color: var(--cyan); font-size: 11px; text-decoration: none;">REFRESH</a>
        </div>
        <div class="gallery" id="gallery-container"></div>
      </div>
    </aside>
  </main>

  <div class="toast" id="toast"></div>

  <script>
    function showToast(msg) {
      const t = document.getElementById('toast');
      t.innerText = ">> " + msg;
      t.style.display = 'block';
      setTimeout(() => { t.style.display = 'none'; }, 2800);
    }

    async function callApi(endpoint, successMsg) {
      try {
        const res = await fetch(endpoint);
        const data = await res.json();
        showToast(successMsg);
        if (endpoint.includes('snapshot')) {
          loadScreenshots();
        }
      } catch (e) {
        showToast("Error executing action");
      }
    }

    async function updateTelemetry() {
      try {
        const res = await fetch('/api/telemetry');
        const data = await res.json();
        if (!data || !data.fps) return;

        document.getElementById('hdr-fps').innerText = data.fps;
        document.getElementById('hdr-source').innerText = data.source;
        document.getElementById('val-fps').innerText = data.fps;
        document.getElementById('val-lat').innerText = data.latency_ms + 'ms';
        document.getElementById('val-targets').innerText = data.target_count;
        document.getElementById('val-res').innerText = data.resolution;
        document.getElementById('target-count-badge').innerText = data.target_count + ' DETECTED';

        // Render Targets
        const container = document.getElementById('targets-container');
        if (data.targets && data.targets.length > 0) {
          container.innerHTML = data.targets.map(t => `
            <div class="target-item">
              <div class="target-name">${t.label} [${t.category}]</div>
              <div class="target-meta">
                <span>${t.id} | ${t.action}</span>
                <span style="color: var(--green); font-weight: bold;">${t.confidence}%</span>
              </div>
              <div class="meter-wrap">
                <div class="meter-bar" style="width: ${t.confidence}%;"></div>
              </div>
            </div>
          `).join('');
        } else {
          container.innerHTML = '<div style="color: #64748B; font-size: 12px; text-align: center; padding: 18px 0;">Scanning roadway for traffic signs...</div>';
        }
      } catch (e) {}
    }

    async function loadScreenshots() {
      try {
        const res = await fetch('/api/screenshots');
        const data = await res.json();
        const gallery = document.getElementById('gallery-container');
        if (data.screenshots && data.screenshots.length > 0) {
          gallery.innerHTML = data.screenshots.map(s => `
            <a href="/screenshots/${s}" target="_blank" title="${s}">
              <img class="gallery-img" src="/screenshots/${s}" alt="${s}">
            </a>
          `).join('');
        } else {
          gallery.innerHTML = '<div style="color: #64748B; font-size: 11px; grid-column: span 3; text-align: center;">No snapshots yet. Press [S] to capture.</div>';
        }
      } catch (e) {}
    }

    setInterval(updateTelemetry, 400);
    loadScreenshots();
  </script>
</body>
</html>
"""


def run_web_app(port: int = 8080, camera_id: int = 0, width: int = DEFAULT_FRAME_WIDTH, height: int = DEFAULT_FRAME_HEIGHT):
    global pipeline
    print("=" * 70)
    print("  ANTIGRAVITY // AI TRAFFIC HUD WEB PROTOTYPE SERVER")
    print("=" * 70)
    print(f"[*] Initializing video pipeline (Camera Device {camera_id}, {width}x{height})...")
    pipeline = VideoPipeline(camera_id=camera_id, width=width, height=height)

    server_address = ("0.0.0.0", port)
    httpd = ThreadedHTTPServer(server_address, CyberHudWebHandler)

    print(f"\n[+] Localhost Working Prototype Active!")
    print(f"    LOCAL ACCESS URL:  http://localhost:{port}")
    print(f"    NETWORK URL:       http://127.0.0.1:{port}")
    print(f"    STREAM ENDPOINT:   http://localhost:{port}/video_feed")
    print(f"    TELEMETRY API:     http://localhost:{port}/api/telemetry\n")
    print("[*] Press Ctrl+C in terminal to stop server.\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Shutting down web server...")
    finally:
        httpd.server_close()
        pipeline.stop()
        print("[+] Web server and video pipeline gracefully stopped.\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Cyberpunk AI Traffic HUD Web Server")
    parser.add_argument("--port", type=int, default=8080, help="Web server port (default: 8080)")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--width", type=int, default=DEFAULT_FRAME_WIDTH, help="Frame width (default: 1280)")
    parser.add_argument("--height", type=int, default=DEFAULT_FRAME_HEIGHT, help="Frame height (default: 720)")
    args = parser.parse_args()

    run_web_app(port=args.port, camera_id=args.camera, width=args.width, height=args.height)
