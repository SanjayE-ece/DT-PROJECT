"""
AI Traffic Sign & Signal Analysis HUD Application
Real-time Cyberpunk Heads-Up Display for Autonomous Driving & ADAS telemetry.

Controls:
- 'q' : Gracefully exit video stream loop and release all resources
- 's' : Capture and save high-res screenshot of current frame with HUD overlays
- 'h' : Toggle HUD overlay graphics
- 'c' : Switch between Physical Webcam and High-Definition Simulator
- 'm' : Toggle structural preprocessing mask view (Edge & Color Saliency)
"""

import cv2
import time
import os
import argparse
import datetime
from hud.camera_stream import CameraStream
from hud.detector import TrafficSignDetector
from hud.inference_engine import TrafficSignInferenceEngine
from hud.tracker import TrafficSignTracker
from hud.hud_renderer import CyberHudRenderer
from hud.config import SCREENSHOTS_DIR, DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT


def run_hud_app(camera_id: int = 0, width: int = DEFAULT_FRAME_WIDTH, height: int = DEFAULT_FRAME_HEIGHT, max_frames: int = 0):
    print("=" * 70)
    print("  ANTIGRAVITY // AI TRAFFIC SIGN & SIGNAL ANALYSIS HUD SYSTEM")
    print("=" * 70)
    print(f"[*] Initializing camera capture stream (Device index: {camera_id})...")
    stream = CameraStream(camera_index=camera_id, target_width=width, target_height=height)

    print("[*] Initializing computer vision structural detector & preprocessor...")
    detector = TrafficSignDetector()

    print("[*] Initializing backend inference engine (T-Sign Neural v2.4)...")
    inference = TrafficSignInferenceEngine()

    print("[*] Initializing temporal tracker & motion smoother...")
    tracker = TrafficSignTracker()

    print("[*] Initializing Cyberpunk HUD visual renderer...")
    renderer = CyberHudRenderer()

    # Interactive Flags
    show_mask_view = False
    window_name = "ANTIGRAVITY // CYBER-TRAFFIC HUD [AI INFERENCE]"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, width, height)

    # Performance Telemetry Tracking
    fps_history = []
    prev_time = time.time()
    total_frames = 0

    print("\n[+] HUD Application Active. Ready for input.")
    print("    [Q] Exit Stream  |  [S] Save Snapshot  |  [H] Toggle HUD  |  [C] Switch Feed  |  [M] Mask View\n")

    try:
        while True:
            t_frame_start = time.perf_counter()

            # 1. Capture video frame
            ret, frame = stream.read()
            if not ret or frame is None:
                print("[!] Frame read returned empty. Retrying...")
                time.sleep(0.01)
                continue

            total_frames += 1
            if max_frames > 0 and total_frames >= max_frames:
                print(f"[*] Reached target frame limit ({max_frames} frames). Terminating...")
                break

            # 2. Extract candidate ROIs via edge detection, contours, and color saliency
            t_det_start = time.perf_counter()
            candidates = detector.extract_rois(frame)

            # 3. Backend Model Inference on extracted ROIs
            active_detections = []
            for item in candidates:
                roi = item["roi"]
                shape_hint = item["shape_hint"]
                pred = inference.predict_roi(roi, shape_hint)
                if pred:
                    pred["bbox"] = item["bbox"]
                    active_detections.append(pred)

            latency_ms = (time.perf_counter() - t_det_start) * 1000.0

            # 4. Multi-Target Temporal Tracking and Bounding Box Stabilization
            active_tracks = tracker.update(active_detections)

            # 5. Calculate Smooth Real-Time FPS
            curr_time = time.time()
            dt = curr_time - prev_time
            prev_time = curr_time
            instant_fps = (1.0 / dt) if dt > 0 else 30.0
            fps_history.append(instant_fps)
            if len(fps_history) > 15:
                fps_history.pop(0)
            avg_fps = sum(fps_history) / len(fps_history)

            # 6. Render Cyberpunk HUD Overlays
            if show_mask_view:
                # Structural Preprocessing Inspection View
                _, color_mask, salient_edges = detector.preprocess_frame(frame)
                bgr_mask = cv2.cvtColor(salient_edges, cv2.COLOR_GRAY2BGR)
                display_frame = renderer.render(
                    bgr_mask,
                    active_tracks,
                    avg_fps,
                    latency_ms,
                    f"{inference.model_name} [MASK-VIEW]",
                    stream.source_label
                )
            else:
                display_frame = renderer.render(
                    frame,
                    active_tracks,
                    avg_fps,
                    latency_ms,
                    inference.model_name,
                    stream.source_label
                )

            # 7. Display Frame
            cv2.imshow(window_name, display_frame)

            # 8. Interactive Keyboard Input Handler
            key = cv2.waitKey(1) & 0xFF

            # [Q] Graceful Exit
            if key == ord('q') or key == ord('Q') or key == 27:  # ESC or Q
                print("\n[*] 'q' key pressed. Gracefully shutting down video stream...")
                break

            # [S] Capture High-Res Screenshot with HUD overlays intact
            elif key == ord('s') or key == ord('S'):
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
                filename = f"hud_capture_{timestamp}.png"
                filepath = os.path.join(SCREENSHOTS_DIR, filename)
                cv2.imwrite(filepath, display_frame)
                print(f"[+] High-res snapshot saved: {filepath}")
                renderer.trigger_notification(f"SNAPSHOT SAVED: {filename}", duration=2.5)

            # [H] Toggle HUD Overlay
            elif key == ord('h') or key == ord('H'):
                renderer.show_hud = not renderer.show_hud
                status_str = "ENABLED" if renderer.show_hud else "DISABLED"
                print(f"[*] HUD Overlays {status_str}")

            # [C] Switch Feed Source (Physical Webcam <-> Synthetic Simulator)
            elif key == ord('c') or key == ord('C'):
                stream.toggle_source()
                renderer.trigger_notification(f"FEED: {stream.source_label}", duration=2.0)

            # [M] Toggle Structural Edge & Color Mask View
            elif key == ord('m') or key == ord('M'):
                show_mask_view = not show_mask_view
                view_str = "STRUCTURAL MASK" if show_mask_view else "LIVE RGB"
                print(f"[*] View mode toggled to: {view_str}")
                renderer.trigger_notification(f"VIEW: {view_str}", duration=2.0)

    except KeyboardInterrupt:
        print("\n[*] KeyboardInterrupt detected. Cleaning up...")

    finally:
        # Cleanup and release hardware resources
        print("[*] Releasing video capture hardware and closing GUI windows...")
        stream.release()
        cv2.destroyAllWindows()
        print("[+] Application gracefully terminated. Goodbye!\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cyberpunk AI Traffic Sign & Signal Analysis HUD")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--width", type=int, default=DEFAULT_FRAME_WIDTH, help="Frame width (default: 1280)")
    parser.add_argument("--height", type=int, default=DEFAULT_FRAME_HEIGHT, help="Frame height (default: 720)")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (default: 0 for continuous)")
    args = parser.parse_args()

    run_hud_app(camera_id=args.camera, width=args.width, height=args.height, max_frames=args.max_frames)
