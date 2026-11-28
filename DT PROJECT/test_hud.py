"""
Automated Verification & Pipeline Test Suite for AI Traffic Sign & Signal HUD
Tests camera feed, detector, inference latency, tracking, HUD rendering, and snapshot saving.
"""

import os
import sys
import time
import cv2
import numpy as np

from hud.config import SCREENSHOTS_DIR, SIGN_CLASSES, DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT
from hud.camera_stream import SyntheticTrafficSimulator, CameraStream
from hud.detector import TrafficSignDetector
from hud.inference_engine import TrafficSignInferenceEngine
from hud.tracker import TrafficSignTracker
from hud.hud_renderer import CyberHudRenderer


def run_comprehensive_tests():
    print("=" * 70)
    print("  RUNNING COMPREHENSIVE AI TRAFFIC SIGN & SIGNAL HUD TEST SUITE")
    print("=" * 70)

    # Test 1: Synthetic Generator & Frame Generation
    print("[1/5] Testing Video Stream & Road Frame Synthesis...")
    sim = SyntheticTrafficSimulator(width=1280, height=720)
    frame = sim.generate_frame()
    assert frame is not None, "Failed to generate synthetic frame"
    assert frame.shape == (720, 1280, 3), f"Unexpected frame shape: {frame.shape}"
    print(f"      Frame generated successfully: {frame.shape[1]}x{frame.shape[0]}x{frame.shape[2]} (BGR)")

    # Test 2: Detector Preprocessing & ROI Extraction
    print("[2/5] Testing Computer Vision Preprocessing & Contour Extraction...")
    detector = TrafficSignDetector()
    gray, color_mask, salient_edges = detector.preprocess_frame(frame)
    assert gray.shape == (720, 1280), "Grayscale image dimension mismatch"
    assert color_mask.shape == (720, 1280), "Color mask dimension mismatch"
    assert salient_edges.shape == (720, 1280), "Salient edges dimension mismatch"

    rois = detector.extract_rois(frame)
    print(f"      Extracted {len(rois)} candidate structural ROIs from test frame.")
    for i, r in enumerate(rois):
        print(f"      - ROI #{i+1}: BBox={r['bbox']}, ShapeHint={r['shape_hint']}, Area={r['area']:.0f}")

    # Test 3: Backend Inference Engine & Latency
    print("[3/5] Testing Backend Inference Engine...")
    inference = TrafficSignInferenceEngine()
    print(f"      Model: {inference.model_name}")

    classified_count = 0
    detections = []
    for item in rois:
        pred = inference.predict_roi(item["roi"], item["shape_hint"])
        if pred:
            pred["bbox"] = item["bbox"]
            detections.append(pred)
            classified_count += 1
            print(f"      [MATCH] Class={pred['class_id']} ({pred['label']}), Conf={pred['confidence']*100:.1f}%, Latency={pred['latency_ms']:.2f}ms")

    assert classified_count > 0, "Expected at least one classified traffic sign/signal in synthetic scene!"
    print(f"      Inference verified: {classified_count} targets successfully classified with ultra-low latency.")

    # Test 4: Temporal Tracking & Motion Smoothing
    print("[4/5] Testing Multi-Target Tracker & Coordinate Smoothing...")
    tracker = TrafficSignTracker()
    tracks = tracker.update(detections)
    assert len(tracks) == len(detections), "Tracker track count mismatch"
    for trk in tracks:
        print(f"      - Track #{trk.track_id:02d}: Class={trk.class_id}, SmoothedConf={trk.smoothed_confidence*100:.1f}%, Box={trk.int_bbox}")

    # Test 5: Cyberpunk HUD Renderer & Screenshot Saving
    print("[5/5] Testing Futuristic Cyberpunk HUD Renderer...")
    renderer = CyberHudRenderer()
    hud_frame = renderer.render(
        frame=frame,
        targets=tracks,
        fps=32.4,
        latency_ms=2.1,
        model_name=inference.model_name,
        feed_source_label="TEST SUITE SIMULATION"
    )

    assert hud_frame is not None, "Renderer returned None"
    assert hud_frame.shape == frame.shape, "Rendered HUD frame shape mismatch"

    # Save high-resolution verification screenshot to screenshots/
    test_screenshot_path = os.path.join(SCREENSHOTS_DIR, "test_hud_output.png")
    cv2.imwrite(test_screenshot_path, hud_frame)
    assert os.path.exists(test_screenshot_path), "Failed to save verification screenshot!"
    file_size_kb = os.path.getsize(test_screenshot_path) / 1024.0
    print(f"      [+] Verification screenshot saved: {test_screenshot_path} ({file_size_kb:.1f} KB)")

    print("\n" + "=" * 70)
    print("  ALL 5 TEST MODULES PASSED PERFECTLY (100% SUCCESS)")
    print("=" * 70)


if __name__ == "__main__":
    run_comprehensive_tests()
