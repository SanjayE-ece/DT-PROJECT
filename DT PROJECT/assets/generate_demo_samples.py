"""
Generates high-definition reference benchmark traffic sign & signal images.
"""

import os
import sys

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from hud.camera_stream import SyntheticTrafficSimulator
from hud.config import ASSETS_DIR


def generate_benchmark_assets():
    samples_dir = os.path.join(ASSETS_DIR, "samples")
    os.makedirs(samples_dir, exist_ok=True)
    sim = SyntheticTrafficSimulator(width=300, height=300)

    # 1. Stop Sign
    img_stop = np.zeros((200, 200, 3), dtype=np.uint8) + 40
    sim._draw_stop_sign(img_stop, 100, 100, size=150)
    cv2.imwrite(os.path.join(samples_dir, "benchmark_stop_sign.png"), img_stop)

    # 2. Speed Limit 50
    img_speed50 = np.zeros((200, 200, 3), dtype=np.uint8) + 40
    sim._draw_speed_limit_sign(img_speed50, 100, 100, speed=50, size=150)
    cv2.imwrite(os.path.join(samples_dir, "benchmark_speed_limit_50.png"), img_speed50)

    # 3. Speed Limit 80
    img_speed80 = np.zeros((200, 200, 3), dtype=np.uint8) + 40
    sim._draw_speed_limit_sign(img_speed80, 100, 100, speed=80, size=150)
    cv2.imwrite(os.path.join(samples_dir, "benchmark_speed_limit_80.png"), img_speed80)

    # 4. Yield Sign
    img_yield = np.zeros((200, 200, 3), dtype=np.uint8) + 40
    sim._draw_yield_sign(img_yield, 100, 100, size=150)
    cv2.imwrite(os.path.join(samples_dir, "benchmark_yield.png"), img_yield)

    # 5. Blue Turn Right
    img_turn = np.zeros((200, 200, 3), dtype=np.uint8) + 40
    sim._draw_blue_turn_sign(img_turn, 100, 100, size=140)
    cv2.imwrite(os.path.join(samples_dir, "benchmark_turn_right.png"), img_turn)

    # 6. Traffic Light Red
    img_tl_red = np.zeros((240, 120, 3), dtype=np.uint8) + 30
    sim._draw_traffic_light(img_tl_red, 36, 20, state="RED")
    cv2.imwrite(os.path.join(samples_dir, "benchmark_traffic_light_red.png"), img_tl_red)

    # 7. Traffic Light Green
    img_tl_grn = np.zeros((240, 120, 3), dtype=np.uint8) + 30
    sim._draw_traffic_light(img_tl_grn, 36, 20, state="GREEN")
    cv2.imwrite(os.path.join(samples_dir, "benchmark_traffic_light_green.png"), img_tl_grn)

    print(f"[+] Successfully generated benchmark sign assets in: {samples_dir}")


if __name__ == "__main__":
    generate_benchmark_assets()
