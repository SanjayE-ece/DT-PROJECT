"""
Configuration and Cyberpunk Aesthetic Theme Constants
"""

import os

# Base paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCREENSHOTS_DIR = os.path.join(PROJECT_ROOT, "screenshots")
ASSETS_DIR = os.path.join(PROJECT_ROOT, "assets")

# Ensure directories exist
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

# Cyberpunk HUD Color Palette (OpenCV BGR format)
COLOR_CYBER_CYAN     = (255, 230, 0)    # Primary HUD glow
COLOR_CYBER_MAGENTA  = (255, 0, 230)    # Warning / highlight
COLOR_CYBER_YELLOW   = (0, 230, 255)    # Caution / secondary telemetry
COLOR_NEON_GREEN     = (80, 255, 0)     # Go / high confidence / nominal
COLOR_NEON_RED       = (50, 50, 255)    # Stop / critical alert
COLOR_NEON_ORANGE    = (0, 140, 255)    # Yield / moderate alert
COLOR_DEEP_BLUE      = (220, 80, 20)    # Mandatory Blue signs
COLOR_TECH_DARK      = (18, 14, 10)     # Panel backdrop (dark navy/black)
COLOR_TECH_BORDER    = (120, 100, 40)   # Subtle frame border
COLOR_WHITE          = (245, 245, 245)  # Primary text
COLOR_DIM_WHITE      = (160, 160, 160)  # Secondary text

# Traffic Sign & Signal Classification Map across ALL Colors & Categories
SIGN_CLASSES = {
    # --- RED REGULATORY SIGNS ---
    "STOP": {
        "name": "STOP SIGN",
        "category": "REGULATORY",
        "color": COLOR_NEON_RED,
        "symbol": "[OCT]",
        "desc": "Full Stop Required at Intersection",
        "action": "HALT / SPEED 0",
    },
    "NO_ENTRY": {
        "name": "NO ENTRY",
        "category": "PROHIBITORY",
        "color": COLOR_NEON_RED,
        "symbol": "[NO-IN]",
        "desc": "Entry Strictly Prohibited",
        "action": "DO NOT ENTER / REVERSE",
    },
    "YIELD": {
        "name": "YIELD",
        "category": "PRIORITY",
        "color": COLOR_NEON_ORANGE,
        "symbol": "[TRI]",
        "desc": "Give Right of Way to Cross Traffic",
        "action": "DECELERATE / GIVE WAY",
    },
    "NO_OVERTAKING": {
        "name": "NO OVERTAKING",
        "category": "PROHIBITORY",
        "color": COLOR_NEON_RED,
        "symbol": "[NO-PASS]",
        "desc": "Do Not Overtake Vehicles",
        "action": "MAINTAIN LANE",
    },

    # --- SPEED LIMIT SIGNS (RED RING + WHITE DISC + DIGITS) ---
    "SPEED_LIMIT_20": {
        "name": "SPEED LIMIT 20",
        "category": "RESTRICTION",
        "color": COLOR_CYBER_YELLOW,
        "symbol": "[20]",
        "desc": "Max 20 km/h School/Residential Zone",
        "action": "LIMIT 20 KM/H",
    },
    "SPEED_LIMIT_30": {
        "name": "SPEED LIMIT 30",
        "category": "RESTRICTION",
        "color": COLOR_CYBER_YELLOW,
        "symbol": "[30]",
        "desc": "Max 30 km/h Slow Traffic Zone",
        "action": "LIMIT 30 KM/H",
    },
    "SPEED_LIMIT_40": {
        "name": "SPEED LIMIT 40",
        "category": "RESTRICTION",
        "color": COLOR_CYBER_YELLOW,
        "symbol": "[40]",
        "desc": "Max 40 km/h Urban District",
        "action": "LIMIT 40 KM/H",
    },
    "SPEED_LIMIT_50": {
        "name": "SPEED LIMIT 50",
        "category": "RESTRICTION",
        "color": COLOR_CYBER_YELLOW,
        "symbol": "[50]",
        "desc": "Max 50 km/h Standard Urban Road",
        "action": "LIMIT 50 KM/H",
    },
    "SPEED_LIMIT_60": {
        "name": "SPEED LIMIT 60",
        "category": "RESTRICTION",
        "color": COLOR_CYBER_YELLOW,
        "symbol": "[60]",
        "desc": "Max 60 km/h Arterial Boulevard",
        "action": "LIMIT 60 KM/H",
    },
    "SPEED_LIMIT_70": {
        "name": "SPEED LIMIT 70",
        "category": "RESTRICTION",
        "color": COLOR_CYBER_YELLOW,
        "symbol": "[70]",
        "desc": "Max 70 km/h Sub-Highway",
        "action": "LIMIT 70 KM/H",
    },
    "SPEED_LIMIT_80": {
        "name": "SPEED LIMIT 80",
        "category": "RESTRICTION",
        "color": COLOR_CYBER_YELLOW,
        "symbol": "[80]",
        "desc": "Max 80 km/h Highway Corridor",
        "action": "LIMIT 80 KM/H",
    },
    "SPEED_LIMIT_100": {
        "name": "SPEED LIMIT 100",
        "category": "RESTRICTION",
        "color": COLOR_CYBER_YELLOW,
        "symbol": "[100]",
        "desc": "Max 100 km/h Express Highway",
        "action": "LIMIT 100 KM/H",
    },

    # --- BLUE MANDATORY & INFORMATION SIGNS ---
    "TURN_RIGHT": {
        "name": "TURN RIGHT MANDATORY",
        "category": "MANDATORY",
        "color": COLOR_DEEP_BLUE,
        "symbol": "[DIR->]",
        "desc": "Mandatory Right Turn Ahead",
        "action": "LANE ALIGNMENT RIGHT",
    },
    "TURN_LEFT": {
        "name": "TURN LEFT MANDATORY",
        "category": "MANDATORY",
        "color": COLOR_DEEP_BLUE,
        "symbol": "[<-DIR]",
        "desc": "Mandatory Left Turn Ahead",
        "action": "LANE ALIGNMENT LEFT",
    },
    "AHEAD_ONLY": {
        "name": "STRAIGHT AHEAD ONLY",
        "category": "MANDATORY",
        "color": COLOR_DEEP_BLUE,
        "symbol": "[^DIR]",
        "desc": "Mandatory Straight Travel Only",
        "action": "HOLD LANE DIRECTION",
    },
    "ROUNDABOUT": {
        "name": "ROUNDABOUT MANDATORY",
        "category": "MANDATORY",
        "color": COLOR_DEEP_BLUE,
        "symbol": "[O-CIR]",
        "desc": "Mandatory Rotary Circular Motion",
        "action": "YIELD TO CIRCLING",
    },
    "PEDESTRIAN_CROSSING": {
        "name": "PEDESTRIAN CROSSING",
        "category": "HAZARD",
        "color": COLOR_CYBER_CYAN,
        "symbol": "[PED]",
        "desc": "Pedestrian Crosswalk Ahead",
        "action": "WATCH SURROUNDINGS",
    },
    "PARKING": {
        "name": "PARKING FACILITY",
        "category": "INFORMATION",
        "color": COLOR_DEEP_BLUE,
        "symbol": "[P]",
        "desc": "Designated Parking Zone",
        "action": "PARKING ALLOWED",
    },

    # --- YELLOW / AMBER WARNING SIGNS ---
    "WARNING_HAZARD": {
        "name": "HAZARD / GENERAL WARNING",
        "category": "WARNING",
        "color": COLOR_CYBER_YELLOW,
        "symbol": "[WARN!]",
        "desc": "Caution: Road Danger Ahead",
        "action": "REDUCE SPEED / CAUTION",
    },
    "CONSTRUCTION_ZONE": {
        "name": "ROAD WORK / CONSTRUCTION",
        "category": "WARNING",
        "color": COLOR_NEON_ORANGE,
        "symbol": "[WORK]",
        "desc": "Men at Work Ahead",
        "action": "SLOW DOWN / DETOUR",
    },
    "CURVE_AHEAD": {
        "name": "SHARP CURVE AHEAD",
        "category": "WARNING",
        "color": COLOR_CYBER_YELLOW,
        "symbol": "[CURV]",
        "desc": "Sharp Bend in Roadway",
        "action": "DECELERATE FOR TURN",
    },

    # --- TRAFFIC LIGHT SIGNALS ---
    "TRAFFIC_LIGHT_RED": {
        "name": "SIGNAL: RED",
        "category": "SIGNAL",
        "color": COLOR_NEON_RED,
        "symbol": "[STOP]",
        "desc": "Signal Red Active - Halt",
        "action": "HOLD POSITION",
    },
    "TRAFFIC_LIGHT_YELLOW": {
        "name": "SIGNAL: YELLOW",
        "category": "SIGNAL",
        "color": COLOR_CYBER_YELLOW,
        "symbol": "[WAIT]",
        "desc": "Signal Clearance Phase - Prepare",
        "action": "PREPARE STOP",
    },
    "TRAFFIC_LIGHT_GREEN": {
        "name": "SIGNAL: GREEN",
        "category": "SIGNAL",
        "color": COLOR_NEON_GREEN,
        "symbol": "[GO]",
        "desc": "Signal Passage Clear - Proceed",
        "action": "PROCEED NOMINAL",
    },
}

# Detection and Tracking thresholds
DEFAULT_CONFIDENCE_THRESHOLD = 0.55
NMS_IOU_THRESHOLD = 0.35
MIN_CONTOUR_AREA = 1100
MAX_CONTOUR_AREA = 250000
MAX_DISPLAYED_TARGETS = 6

# HUD Visual Settings
DEFAULT_FRAME_WIDTH = 1280
DEFAULT_FRAME_HEIGHT = 720
HUD_ALPHA_GLOW = 0.45
HUD_ALPHA_PANEL = 0.72
RETICLE_CORNER_LENGTH = 16
RETICLE_THICKNESS = 2
SCANLINE_INTERVAL = 4
SCANLINE_OPACITY = 0.04
