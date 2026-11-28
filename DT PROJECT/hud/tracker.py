"""
Multi-Target Temporal Tracker and Motion Smoother
Provides jitter-free bounding box interpolation and temporal confidence stabilization.
"""

import time
from typing import List, Dict, Any, Tuple
from hud.config import MAX_DISPLAYED_TARGETS


class TrackedTarget:
    """
    Represents an actively locked traffic sign/signal track.
    """
    _id_counter = 1

    def __init__(self, detection: Dict[str, Any]):
        self.track_id = TrackedTarget._id_counter
        TrackedTarget._id_counter += 1

        self.bbox = list(detection["bbox"])  # [x, y, w, h]
        self.smoothed_bbox = list(detection["bbox"])
        self.class_id = detection["class_id"]
        self.label = detection["label"]
        self.category = detection["category"]
        self.color = detection["color"]
        self.symbol = detection["symbol"]
        self.desc = detection["desc"]
        self.action = detection["action"]
        self.latency_ms = detection["latency_ms"]
        self.model = detection["model"]

        self.confidence = float(detection["confidence"])
        self.smoothed_confidence = float(detection["confidence"])

        self.first_seen = time.time()
        self.last_seen = time.time()
        self.hits = 1
        self.time_since_update = 0

    def update(self, detection: Dict[str, Any], alpha: float = 0.45):
        """
        Updates track state with new observation using exponential moving average.
        """
        self.last_seen = time.time()
        self.hits += 1
        self.time_since_update = 0

        # Update metadata if class matched or stronger
        if detection["confidence"] >= self.confidence * 0.9:
            self.class_id = detection["class_id"]
            self.label = detection["label"]
            self.category = detection["category"]
            self.color = detection["color"]
            self.symbol = detection["symbol"]
            self.desc = detection["desc"]
            self.action = detection["action"]

        self.confidence = float(detection["confidence"])
        self.smoothed_confidence = (1.0 - alpha) * self.smoothed_confidence + alpha * self.confidence

        # Smooth bbox coordinates
        new_bbox = detection["bbox"]
        for i in range(4):
            self.smoothed_bbox[i] = (1.0 - alpha) * self.smoothed_bbox[i] + alpha * new_bbox[i]
        self.bbox = list(new_bbox)

    def mark_missed(self):
        self.time_since_update += 1

    @property
    def lock_duration(self) -> float:
        return time.time() - self.first_seen

    @property
    def int_bbox(self) -> Tuple[int, int, int, int]:
        return (
            int(round(self.smoothed_bbox[0])),
            int(round(self.smoothed_bbox[1])),
            int(round(self.smoothed_bbox[2])),
            int(round(self.smoothed_bbox[3]))
        )


class TrafficSignTracker:
    """
    Associates frame detections with persistent tracks using IoU matching.
    """

    def __init__(self, max_missed_frames: int = 2, iou_match_threshold: float = 0.25, max_targets: int = MAX_DISPLAYED_TARGETS):
        self.tracks: List[TrackedTarget] = []
        self.max_missed_frames = max_missed_frames
        self.iou_match_threshold = iou_match_threshold
        self.max_targets = max_targets

    def update(self, detections: List[Dict[str, Any]]) -> List[TrackedTarget]:
        """
        Updates tracked targets with current frame detections.
        """
        unmatched_detections = list(detections)
        matched_tracks = set()

        # Match existing tracks with best overlapping detection
        for track in self.tracks:
            best_iou = 0.0
            best_det_idx = -1

            for idx, det in enumerate(unmatched_detections):
                iou = self._iou(track.int_bbox, det["bbox"])
                if iou > best_iou and iou >= self.iou_match_threshold:
                    best_iou = iou
                    best_det_idx = idx

            if best_det_idx >= 0:
                det = unmatched_detections.pop(best_det_idx)
                track.update(det)
                matched_tracks.add(track)
            else:
                track.mark_missed()

        # Create new tracks for unmatched detections
        for det in unmatched_detections:
            new_track = TrackedTarget(det)
            self.tracks.append(new_track)

        # Remove dead tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_missed_frames]

        # Prioritize most salient targets
        self.tracks.sort(key=lambda t: t.smoothed_confidence * (t.int_bbox[2] * t.int_bbox[3]), reverse=True)
        self.tracks = self.tracks[:self.max_targets]

        return self.tracks

    @staticmethod
    def _iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
        yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = boxA[2] * boxA[3]
        boxBArea = boxB[2] * boxB[3]
        unionArea = float(boxAArea + boxBArea - interArea)

        if unionArea <= 0:
            return 0.0
        return interArea / unionArea
