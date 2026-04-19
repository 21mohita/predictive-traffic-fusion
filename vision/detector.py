"""
CCTV Vehicle Detector using YOLOv8.
Extracts vehicle density, flow rate, and anomaly flags from video frames.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from collections import deque
from typing import Optional
import time

# Attempt to import ultralytics; fall back to mock if unavailable
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
ANOMALY_THRESHOLD_SPEED = 2.0   # px/frame — below this = stalled
ANOMALY_WINDOW = 30             # frames to confirm stall


@dataclass
class FrameAnalysis:
    timestamp: float
    vehicle_count: int
    density: float          # vehicles per 100px²
    flow_rate: float        # vehicles crossing ROI line per minute
    anomaly_detected: bool
    anomaly_type: Optional[str]
    frame_annotated: Optional[np.ndarray] = field(default=None, repr=False)


class VehicleDetector:
    def __init__(self, model_path: str = "yolov8n.pt", roi_line_y: float = 0.6):
        """
        model_path  : YOLOv8 weights (auto-downloaded on first run)
        roi_line_y  : fractional Y position of the counting line (0–1)
        """
        self.model = YOLO(model_path) if YOLO_AVAILABLE else None
        self.roi_line_y = roi_line_y
        self._prev_centroids: dict = {}
        self._stall_counters: dict = {}
        self._crossing_buffer: deque = deque(maxlen=300)  # last 5 min @ 1fps
        self._frame_count = 0

    # ------------------------------------------------------------------
    def analyze_frame(self, frame: np.ndarray) -> FrameAnalysis:
        h, w = frame.shape[:2]
        roi_y = int(h * self.roi_line_y)
        ts = time.time()

        if self.model is None:
            return self._mock_analysis(ts)

        results = self.model(frame, verbose=False)[0]
        boxes = results.boxes

        vehicle_count = 0
        current_centroids = {}
        anomaly = False
        anomaly_type = None

        for box in boxes:
            cls = int(box.cls[0])
            if cls not in VEHICLE_CLASSES:
                continue
            vehicle_count += 1
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            track_id = int(box.id[0]) if box.id is not None else id(box)
            current_centroids[track_id] = (cx, cy)

            # Stall detection
            if track_id in self._prev_centroids:
                px, py = self._prev_centroids[track_id]
                speed = np.hypot(cx - px, cy - py)
                if speed < ANOMALY_THRESHOLD_SPEED:
                    self._stall_counters[track_id] = self._stall_counters.get(track_id, 0) + 1
                else:
                    self._stall_counters[track_id] = 0

                if self._stall_counters.get(track_id, 0) >= ANOMALY_WINDOW:
                    anomaly = True
                    anomaly_type = f"stalled_{VEHICLE_CLASSES[cls]}"

            # ROI line crossing
            if track_id in self._prev_centroids:
                prev_cy = self._prev_centroids[track_id][1]
                if prev_cy < roi_y <= cy or cy < roi_y <= prev_cy:
                    self._crossing_buffer.append(ts)

            # Annotate
            color = (0, 0, 255) if self._stall_counters.get(track_id, 0) >= ANOMALY_WINDOW else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, VEHICLE_CLASSES[cls], (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        self._prev_centroids = current_centroids
        self._frame_count += 1

        # Flow rate: crossings in last 60 s
        now = time.time()
        recent = [t for t in self._crossing_buffer if now - t <= 60]
        flow_rate = len(recent)  # vehicles/min

        frame_area = (h * w) / 10000  # per 100px²
        density = vehicle_count / frame_area if frame_area > 0 else 0

        cv2.line(frame, (0, roi_y), (w, roi_y), (255, 255, 0), 2)
        cv2.putText(frame, f"Count:{vehicle_count} Flow:{flow_rate}/min",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return FrameAnalysis(
            timestamp=ts,
            vehicle_count=vehicle_count,
            density=round(density, 3),
            flow_rate=flow_rate,
            anomaly_detected=anomaly,
            anomaly_type=anomaly_type,
            frame_annotated=frame,
        )

    # ------------------------------------------------------------------
    def _mock_analysis(self, ts: float) -> FrameAnalysis:
        """Returns synthetic data when YOLO is unavailable (testing mode)."""
        import random
        count = random.randint(5, 40)
        # BUG FIX: anomaly_detected and anomaly_type must be consistent —
        # previously two independent random calls could give anomaly_detected=True
        # but anomaly_type=None (or vice-versa).
        is_anomaly = random.random() < 0.05
        return FrameAnalysis(
            timestamp=ts,
            vehicle_count=count,
            density=round(count / 64, 3),
            flow_rate=random.randint(2, 20),
            anomaly_detected=is_anomaly,
            anomaly_type="stalled_car" if is_anomaly else None,
        )

    # ------------------------------------------------------------------
    def run_stream(self, source, max_frames: int = None):
        """Generator — yields FrameAnalysis for each processed frame.
        source can be an int (webcam index) or str (RTSP/file path).
        BUG FIX: str | int union syntax requires Python 3.10+; use plain annotation
        for broader compatibility. Also convert string digits to int for webcam.
        """
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"[VehicleDetector] Cannot open stream: {source}")
        processed = 0
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                yield self.analyze_frame(frame)
                processed += 1
                if max_frames and processed >= max_frames:
                    break
        finally:
            cap.release()
