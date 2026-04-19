"""
Cross-Modal Fusion Layer.
Correlates CCTV visual counts with Google Maps congestion alerts
to eliminate false positives and produce a unified FusedReading.
"""

import time
from dataclasses import dataclass
from typing import Optional

from vision.detector import FrameAnalysis
from geospatial.maps_client import SegmentData


# Thresholds for fusion logic
DENSITY_HIGH = 0.30          # vehicles per 100px² — "visually congested"
DENSITY_LOW  = 0.08          # "visually clear"
FLOW_DROP_RATIO = 0.4        # flow < 40% of baseline → inflow collapse


@dataclass
class FusedReading:
    segment_id: str
    timestamp: float
    congestion_level: int        # 1–5 (reconciled)
    confidence: float            # 0–1
    false_positive: bool         # Maps said congested but CCTV disagrees
    anomaly_confirmed: bool      # CCTV anomaly + Maps slowdown agree
    visual_density: float
    visual_flow: float
    maps_speed_ratio: float
    notes: str


class FusionCorrelator:
    def __init__(self, flow_baseline: float = 15.0):
        """
        flow_baseline: expected vehicles/min under free-flow conditions.
        Calibrate this per intersection.
        """
        self.flow_baseline = flow_baseline

    # ------------------------------------------------------------------
    def fuse(self, vision: FrameAnalysis, maps: SegmentData) -> FusedReading:
        notes_parts = []
        false_positive = False
        anomaly_confirmed = False
        confidence = 0.5

        maps_congested = maps.congestion_level >= 3
        vision_congested = vision.density >= DENSITY_HIGH
        vision_clear = vision.density <= DENSITY_LOW
        # BUG FIX: ZeroDivisionError if flow_baseline is 0. Guard it.
        flow_collapsed = (vision.flow_rate / max(self.flow_baseline, 0.01)) < FLOW_DROP_RATIO

        # --- False positive detection ---
        if maps_congested and vision_clear and not vision.anomaly_detected:
            false_positive = True
            congestion_level = min(maps.congestion_level, 2)
            confidence = 0.75
            notes_parts.append("Maps shows congestion but CCTV is clear — likely signal delay.")

        # --- Anomaly confirmation ---
        # BUG FIX: vision.anomaly_type could be None when anomaly_detected=True
        # in edge cases. Guard the f-string.
        elif vision.anomaly_detected and maps_congested:
            anomaly_confirmed = True
            congestion_level = max(maps.congestion_level, 4)
            confidence = 0.92
            atype = vision.anomaly_type or "unknown"
            notes_parts.append(f"Anomaly confirmed: {atype} + Maps slowdown.")

        # --- Both agree on congestion ---
        elif maps_congested and vision_congested:
            congestion_level = maps.congestion_level
            confidence = 0.88
            notes_parts.append("Both sources confirm congestion.")

        # --- Flow collapse (inflow drying up — jam forming) ---
        elif flow_collapsed and maps.congestion_level >= 2:
            congestion_level = maps.congestion_level + 1
            confidence = 0.70
            notes_parts.append("Flow collapse detected — jam likely forming upstream.")

        # --- Both agree: clear ---
        else:
            congestion_level = maps.congestion_level
            confidence = 0.80
            notes_parts.append("Normal conditions.")

        congestion_level = max(1, min(5, congestion_level))

        return FusedReading(
            segment_id=maps.segment_id,
            timestamp=time.time(),
            congestion_level=congestion_level,
            confidence=round(confidence, 3),
            false_positive=false_positive,
            anomaly_confirmed=anomaly_confirmed,
            visual_density=vision.density,
            visual_flow=vision.flow_rate,
            maps_speed_ratio=maps.speed_ratio,
            notes=" | ".join(notes_parts),
        )
