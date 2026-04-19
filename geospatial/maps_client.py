"""
Google Maps API client.
Fetches real-time traffic speed, congestion level, and ETA for road segments.
"""

import os
import time
import requests
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

GMAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "")

# Congestion level mapping based on speed ratio (current/free-flow)
def _speed_ratio_to_level(ratio: float) -> int:
    """Returns congestion level 1–5 (5 = standstill)."""
    if ratio >= 0.85:   return 1  # Free flow
    if ratio >= 0.65:   return 2  # Light
    if ratio >= 0.45:   return 3  # Moderate
    if ratio >= 0.25:   return 4  # Heavy
    return 5                       # Standstill


@dataclass
class SegmentData:
    segment_id: str
    origin: tuple          # (lat, lng)
    destination: tuple     # (lat, lng)
    timestamp: float
    duration_sec: int      # current ETA
    duration_free_sec: int # free-flow ETA
    speed_ratio: float     # current / free-flow
    congestion_level: int  # 1–5
    distance_m: int


class MapsClient:
    BASE_URL = "https://maps.googleapis.com/maps/api/distancematrix/json"

    def __init__(self, api_key: str = GMAPS_API_KEY):
        if not api_key:
            print("[MapsClient] WARNING: No API key — running in mock mode.")
        self.api_key = api_key

    # ------------------------------------------------------------------
    def fetch_segment(self, origin: tuple, destination: tuple,
                      segment_id: str = "seg_0") -> SegmentData:
        if not self.api_key:
            return self._mock_segment(origin, destination, segment_id)

        params = {
            "origins": f"{origin[0]},{origin[1]}",
            "destinations": f"{destination[0]},{destination[1]}",
            "departure_time": "now",
            "traffic_model": "best_guess",
            "key": self.api_key,
        }
        resp = requests.get(self.BASE_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        element = data["rows"][0]["elements"][0]
        duration_sec = element["duration_in_traffic"]["value"]
        duration_free = element["duration"]["value"]
        distance_m = element["distance"]["value"]
        ratio = duration_free / duration_sec if duration_sec > 0 else 1.0

        return SegmentData(
            segment_id=segment_id,
            origin=origin,
            destination=destination,
            timestamp=time.time(),
            duration_sec=duration_sec,
            duration_free_sec=duration_free,
            speed_ratio=round(ratio, 3),
            congestion_level=_speed_ratio_to_level(ratio),
            distance_m=distance_m,
        )

    # ------------------------------------------------------------------
    def fetch_multiple(self, segments: list) -> list:
        """segments: list of {id, origin, destination}
        BUG FIX: list[dict] generic syntax requires Python 3.9+; use plain list.
        """
        return [
            self.fetch_segment(s["origin"], s["destination"], s["id"])
            for s in segments
        ]

    # ------------------------------------------------------------------
    def _mock_segment(self, origin, destination, segment_id) -> SegmentData:
        import random
        ratio = round(random.uniform(0.1, 1.0), 3)
        free = random.randint(120, 600)
        # BUG FIX: int(free / ratio) can produce ZeroDivisionError if ratio rounds to 0.
        # Guard with max(1, ratio).
        duration_sec = int(free / max(ratio, 0.01))
        return SegmentData(
            segment_id=segment_id,
            origin=origin,
            destination=destination,
            timestamp=time.time(),
            duration_sec=duration_sec,
            duration_free_sec=free,
            speed_ratio=ratio,
            congestion_level=_speed_ratio_to_level(ratio),
            distance_m=random.randint(500, 5000),
        )
