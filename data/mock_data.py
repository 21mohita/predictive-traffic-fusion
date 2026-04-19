"""
Generates realistic mock fused state for dashboard demo
when live CCTV / Maps API is unavailable.
"""

import random
import time

# Sample road segments in Bangalore
SEGMENTS = [
    {"id": "MG_Road_N",      "origin": [12.9758, 77.6095], "destination": [12.9800, 77.6100]},
    {"id": "Silk_Board",     "origin": [12.9177, 77.6228], "destination": [12.9150, 77.6270]},
    {"id": "Hebbal_Flyover", "origin": [13.0358, 77.5970], "destination": [13.0400, 77.5990]},
    {"id": "Koramangala",    "origin": [12.9352, 77.6245], "destination": [12.9380, 77.6280]},
    {"id": "Whitefield",     "origin": [12.9698, 77.7499], "destination": [12.9720, 77.7530]},
    {"id": "Electronic_City","origin": [12.8399, 77.6770], "destination": [12.8420, 77.6800]},
]


def _random_forecasts(base_level: int) -> list:
    forecasts = []
    for horizon in [15, 30, 45]:
        drift = random.uniform(-0.5, 0.8)
        level = max(1, min(5, round(base_level + drift)))
        p = (level - 1) / 4
        # BUG FIX: clamp probability to [0, 1] — random noise could push it negative
        prob = round(max(0.0, min(1.0, p + random.uniform(-0.05, 0.05))), 3)
        forecasts.append({
            "horizon_minutes": horizon,
            "predicted_level": level,
            "standstill_probability": prob,
        })
    return forecasts


def generate_mock_state() -> list:
    result = []
    for seg in SEGMENTS:
        level = random.choices([1, 2, 3, 4, 5], weights=[15, 25, 30, 20, 10])[0]
        density = round(random.uniform(0.05, 0.6), 3)
        flow = random.randint(2, 25)
        anomaly = random.random() < 0.08

        result.append({
            "segment_id": seg["id"],
            "origin": seg["origin"],
            "destination": seg["destination"],
            "timestamp": time.time(),
            "congestion_level": level,
            "visual_density": density,
            "visual_flow": flow,
            "maps_speed_ratio": round(random.uniform(0.1, 1.0), 3),
            "anomaly_confirmed": anomaly,
            "false_positive": random.random() < 0.05,
            "confidence": round(random.uniform(0.6, 0.95), 3),
            "notes": "Anomaly: stalled vehicle detected." if anomaly else "Normal conditions.",
            "forecasts": _random_forecasts(level),
        })
    return result
