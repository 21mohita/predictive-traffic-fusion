"""
Main orchestrator — wires together all four components:
  1. CCTV Vision (YOLOv8)
  2. Google Maps API
  3. Fusion Correlator
  4. LSTM Forecaster

Run modes:
  python main.py --mode demo      # fully mocked, no API keys needed
  python main.py --mode live      # requires .env with real keys + CCTV stream
  python main.py --mode dashboard # launch GIS dashboard only
"""

import argparse
import sys
import time
import os

sys.path.insert(0, os.path.dirname(__file__))

from vision.detector import VehicleDetector
from geospatial.maps_client import MapsClient
from fusion.correlator import FusionCorrelator
from forecasting.lstm_model import TrafficForecaster

# Sample road segment (Silk Board, Bangalore)
DEMO_SEGMENT = {
    "id": "Silk_Board",
    "origin": (12.9177, 77.6228),
    "destination": (12.9150, 77.6270),
}


def run_demo(iterations: int = 10):
    print("\n=== Traffic Fusion — DEMO MODE ===\n")

    detector = VehicleDetector()          # mock mode (no YOLO weights needed)
    maps = MapsClient()                   # mock mode (no API key needed)
    correlator = FusionCorrelator(flow_baseline=15.0)
    forecaster = TrafficForecaster()      # untrained LSTM (demo)

    for i in range(iterations):
        print(f"--- Tick {i+1}/{iterations} ---")

        # 1. Vision
        vision = detector._mock_analysis(time.time())
        print(f"  [CCTV]    count={vision.vehicle_count}  density={vision.density}"
              f"  flow={vision.flow_rate}/min  anomaly={vision.anomaly_detected}")

        # 2. Maps
        seg_data = maps.fetch_segment(
            DEMO_SEGMENT["origin"], DEMO_SEGMENT["destination"], DEMO_SEGMENT["id"]
        )
        print(f"  [Maps]    level={seg_data.congestion_level}  speed_ratio={seg_data.speed_ratio}")

        # 3. Fusion
        fused = correlator.fuse(vision, seg_data)
        print(f"  [Fusion]  level={fused.congestion_level}  conf={fused.confidence}"
              f"  fp={fused.false_positive}  notes: {fused.notes}")

        # 4. Forecast
        forecaster.push(fused.congestion_level, fused.visual_density,
                        fused.visual_flow, fused.maps_speed_ratio)
        forecasts = forecaster.predict()
        for f in forecasts:
            print(f"  [LSTM]    +{f.horizon_minutes}min → Level {f.predicted_level}"
                  f"  standstill_prob={f.standstill_probability:.2%}")

        print()
        time.sleep(0.5)

    print("Demo complete.")


def run_live(stream_url):
    """stream_url: RTSP string or int webcam index."""
    print("\n=== Traffic Fusion — LIVE MODE ===\n")

    detector = VehicleDetector()
    maps = MapsClient()
    correlator = FusionCorrelator()
    forecaster = TrafficForecaster()

    for vision in detector.run_stream(stream_url):
        seg_data = maps.fetch_segment(
            DEMO_SEGMENT["origin"], DEMO_SEGMENT["destination"], DEMO_SEGMENT["id"]
        )
        fused = correlator.fuse(vision, seg_data)
        forecaster.push(fused.congestion_level, fused.visual_density,
                        fused.visual_flow, fused.maps_speed_ratio)
        forecasts = forecaster.predict()

        print(f"[{time.strftime('%H:%M:%S')}] Level={fused.congestion_level} "
              f"Conf={fused.confidence} | "
              + " | ".join(f"+{f.horizon_minutes}m→L{f.predicted_level}" for f in forecasts))


def run_dashboard():
    print("\n=== Traffic Fusion — DASHBOARD MODE ===")
    print("Open http://localhost:5050 in your browser.\n")
    # BUG FIX: os.chdir breaks relative imports when dirname is empty string.
    # Use abspath to always get a real path.
    base_dir = os.path.abspath(os.path.dirname(__file__) or ".")
    os.chdir(base_dir)
    from dashboard.app import app, _background_updater
    import threading
    t = threading.Thread(target=_background_updater, daemon=True)
    t.start()
    app.run(debug=False, port=5050)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Traffic Fusion System")
    parser.add_argument("--mode", choices=["demo", "live", "dashboard"], default="demo")
    parser.add_argument("--stream", default="0", help="CCTV stream URL or webcam index")
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()

    if args.mode == "demo":
        run_demo(args.iterations)
    elif args.mode == "live":
        # BUG FIX: args.stream is always str from argparse; convert digit strings to int
        stream_src = int(args.stream) if args.stream.isdigit() else args.stream
        run_live(stream_src)
    elif args.mode == "dashboard":
        run_dashboard()
