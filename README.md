# Hybrid Predictive Traffic Intelligence System

Fuses CCTV visual analytics with Google Maps API data to predict traffic congestion.

## Architecture

```
CCTV Feed → YOLOv8 Detector → vehicle count, density, flow, anomalies
                                        ↓
Google Maps API → congestion level, speed ratio, ETA
                                        ↓
                          Fusion Correlator (false-positive filter)
                                        ↓
                          LSTM Forecaster → Level prediction @ 15/30/45 min
                                        ↓
                          Flask + Folium GIS Dashboard
```

## Quick Start

```bash
cd traffic-fusion
pip install -r requirements.txt

# Demo mode (no API keys, no camera needed)
python main.py --mode demo

# Dashboard mode
python main.py --mode dashboard
# → open http://localhost:5050

# Live mode (requires .env with GOOGLE_MAPS_API_KEY + CCTV stream)
cp .env.example .env   # fill in your keys
python main.py --mode live --stream rtsp://your_camera/stream
```

## Components

| File | Role |
|------|------|
| `vision/detector.py` | YOLOv8 vehicle detection, stall anomaly detection |
| `geospatial/maps_client.py` | Google Maps Distance Matrix API ingestion |
| `fusion/correlator.py` | Cross-modal false-positive elimination |
| `forecasting/lstm_model.py` | LSTM standstill probability forecasting |
| `dashboard/app.py` | Flask + Folium interactive GIS dashboard |
| `data/mock_data.py` | Synthetic data generator for demo/testing |

## Training the LSTM

```python
from forecasting.lstm_model import TrafficForecaster
import numpy as np

forecaster = TrafficForecaster()
# X shape: (samples, 20, 4)  — 20 timesteps, 4 features
# y shape: (samples, 3)      — binary standstill label per horizon
X = np.random.rand(1000, 20, 4).astype(np.float32)
y = (np.random.rand(1000, 3) > 0.7).astype(np.float32)
forecaster.train(X, y, epochs=50)
torch.save(forecaster.model.state_dict(), "model.pt")
```
