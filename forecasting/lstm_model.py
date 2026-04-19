"""
LSTM-based temporal forecasting engine.
Predicts probability of Level-5 (Standstill) congestion
in the next 15, 30, and 45 minutes.
"""

import numpy as np
import torch
import torch.nn as nn
from collections import deque
from dataclasses import dataclass
from typing import Optional

SEQUENCE_LEN = 20       # look-back window (readings)
INPUT_FEATURES = 4      # [congestion_level, density, flow_rate, speed_ratio]
HIDDEN_SIZE = 64
NUM_LAYERS = 2
FORECAST_HORIZONS = [15, 30, 45]  # minutes


@dataclass
class ForecastResult:
    horizon_minutes: int
    standstill_probability: float   # 0–1
    predicted_level: int            # 1–5
    confidence: float


class TrafficLSTM(nn.Module):
    def __init__(self, input_size=INPUT_FEATURES, hidden=HIDDEN_SIZE, layers=NUM_LAYERS):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden, len(FORECAST_HORIZONS))   # one output per horizon
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (batch, seq_len, features)
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])   # last timestep
        return self.sigmoid(out)       # probabilities


class TrafficForecaster:
    def __init__(self, model_path: Optional[str] = None):
        self.model = TrafficLSTM()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"[Forecaster] Loaded weights from {model_path}")
        else:
            print("[Forecaster] No weights loaded — using untrained model (demo mode).")

        self.model.eval()
        self._buffer: deque = deque(maxlen=SEQUENCE_LEN)

    # ------------------------------------------------------------------
    def push(self, congestion_level: int, density: float,
             flow_rate: float, speed_ratio: float):
        """Add one timestep reading to the rolling buffer."""
        self._buffer.append([
            congestion_level / 5.0,     # normalize to [0,1]
            min(density, 1.0),
            min(flow_rate / 30.0, 1.0),
            speed_ratio,
        ])

    # ------------------------------------------------------------------
    def predict(self) -> list:
        """Returns forecasts for all horizons. Needs >= SEQUENCE_LEN readings.
        BUG FIX: list[ForecastResult] generic syntax requires Python 3.9+.
        Also: when buffer has exactly SEQUENCE_LEN items, squeeze() on a 1D
        tensor of size 3 is fine, but if FORECAST_HORIZONS ever has 1 item
        squeeze() collapses to scalar — use reshape(-1) instead for safety.
        """
        if len(self._buffer) < SEQUENCE_LEN:
            return self._heuristic_forecast()

        seq = np.array(self._buffer, dtype=np.float32)
        tensor = torch.tensor(seq).unsqueeze(0).to(self.device)  # (1, seq, features)

        with torch.no_grad():
            probs = self.model(tensor).reshape(-1).cpu().numpy()

        results = []
        for i, horizon in enumerate(FORECAST_HORIZONS):
            p = float(probs[i])
            level = self._prob_to_level(p)
            results.append(ForecastResult(
                horizon_minutes=horizon,
                standstill_probability=round(p, 3),
                predicted_level=level,
                confidence=round(0.5 + abs(p - 0.5), 3),
            ))
        return results

    # ------------------------------------------------------------------
    def _prob_to_level(self, p: float) -> int:
        if p >= 0.85: return 5
        if p >= 0.65: return 4
        if p >= 0.45: return 3
        if p >= 0.25: return 2
        return 1

    # ------------------------------------------------------------------
    def _heuristic_forecast(self) -> list:
        """Simple trend extrapolation when buffer is not full yet."""
        if not self._buffer:
            return [ForecastResult(h, 0.1, 1, 0.5) for h in FORECAST_HORIZONS]

        recent = list(self._buffer)
        avg_level = np.mean([r[0] * 5 for r in recent])
        trend = (recent[-1][0] - recent[0][0]) * 5 if len(recent) > 1 else 0

        results = []
        for horizon in FORECAST_HORIZONS:
            projected = avg_level + trend * (horizon / 15)
            projected = float(max(1, min(5, projected)))
            p = (projected - 1) / 4
            # BUG FIX: round(projected) returns float in Python 3 — cast to int
            results.append(ForecastResult(
                horizon_minutes=horizon,
                standstill_probability=round(p, 3),
                predicted_level=int(round(projected)),
                confidence=0.55,
            ))
        return results

    # ------------------------------------------------------------------
    def train(self, X: np.ndarray, y: np.ndarray,
              epochs: int = 50, lr: float = 1e-3):
        """
        X: (samples, SEQUENCE_LEN, INPUT_FEATURES)
        y: (samples, 3) — binary labels for each horizon
        """
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.BCELoss()

        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        y_t = torch.tensor(y, dtype=torch.float32).to(self.device)

        for epoch in range(epochs):
            optimizer.zero_grad()
            out = self.model(X_t)
            loss = criterion(out, y_t)
            loss.backward()
            optimizer.step()
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{epochs}  Loss: {loss.item():.4f}")

        self.model.eval()
        print("[Forecaster] Training complete.")
