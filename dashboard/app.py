"""
Flask + Folium GIS Dashboard.
Displays predicted hotspots, congestion levels, and CCTV thumbnails.
"""

import os
import sys
import time
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flask import Flask, jsonify, render_template_string
import folium

from data.mock_data import generate_mock_state

app = Flask(__name__)

# Shared state updated by background thread
_state_lock = threading.Lock()
_current_state = {"segments": [], "last_updated": 0}

LEVEL_COLORS = {1: "green", 2: "lightgreen", 3: "orange", 4: "red", 5: "darkred"}

MAP_CENTER = [12.9716, 77.5946]   # Bangalore — change to your city


# ------------------------------------------------------------------
def _build_map(segments: list) -> str:
    m = folium.Map(location=MAP_CENTER, zoom_start=13, tiles="CartoDB positron")

    for seg in segments:
        lvl = seg["congestion_level"]
        color = LEVEL_HEX.get(lvl, "#888")
        label = LEVEL_LABELS.get(lvl, "Unknown")

        forecast_lines = "<br>".join(
            f"+{f['horizon_minutes']}min &rarr; <b>L{f['predicted_level']}</b> "
            f"({f['standstill_probability'] * 100:.0f}% standstill)"
            for f in seg.get("forecasts", [])
        )
        anomaly_html = (
            "<div style='background:#7f1d1d;color:#fca5a5;padding:4px 6px;"
            "border-radius:4px;margin:4px 0;font-size:11px;'>"
            f"&#9888; ANOMALY: {seg.get('notes','')}</div>"
            if seg.get("anomaly_confirmed") else ""
        )
        popup_html = (
            f"<div style='font-family:Arial;min-width:220px'>"
            f"<b style='font-size:13px'>{seg['segment_id'].replace('_',' ')}</b><br>"
            f"<span style='background:{color};color:#fff;padding:1px 6px;"
            f"border-radius:10px;font-size:11px'>{label} (Level {lvl})</span><br><br>"
            f"{anomaly_html}"
            f"<b>Visual (CCTV):</b><br>"
            f"&nbsp; Density: {seg['visual_density']} veh/100px&sup2;<br>"
            f"&nbsp; Flow: {seg['visual_flow']} veh/min<br><br>"
            f"<b>Maps API:</b><br>"
            f"&nbsp; Speed ratio: {seg['maps_speed_ratio']*100:.0f}% of free-flow<br><br>"
            f"<b>LSTM Forecast:</b><br>{forecast_lines}<br><br>"
            f"<span style='color:#888;font-size:10px'>Confidence: {seg['confidence']*100:.0f}%</span>"
            f"</div>"
        )

        folium.CircleMarker(
            location=seg["origin"],
            radius=10 + lvl * 4,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"<b>{seg['segment_id'].replace('_',' ')}</b> — {label} (L{lvl})",
        ).add_to(m)

        folium.PolyLine(
            [seg["origin"], seg["destination"]],
            color=color,
            weight=5,
            opacity=0.9,
            tooltip=seg["segment_id"].replace("_", " "),
        ).add_to(m)

    return m._repr_html_()


LEVEL_LABELS = {1: "Free Flow", 2: "Light", 3: "Moderate", 4: "Heavy", 5: "Standstill"}
LEVEL_HEX    = {1: "#22c55e", 2: "#86efac", 3: "#f97316", 4: "#ef4444", 5: "#7f1d1d"}

# ------------------------------------------------------------------
DASHBOARD_HTML = """
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Traffic Fusion Dashboard</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', Arial, sans-serif; background: #0f172a; color: #e2e8f0; height: 100vh; display: flex; flex-direction: column; }

    /* ── TOP BAR ── */
    #topbar {
      background: #1e293b;
      border-bottom: 2px solid #e94560;
      padding: 10px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-shrink: 0;
    }
    #topbar h1 { font-size: 1.1rem; color: #e94560; letter-spacing: 1px; }
    #kpi-row { display: flex; gap: 12px; }
    .kpi {
      background: #0f3460;
      border: 1px solid #334155;
      border-radius: 8px;
      padding: 6px 18px;
      text-align: center;
      min-width: 90px;
    }
    .kpi-label { font-size: 0.65rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; }
    .kpi-value { font-size: 1.5rem; font-weight: 700; color: #e94560; line-height: 1.2; }
    #refresh-time { font-size: 0.72rem; color: #64748b; }

    /* ── MAIN BODY ── */
    #main { display: flex; flex: 1; overflow: hidden; }

    /* ── MAP PANEL ── */
    #map-panel { flex: 1; position: relative; }
    #map-frame { width: 100%; height: 100%; border: none; }

    /* ── LEGEND overlay on map ── */
    #legend {
      position: absolute;
      bottom: 24px;
      left: 12px;
      background: rgba(15,23,42,0.92);
      border: 1px solid #334155;
      border-radius: 8px;
      padding: 10px 14px;
      z-index: 9999;
      font-size: 0.78rem;
    }
    #legend h4 { color: #94a3b8; margin-bottom: 6px; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 1px; }
    .legend-row { display: flex; align-items: center; gap: 8px; margin: 3px 0; }
    .legend-dot { width: 14px; height: 14px; border-radius: 50%; flex-shrink: 0; }

    /* ── SIDE PANEL ── */
    #side-panel {
      width: 360px;
      background: #1e293b;
      border-left: 1px solid #334155;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      flex-shrink: 0;
    }
    #side-panel h2 {
      padding: 12px 16px;
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 1px;
      color: #94a3b8;
      border-bottom: 1px solid #334155;
      flex-shrink: 0;
    }
    #segment-list { overflow-y: auto; flex: 1; }

    /* ── SEGMENT CARD ── */
    .seg-card {
      border-bottom: 1px solid #1e3a5f;
      padding: 12px 16px;
      cursor: pointer;
      transition: background 0.15s;
    }
    .seg-card:hover { background: #0f3460; }
    .seg-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
    .seg-name { font-weight: 600; font-size: 0.9rem; color: #e2e8f0; }
    .level-badge {
      font-size: 0.7rem;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 12px;
      color: #fff;
    }
    .seg-meta { display: flex; gap: 12px; font-size: 0.75rem; color: #94a3b8; margin-bottom: 8px; }
    .seg-meta span { display: flex; align-items: center; gap: 3px; }

    /* anomaly alert */
    .anomaly-alert {
      background: #7f1d1d;
      border: 1px solid #ef4444;
      border-radius: 6px;
      padding: 4px 8px;
      font-size: 0.72rem;
      color: #fca5a5;
      margin-bottom: 6px;
    }

    /* forecast mini-bar */
    .forecast-row { display: flex; gap: 6px; }
    .fc-box {
      flex: 1;
      background: #0f172a;
      border: 1px solid #334155;
      border-radius: 6px;
      padding: 5px 4px;
      text-align: center;
      font-size: 0.68rem;
    }
    .fc-box .fc-time { color: #64748b; margin-bottom: 2px; }
    .fc-box .fc-level { font-weight: 700; font-size: 0.85rem; }
    .fc-box .fc-prob { color: #94a3b8; font-size: 0.65rem; }

    /* scrollbar */
    #segment-list::-webkit-scrollbar { width: 5px; }
    #segment-list::-webkit-scrollbar-track { background: #1e293b; }
    #segment-list::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
  </style>
</head>
<body>

<!-- TOP BAR -->
<div id="topbar">
  <h1>&#128246; Traffic Fusion Intelligence Dashboard</h1>
  <div id="kpi-row">
    <div class="kpi">
      <div class="kpi-label">Segments</div>
      <div class="kpi-value" id="kpi-total">—</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Hotspots L4+</div>
      <div class="kpi-value" id="kpi-hotspots" style="color:#ef4444">—</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Anomalies</div>
      <div class="kpi-value" id="kpi-anomalies" style="color:#f97316">—</div>
    </div>
  </div>
  <div id="refresh-time">Loading...</div>
</div>

<!-- MAIN -->
<div id="main">

  <!-- MAP -->
  <div id="map-panel">
    <iframe id="map-frame" src="/map"></iframe>
    <div id="legend">
      <h4>Congestion Level</h4>
      <div class="legend-row"><div class="legend-dot" style="background:#22c55e"></div> L1 — Free Flow</div>
      <div class="legend-row"><div class="legend-dot" style="background:#86efac"></div> L2 — Light</div>
      <div class="legend-row"><div class="legend-dot" style="background:#f97316"></div> L3 — Moderate</div>
      <div class="legend-row"><div class="legend-dot" style="background:#ef4444"></div> L4 — Heavy</div>
      <div class="legend-row"><div class="legend-dot" style="background:#7f1d1d"></div> L5 — Standstill</div>
      <div style="margin-top:8px; color:#64748b; font-size:0.65rem;">&#9679; Circle size = severity<br>Click circle for details</div>
    </div>
  </div>

  <!-- SIDE PANEL -->
  <div id="side-panel">
    <h2>&#128205; Live Road Segments</h2>
    <div id="segment-list">Loading segments...</div>
  </div>

</div>

<script>
  const LEVEL_COLORS = {1:'#22c55e', 2:'#86efac', 3:'#f97316', 4:'#ef4444', 5:'#7f1d1d'};
  const LEVEL_LABELS = {1:'Free Flow', 2:'Light', 3:'Moderate', 4:'Heavy', 5:'Standstill'};

  function renderSegments(segments) {
    const list = document.getElementById('segment-list');
    list.innerHTML = segments.map(seg => {
      const lvl = seg.congestion_level;
      const color = LEVEL_COLORS[lvl] || '#888';
      const label = LEVEL_LABELS[lvl] || 'Unknown';
      const anomalyHtml = seg.anomaly_confirmed
        ? `<div class="anomaly-alert">&#9888; ANOMALY DETECTED — ${seg.notes}</div>`
        : '';
      const fpHtml = seg.false_positive
        ? `<div style="font-size:0.7rem;color:#fbbf24;margin-bottom:4px;">&#9432; False positive filtered (Maps vs CCTV mismatch)</div>`
        : '';
      const forecasts = (seg.forecasts || []).map(f => `
        <div class="fc-box">
          <div class="fc-time">+${f.horizon_minutes}min</div>
          <div class="fc-level" style="color:${LEVEL_COLORS[f.predicted_level]||'#888'}">L${f.predicted_level}</div>
          <div class="fc-prob">${(f.standstill_probability*100).toFixed(0)}% jam</div>
        </div>`).join('');

      return `
        <div class="seg-card">
          <div class="seg-header">
            <span class="seg-name">${seg.segment_id.replace(/_/g,' ')}</span>
            <span class="level-badge" style="background:${color}">${label}</span>
          </div>
          ${anomalyHtml}${fpHtml}
          <div class="seg-meta">
            <span>&#128663; Density: ${seg.visual_density}</span>
            <span>&#10145; Flow: ${seg.visual_flow} veh/min</span>
            <span>&#128337; Speed: ${(seg.maps_speed_ratio*100).toFixed(0)}%</span>
          </div>
          <div style="font-size:0.7rem;color:#64748b;margin-bottom:6px;">
            Confidence: ${(seg.confidence*100).toFixed(0)}% &nbsp;|&nbsp; ${seg.notes}
          </div>
          <div style="font-size:0.68rem;color:#64748b;margin-bottom:4px;">LSTM FORECAST (standstill probability)</div>
          <div class="forecast-row">${forecasts}</div>
        </div>`;
    }).join('');
  }

  function refresh() {
    fetch('/api/state')
      .then(r => r.json())
      .then(d => {
        document.getElementById('kpi-total').textContent = d.total_segments;
        document.getElementById('kpi-hotspots').textContent = d.hotspots;
        document.getElementById('kpi-anomalies').textContent = d.anomalies;
        document.getElementById('refresh-time').textContent = 'Live \u2022 Updated ' + new Date().toLocaleTimeString();
        renderSegments(d.segments);
        document.getElementById('map-frame').src = '/map?' + Date.now();
      });
  }

  refresh();
  setInterval(refresh, 15000);
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML)


@app.route("/map")
def map_view():
    with _state_lock:
        segs = _current_state["segments"]
    return _build_map(segs)


@app.route("/api/state")
def api_state():
    with _state_lock:
        segs = _current_state["segments"]
    return jsonify({
        "total_segments": len(segs),
        "hotspots": sum(1 for s in segs if s["congestion_level"] >= 4),
        "anomalies": sum(1 for s in segs if s.get("anomaly_confirmed")),
        "segments": segs,
    })


# ------------------------------------------------------------------
def _background_updater():
    """Simulates live data ingestion every 15 seconds."""
    while True:
        state = generate_mock_state()
        with _state_lock:
            _current_state["segments"] = state
            _current_state["last_updated"] = time.time()
        time.sleep(15)


if __name__ == "__main__":
    t = threading.Thread(target=_background_updater, daemon=True)
    t.start()
    import os
    port = int(os.environ.get("PORT", 5050))
    app.run(debug=False, host="0.0.0.0", port=port)
