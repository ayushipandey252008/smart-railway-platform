# Smart Railway AI Platform

A Python-first Streamlit dashboard prototype for an Indian Railways / RPF
control-room AI safety monitoring system. Built entirely with Streamlit,
Pandas, and Plotly — no React/Vite/Node.js frontend.

Streamlit UI plus a FastAPI/SQLite backend. Pages load from the API when it
is running, and fall back to labelled mock data when it is not. See
`DEMO_GUIDE.md` for the operator walkthrough.

## Features

- Dashboard: live stats, camera grid, station map, recent alerts, alert
  summary donut chart, incident timeline, analytics
- Live Monitoring: full camera grid with working station/status/detection
  filters and search
- Alerts: filterable alert management with Acknowledge / Resolve actions
- Stations: searchable station directory with detail dialogs
- Cameras: full camera inventory table with filters and an expandable
  camera view
- Reports: configurable report generation with CSV (and optional PDF)
  download
- Analytics: trends, hourly alerts vs. resolved chart, priority breakdown
- Users: mock personnel directory (no real authentication yet)
- Settings: system toggles and alert threshold sliders
- Quick Actions (sidebar): simulated Broadcast Message, Record Incident,
  and Emergency Alarm dialogs

## Project structure

```text
smart-railway-ai/
├── app.py                  # Entry point — wires header/sidebar/pages together
├── requirements.txt
├── components/             # Reusable UI building blocks
├── view_pages/             # One module per navigation page (not "pages/" -
│                            #   avoids Streamlit's automatic multipage detection)
├── data/                   # Mock data, kept separate from UI code
├── utils/                  # Styling, helpers, SQLite database access
├── ai/                     # Modular inference: detect → track → analyze → alerts
│   ├── detector.py         # UI contract (MockRailwayDetector.detect)
│   ├── pipeline.py         # Orchestrator
│   ├── sources/            # Frame ingest (mock / OpenCV RTSP)
│   ├── detection/          # YOLO object/person detector
│   ├── tracking/           # ByteTrack
│   ├── analysis/           # Crowd, intrusion, unattended, behaviour, panic
│   ├── alerts/             # AlertCandidate generation (not persisted yet)
│   ├── datasets/           # Preparation only (no downloads)
│   ├── training/           # YOLO person-detection transfer learning
│   └── models/             # best.pt after a valid training run
└── database/               # SQLite database file (created automatically)
```

## Getting started (any Mac)

Needs Python 3.11+ (the training dataset is **not** required to run the app).

```bash
cd Smart-Railway-Platform
python3 -m venv .venv
.venv/bin/pip install -r requirements-frontend.txt -r requirements-backend.txt
chmod +x start.sh stop.sh
./start.sh
```

Then open **http://localhost:8501** and sign in as **Rajesh Kumar** / **railway123**.
Stop with `./stop.sh`.

`ai/models/person_detection/best.pt` must be present (it is in the share zip). First pip install downloads PyTorch/Ultralytics and can take several minutes.

What is in the product: `FEATURES.md`. Operator walkthrough: `DEMO_GUIDE.md`.

## Connecting real data later

- **Cameras**: replace `ai/video_processor.MockFrameSource` with
  `OpenCVFrameSource(rtsp_url_or_device_index)` — same interface, no UI
  changes needed.
- **AI detection**: keep `MockRailwayDetector.detect()` in the UI for now.
  The real stack is `ai.pipeline.build_pipeline(mock=False)` (YOLO +
  ByteTrack + analyzers). Data flow is documented in `ai/ARCHITECTURE.md`.
  A later drop can swap the camera grid to `PipelineRailwayDetector`.
- **Persistence**: `utils/database.py` already defines SQLite tables for
  cameras, alerts, stations, incidents, and users. Point the same functions
  at PostgreSQL later without touching the pages.
- **Mock data replacement**: each file in `data/` exposes plain functions
  (`filter_cameras`, `filter_alerts`, etc.) — swap the internals to query a
  real API/database while keeping the same function signatures.

## Notes

- Emergency Alarm, Broadcast Message, and Record Incident are simulated for
  demonstration purposes only — no real PA system or emergency services are
  contacted.
- PDF report generation requires `fpdf2` (included in requirements.txt); if
  it isn't installed, the Reports page still works and offers a CSV
  download.
- If `streamlit-folium`/`folium` aren't available, the Station Overview map
  automatically falls back to a styled Plotly map.

## Team
- Ananya Pattnayak: Streamlit front end
- Ayushi Pandey: Backend
