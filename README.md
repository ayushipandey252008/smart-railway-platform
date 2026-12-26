# Smart Railway AI Platform

A team-built prototype of a railway safety control room for Indian Railways / RPF. It has a Streamlit front end, a FastAPI + SQLite backend and a modular AI pipeline.

## Team
- **Ananya Pattnayak:** Streamlit front end
- **Ayushi Pandey:** Backend

## What works today
- Dashboard, live monitoring, alerts, stations, cameras, reports and analytics pages
- Login, and data loaded from the API when the backend is running
- Labelled sample data when the backend is not running

## What is simulated
- Camera detections shown in the dashboard (the YOLO pipeline is not connected to the UI yet)
- Emergency alarm, broadcast message and record incident actions. No real emergency service is contacted.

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
- Users: mock personnel directory
- Settings: system toggles and alert threshold sliders
- Quick Actions (sidebar): simulated Broadcast Message, Record Incident,
  and Emergency Alarm dialogs

## Project structure

```text
smart-railway-platform/
├── app.py          # Entry point
├── frontend/
│   ├── components/ # Reusable UI parts
│   ├── view_pages/ # One file per page
│   ├── data/       # Sample data
│   └── utils/      # Styling, API client, helpers
├── backend/        # FastAPI app and database layer
├── ai/             # Detection, tracking, analysis and alerts
└── database/       # SQLite database
```

## Getting started

Needs Python 3.11 or newer.

```bash
git clone https://github.com/ayushipandey252008/smart-railway-platform.git
cd smart-railway-platform
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-frontend.txt -r requirements-backend.txt
chmod +x start.sh stop.sh
./start.sh
```

Open http://localhost:8501 and sign in with the demo account **Rajesh Kumar** / **railway123**. Stop with `./stop.sh`.

The first install downloads PyTorch and Ultralytics, so it can take several minutes. See `FEATURES.md` and `DEMO_GUIDE.md` for more.

## Connecting real data later

- **Cameras**: replace `ai/video_processor.MockFrameSource` with
  `OpenCVFrameSource(rtsp_url_or_device_index)` — same interface, no UI
  changes needed.
- **AI detection**: keep `MockRailwayDetector.detect()` in the UI for now.
  The real stack is `ai.pipeline.build_pipeline(mock=False)` (YOLO +
  ByteTrack + analyzers). Data flow is documented in `ai/ARCHITECTURE.md`.
  A later drop can swap the camera grid to `PipelineRailwayDetector`.
- **Persistence**: `frontend/utils/database.py` already defines SQLite tables for
  cameras, alerts, stations, incidents, and users. Point the same functions
  at PostgreSQL later without touching the pages.
- **Mock data replacement**: each file in `frontend/data/` exposes plain functions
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
