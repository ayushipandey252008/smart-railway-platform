# Smart Railway Surveillance Platform — Demo Guide

This is the operator walkthrough for a local demo. It does **not** claim live
station CCTV, passenger counts, emergency dispatch, or railway-platform
validation of the person detector.

## 1. Startup

From the project root (`Smart-Railway-Platform`):

One command: `./start.sh` (works from any directory; starts API + Streamlit). Stop with `./stop.sh`.

```bash
# one-time
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# optional: create/upgrade SQLite schema (also happens on API start)
PYTHONPATH=. .venv/bin/alembic upgrade head
PYTHONPATH=. .venv/bin/python -m backend.seed
```

Two processes:

```bash
# terminal A — API (SQLite, inference worker, camera workers, WebSocket)
# restart so the process loads best.pt; mock must be unset
cd /path/to/Smart-Railway-Platform
unset RAILWAY_INFERENCE_MOCK
PYTHONPATH=. .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# terminal B — Streamlit UI
cd /path/to/Smart-Railway-Platform
PYTHONPATH=. RAILWAY_API_URL=http://127.0.0.1:8000 .venv/bin/streamlit run app.py
```

UI: `http://localhost:8501`  
API health: `http://127.0.0.1:8000/health`

Restart the backend so it loads `ai/models/person_detection/best.pt`, and
leave `RAILWAY_INFERENCE_MOCK` **unset**. The header should then show
**SYSTEM ONLINE** rather than **API ONLINE · MOCK DETECTOR**. **MOCK DATA**
means Streamlit could not reach the API. **BACKEND OFFLINE** means the
health check failed.

## 2. Login

Demo password is defined in `backend/auth.py` as `RAILWAY_DEMO_PASSWORD`
(default **`railway123`**). Seeded Active users include:

| Username | Role |
|---|---|
| Rajesh Kumar | Admin |
| Anita Sharma | RPF Officer |
| Priya Nair | Control Room Operator |
| Suresh Iyer | Security Officer |

Inactive users (for example Vikram Singh) cannot sign in.

JWT is stored in Streamlit `session_state` and sent as `Authorization: Bearer`.
It is never placed in the URL. WebSocket auth uses a one-time ticket from
`POST /api/auth/ws-ticket`, then `{type: auth, ticket: ...}` as the first
socket message.

If the API is down, **Continue with mock data** opens the UI on static
fallback lists. That mode is labelled in the header and on each page.

## 3. Cameras and video upload

Camera inventory comes from SQLite. **Online / LIVE** is only true when a
stream worker is registered (uploaded file, `file:` URI, or RTSP). Seeded
cameras start **Offline** with detection `N/A`.

1. Open **Live Monitoring** or **Dashboard**.
2. Upload an MP4/AVI/MOV/MKV/WEBM clip on a camera card (max 50 MB / 60 s by
   default; the original filename is ignored).
3. Click **Run Detection**. The API stores the file under a UUID name,
   runs detect → ByteTrack → crowd/anomaly heuristics → alerts, writes
   SQLite rows, and attaches the file as that camera’s looping stream.
4. Detections and alerts appear on **Alerts**, **Cameras** (history expander),
   and as WebSocket toasts when the live listener is connected.

Process a single mock/sample/stream frame without upload:

```bash
curl -s -X POST http://127.0.0.1:8000/api/detections/process \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"camera_id":"CAM-01","source":"mock"}'
```

`source=stream` needs a live frame (upload first, or set `RAILWAY_CAMERA_STREAMS`).
`source=sample` uses the in-memory scripted scene — synthetic, not station CCTV.

Optional file/RTSP workers (credentials are redacted from logs):

```bash
export RAILWAY_CAMERA_CONFIG=backend/cameras.example.json
# or
export RAILWAY_CAMERA_STREAMS='CAM-01=file:path/to/clip.mp4'
```

## 4. Detections, alerts, analytics

| Surface | What is real | What is not |
|---|---|---|
| Alerts page | SQLite rows from the pipeline or Record Incident | Seeded mock alerts are removed on API start if they were never linked to a detection |
| Dashboard stat cards | Camera / alert / station counts from API+live overlay | Security status is derived from those counts |
| Analytics cards | Alerts Resolved is counted from stored alerts | Total Passengers, False Alerts, Response Time are **mock** |
| Hourly chart | — | **Mock** (`data/mock_analytics.py`); alerts store clock times, not dates |
| Reports table | Filtered SQLite alerts | Date From/To do not filter (no dates on alerts); False Alerts and Avg Response are mock |
| Stations | Live camera counts and active-alert totals | Crowd level is derived from detections/alerts, not a passenger census |
| Users | `users` table | Role permissions are not enforced in the UI |
| Settings | Stored in SQLite `settings` when the API is up | Session-only if the API is down |

Crowd risk (`LOW`/`MEDIUM`/`HIGH`/`CRITICAL`) is a **heuristic** over a time
window. One crowded frame is never `CRITICAL`. Stampede/panic labels need a
prior frame and a speed spike. They are **not** emergency dispatch.

## 5. WebSocket live updates

After a real login, Streamlit opens `ws://127.0.0.1:8000/ws/events` with a
ticket (not the JWT). Events: `detection`, `alert`, `alert_status`,
`camera_status`, `crowd_risk`. The `emergency` flag on an alert payload is a
**UI severity marker** (High / Person on Track, etc.). It does not contact
police, PA, or any external system.

Broadcast Message and Emergency Alarm in Quick Actions are **simulated**
dialogs. Success text says so; nothing is sent.

## 6. Person-detection training (transfer experiment)

This is an **initial transfer run** on RailGoerl onboard frames plus Open
Images bags. It is **not** railway-platform validation.

Training **stopped at epoch 39/50** by SIGTERM (user-requested early stop).
It did **not** hit Ultralytics patience. PID 40638 is dead; terminal 600472
exited 143. Remaining epochs will **not** run. Do not retrain.

Command that was used:

```bash
PYTHONPATH=. .venv/bin/python -m ai.training \
  --weights yolov8n.pt --epochs 50 --batch 8 --imgsz 640 \
  --device auto --workers 2 --patience 20 --seed 42
```

| Path | Role |
|---|---|
| `ai/models/runs/person_detection/weights/best.pt` | Best checkpoint from the run |
| `ai/models/person_detection/best.pt` | Copied from the run weights — this is what the API loads |
| `ai/models/person_detection/last.pt` | Copied last checkpoint |
| `ai/models/person_detection/results.csv` | Copied val history |
| `ai/models/person_detection/metrics.json` | Test-set metrics |
| `ai/models/person_detection/evaluation.md` | Test-set write-up |
| `ai/models/person_detection/confusion_matrix.png` | Test-set confusion matrix |

Val at last completed epoch 39: mAP50 **0.54155**, mAP50-95 **0.36926**,
precision **0.834**, recall **0.441**. Peak val mAP50 was epoch 38 (**0.571**).

Held-out **test** eval (`split=test`, 1921 images, MPS, imgsz 640):
precision **0.393**, recall **0.547**, mAP50 **0.454**, mAP50-95 **0.318**;
person mAP50-95 **0.456**; backpack/suitcase ~**0.13**. Transfer-set numbers
only — **not** railway-platform CCTV.

For the demo: **restart the backend** so it loads `best.pt`, **unset**
`RAILWAY_INFERENCE_MOCK`, and **upload a video** for a LIVE camera badge
(none is shipped). Analytics cards and Broadcast / Emergency Alarm remain
simulated as before.

```bash
unset RAILWAY_INFERENCE_MOCK
export RAILWAY_YOLO_WEIGHTS=ai/models/person_detection/best.pt
```

## 7. Limitations (read before the demo)

- No physical CCTV is required or assumed. Offline cameras are expected.
- Default zones are placeholder polygons, not surveyed platform geometry.
- Tracker counts, occupancy, and speed are image-plane heuristics.
- Mock detector boxes are canned (`Person on Track` / `Unattended Bag`) and
  labelled **(simulated)** in the UI.
- Upload detections with `RAILWAY_INFERENCE_MOCK=1` are heuristic mock-pipeline
  events, not YOLO.
- Do not treat demo alerts as verified incidents or dispatch triggers.
- SQLite file: `database/railway.db`. Users primary key is `name`.
