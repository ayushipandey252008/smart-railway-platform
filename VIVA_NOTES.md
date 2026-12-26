# Smart Railway Surveillance Platform — Viva Notes

Use this sheet in the exam. State only what the current code does. This is a local prototype with a transfer-learned detector and heuristic alerts — not a production station system.

---

## 1. Title, problem, solution

**Title:** Smart Railway Surveillance Platform.

Control-room operators cannot watch every CCTV feed for unattended bags, people on the track bed, or dense crowds. A live Indian-station deployment would need licensed platform CCTV, surveyed geometry, and a validated detector; this project does not have those. What exists is a Streamlit control-room UI over FastAPI/SQLite: upload a short clip, click **Run Detection**, and a worker runs YOLO → ByteTrack → zone/crowd/anomaly heuristics, writes an annotated MP4 plus SQLite rows, and pushes WebSocket events. The header shows **SYSTEM ONLINE** only when the API is up and the mock detector is off.

---

## 2. Tech stack (from `requirements.txt` and code)

| Layer | Libraries in use |
|---|---|
| UI | Streamlit, Pandas, Plotly, Folium / streamlit-folium, Pillow |
| API | FastAPI, Uvicorn, Pydantic, python-multipart |
| Auth | PyJWT (HS256), bcrypt, HTTP Bearer |
| DB | SQLite (`database/railway.db`); Alembic + SQLAlchemy **for migrations only**; runtime uses `sqlite3` |
| AI | Ultralytics YOLO, OpenCV (`opencv-python-headless`), custom ByteTrack |
| Live | FastAPI WebSockets; `websockets` client in Streamlit |
| Reports | CSV always; PDF if `fpdf2` is installed |
| Tests | pytest, httpx |

Not used: React, Node, PostgreSQL, a real PA/SMS gateway.

---

## 3. Architecture

```
Streamlit (app.py, :8501)
    JWT in session_state → REST  /  one-time WS ticket → /ws/events
        ↓
FastAPI (backend/main.py, :8000)
    Auth, cameras, detections, alerts, users, settings, stations
    InferenceService (worker thread) + CameraStreamService
        ↓
SQLite  cameras | detections | alerts | users | settings | stations
```

**AI pipeline (per frame, then aggregated on upload):**

1. **Detect** — Ultralytics YOLO (`best.pt` if present, else COCO `yolov8n.pt`). Classes: `person`, `backpack`, `handbag`, `suitcase`.
2. **Track** — simplified ByteTrack (two-stage IoU, constant-velocity). IDs, velocity, `stationary_seconds`.
3. **Crowd** — occupancy vs configured capacity; risk `LOW/MEDIUM/HIGH/CRITICAL` over a time window.
4. **Anomaly** — intrusion (zones), unattended bag, abnormal behaviour (run/loiter/turn), panic/stampede heuristics.
5. **Alerts** — `AlertGenerator` (confidence + cooldown) → `AlertService` persists SQLite rows.
6. **Overlay** — consecutive OpenCV frames annotated and written as MP4; last-frame JPEG is fallback only.

YOLO never outputs “Person on Track” or “Unattended Bag”. Those labels are **post-processing**.

---

## 4. Working modules — real / heuristic / simulated

Say the **kind** out loud if asked.

1. **Auth — real (local).** bcrypt + JWT Bearer. Login Rajesh Kumar / `railway123`. Inactive users cannot sign in. JWT stays in `session_state`, never in the URL. API-down path: **Continue with mock data**.
2. **Cameras — real inventory.** SQLite rows. **LIVE** only if a stream worker is registered (upload / `file:` / RTSP). Seeded cameras start Offline, detection `N/A`. No sample MP4 shipped.
3. **Video upload — real.** MP4/AVI/MOV/MKV/WEBM, max 50 MB / 60 s, UUID filename, up to 120 frames. Clip is then attached as that camera’s looping stream.
4. **Detections — real YOLO boxes (transfer weights).** Runs when mock is unset and `best.pt` exists. Events persist in `detections`. Canned mock boxes are labelled **(simulated)**.
5. **Tracking — heuristic ByteTrack.** Image-plane IDs and speed. Occlusions/ID switches distort counts. Not m/s.
6. **Crowd risk — heuristic.** `LOW/MEDIUM/HIGH/CRITICAL` from occupancy, growth, speed, heading over a window (≥5 frames). **CRITICAL never comes from one crowded frame** (also needs ~2 s hold). Not a stampede forecast.
7. **Unattended bag — heuristic.** Bag track stationary ≥ 8 s with no person centroid within gap 0.18. Overlay then paints **unattended** above that bag. Not a trained abandoned-luggage model. **No SMS.**
8. **Person on track — zone, not a YOLO class.** Default lower band = track; person centroid inside → `Person on Track`. Other objects → `Object on Track`. Polygons are placeholders, not surveyed geometry.
9. **Overlay — annotated MP4.** Upload jobs decode consecutive OpenCV frames, run YOLO+ByteTrack, and write an annotated MP4. Streamlit plays it with `st.video`. Marks: filled person **centroid dot** (green; **red** if person-on-track), optional small track id; bag **square** from bbox. Zone tints still draw **under** the marks. Last-frame JPEG is fallback only. Same camera-card UI (upload + **Run Detection**). **Not a live CCTV stream.**
10. **Alerts persistence — real.** Pipeline (or Record Incident with API up) writes SQLite. Acknowledge / Resolve work. WS `emergency` flag is a UI severity marker only — no dispatch.
11. **WebSocket — real local sockets.** After login: ticket from `POST /api/auth/ws-ticket`, then `ws://127.0.0.1:8000/ws/events`. Events: detection, alert, alert_status, camera_status, crowd_risk. No SMS/PA.
12. **Users / settings — real table.** Users page lists SQLite. API has admin write guards; **UI pages are not role-locked**. Settings persist when the API is up; otherwise session-only.
13. **Stations — derived.** Camera counts and active alerts from SQLite. Crowd level is inferred from detections/alerts, not a passenger census.
14. **Reports — mixed.** Table = filtered SQLite alerts. Date From/To do **not** filter (clock times only). CSV real; PDF optional. **False Alerts** and **Avg Response (2.3 min)** are **mock**.
15. **Analytics — mostly mock.** Alerts Resolved is counted from stored alerts. **Total Passengers, False Alerts, Response Time, and the hourly chart are mock.**
16. **Broadcast / Emergency Alarm — simulated.** Sidebar dialogs. Nothing is sent.

---

## 5. Dataset and training (honest)

- **Sources:** RailGoerl24 onboard RGB (CC0, Görlitz test centre) + Open Images bag stills (CC-BY). **Not Indian station CCTV.**
- **Classes (4):** person, backpack, handbag, suitcase. Person-on-track / crowd / panic are **not** trained classes.
- **Splits:** video-disjoint (`video_id` in exactly one split). 7117 / 1841 / 1921 images. Bags exist only on OID stills — expect weak bag AP on a platform clip.
- **Training:** `yolov8n.pt`, batch 8, imgsz 640. **Stopped at epoch 39/50 by SIGTERM (user request), not Ultralytics patience.** Do not retrain.
- **Val (epoch 39):** mAP50 **0.542**, mAP50-95 **0.369**. Peak val mAP50 epoch 38 (**0.571**).
- **Test (1921 images):** precision **0.393**, recall **0.547**, **mAP50 0.454**, mAP50-95 **0.318**. Person mAP50-95 **0.456**; backpack/suitcase ~**0.13**. Transfer-set only.
- **Weights loaded:** `ai/models/person_detection/best.pt`. Do **not** say railway-platform validated YOLO.

---

## 6. Viva demo (exact steps)

Two terminals from `Smart-Railway-Platform`. Restart the backend so it loads `best.pt`. **Leave mock unset.**

```bash
unset RAILWAY_INFERENCE_MOCK
PYTHONPATH=. .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

PYTHONPATH=. RAILWAY_API_URL=http://127.0.0.1:8000 .venv/bin/streamlit run app.py
```

1. UI `http://localhost:8501`. API health `http://127.0.0.1:8000/health` (`inference_mock` should be false).
2. Login **Rajesh Kumar** / **railway123**.
3. Header should read **SYSTEM ONLINE** (not **API ONLINE · MOCK DETECTOR**, not **MOCK DATA**).
4. Dashboard or Live Monitoring → upload a short clip on a camera card → **Run Detection**.
5. Expect: annotated MP4 on the card (`st.video`) with zone tints, person dots, bag squares; last-frame JPEG only if MP4 is missing; people/crowd badges; SQLite alerts; optional WS toast. LIVE badge after the file is attached as a stream.

If mock is still on, detections are heuristic mock-pipeline events, not YOLO — the UI captions **(simulated)**.

---

## 7. Limitations — do not overclaim

| If the examiner asks… | Safe answer |
|---|---|
| Is this trained on Indian Railways CCTV? | No. RailGoerl onboard frames + Open Images bags. |
| Did YOLO learn Person on Track? | No. Person class + placeholder track polygon. Overlay uses a red centroid dot. |
| Is unattended-bag detection a model? | No. Stationary bag ≥ ~8 s, no nearby person. Overlay text **unattended** above the bag. No SMS. |
| Can CRITICAL fire on one frame? | No. Window + hold. Heuristic, not a stampede predictor. |
| Do you send emergency SMS? | No. Broadcast/alarm are simulated dialogs. |
| Are passenger counts real? | No. Analytics passengers / false alerts / response time are mock. |
| Is the overlay live video? | No. Upload job writes an annotated MP4 (person dots, bag squares, zone tints). Streamlit plays it. Last-frame JPEG is fallback only. Not live CCTV. |
| Are zones surveyed? | No. Default 0–1 polygons. |
| Production accuracy? | Test mAP50 ~0.45 on the transfer set. Bags are weak. Training stopped at 39/50. |
| Role-based UI? | API has admin guards; Streamlit pages are not role-locked. |

**Also:** tracker counts are not a census; speed is not m/s; `source=sample` is a synthetic scene; offline cameras are expected; do not treat demo alerts as verified incidents.
