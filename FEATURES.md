# Smart Railway Platform — feature list

This is a **local control-room prototype** (Streamlit + FastAPI + SQLite + YOLO). It is **not** a production station CCTV system. YOLO is transfer-learned on public person/bag images; it is **not railway-platform validated**.

Login: **Rajesh Kumar** / **railway123**

---

## Working features

### Sign-in and roles
- Operator login with bcrypt + JWT (token stays in Streamlit session, never in the URL).
- Inactive users cannot sign in.
- If the API is down: **Continue with mock data** (UI still opens; detections are labelled simulated).
- Users table is real SQLite. API has admin write guards; **pages are not role-locked in the UI**.

### Control-room UI
- Live camera grid (seeded inventory from SQLite).
- Station map (Folium), alerts, analytics, reports, users, settings.
- Header **SYSTEM ONLINE** only when the API is up and mock inference is off.

### Video upload and detection
- Upload MP4/AVI/MOV/MKV/WEBM (max 50 MB / 60 s). Stored under a UUID name (upload filename is not trusted).
- **Run Detection** runs YOLO → ByteTrack → zone/crowd/anomaly heuristics on the API worker.
- Result is an **annotated MP4** (consecutive frames), played in the camera card. Last-frame JPEG is fallback only.
- Overlay marks: person **centroid dots** (green; red if person-on-track), optional track id; bag **squares**; **unattended** text on bags that pass the heuristic.

### What the detector actually outputs
YOLO classes: `person`, `backpack`, `handbag`, `suitcase`.

These labels are **post-processing**, not YOLO classes:
- **Person on Track** / **Object on Track** — centroid inside a placeholder track-bed zone (default lower band of the frame). Not surveyed geometry.
- **Unattended Bag** — bag track stationary ~8 s with no nearby person. Not a trained abandoned-luggage model. **No SMS.**
- **Crowd LOW / MEDIUM / HIGH / CRITICAL** — occupancy vs capacity over a time window. CRITICAL is not stamped from one crowded frame (needs a hold). Not a stampede forecast.

### Alerts and live events
- Pipeline (or Record Incident with API up) writes SQLite alerts.
- Acknowledge / Resolve persist.
- WebSocket live events after login (ticket, not JWT in the URL): detection, alert, alert_status, camera_status, crowd_risk.
- WS `emergency` flag is a **UI severity marker only** — no PA/SMS/dispatch.

### Cameras and stations
- Camera rows in SQLite. Seeded cameras start Offline until a clip is attached (`file:` / upload / RTSP worker).
- Stations page: camera counts and active alerts from SQLite. Crowd level is inferred, not a passenger census.

### Reports and analytics
- Alerts table from SQLite; CSV export is real; PDF if `fpdf2` is installed.
- Date From/To on reports do **not** filter (clock times only).
- **False Alerts**, **Avg Response (2.3 min)**, **Total Passengers**, and the hourly chart are **mock**.
- Alerts Resolved is counted from stored alerts.

### Settings
- Persist in SQLite when the API is up; otherwise session-only.

---

## Simulated / not real

| Item | Status |
|---|---|
| Broadcast / Emergency Alarm sidebar | Dialog only — nothing is sent |
| SMS / PA / emergency dispatch | Not implemented |
| Live Indian-station CCTV | Not connected; upload a clip instead |
| Railway-platform-validated YOLO | Not claimed; transfer weights on public data |
| Stampede prediction | Never from a single frame; heuristic only |
| Reports “False Alerts” / response time | Mock numbers |

---

## Stack

| Layer | What |
|---|---|
| UI | Streamlit (`:8501`) |
| API | FastAPI / Uvicorn (`:8000`) |
| Auth | JWT HS256 Bearer + bcrypt |
| DB | SQLite `database/railway.db` |
| AI | Ultralytics YOLO `ai/models/person_detection/best.pt` + ByteTrack |
| Live | FastAPI WebSocket + ticket handshake |

Local start: `./start.sh` — stop: `./stop.sh`. Public demo: `./host.sh` (tunnels the UI; API stays on this machine).
