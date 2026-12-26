# Sprint status — 20 Nov 2026

Final ~2 hour pass on Smart Railway Surveillance Platform. Training was
**stopped early** at epoch 39/50 (SIGTERM, not patience). No UI redesign.
No fabricated detections, passenger counts, or emergency dispatch. Do not
retrain.

## Training (stopped)

| Item | Value |
|---|---|
| Process | PID 40638 (`python -m ai.training …`) — **dead** |
| Terminal | 600472, **exit 143** (SIGTERM). Started 2026-11-19T20:31:49Z, MPS |
| Stop | Epoch **39 / 50**, user-requested early stop. **Not** Ultralytics patience. Remaining epochs will **not** run. |
| Flags | `--weights yolov8n.pt --epochs 50 --batch 8 --imgsz 640 --device auto --workers 2 --patience 20 --seed 42` |
| Data | sidecar lists next to `ai/models/person_detection/data.yaml` (7117 train / 1841 val / 1921 test). Split files were not modified. |
| Val epoch 39 | mAP50 **0.54155**, mAP50-95 **0.36926**, precision **0.834**, recall **0.441** |
| Peak val mAP50 | Epoch **38** (**0.571**) |
| Weights | `ai/models/person_detection/best.pt` copied from `ai/models/runs/person_detection/weights/best.pt`. `last.pt` and `results.csv` also copied there. |
| Export artifacts | `metrics.json`, `evaluation.md`, `confusion_matrix.png` under `ai/models/person_detection/` |

Held-out **test** eval (`split=test`, 1921 images, MPS, imgsz 640):
precision **0.393**, recall **0.547**, mAP50 **0.454**, mAP50-95 **0.318**;
person mAP50-95 **0.456**; backpack/suitcase ~**0.13**.

These are transfer-set numbers (RailGoerl onboard + Open Images bags). They
are **not** railway-platform validation.

## Completed work

- Camera streams load from env/config and start with the API; uploads attach as looping file workers.
- Camera list **Online/LIVE** comes from stream health. Inventory without a stream is Offline, detection `N/A`.
- Station camera counts, active alerts, crowd level, and status are derived from SQLite, not mock 32-camera census figures.
- Seeded fake detections/alerts were sanitised on the live DB (7 camera detections cleared, 5 seed alerts removed).
- YOLO weights resolve to trained `best.pt` when that export exists; otherwise COCO `yolov8n.pt`. Inference mock is auto-off only after that export exists (tests still force mock).
- Stampede/panic require a prior frame and a speed spike. One crowded frame cannot emit them.
- Mock detector fallback is labelled **(simulated)**. Auth errors no longer silently fake boxes.
- Header status is MOCK DATA / BACKEND OFFLINE / API ONLINE · MOCK DETECTOR / SYSTEM ONLINE — not a hard-coded “SYSTEM ONLINE”.
- Broadcast / Emergency Alarm remain simulated; copy says nothing was sent.
- Alembic upgraded the live DB to `20261118_0002` (detections table).
- `DEMO_GUIDE.md` written. README startup/login pointed at it.

## Tests

```
161 passed, 1 warning in 97.35s
```

Interpreter: `Smart-Railway-Platform/.venv/bin/python` after installing missing
`pytest`, `httpx`, `alembic`, and `sqlalchemy` into that venv (they were listed
in `requirements.txt` but not installed).

`test_empty_person_detection_is_not_ready` now inspects an empty tmp dataset
instead of walking the real ~9k-image tree (that scan hung pytest for several
minutes and no longer matches “empty”). The assertion was kept.

## Bugs fixed

1. `CameraStreamService` was created empty and never started — live/file/RTSP workers never ran.
2. Camera API presented seed Online + fabricated detections as live status.
3. Station API returned seed camera/alert/crowd numbers (e.g. 32 cameras).
4. Panic analyzer could emit stampede/panic from a single crowded frame.
5. Local mock detections looked like real YOLO output; AuthError fell through to mock boxes.
6. Header always showed SYSTEM ONLINE.
7. Settings-down path showed a success toast as if values were persisted.
8. Video jobs always stored `source=upload` even when the mock detector ran.
9. Live DB still held mock ALRT-001…005 and camera “Person on Track” rows with no detections table support.

## Remaining issues / still mocked

- Training stopped at 39/50; remaining epochs will **not** run. Weights are exported. Restart the backend so it loads `best.pt`; **unset** `RAILWAY_INFERENCE_MOCK`.
- Analytics: Total Passengers, False Alerts, Response Time, and the hourly chart are mock (captioned).
- Reports Date From/To do not filter (alerts store clock times only). False Alerts / Avg Response are mock (captioned).
- Quick Actions Broadcast + Emergency Alarm are simulated dialogs.
- UI role permissions are not applied (API still has admin guards on users/settings writes).
- Default zone polygons are placeholders, not surveyed geometry.
- No sample MP4 is shipped; demo upload or `RAILWAY_CAMERA_STREAMS` is required for a LIVE badge.
- Streamlit `frontend/utils/database.py` still has a legacy schema helper; the API owns `database/railway.db`.

## Demo

Follow **`DEMO_GUIDE.md`**. Restart the API after the weight copy so it loads
`ai/models/person_detection/best.pt`. Unset `RAILWAY_INFERENCE_MOCK`. Upload
a video for LIVE — none is shipped. Analytics and broadcast stay simulated.

```bash
unset RAILWAY_INFERENCE_MOCK
PYTHONPATH=. .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
PYTHONPATH=. RAILWAY_API_URL=http://127.0.0.1:8000 .venv/bin/streamlit run app.py
```

Login (from `backend/auth.py`): **Rajesh Kumar** / **railway123**.
