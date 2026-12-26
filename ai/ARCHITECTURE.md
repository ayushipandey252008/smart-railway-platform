# Smart Railway AI architecture

This package is the real inference stack. The Streamlit UI still calls
`MockRailwayDetector.detect()` and is unchanged. Person-detection training
lives in `ai/training/` and refuses to run on an empty or leaking dataset.

## Layout

```text
ai/
├── detector.py              # UI contract: Detection, MockRailwayDetector
├── pipeline.py              # detect → track → analyze → alerts
├── video_processor.py       # README FrameSource re-exports
├── types.py                 # FramePacket, ObjectDetection, Track, Event, AlertCandidate
├── config.py                # thresholds (Settings defaults: crowd 75, confidence 80)
├── geometry.py / zones.py / labels.py
├── sources/                 # Frame ingest only
├── detection/               # YOLO (or mock) boxes only
├── tracking/                # ByteTrack identities only
├── tracker.py               # Multi-camera person tracker (YOLO + ByteTrack)
├── crowd_analysis.py        # Counts, regional density, growth, flow, risk
├── anomaly_detection.py     # Modular video anomalies (not emergency dispatch)
├── analysis/                # crowd, intrusion, unattended, behaviour, panic
├── alerts/                  # Event → AlertCandidate + cooldown (no DB I/O)
├── datasets/                # validation, conversion, video-disjoint splits
├── training/                # YOLO transfer learning (person detection)
├── evaluation/              # video YOLO + ByteTrack scoring (no training)
└── models/                  # best.pt only after a valid training run
```

## Data flow

```text
FrameSource.read()
        │
        ▼
  FramePacket          camera_id, station, platform, timestamp, image
        │
        ▼
  Detector.detect()    YOLO / MockDetector
        │
        ▼
  ObjectDetection[]    class_name, confidence 0..1, bbox xywh 0..1
        │
        ▼
  Tracker.update()     ByteTrack (two-stage IoU)
        │
        ▼
  Track[]              track_id, velocity, history, stationary_seconds
        │
        ├──────────────┬──────────────┬──────────────┬──────────────┐
        ▼              ▼              ▼              ▼              ▼
   Intrusion     Unattended      CrowdDensity   Abnormal       Panic /
   (track &      object          (count /       behaviour      stampede
    restricted   (static bag)     capacity)     (run/loiter/   (speed spike
    polygons)                                   turn)          + divergence)
        │              │              │              │              │
        └──────────────┴────── Event[] ──────────────┴──────────────┘
                                      │
                                      ▼
                            AlertGenerator.generate()
                                      │
                                      ▼
                            AlertCandidate[]     shaped like alerts table
                                      │
                                      ▼
                            AlertSink (NullSink today)
```

Each stage only depends on the types to its left. Analyzers never call YOLO.
The alert generator never inspects pixels. Persistence is a sink, not part of
analysis.

## Stage contracts

| Stage | Input | Output | May call |
|---|---|---|---|
| Source | RTSP / file / mock | `FramePacket` | OpenCV |
| Detection | `FramePacket` | `ObjectDetection[]` | Ultralytics YOLO |
| Tracking | detections + packet | `Track[]` | ByteTrack only |
| Analysis | packet + tracks | `Event[]` | geometry + zones |
| Alerts | packet + events | `AlertCandidate[]` | cooldown / thresholds |

`AlertCandidate` fields match the existing alerts API: `type`, `severity`,
`time`, `station`, `platform`, `camera`, `confidence` (0..100), `status`,
`description`.

## Railway event mapping

YOLO emits COCO names (`person`, `suitcase`, …). Analyzers map geometry +
time into the labels the dashboard already uses, plus three new types:

| Event | How it is produced | Severity |
|---|---|---|
| Person on Track | `person` centroid in track polygon | High |
| Object on Track | non-person centroid in track polygon | High |
| Restricted Area Intrusion | `person` in a restricted polygon that is not the track | High |
| Unattended Bag | bag class stationary ≥ 8s with no nearby person | Medium |
| High Crowd Density | person count / capacity ≥ crowd threshold (default 75%) | Medium |
| Abnormal Behaviour | run speed, loiter, or heading jump | Medium |
| Crowd Panic | ≥5 people and mean speed ≥ 2.5× recent baseline | High |
| Stampede Risk | high occupancy and a combined density/speed/divergence score | High |

Default zones (normalized): platform `y=0.28–0.62`, track/restricted
`y=0.62–1.0`. Calibrate per camera through `ZoneRegistry.register`.

## Crowd analysis (`ai/crowd_analysis.py`)

`CrowdAnalyzer.update(packet, tracks)` is a temporal metrics layer on top of
the tracker. It does **not** replace `CrowdDensityAnalyzer` / `PanicAnalyzer`
in the event pipeline. Each snapshot reports:

- visible people count (occluded tracks and bags excluded)
- occupancy and areal density per configurable region
- growth rate (people / second over `window_seconds`)
- mean speed, heading, heading spread, and speed vs a longer baseline
- pattern flags: `overcapacity`, `rapid_growth`, `motion_surge`, `scatter`,
  `opposing_flow`, `gathering`, `freeze_then_surge`
- risk `LOW | MEDIUM | HIGH | CRITICAL` from measurable thresholds

HIGH needs the raw score to hold for `high_hold_seconds` (default 1s).
CRITICAL needs density **and** a motion change **and**
`critical_hold_seconds` (default 2s). A single crowded frame is never
CRITICAL. The snapshot always includes `disclaimer` and `LIMITATIONS`.

This is a heuristic, not a stampede forecast. Image-plane speed is not m/s,
default region capacities are not surveyed floor area, and synthetic sample
clips do not validate live CCTV.

## Anomaly detection (`ai/anomaly_detection.py`)

`AnomalyDetectionSystem.update(packet, tracks)` is a separate modular layer.
It does **not** feed `AlertGenerator` and is not wired into `build_pipeline()`.
Enabled detectors (each can be omitted or replaced):

| Detector | Signal | Default confirmation |
|---|---|---|
| Sudden crowd dispersal | occupancy drop ≥ 40% plus outward speed | 0.6s |
| Unusual movement | run / turn / heading jitter / loiter | 0.6s |
| Restricted-area intrusion | person centroid in track or restricted polygon | 0.6s |
| Unattended object | bag stationary ≥ 8s with no nearby person | 0.6s extra |
| Abnormal density change | occupancy delta ≥ 0.30 over 2s | 0.6s |

Each published item has `event_type`, `camera_id`, `timestamp`, `confidence`
(0..100), `bounding_box` (xywh 0..1), and `severity`. False-positive controls
are min track hits, min confidence, occluded-track skip, temporal hold, and
cooldown. Detectors never set `verified=True`.

`to_emergency_alerts()` returns `[]` when `demo=True` or when records are
unverified. `python -m ai.anomaly_detection --demo` only prints heuristic
records from synthetic clips. Do not treat those as incidents.

## Confidence

- Detector / tracker: **0..1**
- UI `Detection`, events, alert rows: **0..100** (same as `cameras.confidence`)
- YOLO uses `detect_confidence` (0.25) so ByteTrack still sees weak boxes
- Alert emission uses Settings `confidence_threshold` (default 80)

## Video evaluation (`ai/evaluation/`)

`python -m ai.evaluation` runs the **existing** YOLO weights and ByteTrack on
every file in `ai/datasets/person_detection/videos/`. Person precision/recall
and confidence histograms are measured only on frames with real YOLO labels.
ID switches and ID consistency are measured only where MOT / YOLO-track
annotations exist. Synthetic and unlabelled clips are processed for annotated
videos and previews, but their metrics are recorded as **unavailable** — never
as ground truth. The command does not train or overwrite checkpoints. See
`ai/evaluation/README.md`.

## What this drop does not do

- Train or fine-tune YOLO
- Change Streamlit pages or `camera_grid.py`
- POST alerts or PATCH camera `detection` rows
- Open RTSP unless `OpenCVFrameSource` is constructed by a later worker

## How a later worker would run it

```python
from ai.config import AIConfig
from ai.pipeline import build_pipeline
from ai.video_processor import OpenCVFrameSource

pipeline = build_pipeline(mock=False, config=AIConfig.from_settings(
    crowd_threshold=75, confidence_threshold=80,
))
source = OpenCVFrameSource("rtsp://...", camera_id="CAM-01", station="New Delhi")
for packet in iter(source.read, None):
    result = pipeline.process(packet)
    # result.alerts → POST /api/alerts
    # result.events → camera detection label
```

The UI path stays:

```python
from ai.detector import MockRailwayDetector
MockRailwayDetector().detect(frame)  # list[Detection]
```

Swap later to `PipelineRailwayDetector(mock=False)` without changing the
`detect(frame) -> list[Detection]` signature.

## CCTV ingestion (`backend/services/camera_stream.py`)

`CameraStreamService` runs one worker thread per `camera_id`. Sources are RTSP
URLs or local/uploaded files. Configuration is environment / JSON only
(`RAILWAY_CAMERA_STREAMS`, `RAILWAY_CAMERA_CONFIG`, `RAILWAY_CAMERA_VIDEO_DIR`);
URIs are not stored in SQLite. Each worker reconnects on drop, applies open/read
timeouts, and sets **Online** / **Offline**. `stop()` releases the capture.

Public health dicts and logs go through `redact_uri()` so RTSP userinfo and
token query params never appear. Development uses sample videos
(`attach_frames` / `attach_video`); physical CCTV is not required. The service
does not start from FastAPI import and does not run YOLO.

## FastAPI inference (`backend/services/inference_service.py`)

`POST /api/detections/process` validates the camera and settings, then
**submits** a job to a dedicated inference worker. YOLO (or the mock
detector), ByteTrack, analyzers, and `CrowdAnalyzer` run on that thread, not
on the API worker. The request waits on a Future, then
`AlertService` and the detections API write verified events and alerts in
**one SQLite transaction**.

`GET /api/detections` and `GET /api/detections/{id}` read stored rows only.
Mock/sample sources are the development default (`RAILWAY_INFERENCE_MOCK=1`);
physical CCTV is not required. Streamlit is unchanged.

## Live events (`backend/websocket/`, `backend/services/event_manager.py`)

REST stays Bearer JWT. WebSockets never take JWTs or tickets from the URL.
Clients `POST /api/auth/ws-ticket` with a Bearer token and receive a
short-lived, single-use ticket (hashed at rest, default 30s,
`RAILWAY_WS_TICKET_TTL`). They then connect to `/ws/events` and send
`{"type":"auth","ticket":"..."}` as the first message. Optional
`last_event_id` / `topics` on the ticket request replay missed events after
a drop. Query `token` / `ticket` / `access_token` are rejected with 4401.
Inactive users cannot issue or redeem tickets. The REST write paths
(`POST /api/detections/process`, `PATCH /api/alerts/{id}`, camera stream
status) publish into `EventManager`; GET APIs are unchanged.

Event types: `detection`, `alert` (with `emergency`), `alert_status`,
`camera_status`, `crowd_risk`. Heartbeats are `ping` / `pong`. JWTs and
WebSocket tickets are never logged.
