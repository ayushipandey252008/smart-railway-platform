"""HTTP API for inference jobs and stored detection events. Does not run YOLO."""

from __future__ import annotations

import base64
import json
import logging
import os
import sqlite3
import threading
import time
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ai.config import AIConfig
from ai.labels import UI_LABELS
from ai.types import Event, FramePacket, ObjectDetection
from ai.pipeline import packet_from_frame

from ..auth import get_current_user
from ..database import get_db, row_to_dict, rows_to_dicts
from ..schema import utc_now
from ..services.alert_service import AlertPersistError, AlertService, next_detection_id
from ..services.camera_stream import CameraStreamService
from ..services.event_manager import emit_process_events
from ..services.inference_service import (
    InferenceError,
    InferenceOutcome,
    InferenceService,
    VideoOutcome,
    crowd_public,
)
from ..services.uploads import (
    UploadError,
    annotated_name_for,
    probe_video,
    remove_upload,
    resolve_media,
    store_upload,
    validate_meta,
)
from .alerts import AlertOut

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/detections", tags=["detections"])

_DETECTION_SELECT = """
    SELECT id, camera, station, platform, event_type, severity, confidence,
           bbox, track_id, frame_index, timestamp, verified, source, extras,
           alert_id, created_at
    FROM detections
"""

KNOWN_EVENT_TYPES = frozenset(UI_LABELS)


class ProcessRequest(BaseModel):
    camera_id: str = Field(..., min_length=1, max_length=64)
    source: Literal["mock", "sample", "stream"] = "mock"
    timeout_seconds: float = Field(20.0, ge=1.0, le=120.0)


class DetectionOut(BaseModel):
    id: str
    camera: str
    station: str | None = None
    platform: str | None = None
    event_type: str
    severity: str | None = None
    confidence: float | None = None
    bbox: list[float] | None = None
    track_id: int | None = None
    frame_index: int | None = None
    timestamp: float | None = None
    verified: bool
    source: str | None = None
    extras: dict[str, Any] | None = None
    alert_id: str | None = None
    created_at: str | None = None


class CrowdOut(BaseModel):
    people_count: int
    risk: str
    occupancy: float
    growth_rate: float
    mean_speed: float
    patterns: list[str] = Field(default_factory=list)
    disclaimer: str | None = None
    unique_people: int | None = None


class ProcessResponse(BaseModel):
    job_id: str
    camera_id: str
    source: str
    worker_thread: int
    submit_thread: int
    people_count: int
    unique_people: int = 0
    crowd: CrowdOut
    detections: list[DetectionOut]
    alerts: list[AlertOut]


class UiDetectionOut(BaseModel):
    label: str
    confidence: float
    bbox: list[float]


class VideoProcessResponse(BaseModel):
    status: str
    job_id: str
    camera_id: str
    source: str
    stored_name: str
    frames_processed: int
    duration_seconds: float
    worker_thread: int
    submit_thread: int
    people_count: int
    unique_people: int = 0
    crowd: CrowdOut
    detections: list[DetectionOut]
    alerts: list[AlertOut]
    ui_detections: list[UiDetectionOut] = Field(default_factory=list)
    preview_jpeg_base64: str | None = None
    preview_mp4_base64: str | None = None
    preview_mp4_url: str | None = None
    error: str | None = None


def _inference(request: Request) -> InferenceService:
    service = getattr(request.app.state, "inference", None)
    if service is None or not service.running:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Inference service unavailable")
    return service


def _streams(request: Request) -> CameraStreamService | None:
    return getattr(request.app.state, "streams", None)


def _camera_and_settings(camera_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    with get_db() as conn:
        camera = row_to_dict(
            conn.execute(
                "SELECT id, station, platform, status FROM cameras WHERE id = ?",
                (camera_id,),
            ).fetchone()
        )
        settings = row_to_dict(
            conn.execute(
                """
                SELECT ai_detection, realtime_alerts, auto_logging,
                       crowd_threshold, confidence_threshold, alert_timeout
                FROM settings WHERE id = 1
                """
            ).fetchone()
        )
    if camera is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found")
    if settings is None:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Settings not found")
    if not settings["ai_detection"]:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="AI detection is disabled")
    return camera, settings


def _max_upload_frames() -> int:
    raw = os.environ.get("RAILWAY_UPLOAD_MAX_FRAMES", "").strip()
    try:
        return max(1, min(600, int(raw or "300")))
    except ValueError:
        return 300


def _outcome_from_video(video: VideoOutcome) -> InferenceOutcome:
    from ai.types import PipelineResult

    return InferenceOutcome(
        job_id=video.job_id,
        worker_thread=video.worker_thread,
        submit_thread=video.submit_thread,
        packet=video.packet,
        result=PipelineResult(
            packet=video.packet,
            detections=[],
            tracks=[],
            events=video.events,
            alerts=video.alerts,
        ),
        crowd=video.crowd,
        events=video.events,
        alerts=video.alerts,
        source=video.source,
        elapsed_seconds=video.elapsed_seconds,
        unique_people=video.unique_people,
    )


@router.post("/process", response_model=ProcessResponse)
def process_frame(
    payload: ProcessRequest,
    request: Request,
    _user: dict = Depends(get_current_user),
) -> ProcessResponse:
    inference = _inference(request)
    camera, settings = _camera_and_settings(payload.camera_id)

    packet, overrides = _frame_for_source(payload, camera, _streams(request))
    config = AIConfig.from_settings(
        crowd_threshold=settings["crowd_threshold"],
        confidence_threshold=settings["confidence_threshold"],
        alert_timeout=settings["alert_timeout"],
    )
    submit_thread = threading.get_ident()
    try:
        outcome = inference.process_packet(
            packet,
            detections=overrides,
            config=config,
            timeout=payload.timeout_seconds,
        )
    except TimeoutError:
        logger.error("inference timed out camera=%s", payload.camera_id)
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail="Inference timed out")
    except InferenceError as exc:
        logger.exception("inference error camera=%s", payload.camera_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Inference failed") from exc
    except Exception as exc:
        logger.exception("unexpected inference failure camera=%s", payload.camera_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Inference failed") from exc

    if outcome.worker_thread == submit_thread:
        logger.error("inference ran on the API thread; refusing to persist")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Inference worker misconfigured",
        )

    threshold = float(settings["confidence_threshold"])
    try:
        with get_db() as conn:
            stored_alerts = AlertService().persist(
                conn,
                outcome.alerts,
                camera=camera,
                realtime=bool(settings["realtime_alerts"]),
            )
            stored_detections = []
            if settings["auto_logging"]:
                stored_detections = _persist_detections(
                    conn,
                    outcome,
                    camera=camera,
                    threshold=threshold,
                    alerts=stored_alerts,
                )
            _touch_camera(conn, camera["id"], stored_detections)
    except AlertPersistError as exc:
        logger.exception("alert persist failed camera=%s", payload.camera_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to store alerts") from exc
    except sqlite3.IntegrityError as exc:
        logger.exception("detection persist failed camera=%s", payload.camera_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to store detections") from exc

    crowd = crowd_public(outcome.crowd, unique_people=outcome.unique_people)
    emit_process_events(
        getattr(request.app.state, "events", None),
        camera=camera,
        detections=[_to_out(row).model_dump() for row in stored_detections],
        alerts=stored_alerts,
        crowd=crowd,
    )
    return ProcessResponse(
        job_id=outcome.job_id,
        camera_id=payload.camera_id,
        source=outcome.source,
        worker_thread=outcome.worker_thread,
        submit_thread=outcome.submit_thread,
        people_count=outcome.people_count,
        unique_people=outcome.unique_people,
        crowd=CrowdOut.model_validate(crowd),
        detections=[_to_out(row) for row in stored_detections],
        alerts=[AlertOut.model_validate(row) for row in stored_alerts],
    )


@router.post("/upload", response_model=VideoProcessResponse)
def upload_and_process_video(
    request: Request,
    camera_id: str = Form(...),
    timeout_seconds: float = Form(120.0),
    file: UploadFile = File(...),
    _user: dict = Depends(get_current_user),
) -> VideoProcessResponse:
    inference = _inference(request)
    camera, settings = _camera_and_settings(camera_id)
    stored = None
    try:
        stored = store_upload(file.file, filename_hint=None)
        meta = probe_video(stored.path)
        validate_meta(meta)
    except UploadError as exc:
        if stored is not None:
            remove_upload(stored.path)
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except Exception as exc:
        if stored is not None:
            remove_upload(stored.path)
        logger.exception("upload failed camera=%s", camera_id)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid video upload") from exc

    timeout = min(180.0, max(5.0, float(timeout_seconds)))
    max_frames = _max_upload_frames()
    config = AIConfig.from_settings(
        crowd_threshold=settings["crowd_threshold"],
        confidence_threshold=settings["confidence_threshold"],
        alert_timeout=settings["alert_timeout"],
    )
    submit_thread = threading.get_ident()
    try:
        video = inference.process_video_path(
            stored.path,
            camera_id=camera["id"],
            station=camera.get("station") or "",
            platform=camera.get("platform") or "",
            config=config,
            max_frames=max_frames,
            timeout=timeout,
        )
    except TimeoutError:
        remove_upload(stored.path)
        logger.error("video inference timed out camera=%s stored=%s", camera_id, stored.stored_name)
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail="Inference timed out")
    except InferenceError as exc:
        remove_upload(stored.path)
        logger.exception("video inference error camera=%s stored=%s", camera_id, stored.stored_name)
        detail = "No frames decoded" if "frames" in str(exc).lower() else "Inference failed"
        code = status.HTTP_400_BAD_REQUEST if "frames" in str(exc).lower() else status.HTTP_500_INTERNAL_SERVER_ERROR
        raise HTTPException(status_code=code, detail=detail) from exc
    except Exception as exc:
        remove_upload(stored.path)
        logger.exception("unexpected video inference failure camera=%s stored=%s", camera_id, stored.stored_name)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Inference failed") from exc

    if video.worker_thread == submit_thread:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Inference worker misconfigured",
        )

    outcome = _outcome_from_video(video)
    threshold = float(settings["confidence_threshold"])
    try:
        with get_db() as conn:
            stored_alerts = AlertService().persist(
                conn,
                outcome.alerts,
                camera=camera,
                realtime=bool(settings["realtime_alerts"]),
            )
            stored_detections = []
            if settings["auto_logging"]:
                stored_detections = _persist_detections(
                    conn,
                    outcome,
                    camera=camera,
                    threshold=threshold,
                    alerts=stored_alerts,
                )
            _touch_camera(conn, camera["id"], stored_detections)
    except AlertPersistError as exc:
        logger.exception("alert persist failed camera=%s", camera_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to store alerts") from exc
    except sqlite3.IntegrityError as exc:
        logger.exception("detection persist failed camera=%s", camera_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to store detections") from exc

    crowd = crowd_public(outcome.crowd, unique_people=video.unique_people)
    emit_process_events(
        getattr(request.app.state, "events", None),
        camera=camera,
        detections=[_to_out(row).model_dump() for row in stored_detections],
        alerts=stored_alerts,
        crowd=crowd,
    )
    streams = _streams(request)
    if streams is not None:
        try:
            streams.attach_video(
                camera["id"],
                stored.path,
                station=camera.get("station") or "",
                platform=camera.get("platform") or "",
                start=True,
            )
        except Exception:
            logger.exception("could not attach upload to camera stream camera=%s", camera_id)
    preview = base64.b64encode(video.preview_jpeg).decode("ascii") if video.preview_jpeg else None
    # Keep huge annotated MP4s on disk. Embedding them as base64 blows Streamlit
    # session state and the JSON body, so the UI appears to do nothing.
    preview_video = None
    if video.preview_mp4 and len(video.preview_mp4) <= 400_000:
        preview_video = base64.b64encode(video.preview_mp4).decode("ascii")
    media_name = video.annotated_name or annotated_name_for(stored.stored_name)
    preview_url = f"/api/detections/media/{media_name}" if media_name else None
    return VideoProcessResponse(
        status="completed",
        job_id=video.job_id,
        camera_id=camera["id"],
        source=video.source,
        stored_name=stored.stored_name,
        frames_processed=video.frames_processed,
        duration_seconds=round(meta.duration_seconds or video.duration_seconds, 3),
        worker_thread=video.worker_thread,
        submit_thread=submit_thread,
        people_count=video.people_count,
        unique_people=video.unique_people,
        crowd=CrowdOut.model_validate(crowd),
        detections=[_to_out(row) for row in stored_detections],
        alerts=[AlertOut.model_validate(row) for row in stored_alerts],
        ui_detections=[UiDetectionOut.model_validate(item) for item in video.ui_detections],
        preview_jpeg_base64=preview,
        preview_mp4_base64=preview_video,
        preview_mp4_url=preview_url,
    )


@router.get("/media/{name}")
def get_annotated_media(name: str) -> FileResponse:
    """Stream an annotated MP4 for the Streamlit player. UUID names are unguessable."""
    try:
        path = resolve_media(name)
    except UploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=path.name,
        content_disposition_type="inline",
    )


@router.get("", response_model=list[DetectionOut])
def list_detections(
    camera: str | None = Query(default=None),
    event_type: str | None = Query(default=None),
    verified: bool | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    _user: dict = Depends(get_current_user),
) -> list[DetectionOut]:
    clauses = ["1=1"]
    params: list[Any] = []
    if camera:
        clauses.append("camera = ?")
        params.append(camera)
    if event_type:
        clauses.append("event_type = ?")
        params.append(event_type)
    if verified is not None:
        clauses.append("verified = ?")
        params.append(int(verified))
    sql = (
        _DETECTION_SELECT
        + " WHERE "
        + " AND ".join(clauses)
        + " ORDER BY created_at DESC, id DESC LIMIT ?"
    )
    params.append(limit)
    with get_db() as conn:
        rows = rows_to_dicts(conn.execute(sql, params).fetchall())
    return [_to_out(row) for row in rows]


@router.get("/{detection_id}", response_model=DetectionOut)
def get_detection(detection_id: str, _user: dict = Depends(get_current_user)) -> DetectionOut:
    with get_db() as conn:
        row = row_to_dict(conn.execute(_DETECTION_SELECT + " WHERE id = ?", (detection_id,)).fetchone())
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection not found")
    return _to_out(row)


def _frame_for_source(
    payload: ProcessRequest,
    camera: dict,
    streams: CameraStreamService | None,
) -> tuple[FramePacket, list[ObjectDetection] | None]:
    station = camera.get("station") or ""
    platform = camera.get("platform") or ""
    if payload.source == "stream":
        if streams is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Camera stream service is not available")
        try:
            packet = streams.latest(payload.camera_id)
        except KeyError:
            packet = None
        if packet is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No frame available for camera")
        return (
            FramePacket(
                camera_id=payload.camera_id,
                image=packet.image,
                timestamp=packet.timestamp,
                frame_index=packet.frame_index,
                station=station,
                platform=platform,
                width=packet.width,
                height=packet.height,
            ),
            None,
        )
    if payload.source == "sample":
        image, boxes = _sample_frame()
        packet = packet_from_frame(
            image,
            camera_id=payload.camera_id,
            station=station,
            platform=platform,
            timestamp=time.time(),
        )
        return packet, boxes
    packet = FramePacket(
        camera_id=payload.camera_id,
        timestamp=time.time(),
        frame_index=1,
        station=station,
        platform=platform,
        width=320,
        height=240,
    )
    return packet, None


def _sample_frame() -> tuple[Any, list[ObjectDetection]]:
    try:
        from ai.tracker import generate_sample_scene
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Sample video is unavailable") from exc
    images, schedule = generate_sample_scene(frames=8, size=(160, 120))
    return images[0], list(schedule[0])


def _persist_detections(
    conn: sqlite3.Connection,
    outcome: InferenceOutcome,
    *,
    camera: dict,
    threshold: float,
    alerts: list[dict],
) -> list[dict]:
    alert_by_type = {row["type"]: row["id"] for row in alerts}
    stored: list[dict] = []
    for event in outcome.events:
        row = _event_row(event, outcome, camera, threshold, alert_by_type)
        if row is None:
            continue
        row["id"] = next_detection_id(conn)
        conn.execute(
            """
            INSERT INTO detections (
                id, camera, station, platform, event_type, severity, confidence,
                bbox, track_id, frame_index, timestamp, verified, source, extras, alert_id
            ) VALUES (
                :id, :camera, :station, :platform, :event_type, :severity, :confidence,
                :bbox, :track_id, :frame_index, :timestamp, :verified, :source, :extras, :alert_id
            )
            """,
            row,
        )
        stored.append(row)
    return stored


def _event_row(
    event: Event,
    outcome: InferenceOutcome,
    camera: dict,
    threshold: float,
    alert_by_type: dict[str, str],
) -> dict | None:
    event_type = (event.type or "").strip()
    if not event_type:
        return None
    if event_type not in KNOWN_EVENT_TYPES:
        logger.warning("dropping unknown event type %s", event_type)
        return None
    try:
        confidence = float(event.confidence)
    except (TypeError, ValueError):
        return None
    if confidence < threshold:
        logger.info("skipping unverified event type=%s confidence=%s", event_type, confidence)
        return None
    bbox = _bbox_json(event.bbox)
    extras = dict(event.extras or {})
    extras["job_id"] = outcome.job_id
    extras["people_count"] = outcome.people_count
    extras["unique_people"] = getattr(outcome, "unique_people", 0) or outcome.people_count
    extras["detector"] = "mock" if str(outcome.source or "").startswith("mock") else "yolo"
    if outcome.crowd is not None:
        extras["crowd_risk"] = outcome.crowd.risk
        extras["occupancy"] = round(float(outcome.crowd.occupancy), 4)
    frame_index = extras.get("frame_index", outcome.packet.frame_index)
    try:
        frame_index = int(frame_index)
    except (TypeError, ValueError):
        frame_index = outcome.packet.frame_index
    return {
        "camera": camera["id"],
        "station": camera.get("station"),
        "platform": camera.get("platform"),
        "event_type": event_type,
        "severity": (event.severity or "Medium")[:32],
        "confidence": round(confidence, 1),
        "bbox": bbox,
        "track_id": event.track_id,
        "frame_index": frame_index,
        "timestamp": outcome.packet.timestamp,
        "verified": 1,
        "source": outcome.source,
        "extras": json.dumps(extras),
        "alert_id": alert_by_type.get(event_type) or alert_by_type.get(event.type),
    }


def _bbox_json(bbox: tuple[float, float, float, float] | None) -> str | None:
    if bbox is None or len(bbox) != 4:
        return None
    try:
        values = [round(float(part), 4) for part in bbox]
    except (TypeError, ValueError):
        return None
    if any(value != value or value < -0.5 or value > 2.0 for value in values):
        return None
    return json.dumps(values)


def _touch_camera(conn: sqlite3.Connection, camera_id: str, detections: list[dict]) -> None:
    if not detections:
        conn.execute(
            "UPDATE cameras SET last_updated = ? WHERE id = ?",
            (utc_now(), camera_id),
        )
        return
    top = max(detections, key=lambda row: row.get("confidence") or 0)
    conn.execute(
        """
        UPDATE cameras
        SET detection = ?, confidence = ?, last_updated = ?
        WHERE id = ?
        """,
        (top["event_type"], top["confidence"], utc_now(), camera_id),
    )


def _to_out(row: dict) -> DetectionOut:
    bbox = row.get("bbox")
    extras = row.get("extras")
    if isinstance(bbox, str) and bbox:
        try:
            bbox = json.loads(bbox)
        except json.JSONDecodeError:
            bbox = None
    if isinstance(extras, str) and extras:
        try:
            extras = json.loads(extras)
        except json.JSONDecodeError:
            extras = None
    return DetectionOut(
        id=row["id"],
        camera=row["camera"],
        station=row.get("station"),
        platform=row.get("platform"),
        event_type=row["event_type"],
        severity=row.get("severity"),
        confidence=row.get("confidence"),
        bbox=bbox,
        track_id=row.get("track_id"),
        frame_index=row.get("frame_index"),
        timestamp=row.get("timestamp"),
        verified=bool(row.get("verified")),
        source=row.get("source"),
        extras=extras if isinstance(extras, dict) else None,
        alert_id=row.get("alert_id"),
        created_at=row.get("created_at"),
    )
