"""Background AI inference. The FastAPI thread submits jobs; this worker runs models.

YOLO (or a mock detector), ByteTrack, analyzer events, and crowd analysis all
run on a dedicated thread. Results are returned on a Future. This module does
not write SQLite rows — AlertService + the detections API persist them.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence
from uuid import uuid4

from ai.config import AIConfig
from ai.crowd_analysis import CrowdAnalyzer, CrowdSnapshot
from ai.labels import HIGH_CROWD_DENSITY, PERSON_ON_TRACK, RESTRICTED_INTRUSION, UNATTENDED_BAG, is_person
from ai.overlay import Mp4Writer, annotate_image, jpeg_bytes
from ai.pipeline import InferencePipeline, build_pipeline
from ai.types import AlertCandidate, Event, FramePacket, ObjectDetection, PipelineResult
from ai.zones import ZoneRegistry

DISPLAY_FPS = 10.0

logger = logging.getLogger(__name__)

PipelineFactory = Callable[[], InferencePipeline]


@dataclass
class InferenceJob:
    packet: FramePacket
    detections: list[ObjectDetection] | None = None
    config: AIConfig | None = None
    job_id: str = field(default_factory=lambda: uuid4().hex)
    submit_thread: int = field(default_factory=threading.get_ident)


@dataclass
class VideoJob:
    path: str
    camera_id: str
    station: str = ""
    platform: str = ""
    config: AIConfig | None = None
    max_frames: int = 300
    target_fps: float = DISPLAY_FPS
    job_id: str = field(default_factory=lambda: uuid4().hex)
    submit_thread: int = field(default_factory=threading.get_ident)


@dataclass
class VideoOutcome:
    job_id: str
    worker_thread: int
    submit_thread: int
    packet: FramePacket
    events: list[Event]
    alerts: list[AlertCandidate]
    crowd: CrowdSnapshot | None
    ui_detections: list[dict[str, Any]]
    preview_jpeg: bytes | None
    frames_processed: int
    duration_seconds: float
    source: str
    elapsed_seconds: float
    unique_people: int = 0
    peak_people: int = 0
    preview_mp4: bytes | None = None
    annotated_name: str | None = None

    @property
    def people_count(self) -> int:
        if self.unique_people:
            return self.unique_people
        if self.crowd is not None:
            return self.crowd.people_count
        return self.peak_people


@dataclass
class InferenceOutcome:
    job_id: str
    worker_thread: int
    submit_thread: int
    packet: FramePacket
    result: PipelineResult
    crowd: CrowdSnapshot | None
    events: list[Event]
    alerts: list[AlertCandidate]
    source: str
    elapsed_seconds: float
    unique_people: int = 0

    @property
    def people_count(self) -> int:
        if self.unique_people:
            return self.unique_people
        if self.crowd is not None:
            return self.crowd.people_count
        return sum(1 for track in self.result.tracks if not track.occluded and is_person(track.class_name))


class InferenceError(Exception):
    """Worker-side inference failure."""


class InferenceService:
    """One worker thread, per-camera pipelines so track IDs stay isolated."""

    def __init__(
        self,
        *,
        mock: bool = True,
        config: AIConfig | None = None,
        pipeline_factory: PipelineFactory | None = None,
        crowd_factory: Callable[[AIConfig], CrowdAnalyzer] | None = None,
    ) -> None:
        self.mock = mock
        self.config = config or AIConfig()
        self._pipeline_factory = pipeline_factory
        self._crowd_factory = crowd_factory or (lambda cfg: CrowdAnalyzer(config=cfg))
        self._pipelines: dict[str, InferencePipeline] = {}
        self._crowds: dict[str, CrowdAnalyzer] = {}
        self._jobs: queue.Queue[InferenceJob | VideoJob | None] = queue.Queue()
        self._futures: dict[str, Future] = {}
        self._thread: threading.Thread | None = None
        self._running = threading.Event()
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> InferenceService:
        from ai.config import TRAINED_WEIGHTS

        raw = os.environ.get("RAILWAY_INFERENCE_MOCK")
        if raw is None or str(raw).strip() == "":
            mock = not TRAINED_WEIGHTS.is_file()
        else:
            mock = raw.strip().lower() not in {"0", "false", "no", "off"}
        return cls(mock=mock, config=AIConfig())

    @property
    def running(self) -> bool:
        return self._running.is_set() and self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._running.set()
        self._thread = threading.Thread(target=self._loop, name="inference-worker", daemon=True)
        self._thread.start()
        logger.info(
            "inference worker started mock=%s weights=%s",
            self.mock,
            self.config.weights,
        )

    def stop(self, timeout: float = 5.0) -> None:
        self._running.clear()
        self._jobs.put(None)
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._thread = None
        logger.info("inference worker stopped")

    def submit(self, job: InferenceJob | VideoJob) -> Future:
        if not self.running:
            raise InferenceError("inference worker is not running")
        future: Future = Future()
        with self._lock:
            self._futures[job.job_id] = future
        self._jobs.put(job)
        camera = job.packet.camera_id if isinstance(job, InferenceJob) else job.camera_id
        logger.info(
            "queued inference job %s camera=%s source_thread=%s",
            job.job_id,
            camera,
            job.submit_thread,
        )
        return future

    def process_packet(
        self,
        packet: FramePacket,
        *,
        detections: list[ObjectDetection] | None = None,
        config: AIConfig | None = None,
        timeout: float = 20.0,
    ) -> InferenceOutcome:
        future = self.submit(
            InferenceJob(packet=packet, detections=detections, config=config)
        )
        return future.result(timeout=timeout)

    def process_video_path(
        self,
        path: str | Path,
        *,
        camera_id: str,
        station: str = "",
        platform: str = "",
        config: AIConfig | None = None,
        max_frames: int = 300,
        target_fps: float = DISPLAY_FPS,
        timeout: float = 120.0,
    ) -> VideoOutcome:
        future = self.submit(
            VideoJob(
                path=str(path),
                camera_id=camera_id,
                station=station,
                platform=platform,
                config=config,
                max_frames=max_frames,
                target_fps=target_fps,
            )
        )
        return future.result(timeout=timeout)

    def _loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                break
            with self._lock:
                future = self._futures.pop(job.job_id, None)
            started = time.perf_counter()
            try:
                if isinstance(job, VideoJob):
                    outcome = self._run_video_job(job)
                    camera_id = job.camera_id
                else:
                    outcome = self._run_job(job, elapsed=0.0)
                    camera_id = job.packet.camera_id
                outcome.elapsed_seconds = time.perf_counter() - started
                logger.info(
                    "job %s camera=%s events=%s alerts=%s people=%s worker_thread=%s elapsed=%.3fs",
                    outcome.job_id,
                    camera_id,
                    len(outcome.events),
                    len(outcome.alerts),
                    outcome.people_count,
                    outcome.worker_thread,
                    outcome.elapsed_seconds,
                )
                if future is not None and not future.done():
                    future.set_result(outcome)
            except Exception as exc:
                camera_id = job.packet.camera_id if isinstance(job, InferenceJob) else job.camera_id
                logger.exception("inference job %s failed camera=%s", job.job_id, camera_id)
                if future is not None and not future.done():
                    future.set_exception(InferenceError(str(exc)))

    def _run_job(self, job: InferenceJob, elapsed: float) -> InferenceOutcome:
        worker_thread = threading.get_ident()
        if worker_thread == job.submit_thread:
            raise InferenceError("inference must not run on the API thread")
        config = job.config or self.config
        pipeline = self._pipeline_for(job.packet.camera_id, config)
        crowd = self._crowd_for(job.packet.camera_id, config)
        result = pipeline.process(job.packet, detections=job.detections)
        snapshot = crowd.update(job.packet, result.tracks)
        events = list(result.events)
        crowd_event = _crowd_event(job.packet, snapshot, config)
        if crowd_event is not None:
            events.append(crowd_event)
            extra_alerts = pipeline.alert_generator.generate(job.packet, [crowd_event])
            alerts = list(result.alerts) + extra_alerts
        else:
            alerts = list(result.alerts)
        source = "mock" if self.mock else "yolo"
        unique_people = _unique_people_from(pipeline)
        return InferenceOutcome(
            job_id=job.job_id,
            worker_thread=worker_thread,
            submit_thread=job.submit_thread,
            packet=job.packet,
            result=result,
            crowd=snapshot,
            events=events,
            alerts=alerts,
            source=source,
            elapsed_seconds=elapsed,
            unique_people=unique_people,
        )

    def _run_video_job(self, job: VideoJob) -> VideoOutcome:
        worker_thread = threading.get_ident()
        if worker_thread == job.submit_thread:
            raise InferenceError("inference must not run on the API thread")
        from ai.sources.opencv import OpenCVFrameSource

        config = job.config or self.config
        pipeline = self._pipeline_for(job.camera_id, config)
        crowd = self._crowd_for(job.camera_id, config)
        _reset_clip_state(pipeline, crowd, job.camera_id)
        source = OpenCVFrameSource(
            job.path,
            camera_id=job.camera_id,
            station=job.station,
            platform=job.platform,
            max_frames=job.max_frames,
            target_fps=job.target_fps or DISPLAY_FPS,
            consecutive=True,
        )
        events: list[Event] = []
        alerts: list[AlertCandidate] = []
        snapshot: CrowdSnapshot | None = None
        last_packet: FramePacket | None = None
        last_annotated: Any = None
        processed = 0
        peak_people = 0
        first_ts: float | None = None
        started = time.time()
        writer: Mp4Writer | None = None
        annotated_path = None
        zones = _zones_from_pipeline(pipeline)
        try:
            for raw in source:
                packet = FramePacket(
                    camera_id=job.camera_id,
                    image=raw.image,
                    timestamp=raw.timestamp if raw.timestamp else started + processed / max(job.target_fps, 1.0),
                    frame_index=raw.frame_index,
                    station=job.station,
                    platform=job.platform,
                    width=raw.width,
                    height=raw.height,
                )
                if first_ts is None:
                    first_ts = packet.timestamp
                result = pipeline.process(packet)
                snapshot = crowd.update(packet, result.tracks)
                peak_people = max(peak_people, snapshot.people_count)
                frame_events = list(result.events)
                crowd_event = _crowd_event(packet, snapshot, config)
                if crowd_event is not None:
                    frame_events.append(crowd_event)
                    extra_alerts = pipeline.alert_generator.generate(packet, [crowd_event])
                    frame_alerts = list(result.alerts) + extra_alerts
                else:
                    frame_alerts = list(result.alerts)
                stamped = []
                for event in frame_events:
                    extra = dict(event.extras or {})
                    extra["frame_index"] = packet.frame_index
                    stamped.append(
                        Event(
                            type=event.type,
                            severity=event.severity,
                            confidence=event.confidence,
                            camera_id=event.camera_id,
                            description=event.description,
                            bbox=event.bbox,
                            track_id=event.track_id,
                            extras=extra,
                        )
                    )
                events.extend(stamped)
                alerts.extend(frame_alerts)
                annotated = annotate_image(
                    packet.image,
                    tracks=result.tracks,
                    unattended_ids=_unattended_ids(frame_events),
                    person_alert_ids=_person_alert_ids(frame_events),
                    zones=zones,
                    camera_id=job.camera_id,
                    crowd_risk=snapshot.risk if snapshot is not None else "LOW",
                )
                if writer is None and annotated is not None:
                    width, height = packet.size()
                    fps = getattr(source, "output_fps", None) or job.target_fps or DISPLAY_FPS
                    out_path = Path(job.path).with_name(f"{Path(job.path).stem}_annotated.mp4")
                    writer = Mp4Writer(out_path, width, height, fps)
                if writer is not None and annotated is not None:
                    writer.write_bgr(annotated)
                last_packet = packet
                last_annotated = annotated
                processed += 1
                if job.max_frames and processed >= job.max_frames:
                    break
        finally:
            source.close()
            if writer is not None:
                annotated_path = writer.close_path()
                writer = None
        if last_packet is None:
            raise InferenceError("No frames decoded")
        collapsed = _collapse_events(events)
        ui_detections = _ui_from_events(collapsed)
        unique_people = _unique_people_from(pipeline)
        if not unique_people:
            unique_people = peak_people
        duration = 0.0
        if first_ts is not None:
            duration = max(0.0, last_packet.timestamp - first_ts)
        if duration <= 0:
            duration = processed / max(job.target_fps, 1.0)
        preview_jpeg = jpeg_bytes(last_annotated if last_annotated is not None else last_packet.image)
        preview_mp4 = None
        annotated_name = annotated_path.name if annotated_path is not None else None
        if annotated_path is not None:
            try:
                size = annotated_path.stat().st_size
            except OSError:
                size = 0
            if 0 < size <= 1_500_000:
                try:
                    preview_mp4 = annotated_path.read_bytes()
                except OSError:
                    preview_mp4 = None
        return VideoOutcome(
            job_id=job.job_id,
            worker_thread=worker_thread,
            submit_thread=job.submit_thread,
            packet=last_packet,
            events=collapsed,
            alerts=_unique_alerts(alerts),
            crowd=snapshot,
            ui_detections=ui_detections,
            preview_jpeg=preview_jpeg,
            preview_mp4=preview_mp4,
            frames_processed=processed,
            duration_seconds=duration,
            source="mock" if self.mock else "yolo",
            elapsed_seconds=0.0,
            unique_people=unique_people,
            peak_people=peak_people,
            annotated_name=annotated_name,
        )

    def _pipeline_for(self, camera_id: str, config: AIConfig) -> InferencePipeline:
        pipeline = self._pipelines.get(camera_id)
        if pipeline is None:
            pipeline = (
                self._pipeline_factory()
                if self._pipeline_factory is not None
                else build_pipeline(mock=self.mock, config=config)
            )
            self._pipelines[camera_id] = pipeline
        _apply_config(pipeline, config)
        return pipeline

    def _crowd_for(self, camera_id: str, config: AIConfig) -> CrowdAnalyzer:
        analyzer = self._crowds.get(camera_id)
        if analyzer is None:
            analyzer = self._crowd_factory(config)
            self._crowds[camera_id] = analyzer
        return analyzer


def crowd_public(
    snapshot: CrowdSnapshot | None,
    unique_people: int | None = None,
) -> dict[str, Any]:
    if snapshot is None:
        payload: dict[str, Any] = {
            "people_count": 0,
            "risk": "LOW",
            "occupancy": 0.0,
            "growth_rate": 0.0,
            "mean_speed": 0.0,
            "patterns": [],
        }
    else:
        payload = {
            "people_count": snapshot.people_count,
            "risk": snapshot.risk,
            "occupancy": round(snapshot.occupancy, 4),
            "growth_rate": round(snapshot.growth_rate, 4),
            "mean_speed": round(snapshot.mean_speed, 4),
            "patterns": list(snapshot.patterns),
            "disclaimer": snapshot.disclaimer,
        }
    if unique_people is not None:
        payload["unique_people"] = int(unique_people)
    return payload


def _crowd_event(packet: FramePacket, snapshot: CrowdSnapshot, config: AIConfig) -> Event | None:
    if snapshot.risk not in {"HIGH", "CRITICAL"}:
        occupancy_pct = snapshot.occupancy * 100.0
        if occupancy_pct < config.crowd_threshold:
            return None
        if snapshot.risk == "LOW":
            return None
    confidence = min(100.0, max(config.alert_confidence, snapshot.risk_score))
    return Event(
        type=HIGH_CROWD_DENSITY,
        severity="High" if snapshot.risk == "CRITICAL" else "Medium",
        confidence=confidence,
        camera_id=packet.camera_id,
        description=(
            f"Crowd risk {snapshot.risk} with {snapshot.people_count} people "
            f"({snapshot.occupancy:.0%} occupancy)."
        ),
        extras={
            "people_count": snapshot.people_count,
            "occupancy": snapshot.occupancy,
            "risk": snapshot.risk,
            "patterns": snapshot.patterns,
            "disclaimer": snapshot.disclaimer,
        },
    )


def _apply_config(pipeline: InferencePipeline, config: AIConfig) -> None:
    pipeline.config.alert_confidence = config.alert_confidence
    pipeline.config.crowd_threshold = config.crowd_threshold
    pipeline.config.alert_timeout_minutes = config.alert_timeout_minutes
    pipeline.alert_generator.config.alert_confidence = config.alert_confidence
    for analyzer in pipeline.analyzers:
        cfg = getattr(analyzer, "config", None)
        if cfg is None:
            continue
        cfg.alert_confidence = config.alert_confidence
        cfg.crowd_threshold = config.crowd_threshold


def _collapse_events(events: list[Event]) -> list[Event]:
    best: dict[tuple[str, int | None], Event] = {}
    for event in events:
        key = (event.type, event.track_id)
        previous = best.get(key)
        if previous is None or event.confidence > previous.confidence:
            best[key] = event
    return list(best.values())


def _unique_alerts(alerts: list[AlertCandidate]) -> list[AlertCandidate]:
    seen: set[str] = set()
    unique: list[AlertCandidate] = []
    for alert in alerts:
        if alert.type in seen:
            continue
        seen.add(alert.type)
        unique.append(alert)
    return unique


def _unique_people_from(pipeline: InferencePipeline) -> int:
    tracker = pipeline.tracker
    unique_people = getattr(tracker, "unique_people", None)
    if callable(unique_people):
        return int(unique_people())
    unique_count = getattr(tracker, "unique_count", None)
    if callable(unique_count):
        return int(unique_count())
    return 0


def _reset_clip_state(pipeline: InferencePipeline, crowd: CrowdAnalyzer, camera_id: str) -> None:
    tracker = pipeline.tracker
    reset = getattr(tracker, "reset", None)
    if callable(reset):
        reset()
    crowd.reset(camera_id)


def _zones_from_pipeline(pipeline: InferencePipeline) -> ZoneRegistry:
    for analyzer in pipeline.analyzers:
        zones = getattr(analyzer, "zones", None)
        if isinstance(zones, ZoneRegistry):
            return zones
    return ZoneRegistry()


def _ui_from_events(events: list[Event]) -> list[dict[str, Any]]:
    boxes: list[dict[str, Any]] = []
    seen: set[tuple[str, int | None]] = set()
    for event in events:
        if event.bbox is None:
            continue
        key = (event.type, event.track_id)
        if key in seen:
            continue
        seen.add(key)
        boxes.append(
            {
                "label": event.type,
                "confidence": event.confidence,
                "bbox": list(event.bbox),
                "track_id": event.track_id,
            }
        )
    return boxes


def _unattended_ids(events: Sequence[Event]) -> set[int]:
    return {int(event.track_id) for event in events if event.type == UNATTENDED_BAG and event.track_id is not None}


def _person_alert_ids(events: Sequence[Event]) -> set[int]:
    kinds = {PERSON_ON_TRACK, RESTRICTED_INTRUSION}
    return {int(event.track_id) for event in events if event.type in kinds and event.track_id is not None}
