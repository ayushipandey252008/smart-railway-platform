"""Smart Railway Platform API — initial FastAPI backend."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .api import alerts, auth, cameras, detections, incidents, settings, stations, users
from .auth import ensure_auth_schema
from .database import DB_PATH, close_database, get_db, init_database
from .seed import sanitize_unverified_inventory
from .services.camera_stream import CameraStreamService
from .services.event_manager import EventManager
from .services.inference_service import InferenceService
from .websocket import live as ws_live
from .websocket.auth import install_secret_redaction
from .websocket.tickets import WebSocketTicketStore

install_secret_redaction()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_database()
    ensure_auth_schema()
    with get_db() as conn:
        sanitize_unverified_inventory(conn)
    events = EventManager()
    events.bind_loop(asyncio.get_running_loop())
    ws_tickets = WebSocketTicketStore()

    def _on_camera_status(health, previous: str | None) -> None:
        events.publish_camera_status(
            camera_id=health.camera_id,
            status=health.status,
            station=health.station or None,
            extra={
                "previous_status": previous,
                "frames": health.frames,
                "reconnects": health.reconnects,
                "source_type": health.source_type,
            },
        )

    streams = CameraStreamService.from_env(on_status=_on_camera_status)
    streams.start_all()
    inference = InferenceService.from_env()
    inference.start()
    app.state.events = events
    app.state.ws_tickets = ws_tickets
    app.state.streams = streams
    app.state.inference = inference
    yield
    events.shutdown()
    inference.stop()
    streams.stop_all()
    close_database()


app = FastAPI(
    title="Smart Railway Platform API",
    version="0.1.0",
    description="Minimal REST API over the existing SQLite railway.db.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_origin_regex=r"https://.*\.streamlit\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health(request: Request) -> dict:
    inference = getattr(request.app.state, "inference", None)
    streams = getattr(request.app.state, "streams", None)
    mock = True
    if inference is not None:
        mock = bool(getattr(inference, "mock", True))
    stream_count = 0
    if streams is not None:
        try:
            stream_count = len(streams.public_status())
        except Exception:
            stream_count = 0
    return {
        "status": "ok",
        "database": str(DB_PATH),
        "inference_mock": mock,
        "camera_streams": stream_count,
    }


app.include_router(alerts.router, prefix="/api")
app.include_router(cameras.router, prefix="/api")
app.include_router(stations.router, prefix="/api")
app.include_router(incidents.router, prefix="/api")
app.include_router(auth.router, prefix="/api")
app.include_router(users.router, prefix="/api")
app.include_router(settings.router, prefix="/api")
app.include_router(detections.router, prefix="/api")
app.include_router(ws_live.router)
