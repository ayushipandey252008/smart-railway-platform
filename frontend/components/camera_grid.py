"""Live camera grid with video upload and AI detection."""

from __future__ import annotations

import base64
import io
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

from ai.detector import MockRailwayDetector
from ai.overlay import annotate_pil
from components.modals import camera_view_dialog
from data.mock_cameras import CAMERAS
from utils.api import (
    ApiError,
    AuthError,
    BackendUnavailable,
    detection_media_url,
    fetch_detection_media,
    upload_and_process_video,
)
from utils.auth_session import current_token, is_mock_session
from utils.styles import status_badge


def _session_key(prefix: str, camera_id: str) -> str:
    return f"{prefix}_{camera_id}"


def _read_video_frame(video_bytes: bytes):
    """Extract the first readable frame from an uploaded video."""
    try:
        import cv2
    except ImportError:
        return None

    suffix = ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    try:
        capture = cv2.VideoCapture(tmp_path)
        ok, frame = capture.read()
        capture.release()
        if ok and frame is not None:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(frame_rgb)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return None


def _draw_detections(image: Image.Image, detections) -> Image.Image:
    """Person centroid dots and bag boxes on a PIL image."""
    return annotate_pil(image, detections=detections)


def _annotate_local_video(video_bytes: bytes, detections) -> bytes | None:
    """Overlay mock marks on consecutive decoded frames and return an MP4."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    from ai.overlay import Mp4Writer

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        src_path = Path(tmp.name)
    out_path = src_path.with_name(f"{src_path.stem}_annotated.mp4")
    capture = cv2.VideoCapture(str(src_path))
    writer = None
    try:
        if not capture.isOpened():
            return None
        src_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 10.0
        stride = max(1, int(round(src_fps / 10.0)))
        output_fps = src_fps / stride
        index = 0
        processed = 0
        while processed < 300:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            index += 1
            if (index - 1) % stride != 0:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            annotated = _draw_detections(Image.fromarray(rgb), detections)
            bgr = cv2.cvtColor(np.asarray(annotated), cv2.COLOR_RGB2BGR)
            if writer is None:
                height, width = bgr.shape[:2]
                writer = Mp4Writer(out_path, width, height, output_fps)
            if writer is not None:
                writer.write_bgr(bgr)
            processed += 1
        return writer.close_bytes() if writer is not None else None
    finally:
        capture.release()
        src_path.unlink(missing_ok=True)


def _run_detection(video_bytes: bytes | None, camera_id: str) -> None:
    """Send the clip to the backend pipeline, or fall back to the local mock."""
    error_key = _session_key("detect_error", camera_id)
    st.session_state.pop(error_key, None)
    if not video_bytes:
        st.session_state[error_key] = "No video uploaded."
        return
    token = current_token()
    if not is_mock_session() and token:
        try:
            result = upload_and_process_video(token, camera_id, video_bytes)
            _store_backend_result(camera_id, result)
            return
        except AuthError as exc:
            st.session_state[error_key] = str(exc) or "Sign in again to run detection."
            return
        except BackendUnavailable:
            st.session_state[error_key] = "Backend unavailable. Showing simulated detections only."
            _run_local_mock(video_bytes, camera_id)
            return
        except ApiError as exc:
            if exc.status_code and exc.status_code >= 500:
                st.session_state[error_key] = "Detection service failed. Showing simulated detections only."
                _run_local_mock(video_bytes, camera_id)
                return
            st.session_state[error_key] = str(exc)
            return
        except Exception as exc:
            st.session_state[error_key] = f"Detection failed: {exc}. Showing simulated detections only."
            _run_local_mock(video_bytes, camera_id)
            return
    if is_mock_session():
        _run_local_mock(video_bytes, camera_id)
        return
    st.session_state[error_key] = "Sign in to run detection against the API."


def _store_backend_result(camera_id: str, result: dict) -> None:
    detections = []
    for item in result.get("ui_detections") or []:
        detections.append(
            {
                "label": item.get("label") or "Detection",
                "confidence": float(item.get("confidence") or 0),
                "bbox": item.get("bbox") or (0, 0, 0, 0),
            }
        )
    if not detections:
        for item in result.get("detections") or []:
            detections.append(
                {
                    "label": item.get("event_type") or "Detection",
                    "confidence": float(item.get("confidence") or 0),
                    "bbox": item.get("bbox") or (0, 0, 0, 0),
                }
            )
    st.session_state[_session_key("detections", camera_id)] = detections
    simulated = str(result.get("source") or "").startswith("mock")
    st.session_state[_session_key("detections_simulated", camera_id)] = simulated
    crowd = result.get("crowd") if isinstance(result.get("crowd"), dict) else {}
    unique = result.get("unique_people")
    people = result.get("people_count")
    if unique is None:
        unique = crowd.get("unique_people")
    if people is None:
        people = unique if unique is not None else crowd.get("people_count")
    st.session_state[_session_key("people_count", camera_id)] = int(people or 0)
    st.session_state[_session_key("unique_people", camera_id)] = int(unique or people or 0)
    st.session_state[_session_key("crowd", camera_id)] = crowd
    video_url = detection_media_url(result.get("preview_mp4_url") or result.get("annotated_name"))
    video_preview = result.get("preview_mp4_base64")
    jpeg_preview = result.get("preview_jpeg_base64")
    st.session_state.pop(_session_key("annotated_video_url", camera_id), None)
    if video_preview:
        st.session_state[_session_key("annotated_video", camera_id)] = base64.b64decode(video_preview)
    elif video_url:
        try:
            media = fetch_detection_media(current_token(), video_url)
            st.session_state[_session_key("annotated_video", camera_id)] = media
        except (ApiError, AuthError, BackendUnavailable):
            st.session_state[_session_key("annotated_video_url", camera_id)] = video_url
            st.session_state.pop(_session_key("annotated_video", camera_id), None)
    else:
        st.session_state.pop(_session_key("annotated_video", camera_id), None)
    if jpeg_preview:
        st.session_state[_session_key("annotated", camera_id)] = base64.b64decode(jpeg_preview)
    elif detections and not video_preview and not video_url:
        frame = _read_video_frame(st.session_state.get(_session_key("video_bytes", camera_id)) or b"")
        if frame is not None:
            boxes = [
                type("Box", (), {"label": row["label"], "confidence": row["confidence"], "bbox": tuple(row["bbox"])})()
                for row in detections
                if row.get("bbox")
            ]
            annotated = _draw_detections(frame, boxes)
            buf = io.BytesIO()
            annotated.save(buf, format="JPEG", quality=90)
            st.session_state[_session_key("annotated", camera_id)] = buf.getvalue()
    error_key = _session_key("detect_error", camera_id)
    if not video_url and not video_preview and not jpeg_preview and not detections:
        st.session_state[error_key] = (
            "Detection finished but no overlay video or detections were returned."
        )


def _run_local_mock(video_bytes: bytes | None, camera_id: str) -> None:
    """Optional fallback when the backend is unavailable. Always labelled simulated."""
    frame = _read_video_frame(video_bytes) if video_bytes else None
    detector = MockRailwayDetector()
    detections = detector.detect(frame)

    annotated_video = _annotate_local_video(video_bytes, detections) if video_bytes else None
    st.session_state.pop(_session_key("annotated_video_url", camera_id), None)
    if annotated_video:
        st.session_state[_session_key("annotated_video", camera_id)] = annotated_video
    else:
        st.session_state.pop(_session_key("annotated_video", camera_id), None)
    if frame is not None:
        annotated = _draw_detections(frame, detections)
        buf = io.BytesIO()
        annotated.save(buf, format="JPEG", quality=90)
        st.session_state[_session_key("annotated", camera_id)] = buf.getvalue()
    else:
        st.session_state[_session_key("annotated", camera_id)] = None

    st.session_state[_session_key("detections", camera_id)] = [
        {"label": d.label, "confidence": d.confidence, "bbox": d.bbox} for d in detections
    ]
    st.session_state[_session_key("detections_simulated", camera_id)] = True
    st.session_state[_session_key("people_count", camera_id)] = None
    st.session_state[_session_key("unique_people", camera_id)] = None
    st.session_state[_session_key("crowd", camera_id)] = {}


def _play_video(data, *, caption: str | None = None) -> None:
    try:
        st.video(data, format="video/mp4", autoplay=True, muted=True)
    except TypeError:
        st.video(data, format="video/mp4")
    if caption:
        st.caption(caption)


def _badge_color(label: str) -> str:
    if label in (
        "Person on Track",
        "Object on Track",
        "Restricted Area Intrusion",
        "Crowd Panic",
        "Stampede Risk",
    ):
        return "red"
    if label in ("High Crowd", "High Crowd Density", "Unattended Bag", "Abnormal Behaviour"):
        return "yellow"
    return "green"


def _crowd_badge_color(risk: str) -> str:
    if risk in {"HIGH", "CRITICAL"}:
        return "red"
    if risk == "MEDIUM":
        return "yellow"
    return "green"


def render_camera_card(cam: dict, *, compact: bool = False) -> None:
    camera_id = cam["id"]
    upload_key = _session_key("upload", camera_id)
    detections_key = _session_key("detections", camera_id)
    annotated_key = _session_key("annotated", camera_id)
    annotated_video_key = _session_key("annotated_video", camera_id)
    annotated_video_url_key = _session_key("annotated_video_url", camera_id)
    video_bytes_key = _session_key("video_bytes", camera_id)
    pending_key = _session_key("detect_pending", camera_id)
    error_key = _session_key("detect_error", camera_id)
    camera_name = cam.get("name") or f"Camera {camera_id}"
    camera_station = cam.get("station") or ""
    camera_platform = cam.get("platform") or ""
    is_live = bool(cam.get("live")) if cam.get("live") is not None else cam.get("status") != "Offline"

    live_label = "● LIVE" if is_live else "● OFFLINE"
    live_color = "rgb(239, 68, 68)" if is_live else "rgb(139, 152, 179)"

    st.markdown(
        f"""
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:2px; gap:6px;">
            <div style="font-weight:600; font-size:0.78rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">
                {camera_name} — {camera_station}
            </div>
            <span style="color:{live_color}; font-weight:700; font-size:0.62rem; white-space:nowrap;">{live_label}</span>
        </div>
        <div style="font-size:0.65rem; color:rgb(139, 152, 179); margin-bottom:6px;">{camera_platform}</div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload video",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        key=upload_key,
        label_visibility="collapsed",
        help="Upload a video clip to run AI detection",
    )

    video_bytes = st.session_state.get(video_bytes_key)
    has_video = uploaded is not None or bool(video_bytes)
    detections = st.session_state.get(detections_key)
    annotated = st.session_state.get(annotated_key)
    annotated_video = st.session_state.get(annotated_video_key)
    annotated_video_url = st.session_state.get(annotated_video_url_key)
    pending = bool(st.session_state.get(pending_key))

    if annotated_video_url:
        _play_video(annotated_video_url, caption="AI detection video")
    elif annotated_video:
        _play_video(io.BytesIO(annotated_video), caption="AI detection video")
    elif annotated:
        st.image(annotated, use_container_width=True, caption="AI detection result")
    elif uploaded is not None:
        _play_video(uploaded)
    elif has_video and video_bytes:
        _play_video(io.BytesIO(video_bytes))
    else:
        st.markdown(
            """
            <div class="rw-camera-frame">
                <div style="text-align:center;">
                    <div style="font-size:1.4rem; opacity:0.5;">🎥</div>
                    <div style="font-size:0.65rem; color:rgb(139, 152, 179); margin-top:4px;">Click below to upload a video</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not has_video:
        st.markdown(
            '<div class="rw-upload-hint">Supported: MP4, AVI, MOV, MKV, WEBM</div>',
            unsafe_allow_html=True,
        )

    col_a, col_b = st.columns([1, 1])
    with col_a:
        clicked = st.button(
            "Run Detection",
            key=f"detect_{camera_id}",
            use_container_width=True,
            disabled=not has_video or pending,
            type="primary" if has_video else "secondary",
        )
        if clicked:
            if uploaded is not None:
                st.session_state[video_bytes_key] = uploaded.getvalue()
                video_bytes = st.session_state[video_bytes_key]
            if not video_bytes:
                st.session_state[error_key] = "No video uploaded."
            else:
                st.session_state[pending_key] = True
                st.session_state.pop(error_key, None)
            st.rerun()

    with col_b:
        if st.button("Expand View", key=f"expand_{camera_id}", use_container_width=True):
            camera_view_dialog(camera_id)

    if pending:
        with st.spinner("Running detection on the uploaded station video…"):
            try:
                _run_detection(video_bytes, camera_id)
            except Exception as exc:
                st.session_state[error_key] = f"Detection failed: {exc}"
            finally:
                st.session_state[pending_key] = False
        st.rerun()

    error = st.session_state.get(error_key)
    if error:
        st.error(error)

    simulated = bool(st.session_state.get(_session_key("detections_simulated", camera_id)))
    people_count = st.session_state.get(_session_key("people_count", camera_id))
    if people_count is None:
        people_count = cam.get("unique_people")
    if people_count is None:
        people_count = cam.get("people_count")
    crowd_info = st.session_state.get(_session_key("crowd", camera_id)) or {}
    crowd_risk = crowd_info.get("risk") or cam.get("crowd_risk")
    occupancy = crowd_info.get("occupancy")
    if occupancy is None:
        occupancy = cam.get("occupancy")
    ran_detection = _session_key("detections_simulated", camera_id) in st.session_state
    if ran_detection and simulated:
        st.caption("Simulated detections — not from the live YOLO pipeline.")
    elif ran_detection and not simulated:
        st.caption("YOLO + ByteTrack. Zone colors are advisory — not emergency dispatch.")
    if people_count is not None:
        st.markdown(
            status_badge(f"{int(people_count)} people", _crowd_badge_color(str(crowd_risk or "LOW"))),
            unsafe_allow_html=True,
        )
    if detections:
        for det in detections:
            label = str(det.get("label") or "Detection")
            suffix = " (simulated)" if simulated else ""
            display = "Unattended Bag — left alone" if label == "Unattended Bag" else label
            st.markdown(
                status_badge(
                    f"{display}{suffix} — {float(det.get('confidence') or 0):.1f}%",
                    _badge_color(label),
                ),
                unsafe_allow_html=True,
            )
    elif is_live and cam.get("detection") not in (None, "N/A") and not compact:
        st.markdown(
            status_badge(f"{cam['detection']} — {cam.get('confidence', 0)}%", _badge_color(str(cam["detection"]))),
            unsafe_allow_html=True,
        )
    if crowd_risk:
        crowd = str(crowd_risk)
        occupancy_bit = f" · {float(occupancy):.0%} occupancy" if occupancy is not None else ""
        st.markdown(
            status_badge(f"Crowd {crowd}{occupancy_bit}", _crowd_badge_color(crowd)),
            unsafe_allow_html=True,
        )


def render_camera_grid(cameras: list[dict] | None = None, columns: int = 3, *, compact: bool = False) -> None:
    """Render cameras in a grid. Defaults to the first 6 mock cameras (2x3)."""
    cams = cameras if cameras is not None else CAMERAS[:6]
    rows = [cams[i : i + columns] for i in range(0, len(cams), columns)]
    for row in rows:
        cols = st.columns(columns)
        for col, cam in zip(cols, row):
            with col:
                with st.container(border=True):
                    render_camera_card(cam, compact=compact)
