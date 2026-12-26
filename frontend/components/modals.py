"""
Dialog/modal components.

Uses Streamlit's native `st.dialog` (Streamlit >= 1.31). All dialogs are
simulated: no real messages, PA systems, or emergency services are contacted.
"""

from __future__ import annotations
from datetime import datetime
import streamlit as st

from utils.data_source import (
    get_alert_by_id,
    get_camera_by_id,
    record_incident,
    station_names,
    update_alert_status,
)
from utils.styles import severity_to_color, status_badge


def _station_names() -> list[str]:
    return station_names()


@st.dialog("Broadcast Message")
def broadcast_message_dialog() -> None:
    st.caption("Send an announcement to stations/platforms. (Simulated — no real PA system is contacted.)")
    target_scope = st.radio(
        "Send to", ["All stations", "Selected station", "Platform"], horizontal=True
    )
    station = None
    platform = None
    if target_scope == "Selected station":
        station = st.selectbox("Station", _station_names())
    elif target_scope == "Platform":
        station = st.selectbox("Station", _station_names())
        platform = st.selectbox("Platform", [f"Platform {i}" for i in range(1, 9)])

    message = st.text_area("Message", placeholder="Enter announcement text...")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Send Broadcast", type="primary", use_container_width=True):
            if message.strip():
                st.session_state["last_broadcast"] = {
                    "scope": target_scope,
                    "station": station,
                    "platform": platform,
                    "message": message,
                    "time": datetime.now().strftime("%I:%M %p"),
                }
                st.success("Broadcast sent (simulated).")
                st.rerun()
            else:
                st.warning("Please enter a message.")
    with col2:
        if st.button("Cancel", use_container_width=True):
            st.rerun()


@st.dialog("Record Incident")
def record_incident_dialog() -> None:
    st.caption("Log a new incident. Saved to the API when connected; otherwise kept in this session only.")
    incident_type = st.selectbox(
        "Incident type",
        [
            "Person on Track",
            "Object on Track",
            "Unattended Bag",
            "High Crowd Density",
            "Person Falling",
            "Restricted Area Intrusion",
            "Other",
        ],
    )
    station = st.selectbox("Station", _station_names())
    platform = st.selectbox("Platform", [f"Platform {i}" for i in range(1, 9)])
    camera = st.text_input("Camera", placeholder="e.g. CAM-03")
    description = st.text_area("Description", placeholder="Describe the incident...")
    time_val = st.time_input("Time", value=datetime.now())

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Save Incident", type="primary", use_container_width=True):
            incident = {
                "incident_type": incident_type,
                "station": station,
                "platform": platform,
                "camera": camera or "N/A",
                "description": description,
                "time": time_val.strftime("%I:%M %p"),
            }
            source = record_incident(incident)
            if source == "api":
                st.success("Incident recorded.")
            else:
                st.warning("Incident stored in this session only — the API was unavailable.")
            st.rerun()
    with col2:
        if st.button("Cancel", use_container_width=True, key="cancel_incident"):
            st.rerun()


@st.dialog("⚠ Emergency Alarm")
def emergency_alarm_dialog() -> None:
    st.markdown(
        '<div style="background:rgba(239,68,68,0.15); border:1px solid #ef4444; '
        'border-radius:8px; padding:14px; color:#ef4444; font-weight:600;">'
        "This will trigger a simulated emergency alarm across the control room. "
        "No real emergency services will be contacted."
        "</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    confirm = st.checkbox("I understand this is a simulated demonstration alarm.")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🚨 Trigger Alarm", type="primary", use_container_width=True, disabled=not confirm):
            st.session_state["emergency_triggered_at"] = datetime.now().strftime("%I:%M:%S %p")
            st.rerun()
    with col2:
        if st.button("Cancel", use_container_width=True, key="cancel_alarm"):
            st.rerun()

    if st.session_state.get("emergency_triggered_at"):
        st.error(f"SIMULATED ALARM ACTIVE — triggered at {st.session_state['emergency_triggered_at']}")


@st.dialog("Alert Details")
def alert_details_dialog(alert_id: str) -> None:
    alert = get_alert_by_id(alert_id)
    if not alert:
        st.warning("Alert not found.")
        return

    color = severity_to_color(alert["severity"])
    st.markdown(status_badge(alert["severity"].upper(), color), unsafe_allow_html=True)
    st.markdown(f"### {alert['type']}")
    st.write(alert["description"])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Station:** {alert['station']}")
        st.markdown(f"**Platform:** {alert['platform']}")
        st.markdown(f"**Camera:** {alert['camera']}")
    with c2:
        st.markdown(f"**Detected At:** {alert['time']}")
        st.markdown(f"**Confidence:** {alert['confidence']}%")
        st.markdown(f"**Status:** {alert['status']}")

    st.markdown('<hr class="rw-divider"/>', unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Acknowledge", use_container_width=True):
            update_alert_status(alert_id, "Acknowledged")
            st.rerun()
    with b2:
        if st.button("Mark Resolved", use_container_width=True):
            update_alert_status(alert_id, "Resolved")
            st.rerun()
    with b3:
        if st.button("View Camera", use_container_width=True):
            st.session_state["camera_modal_id"] = alert["camera"]
            st.rerun()


@st.dialog("Camera View")
def camera_view_dialog(camera_id: str) -> None:
    cam = get_camera_by_id(camera_id)
    if not cam:
        st.warning("Camera not found.")
        return

    st.markdown(f"**{cam['name']}** — {cam['station']} · {cam['platform']}")

    uploaded = st.file_uploader(
        "Upload video for this camera",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        key=f"modal_upload_{camera_id}",
    )

    annotated_video = st.session_state.get(f"annotated_video_{camera_id}")
    annotated_video_url = st.session_state.get(f"annotated_video_url_{camera_id}")
    annotated = st.session_state.get(f"annotated_{camera_id}")
    if annotated_video_url:
        try:
            st.video(annotated_video_url, format="video/mp4", autoplay=True, muted=True)
        except TypeError:
            st.video(annotated_video_url, format="video/mp4")
        st.caption("AI detection video")
    elif annotated_video:
        try:
            st.video(annotated_video, format="video/mp4", autoplay=True, muted=True)
        except TypeError:
            st.video(annotated_video, format="video/mp4")
        st.caption("AI detection video")
    elif annotated:
        st.image(annotated, use_container_width=True, caption="AI detection result")
    elif uploaded is not None:
        st.video(uploaded)
    else:
        st.markdown(
            """
            <div class="rw-camera-frame" style="aspect-ratio:16/9;">
                <div style="text-align:center;">
                    <div style="font-size:2rem; opacity:0.5;">🎥</div>
                    <div style="font-size:0.72rem; color:rgb(139, 152, 179); margin-top:6px;">Upload a video to preview and run detection</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Status:** {cam['status']}")
        st.markdown(f"**Detection:** {cam['detection']}")
    with c2:
        st.markdown(f"**Confidence:** {cam['confidence']}%")
        st.markdown(f"**Last Updated:** {cam['last_updated']}")

    if uploaded is not None:
        if st.button("Run Detection", type="primary", use_container_width=True, key=f"modal_detect_{camera_id}"):
            from components.camera_grid import _run_detection

            try:
                with st.spinner("Running detection on the uploaded station video…"):
                    _run_detection(uploaded.getvalue(), camera_id)
            except Exception as exc:
                st.session_state[f"detect_error_{camera_id}"] = f"Detection failed: {exc}"
            st.rerun()

    error = st.session_state.get(f"detect_error_{camera_id}")
    if error:
        st.error(error)

    detections = st.session_state.get(f"detections_{camera_id}")
    people_count = st.session_state.get(f"people_count_{camera_id}")
    crowd = st.session_state.get(f"crowd_{camera_id}") or {}
    simulated = bool(st.session_state.get(f"detections_simulated_{camera_id}"))
    if simulated and (detections or people_count is not None):
        st.caption("Simulated detections — not from the live YOLO pipeline.")
    elif people_count is not None or detections:
        st.caption("YOLO + ByteTrack. Zone colors are advisory — not emergency dispatch.")
    if people_count is not None:
        risk = str(crowd.get("risk") or "LOW")
        color = "red" if risk in {"HIGH", "CRITICAL"} else ("yellow" if risk == "MEDIUM" else "green")
        st.markdown(status_badge(f"{int(people_count)} people", color), unsafe_allow_html=True)
    if detections:
        for det in detections:
            label = str(det.get("label") or "Detection")
            color = "red" if label in ("Person on Track", "Object on Track", "Restricted Area Intrusion") else (
                "yellow" if label in ("High Crowd", "High Crowd Density", "Unattended Bag") else "green"
            )
            display = "Unattended Bag — left alone" if label == "Unattended Bag" else label
            suffix = " (simulated)" if simulated else ""
            st.markdown(
                status_badge(f"{display}{suffix} — {float(det.get('confidence') or 0):.1f}%", color),
                unsafe_allow_html=True,
            )
    if crowd.get("risk"):
        risk = str(crowd["risk"])
        color = "red" if risk in {"HIGH", "CRITICAL"} else ("yellow" if risk == "MEDIUM" else "green")
        st.markdown(status_badge(f"Crowd {risk}", color), unsafe_allow_html=True)
