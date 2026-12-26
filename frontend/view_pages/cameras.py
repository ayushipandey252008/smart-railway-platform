"""Cameras page — full camera table with filters and expandable views."""

from __future__ import annotations
import streamlit as st
import pandas as pd

from components.common import section_title, empty_state
from components.modals import camera_view_dialog
from utils.api import DETECTION_TYPES, filter_cameras
from utils.data_source import apply_live, load_cameras, load_detections
from utils.helpers import unique_values
from utils.live_client import get_live_state


def render() -> None:
    section_title("Cameras", "Complete camera inventory across the network")

    cameras, source = load_cameras()
    cameras, _, detection_rows = apply_live(
        cameras=cameras,
        detections=load_detections()[0],
        state=get_live_state(),
    )
    cameras = cameras or []
    detection_rows = detection_rows or []
    if source != "api":
        st.caption("Showing mock cameras because the backend is unavailable.")
    else:
        st.caption(
            "Online/Live reflects a registered camera stream (uploaded file or RTSP), not seeded inventory."
        )

    stations = ["All"] + unique_values(cameras, "station")
    statuses = ["All", "Online", "Offline", "Warning", "Critical"]
    detections = ["All"] + DETECTION_TYPES

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        station = st.selectbox("Station", stations)
    with c2:
        status = st.selectbox("Status", statuses)
    with c3:
        detection = st.selectbox("Detection", detections)
    with c4:
        search = st.text_input("Search", placeholder="Camera ID, name...")

    filtered = filter_cameras(
        cameras, station=station, status=status, detection_type=detection, search=search,
    )

    if not filtered:
        empty_state("No cameras match the selected filters.")
        return

    df = pd.DataFrame(filtered)[["id", "station", "platform", "status", "detection", "last_updated"]]
    df.columns = ["Camera ID", "Station", "Platform", "Status", "Current Detection", "Last Updated"]
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
    st.caption("Select a camera to open its larger view:")
    selected = st.selectbox("Camera", [c["id"] for c in filtered], label_visibility="collapsed")
    if st.button("Open Camera View", use_container_width=True):
        camera_view_dialog(selected)

    history = [row for row in detection_rows if row.get("camera") == selected] if selected else detection_rows
    if history:
        with st.expander("Detection history", expanded=False):
            frame = pd.DataFrame(history)
            columns = [col for col in ("id", "camera", "event_type", "severity", "confidence", "created_at") if col in frame.columns]
            st.dataframe(frame[columns] if columns else frame, use_container_width=True, hide_index=True)
