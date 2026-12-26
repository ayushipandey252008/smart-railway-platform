"""Live Monitoring page — larger camera grid with working filters."""

from __future__ import annotations
import streamlit as st

from components.camera_grid import render_camera_grid
from components.common import section_title, empty_state
from utils.api import DETECTION_TYPES, filter_cameras
from utils.data_source import apply_live, load_cameras, load_detections
from utils.helpers import unique_values
from utils.live_client import get_live_state


def render() -> None:
    section_title("Live Monitoring", "All camera feeds with real-time AI detection")

    cameras, source = load_cameras()
    detection_rows, detection_source = load_detections()
    cameras, _, detection_rows = apply_live(
        cameras=cameras,
        detections=detection_rows,
        state=get_live_state(),
    )
    cameras = cameras or []
    detection_rows = detection_rows or []
    if source != "api":
        st.caption("Showing mock cameras because the backend is unavailable.")
    elif get_live_state().connected:
        st.caption(f"Live events connected · last id {get_live_state().last_event_id}")
    else:
        st.caption(
            "Online/Live reflects a registered camera stream (uploaded file or RTSP). "
            "Upload a clip and run detection to attach a feed."
        )

    stations = ["All"] + unique_values(cameras, "station")
    statuses = ["All", "Online", "Offline", "Warning", "Critical"]
    detections = ["All"] + DETECTION_TYPES

    f1, f2, f3, f4 = st.columns([1.2, 1, 1.2, 1.4])
    with f1:
        station = st.selectbox("Station", stations)
    with f2:
        status = st.selectbox("Status", statuses)
    with f3:
        detection = st.selectbox("Detection Type", detections)
    with f4:
        search = st.text_input("Search cameras", placeholder="Search by name, ID, station...")

    filtered = filter_cameras(
        cameras, station=station, status=status, detection_type=detection, search=search,
    )

    st.markdown(f"<div style='color:#8b98b3; font-size:0.8rem; margin:8px 0;'>{len(filtered)} camera(s) found</div>", unsafe_allow_html=True)

    if filtered:
        render_camera_grid(filtered, columns=3)
    else:
        empty_state("No cameras match the selected filters.")

    if detection_rows:
        import pandas as pd

        with st.expander("Detection history", expanded=False):
            frame = pd.DataFrame(detection_rows)
            if "extras" in frame.columns:
                extras = frame["extras"]
                frame["people"] = [
                    extra.get("people_count") if isinstance(extra, dict) else None for extra in extras
                ]
                frame["crowd"] = [
                    extra.get("crowd_risk") if isinstance(extra, dict) else None for extra in extras
                ]
            columns = [
                col
                for col in ("id", "camera", "event_type", "severity", "confidence", "people", "crowd", "created_at")
                if col in frame.columns
            ]
            st.dataframe(frame[columns] if columns else frame, use_container_width=True, hide_index=True)
    elif detection_source == "mock":
        st.caption("Detection history is unavailable while the backend is offline.")
