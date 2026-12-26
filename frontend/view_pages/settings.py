"""Settings page — system toggles and alert threshold configuration."""

from __future__ import annotations
import streamlit as st

from components.common import section_title
from utils.data_source import load_settings, save_settings

_SETTING_KEYS = {
    "setting_ai_detection": "ai_detection",
    "setting_realtime_alerts": "realtime_alerts",
    "setting_auto_logging": "auto_logging",
    "setting_camera_monitoring": "camera_monitoring",
    "setting_crowd_threshold": "crowd_threshold",
    "setting_confidence_threshold": "confidence_threshold",
    "setting_alert_timeout": "alert_timeout",
}


def _default(key: str, value):
    if key not in st.session_state:
        st.session_state[key] = value


def _hydrate_from_api() -> str:
    if st.session_state.get("_settings_loaded"):
        return str(st.session_state["_settings_loaded"])
    payload, source = load_settings()
    st.session_state["setting_ai_detection"] = bool(payload.get("ai_detection", True))
    st.session_state["setting_realtime_alerts"] = bool(payload.get("realtime_alerts", True))
    st.session_state["setting_auto_logging"] = bool(payload.get("auto_logging", True))
    st.session_state["setting_camera_monitoring"] = bool(payload.get("camera_monitoring", True))
    st.session_state["setting_crowd_threshold"] = int(payload.get("crowd_threshold", 75))
    st.session_state["setting_confidence_threshold"] = int(payload.get("confidence_threshold", 80))
    st.session_state["setting_alert_timeout"] = int(payload.get("alert_timeout", 5))
    st.session_state["_settings_loaded"] = source
    return source


def _persist() -> None:
    payload = {api_key: st.session_state.get(widget_key) for widget_key, api_key in _SETTING_KEYS.items()}
    source = save_settings(payload)
    st.session_state["_settings_loaded"] = source


def render() -> None:
    section_title("Settings", "System configuration and alert thresholds")

    source = _hydrate_from_api()
    _default("setting_ai_detection", True)
    _default("setting_realtime_alerts", True)
    _default("setting_auto_logging", True)
    _default("setting_camera_monitoring", True)
    _default("setting_crowd_threshold", 75)
    _default("setting_confidence_threshold", 80)
    _default("setting_alert_timeout", 5)

    st.markdown('<div class="rw-card-title" style="font-size:0.95rem;">System</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.toggle("AI Detection", key="setting_ai_detection", on_change=_persist)
        st.toggle("Real-time Alerts", key="setting_realtime_alerts", on_change=_persist)
    with c2:
        st.toggle("Automatic Incident Logging", key="setting_auto_logging", on_change=_persist)
        st.toggle("Camera Monitoring", key="setting_camera_monitoring", on_change=_persist)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="rw-card-title" style="font-size:0.95rem;">Alert Thresholds</div>', unsafe_allow_html=True)

    st.slider("Crowd Density Threshold (%)", 0, 100, key="setting_crowd_threshold", on_change=_persist)
    st.slider("Detection Confidence (%)", 0, 100, key="setting_confidence_threshold", on_change=_persist)
    st.slider("Alert Response Timeout (minutes)", 1, 30, key="setting_alert_timeout", on_change=_persist)

    if source == "api":
        st.success("Settings are stored on the server.")
    else:
        st.warning("Settings were not saved to the API. Values apply to this browser session only.")
