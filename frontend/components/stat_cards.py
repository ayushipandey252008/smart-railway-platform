"""Top-row statistic cards for the Dashboard page."""

from __future__ import annotations
import streamlit as st


def _card(icon: str, title: str, value: str, badge_text: str, badge_color: str) -> str:
    return f"""
    <div class="rw-stat-card">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:4px;">
            <div class="rw-stat-title">{title}</div>
            <div class="rw-stat-icon">{icon}</div>
        </div>
        <div class="rw-stat-value">{value}</div>
        <div class="rw-stat-badge-wrap">
            <span class="rw-badge rw-badge-{badge_color}">{badge_text}</span>
        </div>
    </div>
    """


def render_stat_cards(
    cameras: list[dict] | None = None,
    alerts: list[dict] | None = None,
    stations: list[dict] | None = None,
) -> None:
    cameras = cameras or []
    alerts = alerts or []
    stations = stations or []

    total_cameras = len(cameras)
    cameras_online = sum(1 for cam in cameras if cam.get("status") != "Offline")
    uptime = round((cameras_online / total_cameras) * 100) if total_cameras else 0

    persons_detected = sum(1 for cam in cameras if cam.get("detection") == "Person on Track")
    person_alerts = sum(1 for alert in alerts if alert.get("type") == "Person on Track")

    active_alerts = [alert for alert in alerts if alert.get("status") == "Active"]
    high_active = sum(1 for alert in active_alerts if alert.get("severity") == "High")

    objects_on_track = sum(1 for cam in cameras if cam.get("detection") == "Object on Track")

    high_crowd_stations = sum(1 for station in stations if station.get("crowd_level") == "High")
    crowd_pct = round((high_crowd_stations / len(stations)) * 100) if stations else 0

    has_critical = any(station.get("status") == "Critical" for station in stations)
    has_warning = any(station.get("status") == "Warning" for station in stations)
    if has_critical or high_active:
        security_value, security_badge, security_color = "ALERT", "Action Needed", "red"
    elif has_warning or active_alerts:
        security_value, security_badge, security_color = "WARNING", "Monitor", "yellow"
    else:
        security_value, security_badge, security_color = "ALL CLEAR", "Nominal", "green"

    stats = [
        ("📹", "Cameras Online", f"{cameras_online}/{total_cameras}", f"{uptime}% Uptime", "blue"),
        ("🧍", "Persons Detected", str(persons_detected), f"{person_alerts} alert(s)", "blue"),
        ("🚨", "Active Alerts", str(len(active_alerts)), f"{high_active} High", "red"),
        ("📦", "Objects on Track", str(objects_on_track), "Needs Review" if objects_on_track else "Clear", "yellow"),
        ("👥", "Crowd Density", f"{crowd_pct}%", "Above Threshold" if high_crowd_stations else "Normal", "yellow"),
        ("✅", "Security Status", security_value, security_badge, security_color),
    ]

    for row_start in (0, 3):
        cols = st.columns(3)
        for col, (icon, title, value, badge_text, badge_color) in zip(cols, stats[row_start : row_start + 3]):
            with col:
                st.markdown(_card(icon, title, value, badge_text, badge_color), unsafe_allow_html=True)
