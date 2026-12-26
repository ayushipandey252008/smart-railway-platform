"""Mock analytics data for dashboard charts and the Analytics page."""

from __future__ import annotations
import pandas as pd

ANALYTICS_SUMMARY = {
    "total_passengers": 18245,
    "alerts_resolved": 28,
    "false_alerts": 4,
    "response_time_min": 2.3,
}

ALERT_PRIORITY_SUMMARY = {
    "High": 12,
    "Medium": 14,
    "Low": 6,
}

HOURLY_ALERTS = pd.DataFrame(
    {
        "time": ["08:00", "09:00", "10:00", "11:00", "12:00", "13:00", "14:00"],
        "alerts": [5, 8, 12, 7, 10, 6, 9],
        "resolved": [3, 6, 9, 8, 7, 6, 8],
    }
)

INCIDENT_TIMELINE = [
    {"time": "10:23 AM", "text": "Person detected on track", "level": "critical"},
    {"time": "10:21 AM", "text": "High crowd density detected", "level": "warning"},
    {"time": "10:18 AM", "text": "Unattended bag detected", "level": "warning"},
    {"time": "10:15 AM", "text": "Object detected on track", "level": "critical"},
    {"time": "10:10 AM", "text": "All clear", "level": "normal"},
]
