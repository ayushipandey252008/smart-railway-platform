"""Mock station data used across the Stations page and the map overview."""

from __future__ import annotations
from typing import List, Dict, Any

STATIONS: List[Dict[str, Any]] = [
    {
        "name": "New Delhi",
        "city": "Delhi",
        "lat": 28.6431,
        "lon": 77.2197,
        "cameras": 32,
        "active_alerts": 4,
        "crowd_level": "High",
        "status": "Critical",
    },
    {
        "name": "Jaipur Jn",
        "city": "Jaipur",
        "lat": 26.9196,
        "lon": 75.7878,
        "cameras": 14,
        "active_alerts": 0,
        "crowd_level": "Low",
        "status": "Safe",
    },
    {
        "name": "Ahmedabad Jn",
        "city": "Ahmedabad",
        "lat": 23.0258,
        "lon": 72.6011,
        "cameras": 18,
        "active_alerts": 1,
        "crowd_level": "Medium",
        "status": "Warning",
    },
    {
        "name": "Bhopal Jn",
        "city": "Bhopal",
        "lat": 23.2680,
        "lon": 77.4009,
        "cameras": 10,
        "active_alerts": 0,
        "crowd_level": "Low",
        "status": "Safe",
    },
    {
        "name": "Mumbai CST",
        "city": "Mumbai",
        "lat": 18.9402,
        "lon": 72.8353,
        "cameras": 28,
        "active_alerts": 2,
        "crowd_level": "High",
        "status": "Warning",
    },
    {
        "name": "Howrah Jn",
        "city": "Kolkata",
        "lat": 22.5839,
        "lon": 88.3427,
        "cameras": 24,
        "active_alerts": 0,
        "crowd_level": "Medium",
        "status": "Safe",
    },
    {
        "name": "Chennai Central",
        "city": "Chennai",
        "lat": 13.0827,
        "lon": 80.2755,
        "cameras": 20,
        "active_alerts": 1,
        "crowd_level": "Medium",
        "status": "Warning",
    },
    {
        "name": "Bengaluru City",
        "city": "Bengaluru",
        "lat": 12.9767,
        "lon": 77.5713,
        "cameras": 16,
        "active_alerts": 1,
        "crowd_level": "High",
        "status": "Warning",
    },
]

STATUS_COLOR = {
    "Safe": "#22c55e",
    "Warning": "#f59e0b",
    "Critical": "#ef4444",
}


def filter_stations(search: str = "") -> List[Dict[str, Any]]:
    if not search:
        return STATIONS
    s = search.lower()
    return [
        st for st in STATIONS if s in st["name"].lower() or s in st["city"].lower()
    ]


def get_station_by_name(name: str) -> Dict[str, Any] | None:
    for s in STATIONS:
        if s["name"] == name:
            return s
    return None
