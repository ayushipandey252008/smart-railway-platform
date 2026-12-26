"""
Mock camera data.

This module simulates camera feed metadata. In a future version, this data
will be sourced from a live database and/or CCTV/RTSP camera registry instead
of a static Python list.
"""

from __future__ import annotations
from typing import List, Dict, Any

# Detection types the AI module currently simulates.
DETECTION_TYPES = [
    "Person on Track",
    "Object on Track",
    "High Crowd",
    "Unattended Bag",
    "Normal Activity",
]

STATUS_OPTIONS = ["Online", "Offline", "Warning", "Critical"]

CAMERAS: List[Dict[str, Any]] = [
    {
        "id": "CAM-01",
        "name": "Camera 01",
        "station": "New Delhi",
        "platform": "Platform 1",
        "status": "Online",
        "live": True,
        "detection": "Person on Track",
        "confidence": 94.2,
        "last_updated": "10:23 AM",
    },
    {
        "id": "CAM-02",
        "name": "Camera 02",
        "station": "New Delhi",
        "platform": "Platform 2",
        "status": "Warning",
        "live": True,
        "detection": "Object on Track",
        "confidence": 88.7,
        "last_updated": "10:15 AM",
    },
    {
        "id": "CAM-03",
        "name": "Camera 03",
        "station": "Mumbai CST",
        "platform": "Platform 3",
        "status": "Critical",
        "live": True,
        "detection": "Person on Track",
        "confidence": 94.2,
        "last_updated": "10:23 AM",
    },
    {
        "id": "CAM-04",
        "name": "Camera 04",
        "station": "Chennai Central",
        "platform": "Platform 4",
        "status": "Warning",
        "live": True,
        "detection": "Unattended Bag",
        "confidence": 79.5,
        "last_updated": "10:18 AM",
    },
    {
        "id": "CAM-05",
        "name": "Camera 05",
        "station": "Howrah Jn",
        "platform": "Platform 5",
        "status": "Online",
        "live": True,
        "detection": "Normal Activity",
        "confidence": 99.1,
        "last_updated": "10:10 AM",
    },
    {
        "id": "CAM-06",
        "name": "Camera 06",
        "station": "Bengaluru City",
        "platform": "Platform 6",
        "status": "Warning",
        "live": True,
        "detection": "High Crowd",
        "confidence": 91.4,
        "last_updated": "10:21 AM",
    },
    {
        "id": "CAM-07",
        "name": "Camera 07",
        "station": "Jaipur Jn",
        "platform": "Platform 1",
        "status": "Offline",
        "live": False,
        "detection": "N/A",
        "confidence": 0.0,
        "last_updated": "09:40 AM",
    },
    {
        "id": "CAM-08",
        "name": "Camera 08",
        "station": "Ahmedabad Jn",
        "platform": "Platform 2",
        "status": "Online",
        "live": True,
        "detection": "Normal Activity",
        "confidence": 97.3,
        "last_updated": "10:05 AM",
    },
]


def get_camera_by_id(camera_id: str) -> Dict[str, Any] | None:
    """Return a single camera record by its ID, or None if not found."""
    for cam in CAMERAS:
        if cam["id"] == camera_id:
            return cam
    return None


def filter_cameras(
    station: str = "All",
    status: str = "All",
    detection_type: str = "All",
    search: str = "",
) -> List[Dict[str, Any]]:
    """Filter the mock camera list against simple UI filter criteria."""
    results = CAMERAS
    if station != "All":
        results = [c for c in results if c["station"] == station]
    if status != "All":
        results = [c for c in results if c["status"] == status]
    if detection_type != "All":
        results = [c for c in results if c["detection"] == detection_type]
    if search:
        s = search.lower()
        results = [
            c
            for c in results
            if s in c["name"].lower()
            or s in c["station"].lower()
            or s in c["id"].lower()
        ]
    return results
