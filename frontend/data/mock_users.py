"""Fallback user directory when the API is unavailable. Live sign-in uses /api/auth/login."""

from __future__ import annotations
from typing import List, Dict, Any

USERS: List[Dict[str, Any]] = [
    {
        "name": "Rajesh Kumar",
        "role": "Admin",
        "station": "New Delhi",
        "status": "Active",
        "last_login": "Today, 09:12 AM",
    },
    {
        "name": "Anita Sharma",
        "role": "RPF Officer",
        "station": "Mumbai CST",
        "status": "Active",
        "last_login": "Today, 08:47 AM",
    },
    {
        "name": "Vikram Singh",
        "role": "Station Manager",
        "station": "Chennai Central",
        "status": "Inactive",
        "last_login": "Yesterday, 06:30 PM",
    },
    {
        "name": "Priya Nair",
        "role": "Control Room Operator",
        "station": "Bengaluru City",
        "status": "Active",
        "last_login": "Today, 10:02 AM",
    },
    {
        "name": "Suresh Iyer",
        "role": "Security Officer",
        "station": "Howrah Jn",
        "status": "Active",
        "last_login": "Today, 07:55 AM",
    },
]


def filter_users(search: str = "") -> List[Dict[str, Any]]:
    if not search:
        return USERS
    s = search.lower()
    return [
        u
        for u in USERS
        if s in u["name"].lower() or s in u["role"].lower() or s in u["station"].lower()
    ]
