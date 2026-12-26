"""Class names and alert-type strings used across the AI modules."""

from __future__ import annotations

PERSON = "person"
BAG_CLASSES = frozenset({"backpack", "handbag", "suitcase"})

PERSON_ON_TRACK = "Person on Track"
OBJECT_ON_TRACK = "Object on Track"
HIGH_CROWD = "High Crowd"
HIGH_CROWD_DENSITY = "High Crowd Density"
UNATTENDED_BAG = "Unattended Bag"
NORMAL_ACTIVITY = "Normal Activity"
RESTRICTED_INTRUSION = "Restricted Area Intrusion"
ABNORMAL_BEHAVIOUR = "Abnormal Behaviour"
CROWD_PANIC = "Crowd Panic"
STAMPEDE_RISK = "Stampede Risk"
SUDDEN_CROWD_DISPERSAL = "Sudden Crowd Dispersal"
UNUSUAL_MOVEMENT = "Unusual Movement"
ABNORMAL_DENSITY_CHANGE = "Abnormal Crowd Density Change"

UI_LABELS = (
    PERSON_ON_TRACK,
    OBJECT_ON_TRACK,
    HIGH_CROWD,
    HIGH_CROWD_DENSITY,
    UNATTENDED_BAG,
    NORMAL_ACTIVITY,
    RESTRICTED_INTRUSION,
    ABNORMAL_BEHAVIOUR,
    CROWD_PANIC,
    STAMPEDE_RISK,
)

EVENT_TO_ALERT_TYPE = {
    PERSON_ON_TRACK: PERSON_ON_TRACK,
    OBJECT_ON_TRACK: OBJECT_ON_TRACK,
    HIGH_CROWD: HIGH_CROWD_DENSITY,
    HIGH_CROWD_DENSITY: HIGH_CROWD_DENSITY,
    UNATTENDED_BAG: UNATTENDED_BAG,
    RESTRICTED_INTRUSION: RESTRICTED_INTRUSION,
    ABNORMAL_BEHAVIOUR: ABNORMAL_BEHAVIOUR,
    CROWD_PANIC: CROWD_PANIC,
    STAMPEDE_RISK: STAMPEDE_RISK,
}

HIGH_SEVERITY = frozenset(
    {PERSON_ON_TRACK, OBJECT_ON_TRACK, CROWD_PANIC, STAMPEDE_RISK, RESTRICTED_INTRUSION}
)
MEDIUM_SEVERITY = frozenset({HIGH_CROWD, HIGH_CROWD_DENSITY, UNATTENDED_BAG, ABNORMAL_BEHAVIOUR})


def is_person(class_name: str) -> bool:
    return class_name.lower() == PERSON


def is_bag(class_name: str) -> bool:
    return class_name.lower() in BAG_CLASSES


def is_tracked_class(class_name: str) -> bool:
    """Person and luggage only — COCO extras (chairs, trains) are ignored."""
    return is_person(class_name) or is_bag(class_name)


def default_severity(event_type: str) -> str:
    if event_type in HIGH_SEVERITY:
        return "High"
    if event_type in MEDIUM_SEVERITY:
        return "Medium"
    return "Low"
