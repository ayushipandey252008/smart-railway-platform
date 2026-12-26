"""Per-camera polygons in normalized 0..1 coordinates.

Until a camera is calibrated, a default layout is used: the lower band is
the track bed (restricted), the middle band is the platform.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import Point, Polygon, centroid, point_in_polygon
from .types import ObjectDetection, Track


def _as_polygons(value: tuple[Polygon, ...] | Polygon) -> tuple[Polygon, ...]:
    if not value:
        return ()
    first = value[0]
    if isinstance(first, (int, float)):
        return (tuple(value),)  # type: ignore[arg-type]
    if first and not isinstance(first[0], (list, tuple)):
        return (tuple(value),)
    return tuple(tuple(point) for point in value)

DEFAULT_TRACK: tuple[Point, ...] = ((0.0, 0.62), (1.0, 0.62), (1.0, 1.0), (0.0, 1.0))
DEFAULT_PLATFORM: tuple[Point, ...] = ((0.0, 0.28), (1.0, 0.28), (1.0, 0.62), (0.0, 0.62))
DEFAULT_RESTRICTED: tuple[Point, ...] = ((0.0, 0.62), (1.0, 0.62), (1.0, 1.0), (0.0, 1.0))


@dataclass
class CameraZones:
    camera_id: str
    track: tuple[Polygon, ...] = field(default_factory=lambda: (DEFAULT_TRACK,))
    platform: tuple[Polygon, ...] = field(default_factory=lambda: (DEFAULT_PLATFORM,))
    restricted: tuple[Polygon, ...] = field(default_factory=lambda: (DEFAULT_RESTRICTED,))

    def __post_init__(self) -> None:
        self.track = _as_polygons(self.track)
        self.platform = _as_polygons(self.platform)
        self.restricted = _as_polygons(self.restricted)

    def point_in(self, point: Point, kind: str) -> bool:
        polygons = getattr(self, kind)
        return any(point_in_polygon(point, polygon) for polygon in polygons)

    def box_in(self, bbox: tuple[float, float, float, float], kind: str) -> bool:
        return self.point_in(centroid(bbox), kind)


class ZoneRegistry:
    def __init__(self, cameras: dict[str, CameraZones] | None = None) -> None:
        self._cameras = dict(cameras or {})

    def get(self, camera_id: str) -> CameraZones:
        if camera_id not in self._cameras:
            self._cameras[camera_id] = CameraZones(camera_id=camera_id)
        return self._cameras[camera_id]

    def register(self, zones: CameraZones) -> None:
        self._cameras[zones.camera_id] = zones


def subject_point(item: Track | ObjectDetection) -> Point:
    if isinstance(item, Track):
        return item.centroid
    return centroid(item.bbox)
