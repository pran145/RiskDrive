"""Road-boundary semantics used by training and safety controllers.

The visual appearance of a marking is not enough to decide whether it may be
crossed.  This module keeps the marking, adjacent road space, traffic
direction, work-zone status, and lane-control status together.

The rules model Pennsylvania's ordinary-driving restrictions.  Emergency
crossing is an explicit RiskDrive minimum-risk engineering policy, not a claim
that Pennsylvania law grants a general exception to cross prohibited lines.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

FEET_PER_METER = 3.280839895


class BoundaryType(str, Enum):
    """Semantic road-boundary types represented in RiskDrive."""

    NONE = "none"
    BROKEN_WHITE = "broken_white"
    SOLID_WHITE = "solid_white"
    DOUBLE_WHITE = "double_white"
    DOUBLE_YELLOW = "double_yellow"
    DOTTED_EXTENSION = "dotted_extension"
    ROAD_EDGE = "road_edge"
    PHYSICAL_BARRIER = "physical_barrier"
    TEMPORARY_SOLID = "temporary_solid"


class RoadZone(str, Enum):
    """Road context that can impose rules beyond the painted boundary."""

    NORMAL = "normal"
    TUNNEL = "tunnel"
    WORK_ZONE = "work_zone"


class CrossingPermission(str, Enum):
    """Result of evaluating a boundary crossing."""

    ORDINARY = "ordinary"
    EMERGENCY_ONLY = "emergency_only"
    PROHIBITED = "prohibited"


@dataclass(frozen=True)
class RoadBoundary:
    """A boundary plus the properties of the space on its far side."""

    marking: BoundaryType
    zone: RoadZone = RoadZone.NORMAL
    adjacent_same_direction: bool = True
    adjacent_drivable: bool = True
    lane_control_open: bool = True
    tunnel_lane_change_allowed: bool = False


_ORDINARY_CROSSABLE = frozenset(
    {
        BoundaryType.NONE,
        BoundaryType.BROKEN_WHITE,
        BoundaryType.DOTTED_EXTENSION,
    }
)

_NEVER_CROSSABLE = frozenset(
    {
        BoundaryType.DOUBLE_YELLOW,
        BoundaryType.ROAD_EDGE,
        BoundaryType.PHYSICAL_BARRIER,
    }
)


def crossing_permission(boundary: RoadBoundary) -> CrossingPermission:
    """Return the strongest crossing permission for a road boundary.

    ``EMERGENCY_ONLY`` means RiskDrive's safety supervisor may consider a
    single-lane maneuver after determining that braking is insufficient and
    the adjacent same-direction space is safer.
    """

    if (
        not boundary.adjacent_same_direction
        or not boundary.adjacent_drivable
        or not boundary.lane_control_open
        or boundary.marking in _NEVER_CROSSABLE
    ):
        return CrossingPermission.PROHIBITED

    # Closed or channelized work-zone space is not a verified escape lane.
    if boundary.zone is RoadZone.WORK_ZONE:
        return CrossingPermission.PROHIBITED
    if boundary.marking is BoundaryType.TEMPORARY_SOLID:
        return CrossingPermission.PROHIBITED

    # RiskDrive uses a conservative default in tunnels.  An explicit local
    # control may permit an ordinary lane change; emergency evaluation remains
    # available for verified same-direction drivable space.
    if boundary.zone is RoadZone.TUNNEL and not boundary.tunnel_lane_change_allowed:
        return CrossingPermission.EMERGENCY_ONLY

    if boundary.marking in _ORDINARY_CROSSABLE:
        return CrossingPermission.ORDINARY
    return CrossingPermission.EMERGENCY_ONLY


def can_cross(boundary: RoadBoundary, *, emergency: bool = False) -> bool:
    """Return whether a crossing is permitted in the requested context."""

    permission = crossing_permission(boundary)
    if permission is CrossingPermission.ORDINARY:
        return True
    return emergency and permission is CrossingPermission.EMERGENCY_ONLY


RULE_SOURCES: dict[str, str] = {
    "pa_lane_use": (
        "https://www.legis.state.pa.us/WU01/LI/LI/CT/HTM/"
        "75/00.033.009.000..HTM"
    ),
    "pa_signals": (
        "https://www.legis.state.pa.us/WU01/LI/LI/CT/HTM/"
        "75/00.033.034.000..HTM"
    ),
    "penndot_markings": (
        "https://www.pa.gov/agencies/dmv/driver-services/"
        "pennsylvania-drivers-manual/online-drivers-manual/pavement-markings"
    ),
    "penndot_pub111": (
        "https://www.pa.gov/content/dam/copapwp-pagov/en/penndot/documents/"
        "public/pubsforms/publications/pub%20111.pdf"
    ),
}
