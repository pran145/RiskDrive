from __future__ import annotations

import pytest

from riskdrive.road_rules import (
    BoundaryType,
    CrossingPermission,
    RoadBoundary,
    RoadZone,
    can_cross,
    crossing_permission,
)


@pytest.mark.parametrize(
    "marking",
    [
        BoundaryType.NONE,
        BoundaryType.BROKEN_WHITE,
        BoundaryType.DOTTED_EXTENSION,
    ],
)
def test_permissive_same_direction_boundary_allows_ordinary_crossing(
    marking: BoundaryType,
) -> None:
    boundary = RoadBoundary(marking)
    assert crossing_permission(boundary) is CrossingPermission.ORDINARY
    assert can_cross(boundary)


@pytest.mark.parametrize(
    "marking",
    [BoundaryType.SOLID_WHITE, BoundaryType.DOUBLE_WHITE],
)
def test_white_restricted_marking_is_emergency_only(marking: BoundaryType) -> None:
    boundary = RoadBoundary(marking)
    assert crossing_permission(boundary) is CrossingPermission.EMERGENCY_ONLY
    assert not can_cross(boundary)
    assert can_cross(boundary, emergency=True)


@pytest.mark.parametrize(
    "boundary",
    [
        RoadBoundary(BoundaryType.DOUBLE_YELLOW),
        RoadBoundary(BoundaryType.ROAD_EDGE),
        RoadBoundary(BoundaryType.PHYSICAL_BARRIER),
        RoadBoundary(BoundaryType.BROKEN_WHITE, adjacent_same_direction=False),
        RoadBoundary(BoundaryType.BROKEN_WHITE, adjacent_drivable=False),
        RoadBoundary(BoundaryType.BROKEN_WHITE, lane_control_open=False),
        RoadBoundary(BoundaryType.BROKEN_WHITE, zone=RoadZone.WORK_ZONE),
        RoadBoundary(BoundaryType.TEMPORARY_SOLID),
    ],
)
def test_hard_boundary_is_never_crossable(boundary: RoadBoundary) -> None:
    assert crossing_permission(boundary) is CrossingPermission.PROHIBITED
    assert not can_cross(boundary)
    assert not can_cross(boundary, emergency=True)


def test_tunnel_default_is_emergency_only() -> None:
    boundary = RoadBoundary(BoundaryType.BROKEN_WHITE, zone=RoadZone.TUNNEL)
    assert crossing_permission(boundary) is CrossingPermission.EMERGENCY_ONLY


def test_explicit_tunnel_control_can_allow_ordinary_crossing() -> None:
    boundary = RoadBoundary(
        BoundaryType.BROKEN_WHITE,
        zone=RoadZone.TUNNEL,
        tunnel_lane_change_allowed=True,
    )
    assert crossing_permission(boundary) is CrossingPermission.ORDINARY
