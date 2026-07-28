from __future__ import annotations

import numpy as np
import pytest
from highway_env.road.lane import LineType

from riskdrive.merge.geometry import (
    MergeRoadSpec,
    MergeZone,
    build_merge_road_network,
)


def test_merge_geometry_is_isolated_and_has_expected_lane_counts() -> None:
    network = build_merge_road_network()

    assert len(network.graph["main_start"]["shared_start"]) == 3
    assert len(network.graph["ramp_start"]["shared_start"]) == 1
    assert len(network.graph["shared_start"]["merge_start"]) == 4
    assert len(network.graph["merge_start"]["merge_end"]) == 4
    assert len(network.graph["merge_end"]["taper_end"]) == 4
    assert len(network.graph["taper_end"]["road_end"]) == 3


def test_ramp_connects_continuously_to_acceleration_lane() -> None:
    spec = MergeRoadSpec()
    network = build_merge_road_network(spec)
    ramp_approach = network.get_lane(("ramp_start", "shared_start", 0))
    acceleration_lane = network.get_lane(
        ("shared_start", "merge_start", spec.ramp_lane_id)
    )

    np.testing.assert_allclose(ramp_approach.end, acceleration_lane.start)
    assert ramp_approach.speed_limit == pytest.approx(
        spec.ramp_speed_limit_mps
    )
    assert acceleration_lane.speed_limit == pytest.approx(
        spec.ramp_speed_limit_mps
    )


def test_mainline_is_continuous_through_every_section() -> None:
    spec = MergeRoadSpec()
    network = build_merge_road_network(spec)
    edges = (
        ("main_start", "shared_start"),
        ("shared_start", "merge_start"),
        ("merge_start", "merge_end"),
        ("merge_end", "taper_end"),
        ("taper_end", "road_end"),
    )

    for lane_id in range(spec.highway_lanes):
        for current_edge, next_edge in zip(edges, edges[1:], strict=False):
            current = network.get_lane((*current_edge, lane_id))
            following = network.get_lane((*next_edge, lane_id))
            np.testing.assert_allclose(current.end, following.start)


def test_solid_boundary_precedes_dashed_merge_window() -> None:
    spec = MergeRoadSpec()
    network = build_merge_road_network(spec)
    highway_lane = spec.rightmost_highway_lane_id
    ramp_lane = spec.ramp_lane_id

    acceleration_highway = network.get_lane(
        ("shared_start", "merge_start", highway_lane)
    )
    acceleration_ramp = network.get_lane(
        ("shared_start", "merge_start", ramp_lane)
    )
    merge_highway = network.get_lane(
        ("merge_start", "merge_end", highway_lane)
    )
    merge_ramp = network.get_lane(("merge_start", "merge_end", ramp_lane))

    assert acceleration_highway.line_types[1] is LineType.CONTINUOUS_LINE
    assert acceleration_ramp.line_types[0] is LineType.CONTINUOUS_LINE
    assert merge_highway.line_types[1] is LineType.STRIPED
    assert merge_ramp.line_types[0] is LineType.STRIPED


def test_merge_rules_and_distance_to_deadline_are_explicit() -> None:
    spec = MergeRoadSpec()

    assert spec.zone_at(100.0, on_ramp=True) is MergeZone.RAMP_APPROACH
    assert spec.zone_at(300.0, on_ramp=True) is MergeZone.ACCELERATION
    assert spec.zone_at(500.0, on_ramp=True) is MergeZone.MERGE_WINDOW
    assert spec.zone_at(700.0, on_ramp=True) is MergeZone.TAPER_DEADLINE
    assert spec.zone_at(500.0, on_ramp=False) is MergeZone.MAINLINE

    assert spec.merge_allowed(spec.merge_window_start_m)
    assert spec.merge_allowed(spec.merge_window_end_m - 0.01)
    assert not spec.merge_allowed(spec.merge_window_start_m - 0.01)
    assert not spec.merge_allowed(spec.merge_window_end_m)
    assert spec.distance_to_taper_end(500.0) == pytest.approx(250.0)
    assert spec.distance_to_taper_end(800.0) == pytest.approx(0.0)


def test_invalid_merge_boundaries_are_rejected() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        MergeRoadSpec(merge_window_end_m=300.0)
