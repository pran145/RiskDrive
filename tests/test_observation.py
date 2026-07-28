from __future__ import annotations

from math import inf

import numpy as np

from riskdrive.control import (
    AdjacentLaneRisk,
    LaneChangeDirection,
    LaneChangePhase,
    SafetyAction,
)
from riskdrive.observation import RoadObservation, RoadObservationEncoder
from riskdrive.road_rules import BoundaryType, RoadBoundary, RoadZone


def test_road_observation_has_stable_named_shape_and_normalized_values() -> None:
    encoder = RoadObservationEncoder()
    observation = RoadObservation(
        x_m=100.0,
        current_lane=1,
        lane_count=3,
        segment_end_m=200.0,
        zone=RoadZone.NORMAL,
        lane_control_open=True,
        tunnel_lane_change_allowed=False,
        left_boundary=RoadBoundary(BoundaryType.BROKEN_WHITE),
        right_boundary=RoadBoundary(BoundaryType.SOLID_WHITE),
        left_risk=AdjacentLaneRisk(
            RoadBoundary(BoundaryType.BROKEN_WHITE),
            ahead_gap_m=50.0,
            behind_gap_m=inf,
            ahead_ttc_s=5.0,
            behind_ttc_s=inf,
        ),
        right_risk=None,
        signal_direction=LaneChangeDirection.LEFT,
        signal_distance_m=45.0,
        required_signal_distance_m=90.0,
        lane_change_phase=LaneChangePhase.SIGNALING,
        last_safety_action=SafetyAction.NONE,
    )

    encoded = encoder.encode(observation)
    values = dict(zip(encoder.feature_names, encoded, strict=True))

    assert encoded.shape == (encoder.size,)
    assert encoded.dtype == np.float32
    assert np.all(encoded >= -1.0)
    assert np.all(encoded <= 1.0)
    assert values["left_boundary_broken_white"] == 1.0
    assert values["right_boundary_solid_white"] == 1.0
    assert values["signal_left"] == 1.0
    assert values["signal_progress"] == 0.5
    assert values["lane_position"] == 0.0
    assert values["left_ordinary_crossing_allowed"] == 1.0
    assert values["right_ordinary_crossing_allowed"] == 0.0
    assert values["right_emergency_crossing_allowed"] == 1.0


def test_outer_road_edge_is_not_encoded_as_free_adjacent_space() -> None:
    encoder = RoadObservationEncoder()
    road_edge = RoadBoundary(BoundaryType.ROAD_EDGE, adjacent_drivable=False)
    observation = RoadObservation(
        x_m=0.0,
        current_lane=0,
        lane_count=3,
        segment_end_m=100.0,
        zone=RoadZone.NORMAL,
        lane_control_open=True,
        tunnel_lane_change_allowed=False,
        left_boundary=road_edge,
        right_boundary=RoadBoundary(BoundaryType.BROKEN_WHITE),
        left_risk=None,
        right_risk=None,
        signal_direction=None,
        signal_distance_m=0.0,
        required_signal_distance_m=0.0,
        lane_change_phase=LaneChangePhase.IDLE,
        last_safety_action=SafetyAction.NONE,
    )

    values = dict(
        zip(encoder.feature_names, encoder.encode(observation), strict=True)
    )
    assert values["left_boundary_road_edge"] == 1.0
    assert values["left_ahead_gap"] == 0.0
    assert values["left_emergency_crossing_allowed"] == 0.0
