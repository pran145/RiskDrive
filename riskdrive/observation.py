"""Fixed-size encoding of road rules and controller state for DQN."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from riskdrive.control import (
    AdjacentLaneRisk,
    LaneChangeDirection,
    LaneChangePhase,
    SafetyAction,
)
from riskdrive.hazards import HazardKind, HazardSnapshot
from riskdrive.road_rules import (
    BoundaryType,
    RoadBoundary,
    RoadZone,
    can_cross,
)

BOUNDARY_TYPES = tuple(BoundaryType)
ROAD_ZONES = tuple(RoadZone)
LANE_CHANGE_PHASES = tuple(LaneChangePhase)
SAFETY_ACTIONS = tuple(SafetyAction)
HAZARD_KINDS = tuple(HazardKind)
SIGNAL_STATES: tuple[LaneChangeDirection | None, ...] = (
    None,
    LaneChangeDirection.LEFT,
    LaneChangeDirection.RIGHT,
)


@dataclass(frozen=True)
class RoadObservation:
    """Inputs needed to describe road rules at one policy step."""

    x_m: float
    current_lane: int
    lane_count: int
    segment_end_m: float
    zone: RoadZone
    lane_control_open: bool
    tunnel_lane_change_allowed: bool
    left_boundary: RoadBoundary
    right_boundary: RoadBoundary
    left_risk: AdjacentLaneRisk | None
    right_risk: AdjacentLaneRisk | None
    signal_direction: LaneChangeDirection | None
    signal_distance_m: float
    required_signal_distance_m: float
    lane_change_phase: LaneChangePhase
    last_safety_action: SafetyAction
    hazard: HazardSnapshot | None = None


def _one_hot(value: object, choices: tuple[object, ...]) -> list[float]:
    return [float(value == choice) for choice in choices]


def _normalized_clearance(value: float, maximum: float) -> float:
    if not isfinite(value):
        return 1.0
    return float(np.clip(value / maximum, 0.0, 1.0))


def _risk_features(risk: AdjacentLaneRisk | None) -> list[float]:
    if risk is None:
        return [0.0, 0.0, 0.0, 0.0]
    return [
        _normalized_clearance(risk.ahead_gap_m, 100.0),
        _normalized_clearance(risk.behind_gap_m, 100.0),
        _normalized_clearance(risk.ahead_ttc_s, 10.0),
        _normalized_clearance(risk.behind_ttc_s, 10.0),
    ]


def _hazard_features(snapshot: HazardSnapshot | None) -> list[float]:
    if snapshot is None:
        return [
            0.0,
            *([0.0] * len(HAZARD_KINDS)),
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ]

    distances = list(snapshot.lane_distances_m[:3])
    blocked = list(snapshot.lane_blocked[:3])
    distances.extend([float("inf")] * (3 - len(distances)))
    blocked.extend([False] * (3 - len(blocked)))
    return [
        float(snapshot.detected),
        *_one_hot(snapshot.kind, HAZARD_KINDS),
        _normalized_clearance(snapshot.current_lane_distance_m, 250.0),
        _normalized_clearance(snapshot.current_lane_ttc_s, 10.0),
        *(_normalized_clearance(distance, 250.0) for distance in distances),
        *(float(value) for value in blocked),
        float(snapshot.all_lanes_blocked),
        float(snapshot.dynamic),
        float(snapshot.confidence),
        _normalized_clearance(snapshot.required_stopping_distance_m, 150.0),
        float(snapshot.braking_sufficient),
    ]


class RoadObservationEncoder:
    """Encode semantic road context as a normalized one-dimensional vector."""

    feature_names: tuple[str, ...] = (
        *(f"left_boundary_{marking.value}" for marking in BOUNDARY_TYPES),
        *(f"right_boundary_{marking.value}" for marking in BOUNDARY_TYPES),
        *(f"zone_{zone.value}" for zone in ROAD_ZONES),
        "distance_to_segment_end",
        "left_ahead_gap",
        "left_behind_gap",
        "left_ahead_ttc",
        "left_behind_ttc",
        "right_ahead_gap",
        "right_behind_gap",
        "right_ahead_ttc",
        "right_behind_ttc",
        "signal_none",
        "signal_left",
        "signal_right",
        "signal_progress",
        *(f"phase_{phase.value}" for phase in LANE_CHANGE_PHASES),
        *(f"safety_{action.value}" for action in SAFETY_ACTIONS),
        "lane_position",
        "lane_control_open",
        "tunnel_lane_change_allowed",
        "left_ordinary_crossing_allowed",
        "right_ordinary_crossing_allowed",
        "left_emergency_crossing_allowed",
        "right_emergency_crossing_allowed",
        "hazard_detected",
        *(f"hazard_kind_{kind.value}" for kind in HAZARD_KINDS),
        "hazard_current_lane_distance",
        "hazard_current_lane_ttc",
        "hazard_lane_0_distance",
        "hazard_lane_1_distance",
        "hazard_lane_2_distance",
        "hazard_lane_0_blocked",
        "hazard_lane_1_blocked",
        "hazard_lane_2_blocked",
        "hazard_all_lanes_blocked",
        "hazard_dynamic",
        "hazard_confidence",
        "hazard_required_stopping_distance",
        "hazard_braking_sufficient",
    )

    @property
    def size(self) -> int:
        return len(self.feature_names)

    def encode(self, observation: RoadObservation) -> np.ndarray:
        distance_to_end = max(observation.segment_end_m - observation.x_m, 0.0)
        signal_progress = (
            observation.signal_distance_m / observation.required_signal_distance_m
            if observation.required_signal_distance_m > 0.0
            else 0.0
        )
        lane_position = (
            2.0 * observation.current_lane / (observation.lane_count - 1) - 1.0
            if observation.lane_count > 1
            else 0.0
        )

        values = [
            *_one_hot(observation.left_boundary.marking, BOUNDARY_TYPES),
            *_one_hot(observation.right_boundary.marking, BOUNDARY_TYPES),
            *_one_hot(observation.zone, ROAD_ZONES),
            _normalized_clearance(distance_to_end, 150.0),
            *_risk_features(observation.left_risk),
            *_risk_features(observation.right_risk),
            *_one_hot(observation.signal_direction, SIGNAL_STATES),
            float(np.clip(signal_progress, 0.0, 1.0)),
            *_one_hot(observation.lane_change_phase, LANE_CHANGE_PHASES),
            *_one_hot(observation.last_safety_action, SAFETY_ACTIONS),
            float(np.clip(lane_position, -1.0, 1.0)),
            float(observation.lane_control_open),
            float(observation.tunnel_lane_change_allowed),
            float(can_cross(observation.left_boundary)),
            float(can_cross(observation.right_boundary)),
            float(can_cross(observation.left_boundary, emergency=True)),
            float(can_cross(observation.right_boundary, emergency=True)),
            *_hazard_features(observation.hazard),
        ]
        encoded = np.asarray(values, dtype=np.float32)
        if encoded.shape != (self.size,):
            raise RuntimeError(
                f"Road observation has shape {encoded.shape}; expected {(self.size,)}"
            )
        return encoded
