from __future__ import annotations

from math import inf

import pytest

from riskdrive.control import (
    AdjacentLaneRisk,
    LaneChangeController,
    LaneChangeDirection,
    LaneChangeEvent,
    LaneChangePhase,
    SafetyAction,
    SafetyAssessment,
    SafetySupervisor,
    required_signal_distance_m,
)
from riskdrive.road_rules import BoundaryType, RoadBoundary, RoadZone

BROKEN = RoadBoundary(BoundaryType.BROKEN_WHITE)


def test_signal_distance_changes_at_35_mph() -> None:
    assert required_signal_distance_m(15.0) == pytest.approx(100 / 3.280839895)
    assert required_signal_distance_m(16.0) == pytest.approx(300 / 3.280839895)


def test_lane_change_waits_for_signal_distance_and_safe_gap() -> None:
    controller = LaneChangeController()
    accepted = controller.request(
        LaneChangeDirection.LEFT,
        current_lane=1,
        lane_count=3,
        speed_mps=25.0,
        boundary=BROKEN,
    )
    assert accepted.event is LaneChangeEvent.REQUEST_ACCEPTED
    assert accepted.target_lane == 0

    waiting = controller.advance(
        distance_m=90.0,
        speed_mps=25.0,
        current_lane=1,
        centered_in_lane=True,
        boundary=BROKEN,
        adjacent_gap_safe=True,
    )
    assert waiting.phase is LaneChangePhase.SIGNALING
    assert waiting.execute_direction is None

    ready = controller.advance(
        distance_m=2.0,
        speed_mps=25.0,
        current_lane=1,
        centered_in_lane=True,
        boundary=BROKEN,
        adjacent_gap_safe=True,
    )
    assert ready.event is LaneChangeEvent.READY
    assert ready.execute_direction is LaneChangeDirection.LEFT


def test_active_maneuver_rejects_second_lane_change_until_centered() -> None:
    controller = LaneChangeController()
    controller.request(
        LaneChangeDirection.RIGHT,
        current_lane=0,
        lane_count=3,
        speed_mps=10.0,
        boundary=BROKEN,
    )
    rejected = controller.request(
        LaneChangeDirection.RIGHT,
        current_lane=0,
        lane_count=3,
        speed_mps=10.0,
        boundary=BROKEN,
    )
    assert rejected.event is LaneChangeEvent.REQUEST_REJECTED
    assert rejected.target_lane == 1

    controller.advance(
        distance_m=31.0,
        speed_mps=10.0,
        current_lane=0,
        centered_in_lane=True,
        boundary=BROKEN,
        adjacent_gap_safe=True,
    )
    settling = controller.advance(
        distance_m=1.0,
        speed_mps=10.0,
        current_lane=1,
        centered_in_lane=False,
        boundary=BROKEN,
        adjacent_gap_safe=True,
    )
    assert settling.phase is LaneChangePhase.EXECUTING
    assert settling.execute_direction is None

    completed = controller.advance(
        distance_m=1.0,
        speed_mps=10.0,
        current_lane=1,
        centered_in_lane=True,
        boundary=BROKEN,
        adjacent_gap_safe=True,
    )
    assert completed.event is LaneChangeEvent.COMPLETED
    assert completed.phase is LaneChangePhase.IDLE


def test_emergency_lane_change_also_emits_exactly_one_lateral_command() -> None:
    controller = LaneChangeController()
    started = controller.begin_emergency(
        LaneChangeDirection.LEFT,
        current_lane=2,
        lane_count=3,
    )
    assert started.target_lane == 1
    assert started.execute_direction is LaneChangeDirection.LEFT

    settling = controller.advance(
        distance_m=1.0,
        speed_mps=25.0,
        current_lane=2,
        centered_in_lane=False,
        boundary=BROKEN,
        adjacent_gap_safe=True,
    )
    assert settling.phase is LaneChangePhase.EXECUTING
    assert settling.target_lane == 1
    assert settling.execute_direction is None

    rejected = controller.begin_emergency(
        LaneChangeDirection.LEFT,
        current_lane=1,
        lane_count=3,
    )
    assert rejected.event is LaneChangeEvent.REQUEST_REJECTED
    assert rejected.target_lane == 1


def test_solid_line_and_tunnel_reject_ordinary_request() -> None:
    for boundary in (
        RoadBoundary(BoundaryType.SOLID_WHITE),
        RoadBoundary(BoundaryType.BROKEN_WHITE, zone=RoadZone.TUNNEL),
    ):
        controller = LaneChangeController()
        result = controller.request(
            LaneChangeDirection.LEFT,
            current_lane=1,
            lane_count=3,
            speed_mps=25.0,
            boundary=boundary,
        )
        assert result.event is LaneChangeEvent.REQUEST_REJECTED


def test_rule_change_during_signaling_cancels_request() -> None:
    controller = LaneChangeController()
    controller.request(
        LaneChangeDirection.LEFT,
        current_lane=1,
        lane_count=3,
        speed_mps=25.0,
        boundary=BROKEN,
    )
    cancelled = controller.advance(
        distance_m=10.0,
        speed_mps=25.0,
        current_lane=1,
        centered_in_lane=True,
        boundary=RoadBoundary(BoundaryType.SOLID_WHITE),
        adjacent_gap_safe=True,
    )
    assert cancelled.event is LaneChangeEvent.CANCELLED
    assert cancelled.signal_direction is None


def safe_lane(
    marking: BoundaryType = BoundaryType.BROKEN_WHITE,
    *,
    zone: RoadZone = RoadZone.NORMAL,
) -> AdjacentLaneRisk:
    return AdjacentLaneRisk(
        RoadBoundary(marking, zone=zone),
        ahead_gap_m=40.0,
        behind_gap_m=40.0,
        ahead_ttc_s=5.0,
        behind_ttc_s=5.0,
    )


def test_safety_supervisor_brakes_when_braking_is_sufficient() -> None:
    decision = SafetySupervisor().decide(
        SafetyAssessment(
            lead_gap_m=20.0,
            closing_speed_mps=10.0,
            left=safe_lane(),
        )
    )
    assert decision.action is SafetyAction.EMERGENCY_BRAKE
    assert decision.braking_sufficient


def test_safety_supervisor_can_cross_same_direction_solid_in_emergency() -> None:
    decision = SafetySupervisor().decide(
        SafetyAssessment(
            lead_gap_m=5.0,
            closing_speed_mps=15.0,
            left=safe_lane(BoundaryType.SOLID_WHITE),
        )
    )
    assert decision.action is SafetyAction.EMERGENCY_STEER_LEFT
    assert not decision.braking_sufficient


@pytest.mark.parametrize(
    "risk",
    [
        safe_lane(BoundaryType.DOUBLE_YELLOW),
        safe_lane(BoundaryType.PHYSICAL_BARRIER),
        safe_lane(BoundaryType.BROKEN_WHITE, zone=RoadZone.WORK_ZONE),
        AdjacentLaneRisk(
            RoadBoundary(BoundaryType.BROKEN_WHITE),
            ahead_gap_m=inf,
            behind_gap_m=5.0,
            ahead_ttc_s=inf,
            behind_ttc_s=1.0,
        ),
    ],
)
def test_safety_supervisor_never_steers_into_prohibited_or_unsafe_space(
    risk: AdjacentLaneRisk,
) -> None:
    decision = SafetySupervisor().decide(
        SafetyAssessment(
            lead_gap_m=5.0,
            closing_speed_mps=15.0,
            left=risk,
        )
    )
    assert decision.action is SafetyAction.EMERGENCY_BRAKE


def test_safety_supervisor_picks_safer_of_two_legal_lanes() -> None:
    left = safe_lane()
    right = AdjacentLaneRisk(
        BROKEN,
        ahead_gap_m=60.0,
        behind_gap_m=60.0,
        ahead_ttc_s=8.0,
        behind_ttc_s=8.0,
    )
    decision = SafetySupervisor().decide(
        SafetyAssessment(
            lead_gap_m=5.0,
            closing_speed_mps=15.0,
            left=left,
            right=right,
        )
    )
    assert decision.action is SafetyAction.EMERGENCY_STEER_RIGHT
