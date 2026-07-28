"""Rule-compliant lane-change state and minimum-risk safety decisions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from math import inf

from riskdrive.road_rules import FEET_PER_METER, RoadBoundary, can_cross

MPS_TO_MPH = 2.236936292
LOW_SPEED_SIGNAL_DISTANCE_FT = 100.0
HIGH_SPEED_SIGNAL_DISTANCE_FT = 300.0
SIGNAL_SPEED_THRESHOLD_MPH = 35.0


def required_signal_distance_m(speed_mps: float) -> float:
    """Return Pennsylvania's minimum pre-maneuver signal distance in meters."""

    speed_mph = max(speed_mps, 0.0) * MPS_TO_MPH
    distance_ft = (
        HIGH_SPEED_SIGNAL_DISTANCE_FT
        if speed_mph > SIGNAL_SPEED_THRESHOLD_MPH
        else LOW_SPEED_SIGNAL_DISTANCE_FT
    )
    return distance_ft / FEET_PER_METER


class LaneChangeDirection(IntEnum):
    LEFT = -1
    RIGHT = 1


class LaneChangePhase(str, Enum):
    IDLE = "idle"
    SIGNALING = "signaling"
    EXECUTING = "executing"


class LaneChangeEvent(str, Enum):
    NONE = "none"
    REQUEST_ACCEPTED = "request_accepted"
    REQUEST_REJECTED = "request_rejected"
    READY = "ready"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class LaneChangeUpdate:
    event: LaneChangeEvent
    phase: LaneChangePhase
    signal_direction: LaneChangeDirection | None
    signal_distance_m: float
    required_distance_m: float
    target_lane: int | None
    execute_direction: LaneChangeDirection | None = None


class LaneChangeController:
    """Queue one adjacent-lane maneuver and enforce signaling plus centering."""

    def __init__(self) -> None:
        self.phase = LaneChangePhase.IDLE
        self.direction: LaneChangeDirection | None = None
        self.origin_lane: int | None = None
        self.target_lane: int | None = None
        self.signal_distance_m = 0.0
        self.required_distance_m = 0.0

    @property
    def active(self) -> bool:
        return self.phase is not LaneChangePhase.IDLE

    def _update(self, event: LaneChangeEvent, *, execute: bool = False) -> LaneChangeUpdate:
        return LaneChangeUpdate(
            event=event,
            phase=self.phase,
            signal_direction=self.direction,
            signal_distance_m=self.signal_distance_m,
            required_distance_m=self.required_distance_m,
            target_lane=self.target_lane,
            execute_direction=self.direction if execute else None,
        )

    def _clear(self) -> None:
        self.phase = LaneChangePhase.IDLE
        self.direction = None
        self.origin_lane = None
        self.target_lane = None
        self.signal_distance_m = 0.0
        self.required_distance_m = 0.0

    def request(
        self,
        direction: LaneChangeDirection,
        *,
        current_lane: int,
        lane_count: int,
        speed_mps: float,
        boundary: RoadBoundary,
    ) -> LaneChangeUpdate:
        """Start signaling for one adjacent lane, or reject the request."""

        target_lane = current_lane + int(direction)
        if (
            self.active
            or target_lane < 0
            or target_lane >= lane_count
            or not can_cross(boundary)
        ):
            return self._update(LaneChangeEvent.REQUEST_REJECTED)

        self.phase = LaneChangePhase.SIGNALING
        self.direction = direction
        self.origin_lane = current_lane
        self.target_lane = target_lane
        self.required_distance_m = required_signal_distance_m(speed_mps)
        return self._update(LaneChangeEvent.REQUEST_ACCEPTED)

    def advance(
        self,
        *,
        distance_m: float,
        speed_mps: float,
        current_lane: int,
        centered_in_lane: bool,
        boundary: RoadBoundary,
        adjacent_gap_safe: bool,
    ) -> LaneChangeUpdate:
        """Advance signaling or execution by one policy interval."""

        if not self.active:
            return self._update(LaneChangeEvent.NONE)

        if self.phase is LaneChangePhase.SIGNALING:
            if not can_cross(boundary):
                self._clear()
                return self._update(LaneChangeEvent.CANCELLED)

            self.signal_distance_m += max(distance_m, 0.0)
            # Accelerating above 35 mph before the maneuver raises the minimum
            # to 300 ft; decelerating does not erase the already required lead.
            self.required_distance_m = max(
                self.required_distance_m,
                required_signal_distance_m(speed_mps),
            )
            if (
                self.signal_distance_m >= self.required_distance_m
                and adjacent_gap_safe
            ):
                self.phase = LaneChangePhase.EXECUTING
                return self._update(LaneChangeEvent.READY, execute=True)
            return self._update(LaneChangeEvent.NONE)

        if current_lane == self.target_lane and centered_in_lane:
            self._clear()
            return self._update(LaneChangeEvent.COMPLETED)

        # HighwayEnv interprets a lane action relative to its current target
        # lane.  Reissuing it could therefore skip a second lane.  The command
        # is emitted once when entering EXECUTING, then the low-level steering
        # controller is allowed to settle in that fixed target lane.
        return self._update(LaneChangeEvent.NONE)

    def begin_emergency(
        self,
        direction: LaneChangeDirection,
        *,
        current_lane: int,
        lane_count: int,
    ) -> LaneChangeUpdate:
        """Begin one immediate adjacent-lane maneuver without signal waiting.

        Boundary and risk validation belong to :class:`SafetySupervisor`; this
        method only enforces the one-lane target and maneuver lock.
        """

        target_lane = current_lane + int(direction)
        if self.active or target_lane < 0 or target_lane >= lane_count:
            return self._update(LaneChangeEvent.REQUEST_REJECTED)
        self.phase = LaneChangePhase.EXECUTING
        self.direction = direction
        self.origin_lane = current_lane
        self.target_lane = target_lane
        return self._update(LaneChangeEvent.READY, execute=True)

    def cancel(self) -> LaneChangeUpdate:
        """Cancel signaling or execution and turn off the virtual indicator."""

        if not self.active:
            return self._update(LaneChangeEvent.NONE)
        self._clear()
        return self._update(LaneChangeEvent.CANCELLED)


class SafetyAction(str, Enum):
    NONE = "none"
    EMERGENCY_BRAKE = "emergency_brake"
    EMERGENCY_STEER_LEFT = "emergency_steer_left"
    EMERGENCY_STEER_RIGHT = "emergency_steer_right"


@dataclass(frozen=True)
class AdjacentLaneRisk:
    """Predicted clearance for one adjacent same-direction lane."""

    boundary: RoadBoundary
    ahead_gap_m: float = inf
    behind_gap_m: float = inf
    ahead_ttc_s: float = inf
    behind_ttc_s: float = inf


@dataclass(frozen=True)
class SafetyAssessment:
    """Inputs used by the minimum-risk safety supervisor."""

    lead_gap_m: float
    closing_speed_mps: float
    left: AdjacentLaneRisk | None = None
    right: AdjacentLaneRisk | None = None
    hazard_ahead: bool = False
    all_lanes_blocked: bool = False


@dataclass(frozen=True)
class SafetyDecision:
    action: SafetyAction
    reason: str
    braking_sufficient: bool
    required_stopping_distance_m: float


@dataclass(frozen=True)
class SafetyConfig:
    """Engineering thresholds; these values are not statutory limits."""

    intervention_ttc_s: float = 3.0
    emergency_deceleration_mps2: float = 8.0
    stopping_buffer_m: float = 2.0
    adjacent_min_gap_m: float = 10.0
    adjacent_min_ttc_s: float = 3.0
    full_blockage_brake_distance_m: float = 75.0


class SafetySupervisor:
    """Choose braking first, then a verified one-lane emergency escape."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()

    def adjacent_is_safe(self, risk: AdjacentLaneRisk | None) -> bool:
        """Return whether a predicted adjacent-lane envelope is acceptable."""

        if risk is None or not can_cross(risk.boundary, emergency=True):
            return False
        config = self.config
        return (
            risk.ahead_gap_m >= config.adjacent_min_gap_m
            and risk.behind_gap_m >= config.adjacent_min_gap_m
            and risk.ahead_ttc_s >= config.adjacent_min_ttc_s
            and risk.behind_ttc_s >= config.adjacent_min_ttc_s
        )

    @staticmethod
    def _clearance_score(risk: AdjacentLaneRisk) -> float:
        return min(
            risk.ahead_gap_m,
            risk.behind_gap_m,
            risk.ahead_ttc_s * 10.0,
            risk.behind_ttc_s * 10.0,
        )

    def decide(self, assessment: SafetyAssessment) -> SafetyDecision:
        """Return a deterministic intervention decision."""

        reason_prefix = "hazard_" if assessment.hazard_ahead else ""
        closing_speed = max(assessment.closing_speed_mps, 0.0)
        if closing_speed <= 0.0 or assessment.lead_gap_m == inf:
            return SafetyDecision(SafetyAction.NONE, "no_closing_hazard", True, 0.0)

        config = self.config
        stopping_distance = (
            closing_speed**2 / (2.0 * config.emergency_deceleration_mps2)
            + config.stopping_buffer_m
        )
        ttc = assessment.lead_gap_m / closing_speed
        if (
            assessment.hazard_ahead
            and assessment.all_lanes_blocked
            and assessment.lead_gap_m
            <= config.full_blockage_brake_distance_m
        ):
            return SafetyDecision(
                SafetyAction.EMERGENCY_BRAKE,
                "hazard_full_road_blockage_stop",
                assessment.lead_gap_m >= stopping_distance,
                stopping_distance,
            )
        if ttc > config.intervention_ttc_s:
            return SafetyDecision(
                SafetyAction.NONE,
                "hazard_outside_intervention_horizon",
                assessment.lead_gap_m >= stopping_distance,
                stopping_distance,
            )

        braking_sufficient = assessment.lead_gap_m >= stopping_distance
        if braking_sufficient:
            return SafetyDecision(
                SafetyAction.EMERGENCY_BRAKE,
                f"{reason_prefix}braking_can_avoid_collision",
                True,
                stopping_distance,
            )

        candidates: list[tuple[float, SafetyAction]] = []
        if not assessment.all_lanes_blocked and self.adjacent_is_safe(
            assessment.left
        ):
            assert assessment.left is not None
            candidates.append(
                (
                    self._clearance_score(assessment.left),
                    SafetyAction.EMERGENCY_STEER_LEFT,
                )
            )
        if not assessment.all_lanes_blocked and self.adjacent_is_safe(
            assessment.right
        ):
            assert assessment.right is not None
            candidates.append(
                (
                    self._clearance_score(assessment.right),
                    SafetyAction.EMERGENCY_STEER_RIGHT,
                )
            )
        if candidates:
            _score, action = max(candidates, key=lambda item: item[0])
            return SafetyDecision(
                action,
                f"{reason_prefix}braking_insufficient_adjacent_lane_safer",
                False,
                stopping_distance,
            )
        return SafetyDecision(
            SafetyAction.EMERGENCY_BRAKE,
            f"{reason_prefix}braking_insufficient_no_verified_escape",
            False,
            stopping_distance,
        )
