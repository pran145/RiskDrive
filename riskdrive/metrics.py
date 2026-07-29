"""Safety and comfort telemetry independent of the learned reward."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import inf, isfinite
from typing import Any


@dataclass(frozen=True)
class DrivingState:
    x: float
    speed: float
    lane: int
    nearest_ahead_gap: float
    nearest_behind_gap: float
    time_to_collision: float
    near_collision: bool


@dataclass
class EpisodeMetrics:
    return_value: float = 0.0
    steps: int = 0
    speed_sum: float = 0.0
    lane_changes: int = 0
    unsafe_lane_changes: int = 0
    near_collisions: int = 0
    hard_brakes: int = 0
    minimum_following_gap_m: float = 100.0
    following_gap_violations: int = 0
    background_lane_changes: int = 0
    background_hard_brakes: int = 0
    shield_interventions: int = 0
    dangerous_supervisor_interventions: int = 0
    routine_supervisor_interventions: int = 0
    initial_background_vehicles_ahead: int = 0
    initial_background_vehicles_behind: int = 0
    initial_rear_catchup_vehicles: int = 0
    traffic_limited_steps: int = 0
    speed_opportunity_steps: int = 0
    speed_opportunity_met_steps: int = 0
    avoidable_slow_steps: int = 0
    collision: bool = False

    def to_dict(
        self,
        policy_frequency: float,
        *,
        horizon_completed: bool,
        minimum_success_speed_mps: float = 0.0,
        minimum_speed_opportunity_compliance: float = 0.90,
    ) -> dict[str, Any]:
        duration = self.steps / policy_frequency if policy_frequency else 0.0
        average_speed = self.speed_sum / max(self.steps, 1)
        traffic_limited_fraction = self.traffic_limited_steps / max(self.steps, 1)
        if self.speed_opportunity_steps:
            speed_opportunity_compliance = (
                self.speed_opportunity_met_steps / self.speed_opportunity_steps
            )
            speed_requirement_met = (
                minimum_success_speed_mps <= 0
                or speed_opportunity_compliance
                >= minimum_speed_opportunity_compliance
            )
        else:
            # Preserve sensible behavior for callers that construct metrics
            # without per-step traffic-opportunity telemetry.
            speed_opportunity_compliance = (
                1.0
                if minimum_success_speed_mps <= 0
                or (
                    self.steps > 0
                    and self.traffic_limited_steps == self.steps
                )
                else float(average_speed >= minimum_success_speed_mps)
            )
            speed_requirement_met = (
                minimum_success_speed_mps <= 0
                or self.traffic_limited_steps == self.steps
                or average_speed >= minimum_success_speed_mps
            )
        return {
            "return": self.return_value,
            "steps": self.steps,
            "duration_seconds": duration,
            "average_speed_mps": average_speed,
            "lane_changes": self.lane_changes,
            "unsafe_lane_changes": self.unsafe_lane_changes,
            "near_collisions": self.near_collisions,
            "hard_brakes": self.hard_brakes,
            "minimum_following_gap_m": self.minimum_following_gap_m,
            "following_gap_violations": self.following_gap_violations,
            "background_lane_changes": self.background_lane_changes,
            "background_hard_brakes": self.background_hard_brakes,
            "shield_interventions": self.shield_interventions,
            "dangerous_supervisor_interventions": (
                self.dangerous_supervisor_interventions
            ),
            "routine_supervisor_interventions": (
                self.routine_supervisor_interventions
            ),
            "initial_background_vehicles_ahead": (
                self.initial_background_vehicles_ahead
            ),
            "initial_background_vehicles_behind": (
                self.initial_background_vehicles_behind
            ),
            "initial_rear_catchup_vehicles": (
                self.initial_rear_catchup_vehicles
            ),
            "initial_ahead_traffic_present": (
                self.initial_background_vehicles_ahead > 0
            ),
            "initial_rear_traffic_present": (
                self.initial_background_vehicles_behind > 0
            ),
            "traffic_limited_steps": self.traffic_limited_steps,
            "traffic_limited_fraction": traffic_limited_fraction,
            "speed_opportunity_steps": self.speed_opportunity_steps,
            "speed_opportunity_met_steps": self.speed_opportunity_met_steps,
            "speed_opportunity_compliance": speed_opportunity_compliance,
            "minimum_speed_opportunity_compliance": (
                minimum_speed_opportunity_compliance
            ),
            "avoidable_slow_steps": self.avoidable_slow_steps,
            "collision": self.collision,
            "horizon_completed": horizon_completed,
            "speed_requirement_met": speed_requirement_met,
            "success": horizon_completed
            and not self.collision
            and speed_requirement_met,
            "flow_adjusted_success": horizon_completed
            and not self.collision
            and speed_requirement_met,
        }


def _lane_id(vehicle: Any) -> int:
    lane_index = getattr(vehicle, "lane_index", None)
    if lane_index is None:
        return -1
    return int(lane_index[2])


def observe_driving_state(
    ego: Any,
    vehicles: Iterable[Any],
    *,
    near_gap_m: float,
    near_ttc_s: float,
) -> DrivingState:
    """Calculate raw safety measurements from simulated vehicle positions."""

    ego_x = float(ego.position[0])
    ego_speed = float(ego.speed)
    ego_lane = _lane_id(ego)
    ahead_gap = inf
    behind_gap = inf
    ttc = inf

    for other in vehicles:
        if other is ego or _lane_id(other) != ego_lane:
            continue
        relative_x = float(other.position[0]) - ego_x
        if relative_x >= 0:
            ahead_gap = min(ahead_gap, relative_x)
            closing_speed = ego_speed - float(other.speed)
            if closing_speed > 0.01:
                ttc = min(ttc, relative_x / closing_speed)
        else:
            behind_gap = min(behind_gap, abs(relative_x))

    near_collision = ahead_gap < near_gap_m or ttc < near_ttc_s
    return DrivingState(
        x=ego_x,
        speed=ego_speed,
        lane=ego_lane,
        nearest_ahead_gap=ahead_gap,
        nearest_behind_gap=behind_gap,
        time_to_collision=ttc,
        near_collision=near_collision,
    )


def serializable_state(state: DrivingState) -> dict[str, Any]:
    """Convert infinite distance values to ``None`` for JSON and dashboards."""

    result = asdict(state)
    for key in ("nearest_ahead_gap", "nearest_behind_gap", "time_to_collision"):
        if not isfinite(result[key]):
            result[key] = None
    return result
