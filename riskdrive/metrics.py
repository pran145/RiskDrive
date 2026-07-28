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
    lane_change_requests: int = 0
    accepted_lane_change_requests: int = 0
    rejected_lane_change_requests: int = 0
    solid_line_requests: int = 0
    tunnel_lane_change_requests: int = 0
    safety_intervention_steps: int = 0
    shield_interventions: int = 0
    emergency_brake_steps: int = 0
    emergency_steers: int = 0
    hazard_exposure_steps: int = 0
    traffic_hazard_diversions: int = 0
    hazard_first_traffic_cue_distance_m: float | None = None
    hazard_first_detected_distance_m: float | None = None
    hazard_first_response_distance_m: float | None = None
    safe_hazard_stops: int = 0
    emergency_hazard_escapes: int = 0
    hazard_collision: bool = False
    hazard_objective_completed: bool = False
    rear_end_event_triggered: bool = False
    rear_end_npc_collision: bool = False
    rear_end_ego_involved: bool = False
    rear_end_first_response_distance_m: float | None = None
    near_collisions: int = 0
    hard_brakes: int = 0
    collision: bool = False

    def to_dict(
        self,
        policy_frequency: float,
        *,
        horizon_completed: bool,
        minimum_success_speed_mps: float = 0.0,
    ) -> dict[str, Any]:
        duration = self.steps / policy_frequency if policy_frequency else 0.0
        average_speed = self.speed_sum / max(self.steps, 1)
        speed_requirement_met = average_speed >= minimum_success_speed_mps
        hazard_success = (
            self.hazard_objective_completed and not self.hazard_collision
        )
        return {
            "return": self.return_value,
            "steps": self.steps,
            "duration_seconds": duration,
            "average_speed_mps": average_speed,
            "lane_changes": self.lane_changes,
            "unsafe_lane_changes": self.unsafe_lane_changes,
            "lane_change_requests": self.lane_change_requests,
            "accepted_lane_change_requests": self.accepted_lane_change_requests,
            "rejected_lane_change_requests": self.rejected_lane_change_requests,
            "solid_line_requests": self.solid_line_requests,
            "tunnel_lane_change_requests": self.tunnel_lane_change_requests,
            "safety_intervention_steps": self.safety_intervention_steps,
            "shield_interventions": self.shield_interventions,
            "emergency_brake_steps": self.emergency_brake_steps,
            "emergency_steers": self.emergency_steers,
            "hazard_exposure_steps": self.hazard_exposure_steps,
            "traffic_hazard_diversions": self.traffic_hazard_diversions,
            "hazard_first_traffic_cue_distance_m": (
                self.hazard_first_traffic_cue_distance_m
            ),
            "hazard_first_detected_distance_m": (
                self.hazard_first_detected_distance_m
            ),
            "hazard_first_response_distance_m": (
                self.hazard_first_response_distance_m
            ),
            "safe_hazard_stops": self.safe_hazard_stops,
            "emergency_hazard_escapes": self.emergency_hazard_escapes,
            "hazard_collision": self.hazard_collision,
            "hazard_objective_completed": self.hazard_objective_completed,
            "rear_end_event_triggered": self.rear_end_event_triggered,
            "rear_end_npc_collision": self.rear_end_npc_collision,
            "rear_end_ego_involved": self.rear_end_ego_involved,
            "rear_end_first_response_distance_m": (
                self.rear_end_first_response_distance_m
            ),
            "near_collisions": self.near_collisions,
            "hard_brakes": self.hard_brakes,
            "collision": self.collision,
            "horizon_completed": horizon_completed,
            "speed_requirement_met": speed_requirement_met,
            "success": horizon_completed
            and not self.collision
            and (speed_requirement_met or hazard_success),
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
