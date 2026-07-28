"""Environment factory and custom RiskDrive reward wrapper."""

from __future__ import annotations

import os
from math import inf, isfinite
from typing import Any

import gymnasium as gym
import numpy as np

from riskdrive.config import (
    LANE_SAFETY_OBSERVATION_SIZE,
    OBSERVATION_MODES,
    REWARD_PROFILES,
    TRAFFIC_SCENARIOS,
    RewardWeights,
    TrafficScenario,
    highway_config,
)
from riskdrive.control import (
    AdjacentLaneRisk,
    LaneChangeController,
    LaneChangeDirection,
    LaneChangeEvent,
    LaneChangePhase,
    LaneChangeUpdate,
    SafetyAction,
    SafetyAssessment,
    SafetyConfig,
    SafetyDecision,
    SafetySupervisor,
)
from riskdrive.hazards import HazardSnapshot
from riskdrive.metrics import (
    DrivingState,
    EpisodeMetrics,
    observe_driving_state,
    serializable_state,
)
from riskdrive.observation import RoadObservation, RoadObservationEncoder
from riskdrive.road_environment import RiskDriveHighwayEnv
from riskdrive.road_rules import BoundaryType, RoadBoundary, RoadZone


class _RoadsideCameraAnchor:
    """Minimal viewer target used to keep the camera fixed to the road."""

    def __init__(self, position: np.ndarray) -> None:
        self.position = position


class RiskDriveWrapper(gym.Wrapper):
    """Replace the built-in reward and attach interpretable safety telemetry."""

    def __init__(
        self,
        env: gym.Env,
        *,
        reward_weights: RewardWeights,
        target_speed_mps: float,
        traffic_speed_range_mps: tuple[float, float] | None = None,
        render_camera: str = "ego",
        near_gap_m: float = 8.0,
        near_ttc_s: float = 2.0,
        hard_brake_mps2: float = -4.0,
        safety_config: SafetyConfig | None = None,
        road_observation: bool = True,
        passing_gap_m: float = 45.0,
        minimum_success_speed_ratio: float = 0.0,
        safety_shield: bool = False,
        shield_gap_m: float = 12.0,
        shield_ttc_s: float = 2.5,
        necessary_lane_changes_only: bool = False,
        lane_change_need_gap_m: float = 55.0,
        lane_change_need_ttc_s: float = 10.0,
        lane_change_front_clearance_m: float = 25.0,
        lane_change_rear_clearance_m: float = 18.0,
        lane_change_target_ttc_s: float = 4.0,
        lane_change_advantage_m: float = 5.0,
        lane_change_cooldown_steps: int = 12,
    ) -> None:
        super().__init__(env)
        self.reward_weights = reward_weights
        self.target_speed_mps = target_speed_mps
        self.traffic_speed_range_mps = traffic_speed_range_mps
        if render_camera not in {"ego", "roadside"}:
            raise ValueError("render_camera must be 'ego' or 'roadside'")
        self.render_camera = render_camera
        self.near_gap_m = near_gap_m
        self.near_ttc_s = near_ttc_s
        self.hard_brake_mps2 = hard_brake_mps2
        self.passing_gap_m = passing_gap_m
        self.minimum_success_speed_mps = (
            minimum_success_speed_ratio * target_speed_mps
        )
        self.safety_shield = safety_shield
        self.shield_gap_m = shield_gap_m
        self.shield_ttc_s = shield_ttc_s
        self.necessary_lane_changes_only = necessary_lane_changes_only
        self.lane_change_need_gap_m = lane_change_need_gap_m
        self.lane_change_need_ttc_s = lane_change_need_ttc_s
        self.lane_change_front_clearance_m = lane_change_front_clearance_m
        self.lane_change_rear_clearance_m = lane_change_rear_clearance_m
        self.lane_change_target_ttc_s = lane_change_target_ttc_s
        self.lane_change_advantage_m = lane_change_advantage_m
        self.lane_change_cooldown_steps = lane_change_cooldown_steps
        self._lane_change_cooldown_remaining = 0
        self._lane_change_return_lane: int | None = None
        self.episode_metrics = EpisodeMetrics()
        self._previous_state: DrivingState | None = None
        self._previous_near_collision = False
        self.lane_change = LaneChangeController()
        self.safety = SafetySupervisor(safety_config)
        self._last_control_x = 0.0
        self._last_safety_action = SafetyAction.NONE
        self._hazard_stop_recorded = False
        self._hazard_brake_latched = False
        self._hazard_diversion_vehicle_ids: set[int] = set()
        self._roadside_origin_x: float | None = None
        self._roadside_center_y: float | None = None
        self._roadside_anchor: _RoadsideCameraAnchor | None = None
        self.road_observation = road_observation
        self.road_encoder = RoadObservationEncoder()
        self._base_observation_shape = tuple(self.env.observation_space.shape)
        if self.road_observation:
            base_size = int(np.prod(self._base_observation_shape))
            self.observation_space = gym.spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(base_size + self.road_encoder.size,),
                dtype=np.float32,
            )

    @property
    def highway(self) -> Any:
        return self.env.unwrapped

    @property
    def policy_frequency(self) -> float:
        return float(self.highway.config.get("policy_frequency", 1.0))

    def _state(self) -> DrivingState:
        return observe_driving_state(
            self.highway.vehicle,
            self._road_entities(),
            near_gap_m=self.near_gap_m,
            near_ttc_s=self.near_ttc_s,
        )

    def _road_entities(self) -> tuple[Any, ...]:
        return tuple(self.highway.road.vehicles) + tuple(
            self.highway.road.objects
        )

    def _hazard_snapshot(
        self,
        state: DrivingState | None = None,
    ) -> HazardSnapshot:
        state = state or self._state()
        return self.highway.hazard_field.snapshot(
            x_m=state.x,
            speed_mps=state.speed,
            current_lane=state.lane,
            lane_count=int(self.highway.config["lanes_count"]),
            emergency_deceleration_mps2=(
                self.safety.config.emergency_deceleration_mps2
            ),
            stopping_buffer_m=self.safety.config.stopping_buffer_m,
            sensor_range_m=self.highway.config.get("hazard_sensor_range_m"),
        )

    def _initialize_same_direction_traffic(self) -> None:
        """Align and pace background vehicles for a one-way flow scenario."""

        configured_range = self.highway.config.get(
            "traffic_speed_range_mps",
            self.traffic_speed_range_mps,
        )
        if configured_range is None:
            return
        minimum_speed, maximum_speed = configured_range
        for vehicle in self._road_entities():
            if vehicle is self.highway.vehicle:
                continue
            if hasattr(vehicle, "riskdrive_rear_end_actor"):
                continue
            lane = self.highway.road.network.get_lane(vehicle.lane_index)
            longitudinal, _lateral = lane.local_coordinates(vehicle.position)
            vehicle.heading = lane.heading_at(longitudinal)
            speed = float(
                self.highway.np_random.uniform(minimum_speed, maximum_speed)
            )
            vehicle.speed = speed
            if hasattr(vehicle, "target_speed"):
                vehicle.target_speed = speed

    @staticmethod
    def _lane_id(vehicle: Any) -> int:
        return int(vehicle.lane_index[2])

    def _action_indexes(self) -> dict[str, int]:
        mapping = getattr(self.highway.action_type, "actions_indexes", None)
        if mapping is None:
            mapping = {
                "LANE_LEFT": 0,
                "IDLE": 1,
                "LANE_RIGHT": 2,
                "FASTER": 3,
                "SLOWER": 4,
            }
        return {str(name): int(index) for name, index in mapping.items()}

    def _lane_safety(self, lane: int) -> tuple[float, float, float, float]:
        """Return front/rear gaps and TTC values for one lane."""

        ego = self.highway.vehicle
        ahead_gap = behind_gap = ahead_ttc = behind_ttc = inf
        for vehicle in self.highway.road.vehicles:
            if vehicle is ego or self._lane_id(vehicle) != lane:
                continue
            gap = float(vehicle.position[0] - ego.position[0])
            if gap >= 0:
                ahead_gap = min(ahead_gap, gap)
                closing_speed = float(ego.speed - vehicle.speed)
                if closing_speed > 0.01:
                    ahead_ttc = min(ahead_ttc, gap / closing_speed)
            else:
                absolute_gap = abs(gap)
                behind_gap = min(behind_gap, absolute_gap)
                closing_speed = float(vehicle.speed - ego.speed)
                if closing_speed > 0.01:
                    behind_ttc = min(behind_ttc, absolute_gap / closing_speed)
        return ahead_gap, behind_gap, ahead_ttc, behind_ttc

    def _lane_change_target(
        self,
        action: int,
        actions: dict[str, int],
        lane: int,
    ) -> int | None:
        if action == actions["LANE_LEFT"]:
            return lane - 1
        if action == actions["LANE_RIGHT"]:
            return lane + 1
        return None

    def _disciplined_lane_change_guard(
        self,
        action: int,
        actions: dict[str, int],
    ) -> tuple[int, str | None]:
        """Limit ordinary requests to one necessary pass and one safe return."""

        lane = self._lane_id(self.highway.vehicle)
        lane_count = int(self.highway.config["lanes_count"])
        target_lane = self._lane_change_target(action, actions, lane)
        if target_lane is None:
            return action, None
        if not 0 <= target_lane < lane_count:
            return actions["IDLE"], "road_edge"
        if self._lane_change_cooldown_remaining > 0:
            return actions["IDLE"], "lane_change_cooldown"

        ahead, behind, front_ttc, rear_ttc = self._lane_safety(target_lane)
        target_is_safe = (
            ahead >= self.lane_change_front_clearance_m
            and behind >= self.lane_change_rear_clearance_m
            and front_ttc >= self.lane_change_target_ttc_s
            and rear_ttc >= self.lane_change_target_ttc_s
        )

        if self._lane_change_return_lane is not None:
            hazard = self._hazard_snapshot()
            return_lane_blocked = (
                hazard.detected
                and self._lane_change_return_lane < len(hazard.lane_blocked)
                and hazard.lane_blocked[self._lane_change_return_lane]
                and isfinite(
                    hazard.lane_distances_m[self._lane_change_return_lane]
                )
            )
            if hazard.detected and return_lane_blocked:
                return actions["IDLE"], "hazard_return_lane_blocked"
            if lane == self._lane_change_return_lane:
                # The mandatory signal-distance controller may still be holding
                # the first request. Let it arbitrate the opposite request and
                # avoid reporting a second v2-guard intervention.
                self._lane_change_return_lane = None
                self._lane_change_cooldown_remaining = (
                    self.lane_change_cooldown_steps
                )
                return action, None
            if target_lane != self._lane_change_return_lane:
                return actions["IDLE"], "overtake_return_pending"
            if not target_is_safe:
                return actions["IDLE"], "return_lane_not_clear"
            self._lane_change_return_lane = None
            self._lane_change_cooldown_remaining = self.lane_change_cooldown_steps
            return action, None

        current_ahead, _behind, current_ttc, _rear_ttc = self._lane_safety(lane)
        hazard = self._hazard_snapshot()
        hazard_blocks_current_lane = (
            hazard.detected
            and isfinite(hazard.current_lane_distance_m)
            and not hazard.all_lanes_blocked
        )
        if hazard_blocks_current_lane:
            current_ahead = min(
                current_ahead,
                hazard.current_lane_distance_m,
            )
            current_ttc = min(current_ttc, hazard.current_lane_ttc_s)
        lane_is_blocked = (
            hazard_blocks_current_lane
            or current_ahead <= self.lane_change_need_gap_m
            and (
                current_ttc <= self.lane_change_need_ttc_s
                or current_ahead <= self.near_gap_m * 1.5
            )
        )
        if not lane_is_blocked:
            return actions["IDLE"], "lane_change_not_necessary"
        if not target_is_safe:
            return actions["SLOWER"], "lane_change_target_unsafe"
        if (
            not hazard_blocks_current_lane
            and ahead < current_ahead + self.lane_change_advantage_m
        ):
            return actions["SLOWER"], "lane_change_no_clear_advantage"

        self._lane_change_return_lane = lane
        self._lane_change_cooldown_remaining = self.lane_change_cooldown_steps
        return action, None

    def _apply_optional_guards(self, action: int) -> tuple[int, str | None]:
        """Apply v2 policy guards before the mandatory road-rule controller."""

        actions = self._action_indexes()
        lane = self._lane_id(self.highway.vehicle)
        target_lane = self._lane_change_target(action, actions, lane)
        if self.necessary_lane_changes_only and target_lane is not None:
            return self._disciplined_lane_change_guard(action, actions)
        if not self.safety_shield:
            return action, None

        current = self._state()
        if current.time_to_collision < self.shield_ttc_s:
            return actions["SLOWER"], "emergency_brake"
        if target_lane is None:
            return action, None
        lane_count = int(self.highway.config["lanes_count"])
        if not 0 <= target_lane < lane_count:
            return actions["IDLE"], "road_edge"
        ahead, behind, front_ttc, rear_ttc = self._lane_safety(target_lane)
        if (
            ahead < self.shield_gap_m
            or behind < self.shield_gap_m
            or front_ttc < self.shield_ttc_s
            or rear_ttc < self.shield_ttc_s
        ):
            return actions["IDLE"], "unsafe_lane_change"
        return action, None

    def _direction_for_action(self, action: int) -> LaneChangeDirection | None:
        indexes = self._action_indexes()
        if action == indexes["LANE_LEFT"]:
            return LaneChangeDirection.LEFT
        if action == indexes["LANE_RIGHT"]:
            return LaneChangeDirection.RIGHT
        return None

    def _boundary(self, direction: LaneChangeDirection) -> RoadBoundary:
        ego = self.highway.vehicle
        return self.highway.boundary_at(
            float(ego.position[0]),
            self._lane_id(ego),
            int(direction),
        )

    def _centered_in_lane(self) -> bool:
        ego = self.highway.vehicle
        lane = self.highway.road.network.get_lane(ego.lane_index)
        _longitudinal, lateral = lane.local_coordinates(ego.position)
        return abs(float(lateral)) <= 0.30

    def _adjacent_risk(
        self,
        direction: LaneChangeDirection,
    ) -> AdjacentLaneRisk | None:
        ego = self.highway.vehicle
        target_lane = self._lane_id(ego) + int(direction)
        lane_count = int(self.highway.config["lanes_count"])
        if target_lane < 0 or target_lane >= lane_count:
            return None

        ego_x = float(ego.position[0])
        ego_speed = float(ego.speed)
        ahead_gap = behind_gap = ahead_ttc = behind_ttc = inf
        for other in self._road_entities():
            if other is ego or self._lane_id(other) != target_lane:
                continue
            relative_x = float(other.position[0]) - ego_x
            if relative_x >= 0:
                ahead_gap = min(ahead_gap, relative_x)
                closing_speed = ego_speed - float(other.speed)
                if closing_speed > 0.01:
                    ahead_ttc = min(ahead_ttc, relative_x / closing_speed)
            else:
                gap = abs(relative_x)
                behind_gap = min(behind_gap, gap)
                closing_speed = float(other.speed) - ego_speed
                if closing_speed > 0.01:
                    behind_ttc = min(behind_ttc, gap / closing_speed)

        return AdjacentLaneRisk(
            boundary=self._boundary(direction),
            ahead_gap_m=ahead_gap,
            behind_gap_m=behind_gap,
            ahead_ttc_s=ahead_ttc,
            behind_ttc_s=behind_ttc,
        )

    def _safety_assessment(self, state: DrivingState) -> SafetyAssessment:
        hazard = self._hazard_snapshot(state)
        closing_speed = 0.0
        if isfinite(state.nearest_ahead_gap) and isfinite(state.time_to_collision):
            closing_speed = state.nearest_ahead_gap / max(
                state.time_to_collision,
                0.01,
            )
        return SafetyAssessment(
            lead_gap_m=state.nearest_ahead_gap,
            closing_speed_mps=closing_speed,
            left=self._adjacent_risk(LaneChangeDirection.LEFT),
            right=self._adjacent_risk(LaneChangeDirection.RIGHT),
            hazard_ahead=isfinite(hazard.current_lane_distance_m),
            all_lanes_blocked=hazard.all_lanes_blocked,
        )

    def _augment_observation(self, observation: np.ndarray) -> np.ndarray:
        if not self.road_observation:
            return observation

        state = self._state()
        context = self.highway.road_context(state.x)
        left_boundary = self._boundary(LaneChangeDirection.LEFT)
        right_boundary = self._boundary(LaneChangeDirection.RIGHT)
        road_features = self.road_encoder.encode(
            RoadObservation(
                x_m=state.x,
                current_lane=state.lane,
                lane_count=int(self.highway.config["lanes_count"]),
                segment_end_m=float(context["segment_end_m"]),
                zone=RoadZone(str(context["zone"])),
                lane_control_open=bool(context["lane_control_open"]),
                tunnel_lane_change_allowed=bool(
                    context["tunnel_lane_change_allowed"]
                ),
                left_boundary=left_boundary,
                right_boundary=right_boundary,
                left_risk=self._adjacent_risk(LaneChangeDirection.LEFT),
                right_risk=self._adjacent_risk(LaneChangeDirection.RIGHT),
                signal_direction=self.lane_change.direction,
                signal_distance_m=self.lane_change.signal_distance_m,
                required_signal_distance_m=self.lane_change.required_distance_m,
                lane_change_phase=self.lane_change.phase,
                last_safety_action=self._last_safety_action,
                hazard=self._hazard_snapshot(state),
            )
        )
        return np.concatenate(
            (
                np.asarray(observation, dtype=np.float32).reshape(-1),
                road_features,
            )
        ).astype(np.float32, copy=False)

    def _advance_lane_change(
        self,
        state: DrivingState,
    ) -> LaneChangeUpdate | None:
        if not self.lane_change.active or self.lane_change.direction is None:
            return None
        boundary = self._boundary(self.lane_change.direction)
        risk = self._adjacent_risk(self.lane_change.direction)
        adjacent_safe = self.safety.adjacent_is_safe(risk)
        return self.lane_change.advance(
            distance_m=max(state.x - self._last_control_x, 0.0),
            speed_mps=state.speed,
            current_lane=state.lane,
            centered_in_lane=self._centered_in_lane(),
            boundary=boundary,
            adjacent_gap_safe=adjacent_safe,
        )

    @staticmethod
    def _safety_dict(decision: SafetyDecision) -> dict[str, Any]:
        return {
            "action": decision.action.value,
            "reason": decision.reason,
            "braking_sufficient": decision.braking_sufficient,
            "required_stopping_distance_m": decision.required_stopping_distance_m,
        }

    def _process_action(self, requested_action: int) -> tuple[int, dict[str, Any]]:
        """Apply road rules and the safety shield to one five-action request."""

        indexes = self._action_indexes()
        state = self._state()
        hazard = self._hazard_snapshot(state)
        ego_target_lane = int(self.highway.vehicle.target_lane_index[2])
        if (
            hazard.detected
            and ego_target_lane != state.lane
            and hazard.lane_blocked[ego_target_lane]
            and not hazard.lane_blocked[state.lane]
        ):
            self.highway.vehicle.target_lane_index = (
                self.highway.vehicle.lane_index
            )
            if self.lane_change.active:
                self.lane_change.cancel()
            self._lane_change_return_lane = None
        requested_direction = self._direction_for_action(requested_action)
        requested_boundary = (
            self._boundary(requested_direction)
            if requested_direction is not None
            else None
        )
        request_accepted = False
        request_rejected = False
        existing_update = self._advance_lane_change(state)
        hazard_blocks_current_lane = (
            hazard.detected and isfinite(hazard.current_lane_distance_m)
        )
        if not hazard_blocks_current_lane:
            self._hazard_brake_latched = False
        safety_decision = self.safety.decide(self._safety_assessment(state))
        if (
            safety_decision.action is SafetyAction.EMERGENCY_BRAKE
            and hazard_blocks_current_lane
        ):
            self._hazard_brake_latched = True
        elif (
            safety_decision.action is SafetyAction.NONE
            and self._hazard_brake_latched
            and not self.lane_change.active
        ):
            safety_decision = SafetyDecision(
                SafetyAction.EMERGENCY_BRAKE,
                "hazard_brake_hold",
                hazard.braking_sufficient,
                hazard.required_stopping_distance_m,
            )
        processed_action = requested_action
        lane_event = (
            existing_update.event
            if existing_update is not None
            else LaneChangeEvent.NONE
        )

        if safety_decision.action is not SafetyAction.NONE:
            request_rejected = requested_direction is not None
            # If safety intervenes at the exact step a queued ordinary maneuver
            # becomes ready, discard that unsent target before selecting the
            # minimum-risk action.
            if (
                existing_update is not None
                and existing_update.event is LaneChangeEvent.READY
            ):
                cancelled = self.lane_change.cancel()
                lane_event = cancelled.event
            self.highway.apply_emergency_deceleration(
                self.safety.config.emergency_deceleration_mps2
            )
            processed_action = indexes["IDLE"]
            emergency_direction = {
                SafetyAction.EMERGENCY_STEER_LEFT: LaneChangeDirection.LEFT,
                SafetyAction.EMERGENCY_STEER_RIGHT: LaneChangeDirection.RIGHT,
            }.get(safety_decision.action)
            if emergency_direction is not None:
                if self.lane_change.phase is LaneChangePhase.SIGNALING:
                    self.lane_change.cancel()
                if not self.lane_change.active:
                    update = self.lane_change.begin_emergency(
                        emergency_direction,
                        current_lane=state.lane,
                        lane_count=int(self.highway.config["lanes_count"]),
                    )
                    lane_event = update.event
                    if update.execute_direction is not None:
                        action_name = (
                            "LANE_LEFT"
                            if update.execute_direction is LaneChangeDirection.LEFT
                            else "LANE_RIGHT"
                        )
                        processed_action = indexes[action_name]
        elif existing_update is not None and existing_update.execute_direction is not None:
            request_rejected = requested_direction is not None
            action_name = (
                "LANE_LEFT"
                if existing_update.execute_direction is LaneChangeDirection.LEFT
                else "LANE_RIGHT"
            )
            processed_action = indexes[action_name]
        elif self.lane_change.active:
            # Longitudinal commands remain available while signaling.  Further
            # lateral commands are ignored until the current maneuver settles.
            if self._direction_for_action(requested_action) is not None:
                processed_action = indexes["IDLE"]
                lane_event = LaneChangeEvent.REQUEST_REJECTED
                request_rejected = True
        else:
            if requested_direction is not None:
                update = self.lane_change.request(
                    requested_direction,
                    current_lane=state.lane,
                    lane_count=int(self.highway.config["lanes_count"]),
                    speed_mps=state.speed,
                    boundary=requested_boundary,
                )
                lane_event = update.event
                request_accepted = (
                    update.event is LaneChangeEvent.REQUEST_ACCEPTED
                )
                request_rejected = (
                    update.event is LaneChangeEvent.REQUEST_REJECTED
                )
                processed_action = indexes["IDLE"]

        self._last_control_x = state.x
        self._last_safety_action = safety_decision.action
        control_info = {
            "requested_action": requested_action,
            "processed_action": processed_action,
            "lane_change_event": lane_event.value,
            "lane_change_phase": self.lane_change.phase.value,
            "signal_direction": (
                int(self.lane_change.direction)
                if self.lane_change.direction is not None
                else None
            ),
            "signal_distance_m": self.lane_change.signal_distance_m,
            "required_signal_distance_m": self.lane_change.required_distance_m,
            "target_lane": self.lane_change.target_lane,
            "lane_change_requested": requested_direction is not None,
            "lane_change_request_accepted": request_accepted,
            "lane_change_request_rejected": request_rejected,
            "requested_boundary": (
                {
                    "marking": requested_boundary.marking.value,
                    "zone": requested_boundary.zone.value,
                }
                if requested_boundary is not None
                else None
            ),
            "safety": self._safety_dict(safety_decision),
        }
        return processed_action, control_info

    def _road_center_y(self) -> float:
        ego = self.highway.vehicle
        lane_index = ego.lane_index
        lane_count = int(self.highway.config["lanes_count"])
        center_index = (lane_index[0], lane_index[1], lane_count // 2)
        center_lane = self.highway.road.network.get_lane(center_index)
        longitudinal, _lateral = center_lane.local_coordinates(ego.position)
        return float(center_lane.position(longitudinal, 0)[1])

    def _update_roadside_camera(self) -> None:
        viewer = self.highway.viewer
        if viewer is None:
            return
        surface = viewer.sim_surface
        visible_road_m = float(surface.get_width() / surface.scaling)
        ego_x = float(self.highway.vehicle.position[0])
        if self._roadside_origin_x is None:
            self._roadside_origin_x = ego_x - 0.12 * visible_road_m
        elif ego_x >= self._roadside_origin_x + 0.88 * visible_road_m:
            self._roadside_origin_x = ego_x - 0.12 * visible_road_m
        if self._roadside_center_y is None:
            self._roadside_center_y = self._road_center_y()
        anchor_x = self._roadside_origin_x + (
            float(surface.centering_position[0]) * visible_road_m
        )
        position = np.array([anchor_x, self._roadside_center_y], dtype=float)
        if self._roadside_anchor is None:
            self._roadside_anchor = _RoadsideCameraAnchor(position)
        else:
            self._roadside_anchor.position = position
        viewer.observer_vehicle = self._roadside_anchor

    def render(self) -> np.ndarray | None:
        """Render from either the ego camera or a fixed roadside camera."""

        if self.render_camera != "roadside":
            return self.env.render()
        if self.highway.viewer is None:
            self.env.render()
        self._update_roadside_camera()
        return self.env.render()

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        self._initialize_same_direction_traffic()
        if self.traffic_speed_range_mps is not None:
            observation = self.highway.observation_type.observe()
        self.episode_metrics = EpisodeMetrics()
        self.lane_change = LaneChangeController()
        self._last_safety_action = SafetyAction.NONE
        self._hazard_stop_recorded = False
        self._hazard_brake_latched = False
        self._hazard_diversion_vehicle_ids = set()
        self._lane_change_cooldown_remaining = 0
        self._lane_change_return_lane = None
        self._roadside_origin_x = None
        self._roadside_center_y = None
        self._roadside_anchor = None
        self._previous_state = self._state()
        self._previous_near_collision = self._previous_state.near_collision
        self._last_control_x = self._previous_state.x
        info = dict(info)
        info["riskdrive"] = serializable_state(self._previous_state)
        info["road_context"] = self.highway.road_context(self._previous_state.x)
        info["hazard_context"] = self._hazard_snapshot(
            self._previous_state
        ).to_dict()
        if bool(getattr(self.highway, "dynamic_hazard_enabled", False)):
            info["hazard_event"] = self.highway.dynamic_hazard_context()
        if bool(getattr(self.highway, "rear_end_event_enabled", False)):
            info["rear_end_event"] = self.highway.rear_end_event_context()
        active_variant = getattr(
            self.highway,
            "active_scenario_variant",
            None,
        )
        if active_variant is not None:
            info["scenario_variant"] = active_variant
        active_flow_variant = getattr(
            self.highway,
            "active_flow_variant",
            None,
        )
        if active_flow_variant is not None:
            info["flow_variant"] = active_flow_variant
        info["observation_version"] = (
            "road_rules_hazards_v2"
            if self.road_observation
            else "legacy_kinematics_v1"
        )
        return self._augment_observation(observation), info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        elapsed_before_step = self.episode_metrics.steps / self.policy_frequency
        self.highway.activate_pending_hazard(elapsed_before_step)
        self.highway.update_rear_end_event(elapsed_before_step)
        requested_action = int(action)
        effective_action, shield_reason = self._apply_optional_guards(
            requested_action
        )
        processed_action, control_info = self._process_action(effective_action)
        observation, _native_reward, terminated, truncated, info = self.env.step(
            processed_action
        )
        self.highway.update_rear_end_event(
            (self.episode_metrics.steps + 1) / self.policy_frequency
        )
        if self._lane_change_cooldown_remaining > 0:
            self._lane_change_cooldown_remaining -= 1
        current = self._state()
        hazard = self._hazard_snapshot(current)
        if hazard.detected:
            self.highway.note_hazard_detected()
        previous = self._previous_state or current
        dt = 1.0 / self.policy_frequency

        progress_score = np.clip(
            (current.x - previous.x) / max(self.target_speed_mps * dt, 0.01),
            -1.0,
            1.5,
        )
        safe_speed_score = np.clip(
            1.0 - abs(current.speed - self.target_speed_mps) / self.target_speed_mps,
            -1.0,
            1.0,
        )
        overspeed = max(current.speed - self.target_speed_mps, 0.0) / self.target_speed_mps
        collision = bool(getattr(self.highway.vehicle, "crashed", False))
        lane_change = current.lane != previous.lane
        unsafe_lane_change = lane_change and (
            current.near_collision
            or current.nearest_behind_gap < self.near_gap_m
            or current.nearest_ahead_gap < self.near_gap_m
        )
        safe_overtake = (
            lane_change
            and not unsafe_lane_change
            and previous.nearest_ahead_gap < self.passing_gap_m
        )
        speed_deficit = max(self.target_speed_mps - current.speed, 0.0) / (
            self.target_speed_mps
        )
        acceleration = (current.speed - previous.speed) / dt
        hard_braking = acceleration <= self.hard_brake_mps2
        illegal_lane_change_request = bool(
            control_info["lane_change_request_rejected"]
        )
        safety_action = SafetyAction(control_info["safety"]["action"])
        safety_intervention = safety_action is not SafetyAction.NONE
        hazard_collision = collision and any(
            hasattr(road_entity, "riskdrive_hazard")
            and bool(self.highway.vehicle._is_colliding(road_entity, 0.0)[0])
            for road_entity in self._road_entities()
            if road_entity is not self.highway.vehicle
        )
        safe_hazard_stop = (
            hazard.detected
            and isfinite(hazard.current_lane_distance_m)
            and current.speed <= 1.0
            and hazard.current_lane_distance_m > 0.0
            and not hazard_collision
        )
        hazard_cleared = (
            self.highway.hazard_field.cleared(x_m=current.x)
            and not collision
            and not hazard_collision
        )
        hazard_objective_completed = safe_hazard_stop or hazard_cleared
        elapsed_after_step = (
            self.episode_metrics.steps + 1
        ) / self.policy_frequency
        if hazard_objective_completed:
            self.highway.mark_hazard_resolved(elapsed_after_step)
            if bool(getattr(self.highway, "dynamic_hazard_enabled", False)):
                if (
                    self.highway.hazard_recovery_complete(elapsed_after_step)
                    and not terminated
                ):
                    truncated = True
            elif (
                not bool(getattr(self.highway, "rear_end_event_enabled", False))
                and not terminated
            ):
                truncated = True
        average_speed = (
            self.episode_metrics.speed_sum + current.speed
        ) / (self.episode_metrics.steps + 1)
        completion = (
            truncated
            and not collision
            and (
                average_speed >= self.minimum_success_speed_mps
                or hazard_objective_completed
            )
        )

        components = {
            "progress": float(progress_score),
            "safe_speed": float(safe_speed_score),
            "speed_deficit": float(speed_deficit),
            "safe_overtake": float(safe_overtake),
            "collision": float(collision),
            "near_collision": float(current.near_collision),
            "unsafe_lane_change": float(unsafe_lane_change),
            "illegal_lane_change_request": float(illegal_lane_change_request),
            "safety_intervention": float(safety_intervention),
            "hard_braking": float(hard_braking),
            "overspeed": float(overspeed),
            "completion": float(completion),
        }
        weights = self.reward_weights
        reward = (
            weights.progress * components["progress"]
            + weights.safe_speed * components["safe_speed"]
            - weights.speed_deficit * components["speed_deficit"]
            + weights.safe_overtake * components["safe_overtake"]
            - weights.collision * components["collision"]
            - weights.near_collision * components["near_collision"]
            - weights.unsafe_lane_change * components["unsafe_lane_change"]
            - weights.illegal_lane_change_request
            * components["illegal_lane_change_request"]
            - weights.safety_intervention * components["safety_intervention"]
            - weights.hard_braking * components["hard_braking"]
            - weights.overspeed * components["overspeed"]
            + weights.completion_bonus * components["completion"]
        )

        metrics = self.episode_metrics
        metrics.return_value += float(reward)
        metrics.steps += 1
        metrics.speed_sum += current.speed
        metrics.lane_changes += int(lane_change)
        metrics.unsafe_lane_changes += int(unsafe_lane_change)
        metrics.lane_change_requests += int(control_info["lane_change_requested"])
        metrics.accepted_lane_change_requests += int(
            control_info["lane_change_request_accepted"]
        )
        metrics.rejected_lane_change_requests += int(
            control_info["lane_change_request_rejected"]
        )
        requested_boundary = control_info["requested_boundary"]
        if requested_boundary is not None:
            metrics.solid_line_requests += int(
                requested_boundary["marking"]
                in {
                    BoundaryType.SOLID_WHITE.value,
                    BoundaryType.DOUBLE_WHITE.value,
                    BoundaryType.TEMPORARY_SOLID.value,
                }
            )
            metrics.tunnel_lane_change_requests += int(
                requested_boundary["zone"] == RoadZone.TUNNEL.value
            )
        metrics.safety_intervention_steps += int(safety_intervention)
        metrics.shield_interventions += int(shield_reason is not None)
        metrics.emergency_brake_steps += int(
            safety_action is SafetyAction.EMERGENCY_BRAKE
        )
        metrics.emergency_steers += int(
            safety_action
            in {
                SafetyAction.EMERGENCY_STEER_LEFT,
                SafetyAction.EMERGENCY_STEER_RIGHT,
            }
            and control_info["lane_change_event"] == LaneChangeEvent.READY.value
        )
        metrics.hazard_exposure_steps += int(hazard.detected)
        diverting_traffic = [
            vehicle
            for vehicle in self.highway.road.vehicles
            if vehicle is not self.highway.vehicle
            and bool(
                getattr(vehicle, "riskdrive_hazard_diversion", False)
            )
        ]
        self._hazard_diversion_vehicle_ids.update(
            id(vehicle) for vehicle in diverting_traffic
        )
        metrics.traffic_hazard_diversions = len(
            self._hazard_diversion_vehicle_ids
        )
        if (
            metrics.hazard_first_traffic_cue_distance_m is None
            and diverting_traffic
            and self.highway.hazard_field.hazards
        ):
            metrics.hazard_first_traffic_cue_distance_m = min(
                hazard_object.start_m - current.x
                for hazard_object in self.highway.hazard_field.hazards
            )
        visible_hazard_distances = [
            distance
            for distance in hazard.lane_distances_m
            if isfinite(distance)
        ]
        visible_hazard_distance = (
            min(visible_hazard_distances)
            if visible_hazard_distances
            else None
        )
        if (
            metrics.hazard_first_detected_distance_m is None
            and visible_hazard_distance is not None
        ):
            metrics.hazard_first_detected_distance_m = visible_hazard_distance
        actions = self._action_indexes()
        proactive_hazard_response = (
            hazard.detected
            and visible_hazard_distance is not None
            and (
                bool(control_info["lane_change_request_accepted"])
                or requested_action == actions["SLOWER"]
            )
        )
        if (
            metrics.hazard_first_response_distance_m is None
            and proactive_hazard_response
        ):
            metrics.hazard_first_response_distance_m = visible_hazard_distance
        metrics.hazard_collision = (
            metrics.hazard_collision or hazard_collision
        )
        metrics.hazard_objective_completed = (
            metrics.hazard_objective_completed
            or hazard_objective_completed
        )
        if safe_hazard_stop and not self._hazard_stop_recorded:
            metrics.safe_hazard_stops += 1
            self._hazard_stop_recorded = True
        metrics.emergency_hazard_escapes += int(
            hazard.detected
            and safety_action
            in {
                SafetyAction.EMERGENCY_STEER_LEFT,
                SafetyAction.EMERGENCY_STEER_RIGHT,
            }
            and control_info["lane_change_event"] == LaneChangeEvent.READY.value
        )
        metrics.near_collisions += int(
            current.near_collision and not self._previous_near_collision
        )
        metrics.hard_brakes += int(hard_braking)
        metrics.collision = metrics.collision or collision

        rear_end_context = self.highway.rear_end_event_context()
        if bool(rear_end_context["enabled"]):
            metrics.rear_end_event_triggered = (
                metrics.rear_end_event_triggered
                or rear_end_context["triggered_at_s"] is not None
            )
            metrics.rear_end_npc_collision = (
                metrics.rear_end_npc_collision
                or bool(rear_end_context["npc_collision"])
            )
            metrics.rear_end_ego_involved = (
                metrics.rear_end_ego_involved
                or bool(rear_end_context["ego_involved"])
            )
            proactive_response = (
                requested_action == self._action_indexes()["SLOWER"]
                or bool(control_info["lane_change_request_accepted"])
            )
            ego_distance = rear_end_context["ego_distance_m"]
            if (
                metrics.rear_end_event_triggered
                and metrics.rear_end_first_response_distance_m is None
                and proactive_response
                and isinstance(ego_distance, float)
                and ego_distance > 0.0
            ):
                metrics.rear_end_first_response_distance_m = ego_distance

        info = dict(info)
        info["riskdrive"] = serializable_state(current)
        info["road_context"] = self.highway.road_context(current.x)
        info["hazard_context"] = hazard.to_dict()
        if bool(getattr(self.highway, "dynamic_hazard_enabled", False)):
            info["hazard_event"] = self.highway.dynamic_hazard_context()
        if bool(rear_end_context["enabled"]):
            info["rear_end_event"] = rear_end_context
        active_variant = getattr(
            self.highway,
            "active_scenario_variant",
            None,
        )
        if active_variant is not None:
            info["scenario_variant"] = active_variant
        active_flow_variant = getattr(
            self.highway,
            "active_flow_variant",
            None,
        )
        if active_flow_variant is not None:
            info["flow_variant"] = active_flow_variant
        info["control"] = control_info
        info["safety_shield"] = {
            "enabled": self.safety_shield or self.necessary_lane_changes_only,
            "intervened": shield_reason is not None,
            "reason": shield_reason,
            "requested_action": requested_action,
            "effective_action": effective_action,
            "road_rule_action": processed_action,
        }
        info["lane_change_guard"] = {
            "enabled": self.necessary_lane_changes_only,
            "disciplined": self.necessary_lane_changes_only,
            "cooldown_remaining": self._lane_change_cooldown_remaining,
            "return_lane": self._lane_change_return_lane,
        }
        info["observation_version"] = (
            "road_rules_hazards_v2"
            if self.road_observation
            else "legacy_kinematics_v1"
        )
        info["reward_components"] = components
        info["riskdrive_reward"] = float(reward)
        if terminated or truncated:
            episode_metrics = metrics.to_dict(
                self.policy_frequency,
                horizon_completed=bool(truncated),
                minimum_success_speed_mps=self.minimum_success_speed_mps,
            )
            episode_metrics["terminated_early"] = bool(terminated and not truncated)
            if bool(getattr(self.highway, "dynamic_hazard_enabled", False)):
                episode_metrics["success"] = bool(
                    episode_metrics["success"]
                    and metrics.hazard_objective_completed
                )
                episode_metrics["hazard_phase"] = self.highway.hazard_phase
                event_context = self.highway.dynamic_hazard_context()
                episode_metrics["hazard_initial_distance_m"] = (
                    event_context["initial_distance_m"]
                )
                episode_metrics["hazard_blocked_lanes"] = (
                    event_context["blocked_lanes"]
                )
                episode_metrics["hazard_spawn_delays"] = (
                    event_context["spawn_delays"]
                )
            if active_variant is not None:
                episode_metrics["scenario_variant"] = active_variant
            if active_flow_variant is not None:
                episode_metrics["flow_variant"] = active_flow_variant
            if bool(rear_end_context["enabled"]):
                episode_metrics["rear_end_event_mode"] = rear_end_context[
                    "mode"
                ]
                episode_metrics["rear_end_event_phase"] = rear_end_context[
                    "phase"
                ]
                episode_metrics["rear_end_event_lane"] = rear_end_context[
                    "lane"
                ]
            info["episode_metrics"] = episode_metrics

        self._previous_state = current
        self._previous_near_collision = current.near_collision
        return (
            self._augment_observation(observation),
            float(reward),
            terminated,
            truncated,
            info,
        )


class LaneSafetyObservationWrapper(gym.ObservationWrapper):
    """Expose explicit front/rear gaps and closing speeds for every lane."""

    def __init__(self, env: RiskDriveWrapper, max_gap_m: float = 100.0) -> None:
        super().__init__(env)
        self.max_gap_m = max_gap_m
        self.observation_space = gym.spaces.Box(
            low=np.full(LANE_SAFETY_OBSERVATION_SIZE, -1.0, dtype=np.float32),
            high=np.full(LANE_SAFETY_OBSERVATION_SIZE, 1.0, dtype=np.float32),
            dtype=np.float32,
        )

    @property
    def riskdrive(self) -> RiskDriveWrapper:
        return self.env

    def observation(self, observation: np.ndarray) -> np.ndarray:
        del observation
        highway = self.riskdrive.highway
        ego = highway.vehicle
        lane_count = int(highway.config["lanes_count"])
        ego_lane = int(ego.lane_index[2])
        target_speed = max(self.riskdrive.target_speed_mps, 0.01)
        features: list[float] = [
            float(np.clip(ego.speed / (1.5 * target_speed), 0.0, 1.0))
        ]
        features.extend(float(ego_lane == lane) for lane in range(3))
        for lane in range(3):
            lane_exists = lane < lane_count
            ahead_gap = behind_gap = self.max_gap_m
            ahead_closing = behind_closing = 0.0
            if lane_exists:
                for vehicle in self.riskdrive._road_entities():
                    if vehicle is ego or int(vehicle.lane_index[2]) != lane:
                        continue
                    gap = float(vehicle.position[0] - ego.position[0])
                    if 0 <= gap < ahead_gap:
                        ahead_gap = gap
                        ahead_closing = float(ego.speed - vehicle.speed)
                    elif gap < 0 and abs(gap) < behind_gap:
                        behind_gap = abs(gap)
                        behind_closing = float(vehicle.speed - ego.speed)
            features.extend(
                (
                    float(lane_exists),
                    float(np.clip(ahead_gap / self.max_gap_m, 0.0, 1.0)),
                    float(np.clip(ahead_closing / 30.0, -1.0, 1.0)),
                    float(np.clip(behind_gap / self.max_gap_m, 0.0, 1.0)),
                    float(np.clip(behind_closing / 30.0, -1.0, 1.0)),
                )
            )
        result = np.asarray(features, dtype=np.float32)
        if result.shape != (LANE_SAFETY_OBSERVATION_SIZE,):
            raise RuntimeError(
                f"Unexpected lane-safety observation shape: {result.shape}"
            )
        return result


def make_env(
    scenario: str | TrafficScenario = "moderate",
    reward_profile: str | RewardWeights = "balanced",
    *,
    render_mode: str | None = None,
    render_camera: str = "ego",
    observation_mode: str = "road_rules",
    road_observation: bool | None = None,
    safety_shield: bool = False,
    necessary_lane_changes_only: bool = False,
) -> gym.Env:
    """Create an unseeded environment; pass the seed to ``env.reset``."""

    scenario_config = (
        TRAFFIC_SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    )
    weights = (
        REWARD_PROFILES[reward_profile]
        if isinstance(reward_profile, str)
        else reward_profile
    )
    if road_observation is not None:
        observation_mode = "road_rules" if road_observation else "kinematics"
    if observation_mode not in OBSERVATION_MODES:
        raise ValueError(f"observation_mode must be one of {OBSERVATION_MODES}")
    config = highway_config(scenario_config)
    if render_mode == "rgb_array":
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        config["offscreen_rendering"] = True
        config["screen_width"] = 1280
        config["screen_height"] = 520
        config["scaling"] = (
            5.0 if scenario_config.name == "rear_end_flow" else 6.5
        )
    base_env = RiskDriveHighwayEnv(
        config=config,
        render_mode=render_mode,
    )
    wrapped = RiskDriveWrapper(
        base_env,
        reward_weights=weights,
        target_speed_mps=scenario_config.target_speed_mps,
        traffic_speed_range_mps=scenario_config.traffic_speed_range_mps,
        render_camera=render_camera,
        road_observation=observation_mode == "road_rules",
        minimum_success_speed_ratio=0.70
        if (
            isinstance(reward_profile, str)
            and reward_profile == "safety_v2"
            or isinstance(reward_profile, RewardWeights)
            and reward_profile.completion_bonus > 0
        )
        else 0.0,
        safety_shield=safety_shield,
        necessary_lane_changes_only=necessary_lane_changes_only,
    )
    if observation_mode == "lane_safety":
        return LaneSafetyObservationWrapper(wrapped)
    return wrapped
