"""Environment factory and custom RiskDrive reward wrapper."""

from __future__ import annotations

from math import inf, isfinite
from typing import Any

import gymnasium as gym
import numpy as np

from riskdrive.config import (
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
from riskdrive.metrics import (
    DrivingState,
    EpisodeMetrics,
    observe_driving_state,
    serializable_state,
)
from riskdrive.observation import RoadObservation, RoadObservationEncoder
from riskdrive.road_environment import RiskDriveHighwayEnv
from riskdrive.road_rules import BoundaryType, RoadBoundary, RoadZone


class RiskDriveWrapper(gym.Wrapper):
    """Replace the built-in reward and attach interpretable safety telemetry."""

    def __init__(
        self,
        env: gym.Env,
        *,
        reward_weights: RewardWeights,
        target_speed_mps: float,
        near_gap_m: float = 8.0,
        near_ttc_s: float = 2.0,
        hard_brake_mps2: float = -4.0,
        safety_config: SafetyConfig | None = None,
        road_observation: bool = True,
    ) -> None:
        super().__init__(env)
        self.reward_weights = reward_weights
        self.target_speed_mps = target_speed_mps
        self.near_gap_m = near_gap_m
        self.near_ttc_s = near_ttc_s
        self.hard_brake_mps2 = hard_brake_mps2
        self.episode_metrics = EpisodeMetrics()
        self._previous_state: DrivingState | None = None
        self._previous_near_collision = False
        self.lane_change = LaneChangeController()
        self.safety = SafetySupervisor(safety_config)
        self._last_control_x = 0.0
        self._last_safety_action = SafetyAction.NONE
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
            self.highway.road.vehicles,
            near_gap_m=self.near_gap_m,
            near_ttc_s=self.near_ttc_s,
        )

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
        for other in self.highway.road.vehicles:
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
        requested_direction = self._direction_for_action(requested_action)
        requested_boundary = (
            self._boundary(requested_direction)
            if requested_direction is not None
            else None
        )
        request_accepted = False
        request_rejected = False
        existing_update = self._advance_lane_change(state)
        safety_decision = self.safety.decide(self._safety_assessment(state))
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

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        self.episode_metrics = EpisodeMetrics()
        self.lane_change = LaneChangeController()
        self._last_safety_action = SafetyAction.NONE
        self._previous_state = self._state()
        self._previous_near_collision = self._previous_state.near_collision
        self._last_control_x = self._previous_state.x
        info = dict(info)
        info["riskdrive"] = serializable_state(self._previous_state)
        info["road_context"] = self.highway.road_context(self._previous_state.x)
        info["observation_version"] = (
            "road_rules_v1" if self.road_observation else "legacy_kinematics_v1"
        )
        return self._augment_observation(observation), info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        processed_action, control_info = self._process_action(int(action))
        observation, _native_reward, terminated, truncated, info = self.env.step(
            processed_action
        )
        current = self._state()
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
        acceleration = (current.speed - previous.speed) / dt
        hard_braking = acceleration <= self.hard_brake_mps2
        illegal_lane_change_request = bool(
            control_info["lane_change_request_rejected"]
        )
        safety_action = SafetyAction(control_info["safety"]["action"])
        safety_intervention = safety_action is not SafetyAction.NONE

        components = {
            "progress": float(progress_score),
            "safe_speed": float(safe_speed_score),
            "collision": float(collision),
            "near_collision": float(current.near_collision),
            "unsafe_lane_change": float(unsafe_lane_change),
            "illegal_lane_change_request": float(illegal_lane_change_request),
            "safety_intervention": float(safety_intervention),
            "hard_braking": float(hard_braking),
            "overspeed": float(overspeed),
        }
        weights = self.reward_weights
        reward = (
            weights.progress * components["progress"]
            + weights.safe_speed * components["safe_speed"]
            - weights.collision * components["collision"]
            - weights.near_collision * components["near_collision"]
            - weights.unsafe_lane_change * components["unsafe_lane_change"]
            - weights.illegal_lane_change_request
            * components["illegal_lane_change_request"]
            - weights.safety_intervention * components["safety_intervention"]
            - weights.hard_braking * components["hard_braking"]
            - weights.overspeed * components["overspeed"]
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
        metrics.near_collisions += int(
            current.near_collision and not self._previous_near_collision
        )
        metrics.hard_brakes += int(hard_braking)
        metrics.collision = metrics.collision or collision

        info = dict(info)
        info["riskdrive"] = serializable_state(current)
        info["road_context"] = self.highway.road_context(current.x)
        info["control"] = control_info
        info["observation_version"] = (
            "road_rules_v1" if self.road_observation else "legacy_kinematics_v1"
        )
        info["reward_components"] = components
        info["riskdrive_reward"] = float(reward)
        if terminated or truncated:
            episode_metrics = metrics.to_dict(
                self.policy_frequency,
                horizon_completed=bool(truncated),
            )
            episode_metrics["terminated_early"] = bool(terminated and not truncated)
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


def make_env(
    scenario: str | TrafficScenario = "moderate",
    reward_profile: str | RewardWeights = "balanced",
    *,
    render_mode: str | None = None,
    road_observation: bool = True,
) -> RiskDriveWrapper:
    """Create an unseeded environment; pass the seed to ``env.reset``."""

    scenario_config = (
        TRAFFIC_SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    )
    weights = (
        REWARD_PROFILES[reward_profile]
        if isinstance(reward_profile, str)
        else reward_profile
    )
    base_env = RiskDriveHighwayEnv(
        config=highway_config(scenario_config),
        render_mode=render_mode,
    )
    return RiskDriveWrapper(
        base_env,
        reward_weights=weights,
        target_speed_mps=scenario_config.target_speed_mps,
        road_observation=road_observation,
    )
