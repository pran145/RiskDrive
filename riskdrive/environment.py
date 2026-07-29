"""Environment factory and custom RiskDrive reward wrapper."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import highway_env  # noqa: F401  # Import registers HighwayEnv environments.
import numpy as np

from riskdrive.agents import LANE_CHANGE_STRATEGIES
from riskdrive.config import (
    LANE_SAFETY_OBSERVATION_SIZE,
    OBSERVATION_MODES,
    REWARD_PROFILES,
    SIGNAL_AWARE_OBSERVATION_SIZE,
    TRAFFIC_SCENARIOS,
    RewardWeights,
    TrafficScenario,
    highway_config,
)
from riskdrive.metrics import (
    DrivingState,
    EpisodeMetrics,
    observe_driving_state,
    serializable_state,
)

OVERLOAD_BACKGROUND_VEHICLES = 50
OVERLOAD_VEHICLE_DENSITY = 1.75
DANGEROUS_SUPERVISOR_REASONS = frozenset(
    {
        "maximum_emergency_brake",
        "emergency_brake",
        "unsafe_lane_change",
        "lane_change_target_unsafe",
        "rear_collision_escape",
        "return_lane_not_clear",
        "road_edge",
    }
)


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
        passing_gap_m: float = 45.0,
        minimum_success_speed_ratio: float = 0.0,
        minimum_speed_opportunity_compliance: float = 0.90,
        safety_shield: bool = False,
        shield_gap_m: float = 12.0,
        shield_ttc_s: float = 2.5,
        randomize_background_traffic: bool = False,
        background_traffic_intensity: float = 1.0,
        background_vehicle_overload: bool = False,
        maximum_safety_supervisor: bool = False,
        necessary_lane_changes_only: bool = False,
        smooth_following: bool = False,
        assumed_car_length_m: float = 5.0,
        following_response_gap_m: float = 15.0,
        following_target_gap_m: float = 7.5,
        following_minimum_gap_m: float = 5.0,
        following_response_ttc_s: float = 4.0,
        slow_lead_margin_mps: float = 2.0,
        lane_change_need_gap_m: float = 20.0,
        lane_change_need_ttc_s: float = 6.0,
        lane_change_front_clearance_m: float = 25.0,
        lane_change_rear_clearance_m: float = 18.0,
        lane_change_target_ttc_s: float = 4.0,
        lane_change_advantage_m: float = 5.0,
        lane_change_cooldown_steps: int = 12,
        traffic_blocked_gap_m: float = 30.0,
        gentle_acceleration_gain: float = 1.0,
        target_speed_step_mps: float = 0.8,
        rear_escape_acceleration_gain: float = 1.0 / 0.6,
        surround_ego_with_traffic: bool = False,
        initial_rear_gap_m: float = 30.0,
        rear_vehicle_spacing_m: float = 25.0,
        lane_change_strategy: str = "last_resort",
        signal_hold_steps: int = 5,
        require_signal_before_lane_change: bool = False,
        adaptive_speed_assist: bool = False,
        anticipatory_gap_m: float = 30.0,
        anticipatory_ttc_s: float = 6.0,
        recovery_gap_m: float = 35.0,
        recovery_ttc_s: float = 6.5,
        recovery_speed_mps: float = 25.0,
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
        if not 0.0 <= minimum_speed_opportunity_compliance <= 1.0:
            raise ValueError(
                "minimum_speed_opportunity_compliance must be between 0 and 1"
            )
        self.minimum_speed_opportunity_compliance = (
            minimum_speed_opportunity_compliance
        )
        self.safety_shield = safety_shield
        self.shield_gap_m = shield_gap_m
        self.shield_ttc_s = shield_ttc_s
        self.randomize_background_traffic = randomize_background_traffic
        if not 0.5 <= background_traffic_intensity <= 5.0:
            raise ValueError(
                "background_traffic_intensity must be between 0.5 and 5.0"
            )
        self.background_traffic_intensity = background_traffic_intensity
        self.background_vehicle_overload = background_vehicle_overload
        self.maximum_safety_supervisor = maximum_safety_supervisor
        self.necessary_lane_changes_only = necessary_lane_changes_only
        self.smooth_following = smooth_following
        self.assumed_car_length_m = assumed_car_length_m
        self.following_response_gap_m = following_response_gap_m
        self.following_target_gap_m = following_target_gap_m
        self.following_minimum_gap_m = following_minimum_gap_m
        self.following_response_ttc_s = following_response_ttc_s
        self.slow_lead_margin_mps = slow_lead_margin_mps
        self.lane_change_need_gap_m = lane_change_need_gap_m
        self.lane_change_need_ttc_s = lane_change_need_ttc_s
        self.lane_change_front_clearance_m = lane_change_front_clearance_m
        self.lane_change_rear_clearance_m = lane_change_rear_clearance_m
        self.lane_change_target_ttc_s = lane_change_target_ttc_s
        self.lane_change_advantage_m = lane_change_advantage_m
        self.lane_change_cooldown_steps = lane_change_cooldown_steps
        self.traffic_blocked_gap_m = traffic_blocked_gap_m
        self.gentle_acceleration_gain = gentle_acceleration_gain
        self.target_speed_step_mps = target_speed_step_mps
        self.rear_escape_acceleration_gain = rear_escape_acceleration_gain
        self.surround_ego_with_traffic = surround_ego_with_traffic
        self.initial_rear_gap_m = initial_rear_gap_m
        self.rear_vehicle_spacing_m = rear_vehicle_spacing_m
        if lane_change_strategy not in LANE_CHANGE_STRATEGIES:
            raise ValueError(
                f"lane_change_strategy must be one of {LANE_CHANGE_STRATEGIES}"
            )
        self.lane_change_strategy = lane_change_strategy
        self.signal_hold_steps = signal_hold_steps
        self.require_signal_before_lane_change = require_signal_before_lane_change
        self.adaptive_speed_assist = adaptive_speed_assist
        self.anticipatory_gap_m = anticipatory_gap_m
        self.anticipatory_ttc_s = anticipatory_ttc_s
        self.recovery_gap_m = recovery_gap_m
        self.recovery_ttc_s = recovery_ttc_s
        self.recovery_speed_mps = recovery_speed_mps
        self.turn_signal = "off"
        self._turn_signal_steps_remaining = 0
        self._lane_change_cooldown_remaining = 0
        self._lane_change_return_lane: int | None = None
        self.episode_metrics = EpisodeMetrics()
        self._previous_state: DrivingState | None = None
        self._previous_near_collision = False
        self._previous_following_gap_violation = False
        self._background_vehicle_lanes: dict[int, int] = {}
        self._background_hard_brake_events = 0
        self._initial_rear_catchup_vehicles = 0
        self._roadside_origin_x: float | None = None
        self._roadside_center_y: float | None = None
        self._roadside_anchor: _RoadsideCameraAnchor | None = None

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

    def _initialize_same_direction_traffic(self) -> None:
        """Align and pace background vehicles for the dedicated flow scenario."""

        if self.traffic_speed_range_mps is None:
            return
        minimum_speed, maximum_speed = self.traffic_speed_range_mps
        for vehicle in self.highway.road.vehicles:
            if vehicle is self.highway.vehicle:
                continue
            lane = self.highway.road.network.get_lane(vehicle.lane_index)
            longitudinal, _lateral = lane.local_coordinates(vehicle.position)
            vehicle.heading = lane.heading_at(longitudinal)
            speed = float(self.highway.np_random.uniform(minimum_speed, maximum_speed))
            vehicle.speed = speed
            if hasattr(vehicle, "target_speed"):
                vehicle.target_speed = speed

    def _distribute_traffic_around_ego(self) -> None:
        """Place a seeded share of same-direction traffic behind the ego."""

        if not self.surround_ego_with_traffic:
            return
        ego = self.highway.vehicle
        background = [
            vehicle
            for vehicle in self.highway.road.vehicles
            if vehicle is not ego
        ]
        if len(background) < 2:
            return

        rear_count = min(
            len(background) - 1,
            max(1, len(background) // 5),
        )
        lane_count = int(self.highway.config["lanes_count"])
        ego_lane = int(ego.lane_index[2])
        lane_order = [ego_lane] + [
            lane
            for offset in range(1, lane_count)
            for lane in (ego_lane - offset, ego_lane + offset)
            if 0 <= lane < lane_count
        ]
        ego_lane_geometry = self.highway.road.network.get_lane(ego.lane_index)
        ego_longitudinal, _ego_lateral = ego_lane_geometry.local_coordinates(
            ego.position
        )

        for index, vehicle in enumerate(background[:rear_count]):
            target_lane_id = lane_order[index % len(lane_order)]
            lane_index = (
                ego.lane_index[0],
                ego.lane_index[1],
                target_lane_id,
            )
            lane = self.highway.road.network.get_lane(lane_index)
            row = index // len(lane_order)
            rear_gap = (
                self.initial_rear_gap_m
                + row * self.rear_vehicle_spacing_m
            )
            longitudinal = max(5.0, ego_longitudinal - rear_gap)
            vehicle.position = lane.position(longitudinal, 0.0)
            vehicle.heading = lane.heading_at(longitudinal)
            vehicle.lane_index = lane_index
            vehicle.lane = lane
            if hasattr(vehicle, "target_lane_index"):
                vehicle.target_lane_index = lane_index
            if index % 2 == 0:
                maximum_traffic_speed = (
                    self.traffic_speed_range_mps[1]
                    if self.traffic_speed_range_mps is not None
                    else float(ego.speed) + 3.0
                )
                catchup_speed = min(
                    maximum_traffic_speed,
                    float(ego.speed)
                    + float(self.highway.np_random.uniform(2.0, 4.0)),
                )
                if catchup_speed > float(ego.speed):
                    vehicle.speed = catchup_speed
                    if hasattr(vehicle, "target_speed"):
                        vehicle.target_speed = catchup_speed
                    self._initial_rear_catchup_vehicles += 1

    def _background_position_counts(self) -> tuple[int, int]:
        ego_x = float(self.highway.vehicle.position[0])
        ahead = behind = 0
        for vehicle in self.highway.road.vehicles:
            if vehicle is self.highway.vehicle:
                continue
            if float(vehicle.position[0]) >= ego_x:
                ahead += 1
            else:
                behind += 1
        return ahead, behind

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        if self.maximum_safety_supervisor:
            # MDPVehicle's proportional speed controller uses this instance
            # gain. Combined with the 0.8 m/s setpoint grid, it keeps normal
            # positive acceleration gradual without weakening emergency
            # deceleration.
            self.highway.vehicle.KP_A = self.gentle_acceleration_gain
        self._initialize_same_direction_traffic()
        self._initial_rear_catchup_vehicles = 0
        self._distribute_traffic_around_ego()
        if self.traffic_speed_range_mps is not None:
            observation = self.highway.observation_type.observe()
        self.episode_metrics = EpisodeMetrics()
        self._roadside_origin_x = None
        self._roadside_center_y = None
        self._roadside_anchor = None
        self._lane_change_cooldown_remaining = 0
        self._lane_change_return_lane = None
        self.turn_signal = "off"
        self._turn_signal_steps_remaining = 0
        self._previous_state = self._state()
        self._previous_near_collision = self._previous_state.near_collision
        self._previous_following_gap_violation = (
            self._following_clearance(self._previous_state)
            < self.following_minimum_gap_m
        )
        background_vehicles = [
            vehicle
            for vehicle in self.highway.road.vehicles
            if vehicle is not self.highway.vehicle
        ]
        initial_ahead, initial_behind = self._background_position_counts()
        self.episode_metrics.initial_background_vehicles_ahead = initial_ahead
        self.episode_metrics.initial_background_vehicles_behind = initial_behind
        self.episode_metrics.initial_rear_catchup_vehicles = (
            self._initial_rear_catchup_vehicles
        )
        for vehicle in background_vehicles:
            configure_intensity = getattr(vehicle, "configure_intensity", None)
            if configure_intensity is not None:
                configure_intensity(self.background_traffic_intensity)
        self._background_vehicle_lanes = {
            id(vehicle): int(vehicle.lane_index[2])
            for vehicle in background_vehicles
        }
        self._background_hard_brake_events = sum(
            int(getattr(vehicle, "random_hard_brake_events", 0))
            for vehicle in background_vehicles
        )
        info = dict(info)
        info["riskdrive"] = serializable_state(self._previous_state)
        info["background_traffic"] = {
            "randomized": self.randomize_background_traffic,
            "surrounds_ego": self.surround_ego_with_traffic,
            "initial_vehicles_ahead": initial_ahead,
            "initial_vehicles_behind": initial_behind,
            "initial_rear_catchup_vehicles": (
                self._initial_rear_catchup_vehicles
            ),
        }
        return observation, info

    def _road_center_y(self) -> float:
        ego = self.highway.vehicle
        lane_index = ego.lane_index
        lane_count = int(self.highway.config["lanes_count"])
        center_lane_index = (lane_index[0], lane_index[1], lane_count // 2)
        center_lane = self.highway.road.network.get_lane(center_lane_index)
        longitudinal, _lateral = center_lane.local_coordinates(ego.position)
        return float(center_lane.position(longitudinal, 0)[1])

    def _action_map(self) -> dict[str, int]:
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
        ahead_gap = float("inf")
        behind_gap = float("inf")
        front_ttc = float("inf")
        rear_ttc = float("inf")
        for vehicle in self.highway.road.vehicles:
            if vehicle is ego or int(vehicle.lane_index[2]) != lane:
                continue
            gap = float(vehicle.position[0] - ego.position[0])
            if gap >= 0:
                if gap < ahead_gap:
                    ahead_gap = gap
                closing_speed = float(ego.speed - vehicle.speed)
                if closing_speed > 0.01:
                    front_ttc = min(front_ttc, gap / closing_speed)
            else:
                absolute_gap = abs(gap)
                if absolute_gap < behind_gap:
                    behind_gap = absolute_gap
                closing_speed = float(vehicle.speed - ego.speed)
                if closing_speed > 0.01:
                    rear_ttc = min(rear_ttc, absolute_gap / closing_speed)
        return ahead_gap, behind_gap, front_ttc, rear_ttc

    def _front_vehicle_speed(self, lane: int) -> float:
        """Return the speed of the closest vehicle ahead in one lane."""

        ego = self.highway.vehicle
        closest_gap = float("inf")
        closest_speed = float("inf")
        for vehicle in self.highway.road.vehicles:
            if vehicle is ego or int(vehicle.lane_index[2]) != lane:
                continue
            gap = float(vehicle.position[0] - ego.position[0])
            if 0 <= gap < closest_gap:
                closest_gap = gap
                closest_speed = float(vehicle.speed)
        return closest_speed

    def _following_clearance(self, state: DrivingState) -> float:
        """Convert center-to-center simulator distance to bumper clearance."""

        if not np.isfinite(state.nearest_ahead_gap):
            return float("inf")
        return max(state.nearest_ahead_gap - self.assumed_car_length_m, 0.0)

    def _traffic_opportunity(self, state: DrivingState) -> dict[str, Any]:
        """Determine whether low speed is forced by safely unavoidable traffic."""

        lane = int(self.highway.vehicle.lane_index[2])
        lane_count = int(self.highway.config["lanes_count"])
        following_clearance = self._following_clearance(state)
        current_lane_blocked = (
            following_clearance <= self.traffic_blocked_gap_m
            or state.time_to_collision <= self.following_response_ttc_s
        )
        safe_escape_lane_available = False
        if current_lane_blocked:
            for target_lane in (lane - 1, lane + 1):
                if not 0 <= target_lane < lane_count:
                    continue
                ahead, behind, front_ttc, rear_ttc = self._lane_safety(target_lane)
                target_is_safe = (
                    ahead >= self.lane_change_front_clearance_m
                    and behind >= self.lane_change_rear_clearance_m
                    and front_ttc >= self.lane_change_target_ttc_s
                    and rear_ttc >= self.lane_change_target_ttc_s
                )
                meaningful_advantage = (
                    ahead
                    >= state.nearest_ahead_gap + self.lane_change_advantage_m
                )
                if target_is_safe and meaningful_advantage:
                    safe_escape_lane_available = True
                    break

        traffic_limited = (
            current_lane_blocked and not safe_escape_lane_available
        )
        lead_speed = self._front_vehicle_speed(lane)
        flow_target_speed = (
            min(self.target_speed_mps, max(lead_speed, 0.0))
            if traffic_limited and np.isfinite(lead_speed)
            else self.target_speed_mps
        )
        speed_opportunity = not traffic_limited
        speed_opportunity_met = (
            not speed_opportunity
            or state.speed >= self.minimum_success_speed_mps
        )
        return {
            "current_lane_blocked": current_lane_blocked,
            "safe_escape_lane_available": safe_escape_lane_available,
            "traffic_limited": traffic_limited,
            "speed_opportunity": speed_opportunity,
            "speed_opportunity_met": speed_opportunity_met,
            "following_clearance_m": following_clearance,
            "blocked_gap_m": self.traffic_blocked_gap_m,
            "minimum_success_speed_mps": self.minimum_success_speed_mps,
            "flow_target_speed_mps": flow_target_speed,
        }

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

    def _update_turn_signal(self, requested_action: int, actions: dict[str, int]) -> None:
        """Latch lane-change intent long enough to be visible and observable."""

        if requested_action == actions["LANE_LEFT"]:
            self.turn_signal = "left"
            self._turn_signal_steps_remaining = self.signal_hold_steps
            return
        if requested_action == actions["LANE_RIGHT"]:
            self.turn_signal = "right"
            self._turn_signal_steps_remaining = self.signal_hold_steps
            return
        if self._turn_signal_steps_remaining > 0:
            self._turn_signal_steps_remaining -= 1
        if self._turn_signal_steps_remaining == 0:
            self.turn_signal = "off"

    def _disciplined_lane_change_guard(
        self,
        action: int,
        actions: dict[str, int],
    ) -> tuple[int, str | None]:
        """Limit lane changes to one safe pass and one safe return."""

        lane = int(self.highway.vehicle.lane_index[2])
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
            if target_lane != self._lane_change_return_lane:
                return actions["IDLE"], "overtake_return_pending"
            if not target_is_safe:
                return actions["IDLE"], "return_lane_not_clear"
            self._lane_change_return_lane = None
            self._lane_change_cooldown_remaining = self.lane_change_cooldown_steps
            return action, None

        if self.lane_change_strategy == "manual":
            if not target_is_safe:
                return actions["IDLE"], "lane_change_target_unsafe"
            self._lane_change_return_lane = None
            self._lane_change_cooldown_remaining = (
                self.lane_change_cooldown_steps
            )
            return action, None

        current_ahead, _current_behind, current_front_ttc, _current_rear_ttc = (
            self._lane_safety(lane)
        )
        lead_speed = self._front_vehicle_speed(lane)
        slower_lead = (
            current_ahead <= self.lane_change_need_gap_m
            and lead_speed <= self.target_speed_mps - self.slow_lead_margin_mps
            and lead_speed < float(self.highway.vehicle.speed) - 0.5
        )
        lane_is_blocked = current_ahead <= self.lane_change_need_gap_m and (
            self.lane_change_strategy == "fastest_safe_route"
            or current_front_ttc <= self.lane_change_need_ttc_s
            or current_ahead <= self.near_gap_m * 1.5
            or slower_lead
        )
        if not lane_is_blocked:
            return actions["IDLE"], "lane_change_not_necessary"

        if not target_is_safe:
            return actions["SLOWER"], "lane_change_target_unsafe"
        if ahead < current_ahead + self.lane_change_advantage_m:
            return actions["SLOWER"], "lane_change_no_clear_advantage"

        self._lane_change_return_lane = (
            lane
            if self.lane_change_strategy == "last_resort"
            else None
        )
        self._lane_change_cooldown_remaining = self.lane_change_cooldown_steps
        return action, None

    def _smooth_following_guard(
        self,
        action: int,
        actions: dict[str, int],
    ) -> tuple[int, str | None]:
        """Apply gradual car-following control when a safe pass is unavailable."""

        current = self._state()
        gap = self._following_clearance(current)
        closing = np.isfinite(current.time_to_collision)
        must_slow = (
            gap <= self.following_minimum_gap_m
            or current.time_to_collision <= self.following_response_ttc_s
            or (gap <= self.following_response_gap_m and closing)
        )
        if must_slow:
            if action == actions["SLOWER"]:
                return action, None
            return actions["SLOWER"], "smooth_following_brake"

        if action == actions["FASTER"] and gap <= self.following_response_gap_m:
            return actions["IDLE"], "following_gap_hold"
        return action, None

    def _apply_action_guards(
        self,
        action: int,
        *,
        previous_turn_signal: str,
    ) -> tuple[int, str | None]:
        actions = self._action_map()
        lane = int(self.highway.vehicle.lane_index[2])
        target_lane = self._lane_change_target(action, actions, lane)

        if self.maximum_safety_supervisor:
            ego = self.highway.vehicle
            ego.KP_A = self.gentle_acceleration_gain
            current = self._state()
            clearance = self._following_clearance(current)
            if clearance < self.following_minimum_gap_m or (
                current.time_to_collision < self.shield_ttc_s
            ):
                ego.target_speed = max(0.0, float(ego.speed) - 4.0)
                return actions["IDLE"], "maximum_emergency_brake"
            _ahead, behind, _front_ttc, rear_ttc = self._lane_safety(lane)
            rear_clearance = (
                max(behind - self.assumed_car_length_m, 0.0)
                if np.isfinite(behind)
                else float("inf")
            )
            rear_collision_threat = (
                rear_clearance < self.following_minimum_gap_m
                or rear_ttc < self.shield_ttc_s
            )
            clear_escape_path_ahead = (
                clearance >= self.following_response_gap_m
                and current.time_to_collision
                >= self.following_response_ttc_s
            )
            if rear_collision_threat and clear_escape_path_ahead:
                # A fast-closing rear vehicle is the one exception to the
                # gentle positive-acceleration gain. The front-clearance check
                # prevents this escape response from accelerating into traffic.
                ego.KP_A = self.rear_escape_acceleration_gain
                return actions["FASTER"], "rear_collision_escape"
            traffic_opportunity = self._traffic_opportunity(current)
            current_lane_blocked = bool(
                traffic_opportunity["current_lane_blocked"]
            )
            if target_lane is None and not current_lane_blocked:
                if (
                    current.speed < self.minimum_success_speed_mps
                    and action != actions["FASTER"]
                ):
                    return actions["FASTER"], "open_road_speed_recovery"
                if action == actions["SLOWER"]:
                    return actions["IDLE"], "unnecessary_brake_rejected"

        if self.adaptive_speed_assist:
            current = self._state()
            approaching_hazard = (
                current.nearest_ahead_gap < self.anticipatory_gap_m
                or current.time_to_collision < self.anticipatory_ttc_s
            )
            if approaching_hazard and current.speed > self.recovery_speed_mps - 0.5:
                return actions["SLOWER"], "anticipatory_brake"
            lane_is_clear = (
                current.nearest_ahead_gap > self.recovery_gap_m
                and current.time_to_collision > self.recovery_ttc_s
            )
            if lane_is_clear and current.speed < self.recovery_speed_mps - 0.5:
                return actions["FASTER"], "traffic_clear_accelerate"

        if self.require_signal_before_lane_change and target_lane is not None:
            required_signal = (
                "left" if action == actions["LANE_LEFT"] else "right"
            )
            if previous_turn_signal != required_signal:
                return actions["IDLE"], "signal_lead_in"

        if self.necessary_lane_changes_only and target_lane is not None:
            guarded_action, reason = self._disciplined_lane_change_guard(action, actions)
            if reason is None and guarded_action == action:
                return action, None
            if self.smooth_following:
                following_action, following_reason = self._smooth_following_guard(
                    guarded_action,
                    actions,
                )
                if following_reason is not None:
                    return following_action, following_reason
            return guarded_action, reason

        if self.smooth_following:
            guarded_action, reason = self._smooth_following_guard(action, actions)
            if reason is not None:
                return guarded_action, reason
            action = guarded_action

        if not self.safety_shield:
            return action, None

        current = self._state()
        if current.time_to_collision < self.shield_ttc_s:
            return actions["SLOWER"], "emergency_brake"

        lane_count = int(self.highway.config["lanes_count"])
        if target_lane is None:
            return action, None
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
            # Cut to the next roadside camera before the ego leaves the frame.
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
        """Render from either the original ego camera or a road-fixed camera."""

        if self.render_camera != "roadside":
            return self.env.render()
        if self.highway.viewer is None:
            # The first call constructs HighwayEnv's viewer; its ego-centered
            # frame is discarded before the road-fixed anchor is applied.
            self.env.render()
        self._update_roadside_camera()
        return self.env.render()

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        requested_action = int(action)
        previous_turn_signal = self.turn_signal
        actions = self._action_map()
        self._update_turn_signal(requested_action, actions)
        effective_action, shield_reason = self._apply_action_guards(
            requested_action,
            previous_turn_signal=previous_turn_signal,
        )
        observation, _native_reward, terminated, truncated, info = self.env.step(
            effective_action
        )
        if self._lane_change_cooldown_remaining > 0:
            self._lane_change_cooldown_remaining -= 1
        current = self._state()
        previous = self._previous_state or current
        dt = 1.0 / self.policy_frequency
        traffic_opportunity = self._traffic_opportunity(current)
        traffic_limited = bool(traffic_opportunity["traffic_limited"])

        progress_score = np.clip(
            (current.x - previous.x) / max(self.target_speed_mps * dt, 0.01),
            -1.0,
            1.5,
        )
        flow_target_speed = float(traffic_opportunity["flow_target_speed_mps"])
        safe_speed_score = np.clip(
            1.0 - abs(current.speed - flow_target_speed) / self.target_speed_mps,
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
        speed_deficit = (
            0.0
            if traffic_limited
            else max(self.target_speed_mps - current.speed, 0.0)
            / self.target_speed_mps
        )
        acceleration = (current.speed - previous.speed) / dt
        hard_braking = acceleration <= self.hard_brake_mps2
        speed_opportunity = bool(traffic_opportunity["speed_opportunity"])
        speed_opportunity_met = bool(
            traffic_opportunity["speed_opportunity_met"]
        )
        prospective_speed_opportunities = (
            self.episode_metrics.speed_opportunity_steps
            + int(speed_opportunity)
        )
        prospective_speed_opportunities_met = (
            self.episode_metrics.speed_opportunity_met_steps
            + int(speed_opportunity and speed_opportunity_met)
        )
        opportunity_compliance = (
            prospective_speed_opportunities_met
            / prospective_speed_opportunities
            if prospective_speed_opportunities
            else 1.0
        )
        completion_speed_requirement_met = (
            self.minimum_success_speed_mps <= 0
            or opportunity_compliance
            >= self.minimum_speed_opportunity_compliance
        )
        completion = (
            truncated
            and not collision
            and completion_speed_requirement_met
        )

        components = {
            "progress": float(progress_score),
            "safe_speed": float(safe_speed_score),
            "speed_deficit": float(speed_deficit),
            "safe_overtake": float(safe_overtake),
            "collision": float(collision),
            "near_collision": float(current.near_collision),
            "unsafe_lane_change": float(unsafe_lane_change),
            "hard_braking": float(hard_braking),
            "overspeed": float(overspeed),
            "supervisor_intervention": float(shield_reason is not None),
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
            - weights.hard_braking * components["hard_braking"]
            - weights.overspeed * components["overspeed"]
            - weights.supervisor_intervention
            * components["supervisor_intervention"]
            + weights.completion_bonus * components["completion"]
        )

        metrics = self.episode_metrics
        metrics.return_value += float(reward)
        metrics.steps += 1
        metrics.speed_sum += current.speed
        metrics.lane_changes += int(lane_change)
        metrics.unsafe_lane_changes += int(unsafe_lane_change)
        metrics.near_collisions += int(
            current.near_collision and not self._previous_near_collision
        )
        metrics.hard_brakes += int(hard_braking)
        background_vehicles = [
            vehicle
            for vehicle in self.highway.road.vehicles
            if vehicle is not self.highway.vehicle
        ]
        for vehicle in background_vehicles:
            vehicle_id = id(vehicle)
            lane = int(vehicle.lane_index[2])
            previous_lane = self._background_vehicle_lanes.get(vehicle_id, lane)
            metrics.background_lane_changes += int(lane != previous_lane)
            self._background_vehicle_lanes[vehicle_id] = lane
        background_hard_brake_events = sum(
            int(getattr(vehicle, "random_hard_brake_events", 0))
            for vehicle in background_vehicles
        )
        metrics.background_hard_brakes += max(
            0,
            background_hard_brake_events - self._background_hard_brake_events,
        )
        self._background_hard_brake_events = background_hard_brake_events
        following_clearance = self._following_clearance(current)
        if np.isfinite(following_clearance):
            metrics.minimum_following_gap_m = min(
                metrics.minimum_following_gap_m,
                following_clearance,
            )
        following_gap_violation = (
            following_clearance < self.following_minimum_gap_m
        )
        metrics.following_gap_violations += int(
            following_gap_violation
            and not self._previous_following_gap_violation
        )
        metrics.shield_interventions += int(shield_reason is not None)
        dangerous_intervention = (
            shield_reason in DANGEROUS_SUPERVISOR_REASONS
        )
        metrics.dangerous_supervisor_interventions += int(
            dangerous_intervention
        )
        metrics.routine_supervisor_interventions += int(
            shield_reason is not None and not dangerous_intervention
        )
        metrics.traffic_limited_steps += int(traffic_limited)
        metrics.speed_opportunity_steps += int(speed_opportunity)
        metrics.speed_opportunity_met_steps += int(
            speed_opportunity and speed_opportunity_met
        )
        metrics.avoidable_slow_steps += int(
            speed_opportunity and not speed_opportunity_met
        )
        metrics.collision = metrics.collision or collision

        info = dict(info)
        info["riskdrive"] = serializable_state(current)
        info["reward_components"] = components
        info["riskdrive_reward"] = float(reward)
        info["safety_shield"] = {
            "enabled": (
                self.safety_shield
                or self.necessary_lane_changes_only
                or self.smooth_following
                or self.maximum_safety_supervisor
            ),
            "intervened": shield_reason is not None,
            "dangerous_intervention": dangerous_intervention,
            "reason": shield_reason,
            "requested_action": requested_action,
            "effective_action": effective_action,
        }
        info["lane_change_guard"] = {
            "enabled": self.necessary_lane_changes_only,
            "disciplined": self.necessary_lane_changes_only,
            "cooldown_remaining": self._lane_change_cooldown_remaining,
            "return_lane": self._lane_change_return_lane,
            "strategy": self.lane_change_strategy,
        }
        info["following_controller"] = {
            "enabled": self.smooth_following,
            "assumed_car_length_m": self.assumed_car_length_m,
            "response_gap_m": self.following_response_gap_m,
            "target_gap_m": self.following_target_gap_m,
            "minimum_gap_m": self.following_minimum_gap_m,
            "response_ttc_s": self.following_response_ttc_s,
            "normal_target_speed_step_mps": self.target_speed_step_mps,
            "normal_acceleration_gain": self.gentle_acceleration_gain,
            "rear_escape_acceleration_gain": (
                self.rear_escape_acceleration_gain
            ),
        }
        info["maximum_safety_supervisor"] = {
            "enabled": self.maximum_safety_supervisor,
            "collision_avoidance_is_guaranteed": False,
            "emergency_trigger_gap_m": self.following_minimum_gap_m,
            "minimum_buffer_m": self.following_minimum_gap_m,
            "emergency_ttc_s": self.shield_ttc_s,
            "requires_request_only_lane_changes": self.necessary_lane_changes_only,
        }
        info["traffic_opportunity"] = traffic_opportunity
        info["background_traffic"] = {
            "randomized": self.randomize_background_traffic,
            "intensity": self.background_traffic_intensity,
            "overload": self.background_vehicle_overload,
            "vehicle_count": len(background_vehicles),
            "initial_vehicles_ahead": (
                metrics.initial_background_vehicles_ahead
            ),
            "initial_vehicles_behind": (
                metrics.initial_background_vehicles_behind
            ),
            "initial_rear_catchup_vehicles": (
                metrics.initial_rear_catchup_vehicles
            ),
            "surrounds_ego": self.surround_ego_with_traffic,
            "lane_changes": metrics.background_lane_changes,
            "hard_brakes": metrics.background_hard_brakes,
        }
        info["turn_signal"] = {
            "direction": self.turn_signal,
            "left": self.turn_signal == "left",
            "right": self.turn_signal == "right",
            "steps_remaining": self._turn_signal_steps_remaining,
            "lead_in_required": self.require_signal_before_lane_change,
        }
        if terminated or truncated:
            episode_metrics = metrics.to_dict(
                self.policy_frequency,
                horizon_completed=bool(truncated),
                minimum_success_speed_mps=self.minimum_success_speed_mps,
                minimum_speed_opportunity_compliance=(
                    self.minimum_speed_opportunity_compliance
                ),
            )
            episode_metrics["terminated_early"] = bool(terminated and not truncated)
            info["episode_metrics"] = episode_metrics

        self._previous_state = current
        self._previous_near_collision = current.near_collision
        self._previous_following_gap_violation = following_gap_violation
        return observation, float(reward), terminated, truncated, info


class LaneSafetyObservationWrapper(gym.ObservationWrapper):
    """Expose explicit front/rear gaps and closing speeds for every lane."""

    def __init__(
        self,
        env: RiskDriveWrapper,
        max_gap_m: float = 100.0,
        *,
        include_turn_signals: bool = False,
    ) -> None:
        super().__init__(env)
        self.max_gap_m = max_gap_m
        self.include_turn_signals = include_turn_signals
        observation_size = (
            SIGNAL_AWARE_OBSERVATION_SIZE
            if include_turn_signals
            else LANE_SAFETY_OBSERVATION_SIZE
        )
        self.observation_space = gym.spaces.Box(
            low=np.full(observation_size, -1.0, dtype=np.float32),
            high=np.full(observation_size, 1.0, dtype=np.float32),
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
                for vehicle in highway.road.vehicles:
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
        if self.include_turn_signals:
            features.extend(
                (
                    float(self.riskdrive.turn_signal == "left"),
                    float(self.riskdrive.turn_signal == "right"),
                )
            )
        result = np.asarray(features, dtype=np.float32)
        if result.shape != self.observation_space.shape:
            raise RuntimeError(f"Unexpected lane-safety observation shape: {result.shape}")
        return result


def make_env(
    scenario: str | TrafficScenario = "moderate",
    reward_profile: str | RewardWeights = "balanced",
    *,
    render_mode: str | None = None,
    render_camera: str = "ego",
    observation_mode: str = "kinematics",
    safety_shield: bool = False,
    randomize_background_traffic: bool = False,
    background_traffic_intensity: float = 1.0,
    background_vehicle_overload: bool = False,
    background_vehicle_count: int | None = None,
    maximum_safety_supervisor: bool = False,
    necessary_lane_changes_only: bool = False,
    smooth_following: bool = False,
    lane_change_strategy: str = "last_resort",
    policy_frequency_hz: int | None = None,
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
    if observation_mode not in OBSERVATION_MODES:
        raise ValueError(f"observation_mode must be one of {OBSERVATION_MODES}")
    config = highway_config(scenario_config)
    if policy_frequency_hz is not None:
        simulation_frequency = int(config["simulation_frequency"])
        if (
            policy_frequency_hz < 1
            or simulation_frequency % policy_frequency_hz != 0
        ):
            raise ValueError(
                "policy_frequency_hz must be a positive divisor of "
                f"simulation_frequency ({simulation_frequency})"
            )
        config["policy_frequency"] = policy_frequency_hz
    if background_vehicle_count is not None:
        if background_vehicle_count < 1:
            raise ValueError("background_vehicle_count must be positive")
        config["vehicles_count"] = int(background_vehicle_count)
    if background_vehicle_overload:
        if background_vehicle_count is None:
            config["vehicles_count"] = max(
                int(config["vehicles_count"]),
                OVERLOAD_BACKGROUND_VEHICLES,
            )
        config["vehicles_density"] = max(
            float(config["vehicles_density"]),
            OVERLOAD_VEHICLE_DENSITY,
        )
    if randomize_background_traffic:
        config["other_vehicles_type"] = "riskdrive.traffic.RandomTrafficVehicle"
    effective_safety_shield = safety_shield or maximum_safety_supervisor
    effective_lane_guard = (
        necessary_lane_changes_only or maximum_safety_supervisor
    )
    effective_following = smooth_following or maximum_safety_supervisor
    if effective_following:
        # A 0.8 m/s speed grid keeps ordinary acceleration and braking gradual.
        # The saved DQN action space remains unchanged at five actions.
        config["action"]["target_speeds"] = np.linspace(
            0.0,
            32.0,
            41,
        ).tolist()
    default_minimum_success_speed_ratio = (
        0.70 if weights.completion_bonus > 0 else 0.0
    )
    if render_mode == "rgb_array":
        config["offscreen_rendering"] = True
        config["screen_width"] = 1280
        config["screen_height"] = 520
        config["scaling"] = 6.5
    base_env = gym.make(
        "highway-fast-v0",
        config=config,
        render_mode=render_mode,
    )
    wrapped = RiskDriveWrapper(
        base_env,
        reward_weights=weights,
        target_speed_mps=scenario_config.target_speed_mps,
        traffic_speed_range_mps=scenario_config.traffic_speed_range_mps,
        render_camera=render_camera,
        minimum_success_speed_ratio=(
            scenario_config.minimum_success_speed_ratio
            if scenario_config.minimum_success_speed_ratio is not None
            else default_minimum_success_speed_ratio
        ),
        safety_shield=effective_safety_shield,
        randomize_background_traffic=randomize_background_traffic,
        background_traffic_intensity=background_traffic_intensity,
        background_vehicle_overload=background_vehicle_overload,
        maximum_safety_supervisor=maximum_safety_supervisor,
        necessary_lane_changes_only=effective_lane_guard,
        smooth_following=effective_following,
        shield_gap_m=18.0 if maximum_safety_supervisor else 12.0,
        shield_ttc_s=4.0 if maximum_safety_supervisor else 2.5,
        following_response_gap_m=20.0 if maximum_safety_supervisor else 15.0,
        following_target_gap_m=7.5,
        following_minimum_gap_m=5.0,
        following_response_ttc_s=6.0 if maximum_safety_supervisor else 4.0,
        lane_change_front_clearance_m=30.0
        if maximum_safety_supervisor
        else 25.0,
        lane_change_rear_clearance_m=25.0
        if maximum_safety_supervisor
        else 18.0,
        lane_change_target_ttc_s=6.0
        if maximum_safety_supervisor
        else 4.0,
        lane_change_need_gap_m=30.0
        if lane_change_strategy == "fastest_safe_route"
        else (18.0 if maximum_safety_supervisor else 20.0),
        gentle_acceleration_gain=1.0,
        target_speed_step_mps=0.8,
        rear_escape_acceleration_gain=1.0 / 0.6,
        surround_ego_with_traffic=(
            randomize_background_traffic or maximum_safety_supervisor
        ),
        initial_rear_gap_m=30.0,
        rear_vehicle_spacing_m=25.0,
        lane_change_strategy=lane_change_strategy,
        require_signal_before_lane_change=observation_mode == "lane_safety_signals",
        adaptive_speed_assist=scenario_config.adaptive_speed_assist,
    )
    if observation_mode in {"lane_safety", "lane_safety_signals"}:
        return LaneSafetyObservationWrapper(
            wrapped,
            include_turn_signals=observation_mode == "lane_safety_signals",
        )
    return wrapped
