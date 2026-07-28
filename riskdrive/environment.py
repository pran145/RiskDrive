"""Environment factory and custom RiskDrive reward wrapper."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import highway_env  # noqa: F401  # Import registers HighwayEnv environments.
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
from riskdrive.metrics import (
    DrivingState,
    EpisodeMetrics,
    observe_driving_state,
    serializable_state,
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
        safety_shield: bool = False,
        shield_gap_m: float = 12.0,
        shield_ttc_s: float = 2.5,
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
        self._lane_change_cooldown_remaining = 0
        self._lane_change_return_lane: int | None = None
        self.episode_metrics = EpisodeMetrics()
        self._previous_state: DrivingState | None = None
        self._previous_near_collision = False
        self._previous_following_gap_violation = False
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

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        self._initialize_same_direction_traffic()
        if self.traffic_speed_range_mps is not None:
            observation = self.highway.observation_type.observe()
        self.episode_metrics = EpisodeMetrics()
        self._roadside_origin_x = None
        self._roadside_center_y = None
        self._roadside_anchor = None
        self._lane_change_cooldown_remaining = 0
        self._lane_change_return_lane = None
        self._previous_state = self._state()
        self._previous_near_collision = self._previous_state.near_collision
        self._previous_following_gap_violation = (
            self._following_clearance(self._previous_state)
            < self.following_minimum_gap_m
        )
        info = dict(info)
        info["riskdrive"] = serializable_state(self._previous_state)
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

        current_ahead, _current_behind, current_front_ttc, _current_rear_ttc = (
            self._lane_safety(lane)
        )
        lead_speed = self._front_vehicle_speed(lane)
        slower_lead = (
            current_ahead <= self.lane_change_need_gap_m
            and lead_speed <= self.target_speed_mps - self.slow_lead_margin_mps
            and lead_speed < float(self.highway.vehicle.speed) - 0.5
        )
        lane_is_blocked = (
            current_ahead <= self.lane_change_need_gap_m
            and (
                current_front_ttc <= self.lane_change_need_ttc_s
                or current_ahead <= self.near_gap_m * 1.5
                or slower_lead
            )
        )
        if not lane_is_blocked:
            return actions["IDLE"], "lane_change_not_necessary"

        if not target_is_safe:
            return actions["SLOWER"], "lane_change_target_unsafe"
        if ahead < current_ahead + self.lane_change_advantage_m:
            return actions["SLOWER"], "lane_change_no_clear_advantage"

        self._lane_change_return_lane = lane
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

    def _apply_action_guards(self, action: int) -> tuple[int, str | None]:
        actions = self._action_map()
        lane = int(self.highway.vehicle.lane_index[2])
        target_lane = self._lane_change_target(action, actions, lane)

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
        effective_action, shield_reason = self._apply_action_guards(requested_action)
        observation, _native_reward, terminated, truncated, info = self.env.step(
            effective_action
        )
        if self._lane_change_cooldown_remaining > 0:
            self._lane_change_cooldown_remaining -= 1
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
        average_speed = (
            self.episode_metrics.speed_sum + current.speed
        ) / (self.episode_metrics.steps + 1)
        completion = (
            truncated
            and not collision
            and average_speed >= self.minimum_success_speed_mps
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
            ),
            "intervened": shield_reason is not None,
            "reason": shield_reason,
            "requested_action": requested_action,
            "effective_action": effective_action,
        }
        info["lane_change_guard"] = {
            "enabled": self.necessary_lane_changes_only,
            "disciplined": self.necessary_lane_changes_only,
            "cooldown_remaining": self._lane_change_cooldown_remaining,
            "return_lane": self._lane_change_return_lane,
        }
        info["following_controller"] = {
            "enabled": self.smooth_following,
            "assumed_car_length_m": self.assumed_car_length_m,
            "response_gap_m": self.following_response_gap_m,
            "target_gap_m": self.following_target_gap_m,
            "minimum_gap_m": self.following_minimum_gap_m,
            "response_ttc_s": self.following_response_ttc_s,
        }
        if terminated or truncated:
            episode_metrics = metrics.to_dict(
                self.policy_frequency,
                horizon_completed=bool(truncated),
                minimum_success_speed_mps=self.minimum_success_speed_mps,
            )
            episode_metrics["terminated_early"] = bool(terminated and not truncated)
            info["episode_metrics"] = episode_metrics

        self._previous_state = current
        self._previous_near_collision = current.near_collision
        self._previous_following_gap_violation = following_gap_violation
        return observation, float(reward), terminated, truncated, info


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
        result = np.asarray(features, dtype=np.float32)
        if result.shape != (LANE_SAFETY_OBSERVATION_SIZE,):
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
    necessary_lane_changes_only: bool = False,
    smooth_following: bool = False,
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
    if smooth_following:
        # A 1 m/s speed grid keeps each high-level SLOWER command gradual.
        # The saved DQN action space remains unchanged at five actions.
        config["action"]["target_speeds"] = [
            float(speed) for speed in range(0, 33)
        ]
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
        smooth_following=smooth_following,
    )
    if observation_mode == "lane_safety":
        return LaneSafetyObservationWrapper(wrapped)
    return wrapped
