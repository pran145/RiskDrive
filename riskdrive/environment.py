"""Environment factory and custom RiskDrive reward wrapper."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import highway_env  # noqa: F401  # Import registers HighwayEnv environments.
import numpy as np

from riskdrive.config import (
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


class RiskDriveWrapper(gym.Wrapper):
    """Replace the built-in reward and attach interpretable safety telemetry."""

    def __init__(
        self,
        env: gym.Env,
        *,
        reward_weights: RewardWeights,
        target_speed_mps: float,
        traffic_speed_range_mps: tuple[float, float] | None = None,
        near_gap_m: float = 8.0,
        near_ttc_s: float = 2.0,
        hard_brake_mps2: float = -4.0,
        passing_gap_m: float = 45.0,
    ) -> None:
        super().__init__(env)
        self.reward_weights = reward_weights
        self.target_speed_mps = target_speed_mps
        self.traffic_speed_range_mps = traffic_speed_range_mps
        self.near_gap_m = near_gap_m
        self.near_ttc_s = near_ttc_s
        self.hard_brake_mps2 = hard_brake_mps2
        self.passing_gap_m = passing_gap_m
        self.episode_metrics = EpisodeMetrics()
        self._previous_state: DrivingState | None = None
        self._previous_near_collision = False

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
        self._previous_state = self._state()
        self._previous_near_collision = self._previous_state.near_collision
        info = dict(info)
        info["riskdrive"] = serializable_state(self._previous_state)
        return observation, info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        observation, _native_reward, terminated, truncated, info = self.env.step(action)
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
        metrics.collision = metrics.collision or collision

        info = dict(info)
        info["riskdrive"] = serializable_state(current)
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
        return observation, float(reward), terminated, truncated, info


def make_env(
    scenario: str | TrafficScenario = "moderate",
    reward_profile: str | RewardWeights = "balanced",
    *,
    render_mode: str | None = None,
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
    base_env = gym.make(
        "highway-fast-v0",
        config=highway_config(scenario_config),
        render_mode=render_mode,
    )
    return RiskDriveWrapper(
        base_env,
        reward_weights=weights,
        target_speed_mps=scenario_config.target_speed_mps,
        traffic_speed_range_mps=scenario_config.traffic_speed_range_mps,
    )
