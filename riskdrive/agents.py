"""Learned-policy adapter and transparent rule-based baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from stable_baselines3 import DQN

from riskdrive.config import LANE_SAFETY_OBSERVATION_SIZE
from riskdrive.control import LaneChangeDirection
from riskdrive.road_rules import can_cross


class DrivingPolicy(Protocol):
    def action(self, observation: Any, env: Any) -> int:
        """Choose one HighwayEnv discrete meta-action."""


class SB3Policy:
    def __init__(self, model: DQN, deterministic: bool = True) -> None:
        self.model = model
        self.deterministic = deterministic

    @classmethod
    def load(cls, path: str | Path, deterministic: bool = True) -> SB3Policy:
        return cls(DQN.load(str(path)), deterministic=deterministic)

    @property
    def expected_observation_shape(self) -> tuple[int, ...]:
        return tuple(int(size) for size in self.model.observation_space.shape)

    @property
    def uses_legacy_observation(self) -> bool:
        return self.expected_observation_shape == (10, 5)

    @property
    def observation_mode(self) -> str:
        """Infer which environment observation a saved model expects."""

        shape = self.expected_observation_shape
        if shape == (LANE_SAFETY_OBSERVATION_SIZE,):
            return "lane_safety"
        if shape == (10, 5):
            return "kinematics"
        return "road_rules"

    def action(self, observation: Any, env: Any) -> int:
        del env
        action, _state = self.model.predict(
            observation,
            deterministic=self.deterministic,
        )
        return int(action)


class RuleBasedPolicy:
    """Simple gap-acceptance controller used as a non-learning baseline."""

    def __init__(
        self,
        target_speed_mps: float = 25.0,
        braking_gap_m: float = 18.0,
        lane_change_gap_m: float = 12.0,
    ) -> None:
        self.target_speed_mps = target_speed_mps
        self.braking_gap_m = braking_gap_m
        self.lane_change_gap_m = lane_change_gap_m

    @staticmethod
    def _lane(vehicle: Any) -> int:
        return int(vehicle.lane_index[2])

    @staticmethod
    def _action_map(env: Any) -> dict[str, int]:
        action_type = env.unwrapped.action_type
        mapping = getattr(action_type, "actions_indexes", None)
        if mapping is None:
            mapping = {
                "LANE_LEFT": 0,
                "IDLE": 1,
                "LANE_RIGHT": 2,
                "FASTER": 3,
                "SLOWER": 4,
            }
        return {str(key): int(value) for key, value in mapping.items()}

    def _lane_gaps(self, highway: Any, lane: int) -> tuple[float, float]:
        ego = highway.vehicle
        ahead = float("inf")
        behind = float("inf")
        for vehicle in highway.road.vehicles:
            if vehicle is ego or self._lane(vehicle) != lane:
                continue
            gap = float(vehicle.position[0] - ego.position[0])
            if gap >= 0:
                ahead = min(ahead, gap)
            else:
                behind = min(behind, abs(gap))
        return ahead, behind

    def action(self, observation: Any, env: Any) -> int:
        del observation
        highway = env.unwrapped
        ego = highway.vehicle
        lane = self._lane(ego)
        lane_count = int(highway.config["lanes_count"])
        actions = self._action_map(highway)
        front_gap, _ = self._lane_gaps(highway, lane)

        if env.lane_change.active:
            if front_gap < self.braking_gap_m:
                return actions["SLOWER"]
            return actions["IDLE"]

        if front_gap < self.braking_gap_m * 1.8:
            candidates: list[tuple[float, str]] = []
            if lane > 0:
                ahead, behind = self._lane_gaps(highway, lane - 1)
                boundary = highway.boundary_at(
                    float(ego.position[0]),
                    lane,
                    int(LaneChangeDirection.LEFT),
                )
                if (
                    can_cross(boundary)
                    and min(ahead, behind) > self.lane_change_gap_m
                ):
                    candidates.append((ahead, "LANE_LEFT"))
            if lane < lane_count - 1:
                ahead, behind = self._lane_gaps(highway, lane + 1)
                boundary = highway.boundary_at(
                    float(ego.position[0]),
                    lane,
                    int(LaneChangeDirection.RIGHT),
                )
                if (
                    can_cross(boundary)
                    and min(ahead, behind) > self.lane_change_gap_m
                ):
                    candidates.append((ahead, "LANE_RIGHT"))
            if candidates:
                _gap, action_name = max(candidates)
                return actions[action_name]
            return actions["SLOWER"]

        if float(ego.speed) < self.target_speed_mps - 1.0:
            return actions["FASTER"]
        if float(ego.speed) > self.target_speed_mps + 1.0:
            return actions["SLOWER"]
        return actions["IDLE"]
