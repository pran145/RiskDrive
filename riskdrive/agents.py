"""Learned-policy adapter and transparent rule-based baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from stable_baselines3 import DQN

from riskdrive.config import (
    LANE_SAFETY_OBSERVATION_SIZE,
    SIGNAL_AWARE_OBSERVATION_SIZE,
)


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

    def action(self, observation: Any, env: Any) -> int:
        del env
        action, _state = self.model.predict(
            observation,
            deterministic=self.deterministic,
        )
        return int(action)

    @property
    def observation_mode(self) -> str:
        """Infer the environment observation mode expected by the saved model."""

        shape = tuple(self.model.observation_space.shape)
        if shape == (SIGNAL_AWARE_OBSERVATION_SIZE,):
            return "lane_safety_signals"
        if shape == (LANE_SAFETY_OBSERVATION_SIZE,):
            return "lane_safety"
        return "kinematics"


class RuleBasedPolicy:
    """Simple gap-acceptance controller used as a non-learning baseline."""

    def __init__(
        self,
        target_speed_mps: float = 25.0,
        braking_gap_m: float = 18.0,
        lane_change_gap_m: float = 12.0,
        overtaking_gap_m: float = 55.0,
        lane_advantage_m: float = 8.0,
        lane_change_cooldown_steps: int = 15,
    ) -> None:
        self.target_speed_mps = target_speed_mps
        self.braking_gap_m = braking_gap_m
        self.lane_change_gap_m = lane_change_gap_m
        self.overtaking_gap_m = overtaking_gap_m
        self.lane_advantage_m = lane_advantage_m
        self.lane_change_cooldown_steps = lane_change_cooldown_steps
        self._observed_lane: int | None = None
        self._steps_since_lane_change = lane_change_cooldown_steps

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

        if self._observed_lane is None:
            self._observed_lane = lane
        elif lane != self._observed_lane:
            self._observed_lane = lane
            self._steps_since_lane_change = 0
        else:
            self._steps_since_lane_change += 1

        can_change_lane = (
            self._steps_since_lane_change >= self.lane_change_cooldown_steps
        )
        if front_gap < self.overtaking_gap_m and can_change_lane:
            candidates: list[tuple[float, str]] = []
            if lane > 0:
                ahead, behind = self._lane_gaps(highway, lane - 1)
                if (
                    min(ahead, behind) > self.lane_change_gap_m
                    and ahead > front_gap + self.lane_advantage_m
                ):
                    candidates.append((ahead, "LANE_LEFT"))
            if lane < lane_count - 1:
                ahead, behind = self._lane_gaps(highway, lane + 1)
                if (
                    min(ahead, behind) > self.lane_change_gap_m
                    and ahead > front_gap + self.lane_advantage_m
                ):
                    candidates.append((ahead, "LANE_RIGHT"))
            if candidates:
                _gap, action_name = max(candidates)
                self._steps_since_lane_change = 0
                return actions[action_name]

        if front_gap < self.braking_gap_m:
            return actions["SLOWER"]

        if float(ego.speed) < self.target_speed_mps - 1.0:
            return actions["FASTER"]
        if float(ego.speed) > self.target_speed_mps + 1.0:
            return actions["SLOWER"]
        return actions["IDLE"]
