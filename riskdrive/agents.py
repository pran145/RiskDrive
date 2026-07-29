"""Learned-policy adapter and transparent rule-based baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from stable_baselines3 import DQN

from riskdrive.config import (
    LANE_SAFETY_OBSERVATION_SIZE,
    SIGNAL_AWARE_OBSERVATION_SIZE,
)

LANE_CHANGE_STRATEGIES: tuple[str, ...] = (
    "last_resort",
    "fastest_safe_route",
    "manual",
)
MANUAL_LANE_DIRECTIONS: tuple[str, ...] = ("left", "keep", "right")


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


class LaneStrategyPolicy:
    """Dashboard policy adapter for safe automatic or manual lane requests."""

    def __init__(
        self,
        policy: DrivingPolicy,
        *,
        strategy: str = "last_resort",
        manual_direction: str = "keep",
        passing_trigger_gap_m: float = 30.0,
        target_front_gap_m: float = 30.0,
        target_rear_gap_m: float = 25.0,
        target_ttc_s: float = 6.0,
        lane_advantage_m: float = 5.0,
    ) -> None:
        if strategy not in LANE_CHANGE_STRATEGIES:
            raise ValueError(
                f"strategy must be one of {LANE_CHANGE_STRATEGIES}"
            )
        if manual_direction not in MANUAL_LANE_DIRECTIONS:
            raise ValueError(
                f"manual_direction must be one of {MANUAL_LANE_DIRECTIONS}"
            )
        self.policy = policy
        self.strategy = strategy
        self.manual_direction = manual_direction
        self.passing_trigger_gap_m = passing_trigger_gap_m
        self.target_front_gap_m = target_front_gap_m
        self.target_rear_gap_m = target_rear_gap_m
        self.target_ttc_s = target_ttc_s
        self.lane_advantage_m = lane_advantage_m
        self._manual_start_lane: int | None = None
        self._manual_request_completed = False

    @property
    def observation_mode(self) -> str:
        return str(getattr(self.policy, "observation_mode", "kinematics"))

    @staticmethod
    def _lane(vehicle: Any) -> int:
        return int(vehicle.lane_index[2])

    @staticmethod
    def _action_map(highway: Any) -> dict[str, int]:
        mapping = getattr(highway.action_type, "actions_indexes", None)
        if mapping is None:
            mapping = {
                "LANE_LEFT": 0,
                "IDLE": 1,
                "LANE_RIGHT": 2,
                "FASTER": 3,
                "SLOWER": 4,
            }
        return {str(name): int(value) for name, value in mapping.items()}

    def _lane_safety(
        self,
        highway: Any,
        lane: int,
    ) -> tuple[float, float, float, float]:
        ego = highway.vehicle
        ahead = behind = front_ttc = rear_ttc = float("inf")
        for vehicle in highway.road.vehicles:
            if vehicle is ego or self._lane(vehicle) != lane:
                continue
            gap = float(vehicle.position[0] - ego.position[0])
            if gap >= 0:
                ahead = min(ahead, gap)
                closing_speed = float(ego.speed - vehicle.speed)
                if closing_speed > 0.01:
                    front_ttc = min(front_ttc, gap / closing_speed)
            else:
                rear_gap = abs(gap)
                behind = min(behind, rear_gap)
                closing_speed = float(vehicle.speed - ego.speed)
                if closing_speed > 0.01:
                    rear_ttc = min(rear_ttc, rear_gap / closing_speed)
        return ahead, behind, front_ttc, rear_ttc

    def _target_is_safe(
        self,
        highway: Any,
        lane: int,
    ) -> tuple[bool, float]:
        ahead, behind, front_ttc, rear_ttc = self._lane_safety(highway, lane)
        return (
            ahead >= self.target_front_gap_m
            and behind >= self.target_rear_gap_m
            and front_ttc >= self.target_ttc_s
            and rear_ttc >= self.target_ttc_s,
            ahead,
        )

    @staticmethod
    def _suppress_lane_action(
        action: int,
        actions: dict[str, int],
    ) -> int:
        if action in (actions["LANE_LEFT"], actions["LANE_RIGHT"]):
            return actions["IDLE"]
        return action

    def _fastest_safe_action(
        self,
        highway: Any,
        base_action: int,
        actions: dict[str, int],
    ) -> int:
        ego_lane = self._lane(highway.vehicle)
        lane_count = int(highway.config["lanes_count"])
        current_ahead, _behind, _front_ttc, _rear_ttc = self._lane_safety(
            highway,
            ego_lane,
        )
        if current_ahead > self.passing_trigger_gap_m:
            return base_action

        candidates: list[tuple[float, int]] = []
        for target_lane, action_name in (
            (ego_lane - 1, "LANE_LEFT"),
            (ego_lane + 1, "LANE_RIGHT"),
        ):
            if not 0 <= target_lane < lane_count:
                continue
            target_is_safe, target_ahead = self._target_is_safe(
                highway,
                target_lane,
            )
            if (
                target_is_safe
                and target_ahead
                >= current_ahead + self.lane_advantage_m
            ):
                candidates.append((target_ahead, actions[action_name]))
        if candidates:
            _best_gap, best_action = max(candidates, key=lambda item: item[0])
            return best_action
        return base_action

    def _manual_action(
        self,
        highway: Any,
        base_action: int,
        actions: dict[str, int],
    ) -> int:
        ego_lane = self._lane(highway.vehicle)
        if self._manual_start_lane is None:
            self._manual_start_lane = ego_lane
        elif ego_lane != self._manual_start_lane:
            self._manual_request_completed = True

        if (
            self.manual_direction == "keep"
            or self._manual_request_completed
        ):
            return self._suppress_lane_action(base_action, actions)

        lane_delta = -1 if self.manual_direction == "left" else 1
        target_lane = ego_lane + lane_delta
        lane_count = int(highway.config["lanes_count"])
        if not 0 <= target_lane < lane_count:
            return self._suppress_lane_action(base_action, actions)
        target_is_safe, _target_ahead = self._target_is_safe(
            highway,
            target_lane,
        )
        if target_is_safe:
            return actions[
                "LANE_LEFT"
                if self.manual_direction == "left"
                else "LANE_RIGHT"
            ]
        return self._suppress_lane_action(base_action, actions)

    def action(self, observation: Any, env: Any) -> int:
        base_action = int(self.policy.action(observation, env))
        highway = env.unwrapped
        actions = self._action_map(highway)
        if self.strategy == "fastest_safe_route":
            return self._fastest_safe_action(
                highway,
                base_action,
                actions,
            )
        if self.strategy == "manual":
            return self._manual_action(
                highway,
                base_action,
                actions,
            )
        return base_action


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
