"""Visual replay helpers for the isolated learned merge policy."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from math import inf
from typing import Any

import numpy as np

from riskdrive.merge.control import MergePhase
from riskdrive.merge.environment import MergeTrafficEnv
from riskdrive.merge.observation import MergeObservationType
from riskdrive.merge.traffic import MERGE_TRAFFIC_LEVELS


@dataclass(frozen=True)
class MergeReplayResult:
    """Human-readable metrics collected during one model replay."""

    traffic_level: str
    seed: int
    success: bool
    crashed: bool
    final_phase: str
    terminal_reason: str
    steps: int
    duration_s: float
    episode_return: float
    final_x_m: float
    signal_started_at_s: float | None
    merge_committed_at_s: float | None
    minimum_front_ttc_s: float | None
    minimum_rear_ttc_s: float | None
    requested_actions: tuple[tuple[str, int], ...]
    applied_actions: tuple[tuple[str, int], ...]

    def flat(self) -> dict[str, object]:
        values = asdict(self)
        values["requested_actions"] = ", ".join(
            f"{action}: {count}" for action, count in self.requested_actions
        )
        values["applied_actions"] = ", ".join(
            f"{action}: {count}" for action, count in self.applied_actions
        )
        return values


def run_merge_model_replay(
    model: Any,
    *,
    traffic_level: str,
    seed: int,
    capture_frames: bool = True,
) -> tuple[MergeReplayResult, list[np.ndarray]]:
    """Run a deterministic learned policy and optionally capture RGB frames."""

    if traffic_level not in MERGE_TRAFFIC_LEVELS:
        options = ", ".join(MERGE_TRAFFIC_LEVELS)
        raise ValueError(
            f"Unknown merge traffic level {traffic_level!r}; choose {options}."
        )
    observation_shape = tuple(
        int(size) for size in model.observation_space.shape
    )
    if observation_shape not in {(34,), (42,)}:
        raise ValueError(
            "Merge replay requires a model with observation shape "
            "(34,) or (42,), "
            f"received {observation_shape}."
        )
    observation_version = "v2" if observation_shape == (42,) else "v1"

    env = MergeTrafficEnv(
        {
            "traffic_level": traffic_level,
            "training_reward_enabled": True,
            "duration": 45,
            "merge_observation_version": observation_version,
        },
        render_mode="rgb_array" if capture_frames else None,
    )
    frames: list[np.ndarray] = []
    requested_actions: Counter[str] = Counter()
    applied_actions: Counter[str] = Counter()
    minimum_front_ttc_s = inf
    minimum_rear_ttc_s = inf
    signal_started_at_s: float | None = None
    merge_committed_at_s: float | None = None
    episode_return = 0.0
    steps = 0
    final_info: dict[str, Any] = {}

    try:
        observation, _info = env.reset(seed=seed)
        if capture_frames:
            frames.append(env.render())

        while True:
            action, _state = model.predict(
                observation,
                deterministic=True,
            )
            action_value = int(np.asarray(action).item())
            (
                observation,
                reward,
                terminated,
                truncated,
                final_info,
            ) = env.step(action_value)
            episode_return += float(reward)
            steps += 1

            control = final_info["merge_control"]
            requested_actions[str(control["requested_action"])] += 1
            applied_actions[str(control["applied_action"])] += 1
            if bool(control["signal_on"]) and signal_started_at_s is None:
                signal_started_at_s = float(env.time)
            if (
                bool(control["merge_committed"])
                and merge_committed_at_s is None
            ):
                merge_committed_at_s = float(env.time)

            observation_type = env.observation_type
            if not isinstance(observation_type, MergeObservationType):
                raise RuntimeError(
                    "Merge replay requires MergeObservationType."
                )
            snapshot = observation_type.last_snapshot
            if snapshot is not None:
                if snapshot.front_ttc_s is not None:
                    minimum_front_ttc_s = min(
                        minimum_front_ttc_s,
                        snapshot.front_ttc_s,
                    )
                if snapshot.rear_ttc_s is not None:
                    minimum_rear_ttc_s = min(
                        minimum_rear_ttc_s,
                        snapshot.rear_ttc_s,
                    )

            if capture_frames:
                frames.append(env.render())
            if terminated or truncated:
                break

        phase = env.merge_controller.phase
        terminal_reason = str(
            final_info.get("merge_reward", {}).get(
                "terminal_reason",
                "unknown",
            )
        )
        result = MergeReplayResult(
            traffic_level=traffic_level,
            seed=seed,
            success=phase is MergePhase.COMPLETE
            and not bool(env.vehicle.crashed),
            crashed=bool(env.vehicle.crashed),
            final_phase=phase.value,
            terminal_reason=terminal_reason,
            steps=steps,
            duration_s=float(env.time),
            episode_return=episode_return,
            final_x_m=float(env.vehicle.position[0]),
            signal_started_at_s=signal_started_at_s,
            merge_committed_at_s=merge_committed_at_s,
            minimum_front_ttc_s=(
                None
                if minimum_front_ttc_s == inf
                else minimum_front_ttc_s
            ),
            minimum_rear_ttc_s=(
                None
                if minimum_rear_ttc_s == inf
                else minimum_rear_ttc_s
            ),
            requested_actions=tuple(sorted(requested_actions.items())),
            applied_actions=tuple(sorted(applied_actions.items())),
        )
        return result, frames
    finally:
        env.close()
