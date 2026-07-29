"""Current-state-only rule baseline for the isolated merge scenario."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from math import inf

from riskdrive.merge.control import MergePhase
from riskdrive.merge.environment import MergeTrafficEnv
from riskdrive.merge.observation import (
    MergeObservationSnapshot,
    MergeObservationType,
)
from riskdrive.merge.traffic import MERGE_CURRICULUM_LEVELS


@dataclass(frozen=True)
class MergeRulePolicyConfig:
    """Thresholds used by the transparent non-learning reference driver."""

    signal_distance_m: float = 140.0
    speed_tolerance_mps: float = 1.5
    urgent_front_ttc_s: float = 5.0
    fast_rear_closing_mps: float = 2.0
    urgent_rear_ttc_s: float = 5.0


class MergeRuleBasedPolicy:
    """Choose merge actions using only one current observation snapshot."""

    def __init__(self, config: MergeRulePolicyConfig | None = None) -> None:
        self.config = config or MergeRulePolicyConfig()

    def decide(self, snapshot: MergeObservationSnapshot) -> str:
        """Return a DiscreteMetaAction name without reading environment state."""

        if snapshot.merge_phase in {MergePhase.COMPLETE, MergePhase.FAILED}:
            return "IDLE"

        if snapshot.merge_phase in {
            MergePhase.MERGING,
            MergePhase.STABILIZING,
        }:
            return self._speed_action(snapshot)

        if (
            snapshot.on_ramp
            and not snapshot.signal_on
            and snapshot.distance_to_merge_start_m
            <= self.config.signal_distance_m
        ):
            return "LANE_LEFT"

        if (
            snapshot.on_ramp
            and snapshot.merge_allowed
            and snapshot.signal_progress >= 1.0
            and snapshot.gap_acceptable
            and self._ttc_is_safe(
                snapshot.front_ttc_s,
                self.config.urgent_front_ttc_s,
            )
            and self._ttc_is_safe(
                snapshot.rear_ttc_s,
                self.config.urgent_rear_ttc_s,
            )
        ):
            return "LANE_LEFT"

        return self._speed_action(snapshot)

    @staticmethod
    def _ttc_is_safe(value_s: float | None, minimum_s: float) -> bool:
        return value_s is None or value_s > minimum_s

    def _speed_action(self, snapshot: MergeObservationSnapshot) -> str:
        front_urgent = (
            not snapshot.front_gap_sufficient
            or (
                snapshot.front_ttc_s is not None
                and snapshot.front_ttc_s <= self.config.urgent_front_ttc_s
            )
        )
        if front_urgent:
            return "SLOWER"

        rear_closing_fast = (
            snapshot.rear_relative_speed_mps is not None
            and snapshot.rear_relative_speed_mps
            >= self.config.fast_rear_closing_mps
        )
        rear_urgent = (
            not snapshot.rear_gap_sufficient
            or (
                snapshot.rear_ttc_s is not None
                and snapshot.rear_ttc_s <= self.config.urgent_rear_ttc_s
            )
        )
        if snapshot.on_ramp and rear_closing_fast and rear_urgent:
            return "SLOWER"

        if snapshot.speed_error_mps < -self.config.speed_tolerance_mps:
            return "FASTER"
        if snapshot.speed_error_mps > self.config.speed_tolerance_mps:
            return "SLOWER"
        return "IDLE"


@dataclass(frozen=True)
class MergeBaselineResult:
    """Outcome and safety measurements from one deterministic replay."""

    traffic_level: str
    seed: int
    success: bool
    crashed: bool
    final_phase: str
    steps: int
    elapsed_s: float
    final_x_m: float
    minimum_front_ttc_s: float | None
    minimum_rear_ttc_s: float | None
    rejected_actions: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class MergeBaselineSummary:
    """Aggregate result for one traffic level."""

    traffic_level: str
    episodes: int
    successes: int
    crashes: int
    success_rate: float


def run_merge_baseline_episode(
    traffic_level: str,
    seed: int,
    *,
    policy: MergeRuleBasedPolicy | None = None,
    duration_s: float = 45.0,
) -> MergeBaselineResult:
    """Run one seed without enabling or calculating a training reward."""

    env = MergeTrafficEnv(
        {
            "traffic_level": traffic_level,
            "duration": duration_s,
        }
    )
    driver = policy or MergeRuleBasedPolicy()
    minimum_front_ttc_s = inf
    minimum_rear_ttc_s = inf
    rejected_actions: Counter[str] = Counter()
    steps = 0

    try:
        env.reset(seed=seed)
        while True:
            observation_type = env.observation_type
            if not isinstance(observation_type, MergeObservationType):
                raise RuntimeError(
                    "Merge baseline requires MergeObservationType."
                )
            snapshot = observation_type.last_snapshot
            if snapshot is None:
                raise RuntimeError("Merge observation is unavailable.")

            action_name = driver.decide(snapshot)
            action = env.action_type.actions_indexes[action_name]
            _observation, reward, terminated, truncated, info = env.step(
                action
            )
            if reward != 0.0:
                raise RuntimeError(
                    "The baseline must run before training rewards are enabled."
                )
            steps += 1

            latest = observation_type.last_snapshot
            if latest is not None:
                if latest.front_ttc_s is not None:
                    minimum_front_ttc_s = min(
                        minimum_front_ttc_s,
                        latest.front_ttc_s,
                    )
                if latest.rear_ttc_s is not None:
                    minimum_rear_ttc_s = min(
                        minimum_rear_ttc_s,
                        latest.rear_ttc_s,
                    )

            decision = str(info["merge_control"]["decision"])
            if decision != "applied":
                rejected_actions[decision] += 1

            if (
                env.merge_controller.phase is MergePhase.COMPLETE
                or terminated
                or truncated
            ):
                break

        phase = env.merge_controller.phase
        return MergeBaselineResult(
            traffic_level=traffic_level,
            seed=seed,
            success=phase is MergePhase.COMPLETE
            and not bool(env.vehicle.crashed),
            crashed=bool(env.vehicle.crashed),
            final_phase=phase.value,
            steps=steps,
            elapsed_s=float(env.time),
            final_x_m=float(env.vehicle.position[0]),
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
            rejected_actions=tuple(sorted(rejected_actions.items())),
        )
    finally:
        env.close()


def evaluate_merge_baseline(
    seeds: Iterable[int],
    *,
    traffic_levels: Iterable[str] = MERGE_CURRICULUM_LEVELS,
    policy: MergeRuleBasedPolicy | None = None,
) -> tuple[tuple[MergeBaselineResult, ...], tuple[MergeBaselineSummary, ...]]:
    """Replay every requested seed and return per-episode and level metrics."""

    seed_values = tuple(seeds)
    level_values = tuple(traffic_levels)
    results = tuple(
        run_merge_baseline_episode(
            level,
            seed,
            policy=policy,
        )
        for level in level_values
        for seed in seed_values
    )
    summaries = []
    for level in level_values:
        level_results = tuple(
            result for result in results if result.traffic_level == level
        )
        successes = sum(result.success for result in level_results)
        crashes = sum(result.crashed for result in level_results)
        episodes = len(level_results)
        summaries.append(
            MergeBaselineSummary(
                traffic_level=level,
                episodes=episodes,
                successes=successes,
                crashes=crashes,
                success_rate=successes / episodes if episodes else 0.0,
            )
        )
    return results, tuple(summaries)
