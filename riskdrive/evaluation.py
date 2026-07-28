"""Seeded evaluation shared by the CLI, training loop, and dashboard."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

import numpy as np

from riskdrive.agents import DrivingPolicy
from riskdrive.config import RewardWeights, TrafficScenario
from riskdrive.environment import make_env


@dataclass
class EpisodeResult:
    seed: int
    scenario: str
    metrics: dict[str, Any]

    def flat(self) -> dict[str, Any]:
        return {"seed": self.seed, "scenario": self.scenario, **self.metrics}


def run_episode(
    policy: DrivingPolicy,
    *,
    scenario: str | TrafficScenario,
    reward_profile: str | RewardWeights = "balanced",
    seed: int,
    capture_frames: bool = False,
) -> tuple[EpisodeResult, list[np.ndarray]]:
    """Run exactly one episode and return metrics plus optional RGB frames."""

    env = make_env(
        scenario,
        reward_profile,
        render_mode="rgb_array" if capture_frames else None,
        road_observation=not bool(
            getattr(policy, "uses_legacy_observation", False)
        ),
    )
    scenario_name = scenario if isinstance(scenario, str) else scenario.name
    frames: list[np.ndarray] = []
    try:
        observation, _info = env.reset(seed=seed)
        if capture_frames:
            frames.append(env.render())

        terminated = truncated = False
        final_info: dict[str, Any] = {}
        while not (terminated or truncated):
            action = policy.action(observation, env)
            observation, _reward, terminated, truncated, final_info = env.step(action)
            if capture_frames:
                frames.append(env.render())

        metrics = dict(final_info["episode_metrics"])
        metrics["observation_version"] = final_info["observation_version"]
        return EpisodeResult(seed=seed, scenario=scenario_name, metrics=metrics), frames
    finally:
        env.close()


def evaluate_policy(
    policy: DrivingPolicy,
    *,
    scenario: str | TrafficScenario,
    reward_profile: str | RewardWeights = "balanced",
    seeds: Iterable[int],
) -> list[EpisodeResult]:
    return [
        run_episode(
            policy,
            scenario=scenario,
            reward_profile=reward_profile,
            seed=seed,
        )[0]
        for seed in seeds
    ]


def summarize(results: list[EpisodeResult]) -> dict[str, Any]:
    if not results:
        raise ValueError("At least one episode result is required.")

    rows = [result.flat() for result in results]

    def mean(key: str) -> float:
        return float(fmean(float(row[key]) for row in rows))

    def standard_error(key: str) -> float:
        values = [float(row[key]) for row in rows]
        if len(values) < 2:
            return 0.0
        return float(stdev(values) / len(values) ** 0.5)

    return {
        "episodes": len(rows),
        "scenario": results[0].scenario,
        "collision_rate": mean("collision"),
        "success_rate": mean("success"),
        "average_speed_mps": mean("average_speed_mps"),
        "average_speed_standard_error": standard_error("average_speed_mps"),
        "average_completion_time_seconds": mean("duration_seconds"),
        "near_collisions_per_episode": mean("near_collisions"),
        "lane_changes_per_episode": mean("lane_changes"),
        "unsafe_lane_changes_per_episode": mean("unsafe_lane_changes"),
        "lane_change_requests_per_episode": mean("lane_change_requests"),
        "rejected_lane_change_requests_per_episode": mean(
            "rejected_lane_change_requests"
        ),
        "solid_line_requests_per_episode": mean("solid_line_requests"),
        "tunnel_lane_change_requests_per_episode": mean(
            "tunnel_lane_change_requests"
        ),
        "safety_intervention_steps_per_episode": mean(
            "safety_intervention_steps"
        ),
        "emergency_brake_steps_per_episode": mean("emergency_brake_steps"),
        "emergency_steers_per_episode": mean("emergency_steers"),
        "hard_brakes_per_episode": mean("hard_brakes"),
        "average_return": mean("return"),
    }


def save_results(
    results: list[EpisodeResult],
    output_prefix: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write both episode-level CSV and summarized JSON outputs."""

    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = prefix.with_suffix(".csv")
    json_path = prefix.with_suffix(".json")

    rows = [result.flat() for result in results]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "summary": summarize(results),
        "metadata": metadata or {},
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    return csv_path, json_path
