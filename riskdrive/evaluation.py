"""Seeded evaluation shared by the CLI, training loop, and dashboard."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

import numpy as np

from riskdrive.agents import DrivingPolicy, SB3Policy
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
    render_camera: str = "ego",
    observation_mode: str = "auto",
    safety_shield: bool = False,
    necessary_lane_changes_only: bool = False,
) -> tuple[EpisodeResult, list[np.ndarray]]:
    """Run exactly one episode and return metrics plus optional RGB frames."""

    resolved_observation_mode = (
        policy.observation_mode
        if observation_mode == "auto" and isinstance(policy, SB3Policy)
        else "road_rules"
        if observation_mode == "auto"
        else observation_mode
    )
    env = make_env(
        scenario,
        reward_profile,
        render_mode="rgb_array" if capture_frames else None,
        render_camera=render_camera,
        observation_mode=resolved_observation_mode,
        safety_shield=safety_shield,
        necessary_lane_changes_only=necessary_lane_changes_only,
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
    observation_mode: str = "auto",
    safety_shield: bool = False,
    necessary_lane_changes_only: bool = False,
) -> list[EpisodeResult]:
    return [
        run_episode(
            policy,
            scenario=scenario,
            reward_profile=reward_profile,
            seed=seed,
            observation_mode=observation_mode,
            safety_shield=safety_shield,
            necessary_lane_changes_only=necessary_lane_changes_only,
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

    successes = sum(bool(row["success"]) for row in rows)
    success_lower, success_upper = wilson_interval(successes, len(rows))

    return {
        "episodes": len(rows),
        "scenario": results[0].scenario,
        "collision_rate": mean("collision"),
        "success_rate": mean("success"),
        "success_rate_wilson_95_lower": success_lower,
        "success_rate_wilson_95_upper": success_upper,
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
        "shield_interventions_per_episode": mean("shield_interventions"),
        "emergency_brake_steps_per_episode": mean("emergency_brake_steps"),
        "emergency_steers_per_episode": mean("emergency_steers"),
        "hazard_exposure_steps_per_episode": mean("hazard_exposure_steps"),
        "safe_hazard_stops_per_episode": mean("safe_hazard_stops"),
        "emergency_hazard_escapes_per_episode": mean(
            "emergency_hazard_escapes"
        ),
        "hazard_collision_rate": mean("hazard_collision"),
        "rear_end_event_trigger_rate": mean("rear_end_event_triggered"),
        "rear_end_npc_collision_rate": mean("rear_end_npc_collision"),
        "rear_end_ego_involvement_rate": mean("rear_end_ego_involved"),
        "hard_brakes_per_episode": mean("hard_brakes"),
        "average_return": mean("return"),
    }


def wilson_interval(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Return a Wilson score confidence interval for a binomial success rate."""

    if total < 1:
        raise ValueError("total must be positive")
    proportion = successes / total
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    margin = (
        z
        * sqrt(
            proportion * (1 - proportion) / total
            + z**2 / (4 * total**2)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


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
