"""Seeded evaluation shared by the CLI, training loop, and dashboard."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

import numpy as np

from riskdrive.agents import DrivingPolicy
from riskdrive.config import RewardWeights, TrafficScenario
from riskdrive.environment import make_env
from riskdrive.telemetry import StepTelemetry, action_name


@dataclass
class EpisodeResult:
    seed: int
    scenario: str
    metrics: dict[str, Any]
    trace: list[StepTelemetry] = field(default_factory=list)

    def flat(self) -> dict[str, Any]:
        return {"seed": self.seed, "scenario": self.scenario, **self.metrics}


def resolve_observation_mode(policy: DrivingPolicy, requested_mode: str) -> str:
    """Resolve auto mode without relying on reload-sensitive class identity."""

    if requested_mode != "auto":
        return requested_mode
    return str(getattr(policy, "observation_mode", "kinematics"))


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
    randomize_background_traffic: bool = False,
    background_traffic_intensity: float = 1.0,
    background_vehicle_overload: bool = False,
    background_vehicle_count: int | None = None,
    maximum_safety_supervisor: bool = False,
    necessary_lane_changes_only: bool = False,
    smooth_following: bool = False,
    lane_change_strategy: str = "last_resort",
    capture_trace: bool = False,
) -> tuple[EpisodeResult, list[np.ndarray]]:
    """Run exactly one episode and return metrics plus optional RGB frames."""

    # Streamlit may reload modules without recreating every existing object.
    # Capability detection remains reliable when class identity does not.
    resolved_observation_mode = resolve_observation_mode(policy, observation_mode)
    env = make_env(
        scenario,
        reward_profile,
        render_mode="rgb_array" if capture_frames else None,
        render_camera=render_camera,
        observation_mode=resolved_observation_mode,
        safety_shield=safety_shield,
        randomize_background_traffic=randomize_background_traffic,
        background_traffic_intensity=background_traffic_intensity,
        background_vehicle_overload=background_vehicle_overload,
        background_vehicle_count=background_vehicle_count,
        maximum_safety_supervisor=maximum_safety_supervisor,
        necessary_lane_changes_only=necessary_lane_changes_only,
        smooth_following=smooth_following,
        lane_change_strategy=lane_change_strategy,
    )
    scenario_name = scenario if isinstance(scenario, str) else scenario.name
    frames: list[np.ndarray] = []
    trace: list[StepTelemetry] = []
    try:
        observation, _info = env.reset(seed=seed)
        if capture_frames:
            frames.append(env.render())

        terminated = truncated = False
        final_info: dict[str, Any] = {}
        while not (terminated or truncated):
            action = policy.action(observation, env)
            observation, reward, terminated, truncated, final_info = env.step(action)
            if capture_trace:
                guard = final_info["safety_shield"]
                effective_action = int(guard["effective_action"])
                trace.append(
                    StepTelemetry(
                        step=len(trace) + 1,
                        requested_action=int(guard["requested_action"]),
                        effective_action=effective_action,
                        action_name=action_name(effective_action),
                        reward=float(reward),
                        state=dict(final_info["riskdrive"]),
                        reward_components=dict(final_info["reward_components"]),
                        guard_intervened=bool(guard["intervened"]),
                        guard_reason=guard["reason"],
                        turn_signal=str(final_info["turn_signal"]["direction"]),
                    )
                )
            if capture_frames:
                frames.append(env.render())

        metrics = final_info["episode_metrics"]
        return EpisodeResult(
            seed=seed,
            scenario=scenario_name,
            metrics=metrics,
            trace=trace,
        ), frames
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
    randomize_background_traffic: bool = False,
    background_traffic_intensity: float = 1.0,
    background_vehicle_overload: bool = False,
    background_vehicle_count: int | None = None,
    maximum_safety_supervisor: bool = False,
    necessary_lane_changes_only: bool = False,
    smooth_following: bool = False,
    lane_change_strategy: str = "last_resort",
) -> list[EpisodeResult]:
    return [
        run_episode(
            policy,
            scenario=scenario,
            reward_profile=reward_profile,
            seed=seed,
            observation_mode=observation_mode,
            safety_shield=safety_shield,
            randomize_background_traffic=randomize_background_traffic,
            background_traffic_intensity=background_traffic_intensity,
            background_vehicle_overload=background_vehicle_overload,
            background_vehicle_count=background_vehicle_count,
            maximum_safety_supervisor=maximum_safety_supervisor,
            necessary_lane_changes_only=necessary_lane_changes_only,
            smooth_following=smooth_following,
            lane_change_strategy=lane_change_strategy,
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
        "flow_adjusted_success_rate": mean("flow_adjusted_success"),
        "success_rate_wilson_95_lower": success_lower,
        "success_rate_wilson_95_upper": success_upper,
        "average_speed_mps": mean("average_speed_mps"),
        "average_speed_standard_error": standard_error("average_speed_mps"),
        "average_completion_time_seconds": mean("duration_seconds"),
        "near_collisions_per_episode": mean("near_collisions"),
        "lane_changes_per_episode": mean("lane_changes"),
        "unsafe_lane_changes_per_episode": mean("unsafe_lane_changes"),
        "hard_brakes_per_episode": mean("hard_brakes"),
        "minimum_following_gap_m": min(
            float(row["minimum_following_gap_m"]) for row in rows
        ),
        "following_gap_violations_per_episode": mean(
            "following_gap_violations"
        ),
        "background_lane_changes_per_episode": mean(
            "background_lane_changes"
        ),
        "background_hard_brakes_per_episode": mean(
            "background_hard_brakes"
        ),
        "shield_interventions_per_episode": mean("shield_interventions"),
        "dangerous_supervisor_interventions_per_episode": mean(
            "dangerous_supervisor_interventions"
        ),
        "routine_supervisor_interventions_per_episode": mean(
            "routine_supervisor_interventions"
        ),
        "initial_background_vehicles_ahead": mean(
            "initial_background_vehicles_ahead"
        ),
        "initial_background_vehicles_behind": mean(
            "initial_background_vehicles_behind"
        ),
        "initial_rear_catchup_vehicles": mean(
            "initial_rear_catchup_vehicles"
        ),
        "episodes_with_ahead_traffic_rate": mean(
            "initial_ahead_traffic_present"
        ),
        "episodes_with_rear_traffic_rate": mean(
            "initial_rear_traffic_present"
        ),
        "traffic_limited_fraction": mean("traffic_limited_fraction"),
        "speed_opportunity_compliance": mean(
            "speed_opportunity_compliance"
        ),
        "avoidable_slow_steps_per_episode": mean("avoidable_slow_steps"),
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
