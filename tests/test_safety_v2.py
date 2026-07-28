from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from riskdrive.agents import SB3Policy
from riskdrive.checkpointing import SafetyEvalCallback
from riskdrive.config import (
    FLOW_CURRICULUM_LEVELS,
    FLOW_PROMOTION_THRESHOLDS,
    LANE_SAFETY_OBSERVATION_SIZE,
    REWARD_PROFILES,
)
from riskdrive.environment import make_env
from riskdrive.evaluation import wilson_interval
from riskdrive.metrics import EpisodeMetrics


def test_safety_v2_reward_makes_collision_dominate_step_rewards() -> None:
    weights = REWARD_PROFILES["safety_v2"]
    maximum_positive_step_reward = (
        weights.progress + weights.safe_speed + weights.safe_overtake
    )

    assert weights.collision >= 40
    assert weights.completion_bonus >= 20
    assert weights.collision > maximum_positive_step_reward * 100


def test_flow_curriculum_finishes_with_a_95_percent_gate() -> None:
    assert FLOW_CURRICULUM_LEVELS[-1] == "flow_challenge"
    assert [
        FLOW_PROMOTION_THRESHOLDS[level] for level in FLOW_CURRICULUM_LEVELS
    ] == [0.80, 0.85, 0.90, 0.93, 0.95]


def test_lane_safety_observation_has_fixed_lane_centric_shape() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_v2",
        observation_mode="lane_safety",
    )
    try:
        observation, _info = env.reset(seed=10_000)

        assert observation.shape == (LANE_SAFETY_OBSERVATION_SIZE,)
        assert observation.dtype == np.float32
        assert env.observation_space.contains(observation)
        assert observation[2] == 1.0  # Center-lane one-hot feature.
        assert observation[[4, 9, 14]].tolist() == [1.0, 1.0, 1.0]
    finally:
        env.close()


def test_model_observation_mode_is_inferred_from_saved_space() -> None:
    model = SimpleNamespace(
        observation_space=SimpleNamespace(shape=(LANE_SAFETY_OBSERVATION_SIZE,))
    )
    policy = SB3Policy(model)  # type: ignore[arg-type]

    assert policy.observation_mode == "lane_safety"


def test_safety_shield_rejects_lane_change_into_close_vehicle() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_v2",
        safety_shield=True,
    )
    try:
        _observation, _info = env.reset(seed=10_000)
        highway = env.unwrapped
        ego = highway.vehicle
        left_lane_vehicle = next(
            vehicle
            for vehicle in highway.road.vehicles
            if vehicle is not ego and int(vehicle.lane_index[2]) == 0
        )
        left_lane_vehicle.position[0] = ego.position[0] + 5.0
        left_lane_vehicle.speed = ego.speed

        lane_left = highway.action_type.actions_indexes["LANE_LEFT"]
        idle = highway.action_type.actions_indexes["IDLE"]
        _observation, _reward, _terminated, _truncated, info = env.step(lane_left)

        assert info["safety_shield"]["intervened"] is True
        assert info["safety_shield"]["reason"] == "unsafe_lane_change"
        assert info["safety_shield"]["effective_action"] == idle
    finally:
        env.close()


def test_disciplined_lane_guard_rejects_unnecessary_lane_change() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_v2",
        necessary_lane_changes_only=True,
    )
    try:
        _observation, _info = env.reset(seed=10_000)
        highway = env.unwrapped
        ego = highway.vehicle
        current_lane = int(ego.lane_index[2])
        for index, vehicle in enumerate(highway.road.vehicles):
            if vehicle is ego or int(vehicle.lane_index[2]) != current_lane:
                continue
            vehicle.position[0] = ego.position[0] + 100.0 + index * 5.0
            vehicle.speed = ego.speed

        lane_left = highway.action_type.actions_indexes["LANE_LEFT"]
        idle = highway.action_type.actions_indexes["IDLE"]
        _observation, _reward, _terminated, _truncated, info = env.step(lane_left)

        assert info["safety_shield"]["intervened"] is True
        assert info["safety_shield"]["reason"] == "lane_change_not_necessary"
        assert info["safety_shield"]["effective_action"] == idle
        assert info["lane_change_guard"]["disciplined"] is True
    finally:
        env.close()


def test_disciplined_lane_guard_allows_required_change_into_clear_lane() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_v2",
        necessary_lane_changes_only=True,
    )
    try:
        _observation, _info = env.reset(seed=10_000)
        highway = env.unwrapped
        ego = highway.vehicle
        current_lane = int(ego.lane_index[2])
        target_lane = current_lane - 1
        current_lane_vehicles = [
            vehicle
            for vehicle in highway.road.vehicles
            if vehicle is not ego and int(vehicle.lane_index[2]) == current_lane
        ]
        lead_vehicle = current_lane_vehicles[0]
        lead_vehicle.position[0] = ego.position[0] + 18.0
        lead_vehicle.speed = ego.speed - 8.0
        for index, vehicle in enumerate(current_lane_vehicles[1:]):
            vehicle.position[0] = ego.position[0] + 100.0 + index * 10.0
            vehicle.speed = ego.speed
        for index, vehicle in enumerate(highway.road.vehicles):
            if vehicle is ego or int(vehicle.lane_index[2]) != target_lane:
                continue
            direction = 1.0 if index % 2 == 0 else -1.0
            vehicle.position[0] = ego.position[0] + direction * (80.0 + index * 5.0)
            vehicle.speed = ego.speed

        lane_left = highway.action_type.actions_indexes["LANE_LEFT"]
        _observation, _reward, _terminated, _truncated, info = env.step(lane_left)

        assert info["safety_shield"]["intervened"] is False
        assert info["safety_shield"]["effective_action"] == lane_left
        assert info["lane_change_guard"]["cooldown_remaining"] > 0
        assert info["lane_change_guard"]["return_lane"] == current_lane
    finally:
        env.close()


def test_disciplined_lane_guard_allows_one_safe_return_after_pass() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_v2",
        necessary_lane_changes_only=True,
    )
    try:
        _observation, _info = env.reset(seed=10_000)
        highway = env.unwrapped
        ego = highway.vehicle
        original_lane = int(ego.lane_index[2])
        current_lane_vehicles = [
            vehicle
            for vehicle in highway.road.vehicles
            if vehicle is not ego and int(vehicle.lane_index[2]) == original_lane
        ]
        lead_vehicle = current_lane_vehicles[0]
        lead_vehicle.position[0] = ego.position[0] + 18.0
        lead_vehicle.speed = ego.speed - 8.0
        for index, vehicle in enumerate(current_lane_vehicles[1:]):
            vehicle.position[0] = ego.position[0] + 100.0 + index * 10.0
            vehicle.speed = ego.speed
        for index, vehicle in enumerate(highway.road.vehicles):
            if vehicle is ego or int(vehicle.lane_index[2]) != original_lane - 1:
                continue
            direction = 1.0 if index % 2 == 0 else -1.0
            vehicle.position[0] = ego.position[0] + direction * (80.0 + index * 5.0)
            vehicle.speed = ego.speed

        lane_left = highway.action_type.actions_indexes["LANE_LEFT"]
        lane_right = highway.action_type.actions_indexes["LANE_RIGHT"]
        idle = highway.action_type.actions_indexes["IDLE"]
        env.step(lane_left)

        for index, vehicle in enumerate(current_lane_vehicles):
            direction = 1.0 if index % 2 == 0 else -1.0
            vehicle.position[0] = ego.position[0] + direction * (80.0 + index * 5.0)
            vehicle.speed = ego.speed
        for _ in range(env.lane_change_cooldown_steps + 2):
            env.step(idle)

        _observation, _reward, _terminated, _truncated, info = env.step(lane_right)

        assert info["safety_shield"]["intervened"] is False
        assert info["safety_shield"]["effective_action"] == lane_right
        assert info["lane_change_guard"]["return_lane"] is None
    finally:
        env.close()


def test_smooth_following_uses_one_mps_speed_steps() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_v2",
        smooth_following=True,
    )
    try:
        env.reset(seed=10_000)
        target_speeds = env.unwrapped.action_type.target_speeds

        assert target_speeds[0] == 0.0
        assert target_speeds[-1] == 32.0
        assert np.diff(target_speeds).tolist() == [1.0] * 32
    finally:
        env.close()


def test_smooth_following_brakes_gradually_when_safe_pass_is_unavailable() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_v2",
        smooth_following=True,
        necessary_lane_changes_only=True,
    )
    try:
        _observation, _info = env.reset(seed=10_000)
        highway = env.unwrapped
        ego = highway.vehicle
        current_lane = int(ego.lane_index[2])
        lead_vehicle = next(
            vehicle
            for vehicle in highway.road.vehicles
            if vehicle is not ego and int(vehicle.lane_index[2]) == current_lane
        )
        lead_vehicle.position[0] = ego.position[0] + 20.0
        lead_vehicle.speed = ego.speed - 5.0
        for vehicle in highway.road.vehicles:
            if vehicle is ego or vehicle is lead_vehicle:
                continue
            if int(vehicle.lane_index[2]) != current_lane:
                vehicle.position[0] = ego.position[0] + 6.0

        idle = highway.action_type.actions_indexes["IDLE"]
        slower = highway.action_type.actions_indexes["SLOWER"]
        previous_target_speed = float(ego.target_speed)
        _observation, _reward, _terminated, _truncated, info = env.step(idle)

        assert info["safety_shield"]["reason"] == "smooth_following_brake"
        assert info["safety_shield"]["effective_action"] == slower
        assert previous_target_speed - float(ego.target_speed) <= 1.0
        assert info["reward_components"]["hard_braking"] == 0.0
    finally:
        env.close()


def test_smooth_following_never_initiates_lane_change_without_request() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_v2",
        smooth_following=True,
        necessary_lane_changes_only=True,
    )
    try:
        _observation, _info = env.reset(seed=10_000)
        highway = env.unwrapped
        ego = highway.vehicle
        current_lane = int(ego.lane_index[2])
        lead_vehicle = next(
            vehicle
            for vehicle in highway.road.vehicles
            if vehicle is not ego and int(vehicle.lane_index[2]) == current_lane
        )
        lead_vehicle.position[0] = ego.position[0] + 18.0
        lead_vehicle.speed = ego.speed - 5.0
        for index, vehicle in enumerate(highway.road.vehicles):
            if vehicle is ego or vehicle is lead_vehicle:
                continue
            direction = 1.0 if index % 2 == 0 else -1.0
            vehicle.position[0] = ego.position[0] + direction * (90.0 + index)
            vehicle.speed = ego.speed

        idle = highway.action_type.actions_indexes["IDLE"]
        slower = highway.action_type.actions_indexes["SLOWER"]
        _observation, _reward, _terminated, _truncated, info = env.step(idle)

        assert info["safety_shield"]["reason"] == "smooth_following_brake"
        assert info["safety_shield"]["effective_action"] == slower
        assert info["lane_change_guard"]["return_lane"] is None
    finally:
        env.close()


def test_denied_lane_return_falls_back_to_smooth_braking() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_v2",
        smooth_following=True,
        necessary_lane_changes_only=True,
    )
    try:
        _observation, _info = env.reset(seed=10_000)
        highway = env.unwrapped
        ego = highway.vehicle
        current_lane = int(ego.lane_index[2])
        return_lane = current_lane + 1
        env._lane_change_return_lane = return_lane
        env._lane_change_cooldown_remaining = 0

        lead_vehicle = next(
            vehicle
            for vehicle in highway.road.vehicles
            if vehicle is not ego and int(vehicle.lane_index[2]) == current_lane
        )
        lead_vehicle.position[0] = ego.position[0] + 18.0
        lead_vehicle.speed = ego.speed - 5.0
        return_lane_vehicle = next(
            vehicle
            for vehicle in highway.road.vehicles
            if vehicle is not ego and int(vehicle.lane_index[2]) == return_lane
        )
        return_lane_vehicle.position[0] = ego.position[0] + 6.0
        return_lane_vehicle.speed = ego.speed

        lane_right = highway.action_type.actions_indexes["LANE_RIGHT"]
        slower = highway.action_type.actions_indexes["SLOWER"]
        _observation, _reward, _terminated, _truncated, info = env.step(lane_right)

        assert info["safety_shield"]["reason"] == "smooth_following_brake"
        assert info["safety_shield"]["effective_action"] == slower
        assert info["reward_components"]["hard_braking"] == 0.0
    finally:
        env.close()


def test_success_requires_minimum_average_speed_when_configured() -> None:
    metrics = EpisodeMetrics(steps=10, speed_sum=100, collision=False)

    result = metrics.to_dict(
        policy_frequency=5,
        horizon_completed=True,
        minimum_success_speed_mps=17.5,
    )

    assert result["speed_requirement_met"] is False
    assert result["success"] is False


def test_wilson_interval_does_not_overstate_small_evaluations() -> None:
    lower, upper = wilson_interval(95, 100)

    assert lower < 0.95 < upper


def test_validation_gate_saves_best_and_distinguishes_observed_from_confident(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary = {
        "collision_rate": 0.05,
        "success_rate": 0.95,
        "success_rate_wilson_95_lower": 0.89,
        "near_collisions_per_episode": 0.2,
        "average_return": 10.0,
    }
    monkeypatch.setattr(
        "riskdrive.checkpointing.evaluate_policy",
        lambda *_args, **_kwargs: [object()],
    )
    monkeypatch.setattr(
        "riskdrive.checkpointing.summarize",
        lambda _results: summary,
    )
    saved_paths: list[object] = []
    callback = SafetyEvalCallback(
        scenario="same_direction_flow",
        reward_profile="safety_v2",
        observation_mode="lane_safety",
        output_dir=tmp_path,
        run_name="test",
        episodes=100,
        target_success_rate=0.95,
    )
    callback.model = SimpleNamespace(save=saved_paths.append)
    callback.num_timesteps = 25_000
    callback._on_training_start()

    assert callback._evaluate() is True
    assert callback.target_achieved is True
    assert callback.confidence_target_achieved is False
    assert saved_paths == [callback.best_model_path]
    assert callback.report_path.exists()
