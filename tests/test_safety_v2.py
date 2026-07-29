from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from riskdrive.agents import LaneStrategyPolicy, SB3Policy
from riskdrive.checkpointing import SafetyEvalCallback
from riskdrive.config import (
    FLOW_CURRICULUM_LEVELS,
    FLOW_PROMOTION_THRESHOLDS,
    LANE_SAFETY_OBSERVATION_SIZE,
    QUALIFICATION_CURRICULUM_LEVELS,
    QUALIFICATION_CURRICULUM_STRESS,
    REWARD_PROFILES,
    SAFETY_CURRICULUM_LEVELS,
    SAFETY_CURRICULUM_STRESS,
    SAFETY_PROMOTION_THRESHOLDS,
    SIGNAL_AWARE_OBSERVATION_SIZE,
    TRAFFIC_SCENARIOS,
)
from riskdrive.environment import (
    OVERLOAD_BACKGROUND_VEHICLES,
    OVERLOAD_VEHICLE_DENSITY,
    make_env,
)
from riskdrive.evaluation import resolve_observation_mode, wilson_interval
from riskdrive.interactive import ManualDriveSession
from riskdrive.metrics import EpisodeMetrics
from riskdrive.traffic import RandomTrafficVehicle
from riskdrive.train import meets_promotion_criteria, parse_args


class FixedActionPolicy:
    observation_mode = "kinematics"

    def __init__(self, action: int) -> None:
        self.fixed_action = action
        self.calls = 0

    def action(self, observation: object, env: object) -> int:
        del observation, env
        self.calls += 1
        return self.fixed_action


def make_manual_drive_session(seed: int = 10_000) -> ManualDriveSession:
    env = make_env(
        "same_direction_flow",
        "flow_safe_max",
        render_mode="rgb_array",
        render_camera="roadside",
        maximum_safety_supervisor=True,
        lane_change_strategy="manual",
        policy_frequency_hz=15,
    )
    observation, reset_info = env.reset(seed=seed)
    idle = env.unwrapped.action_type.actions_indexes["IDLE"]
    return ManualDriveSession(
        env=env,
        policy=FixedActionPolicy(idle),
        observation=observation,
        reset_info=reset_info,
        model_decision_interval=3,
    )


def test_safety_v2_reward_makes_collision_dominate_step_rewards() -> None:
    weights = REWARD_PROFILES["safety_v2"]
    maximum_positive_step_reward = (
        weights.progress + weights.safe_speed + weights.safe_overtake
    )

    assert weights.collision >= 40
    assert weights.completion_bonus >= 20
    assert weights.collision > maximum_positive_step_reward * 100


def test_safety_max_cannot_qualify_by_stopping() -> None:
    env = make_env("safety_sparse_1x", "safety_max")
    try:
        assert env.minimum_success_speed_mps == 17.5
    finally:
        env.close()


def test_flow_safe_max_rewards_progress_without_weakening_collision_penalty() -> None:
    weights = REWARD_PROFILES["flow_safe_max"]
    conservative = REWARD_PROFILES["safety_max"]

    assert weights.collision >= 150.0
    assert weights.unsafe_lane_change >= conservative.unsafe_lane_change
    assert weights.speed_deficit > conservative.speed_deficit
    assert weights.safe_overtake > conservative.safe_overtake
    assert weights.supervisor_intervention < conservative.supervisor_intervention


def test_flow_curriculum_finishes_with_a_95_percent_gate() -> None:
    assert FLOW_CURRICULUM_LEVELS[-1] == "flow_challenge"
    assert [
        FLOW_PROMOTION_THRESHOLDS[level] for level in FLOW_CURRICULUM_LEVELS
    ] == [0.80, 0.85, 0.90, 0.93, 0.95]


def test_maximum_safety_curriculum_spans_sparse_1x_to_50_car_5x() -> None:
    assert [
        TRAFFIC_SCENARIOS[level].vehicles_count
        for level in SAFETY_CURRICULUM_LEVELS
    ] == [2, 6, 12, 20, 30, 40, 50]
    assert [
        SAFETY_CURRICULUM_STRESS[level]
        for level in SAFETY_CURRICULUM_LEVELS
    ] == [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    assert SAFETY_PROMOTION_THRESHOLDS[SAFETY_CURRICULUM_LEVELS[-1]] == 0.95


def test_qualification_curriculum_allocates_five_exact_stress_levels() -> None:
    assert [
        QUALIFICATION_CURRICULUM_STRESS[level]
        for level in QUALIFICATION_CURRICULUM_LEVELS
    ] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert [
        TRAFFIC_SCENARIOS[level].vehicles_count
        for level in QUALIFICATION_CURRICULUM_LEVELS
    ] == [2, 12, 30, 40, 50]
    assert len(QUALIFICATION_CURRICULUM_LEVELS) * 5 * 200_000 == 5_000_000
    assert all(
        TRAFFIC_SCENARIOS[level].duration_seconds == 60
        for level in QUALIFICATION_CURRICULUM_LEVELS
    )


def test_maximum_safety_promotion_rejects_danger_and_excess_corrections() -> None:
    clean_summary = {
        "success_rate": 0.95,
        "collision_rate": 0.0,
        "following_gap_violations_per_episode": 0.0,
        "unsafe_lane_changes_per_episode": 0.0,
        "shield_interventions_per_episode": 0.05,
        "dangerous_supervisor_interventions_per_episode": 0.0,
        "episodes_with_ahead_traffic_rate": 1.0,
        "episodes_with_rear_traffic_rate": 1.0,
    }
    requirements = {
        "require_zero_collisions": True,
        "require_zero_gap_violations": True,
        "require_zero_unsafe_lane_changes": True,
        "require_zero_dangerous_interventions": True,
        "max_supervisor_interventions_per_episode": 0.05,
        "require_ahead_and_rear_traffic": True,
    }

    assert meets_promotion_criteria(clean_summary, 0.95, **requirements)
    for key in (
        "collision_rate",
        "following_gap_violations_per_episode",
        "unsafe_lane_changes_per_episode",
        "dangerous_supervisor_interventions_per_episode",
    ):
        unsafe_summary = {**clean_summary, key: 0.01}
        assert not meets_promotion_criteria(
            unsafe_summary,
            0.95,
            **requirements,
        )
    assert not meets_promotion_criteria(
        {**clean_summary, "shield_interventions_per_episode": 0.051},
        0.95,
        **requirements,
    )
    assert not meets_promotion_criteria(
        {**clean_summary, "episodes_with_rear_traffic_rate": 0.99},
        0.95,
        **requirements,
    )


def test_train_cli_accepts_forced_overload_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "riskdrive.train",
            "--mode",
            "curriculum",
            "--curriculum-kind",
            "qualification",
            "--start-level",
            "4",
            "--continue-on-promotion-failure",
            "--train-full-level-budget",
            "--resume-model",
            "checkpoint.zip",
        ],
    )

    args = parse_args()

    assert args.start_level == 4
    assert args.continue_on_promotion_failure is True
    assert args.train_full_level_budget is True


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


def test_random_background_traffic_is_seeded_and_reproducible() -> None:
    profiles: list[list[tuple[float, float, float]]] = []
    for _ in range(2):
        env = make_env(
            "same_direction_flow",
            "safety_v2",
            randomize_background_traffic=True,
        )
        try:
            env.reset(seed=12_345)
            background = [
                vehicle
                for vehicle in env.highway.road.vehicles
                if vehicle is not env.highway.vehicle
            ]
            assert all(
                isinstance(vehicle, RandomTrafficVehicle)
                for vehicle in background
            )
            profiles.append(
                [
                    (
                        vehicle.random_lane_change_rate_hz,
                        vehicle.random_hard_brake_rate_hz,
                        vehicle.TIME_WANTED,
                    )
                    for vehicle in background
                ]
            )
        finally:
            env.close()

    assert profiles[0] == profiles[1]


@pytest.mark.parametrize("scenario", QUALIFICATION_CURRICULUM_LEVELS)
def test_qualification_traffic_starts_ahead_and_behind_ego(
    scenario: str,
) -> None:
    env = make_env(
        scenario,
        "flow_safe_max",
        randomize_background_traffic=True,
        maximum_safety_supervisor=True,
    )
    try:
        _observation, info = env.reset(seed=12_345)
        ego = env.highway.vehicle
        background = [
            vehicle
            for vehicle in env.highway.road.vehicles
            if vehicle is not ego
        ]
        ahead = [
            vehicle
            for vehicle in background
            if float(vehicle.position[0]) >= float(ego.position[0])
        ]
        behind = [
            vehicle
            for vehicle in background
            if float(vehicle.position[0]) < float(ego.position[0])
        ]

        assert ahead
        assert behind
        assert len(ahead) + len(behind) == len(background)
        assert info["background_traffic"]["surrounds_ego"] is True
        assert info["background_traffic"]["initial_vehicles_ahead"] == len(ahead)
        assert info["background_traffic"]["initial_vehicles_behind"] == len(
            behind
        )
        expected_behind = max(1, len(background) // 5)
        expected_ahead = len(background) - expected_behind
        expected_catchup = (expected_behind + 1) // 2
        assert len(ahead) == expected_ahead
        assert len(behind) == expected_behind
        assert info["background_traffic"][
            "initial_rear_catchup_vehicles"
        ] == expected_catchup
        assert (
            sum(float(vehicle.speed) > float(ego.speed) for vehicle in behind)
            >= expected_catchup
        )
        assert any(
            int(vehicle.lane_index[2]) == int(ego.lane_index[2])
            for vehicle in behind
        )
        assert all(
            np.cos(float(vehicle.heading) - float(ego.heading)) > 0.99
            for vehicle in background
        )
    finally:
        env.close()


def test_random_background_hard_brake_is_reported() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_v2",
        randomize_background_traffic=True,
    )
    try:
        _observation, _info = env.reset(seed=12_345)
        background = [
            vehicle
            for vehicle in env.highway.road.vehicles
            if vehicle is not env.highway.vehicle
        ]
        braking_vehicle = background[0]
        assert isinstance(braking_vehicle, RandomTrafficVehicle)
        braking_vehicle._random_brake_remaining_s = 0.5
        braking_vehicle._random_brake_deceleration_mps2 = -5.0
        braking_vehicle.random_hard_brake_events += 1
        idle = env.highway.action_type.actions_indexes["IDLE"]

        _observation, _reward, _terminated, _truncated, info = env.step(idle)

        assert info["background_traffic"]["randomized"] is True
        assert info["background_traffic"]["hard_brakes"] == 1
        assert braking_vehicle.action["acceleration"] <= -4.5
    finally:
        env.close()


def test_background_traffic_intensity_scales_events_without_unsafe_gaps() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_v2",
        randomize_background_traffic=True,
        background_traffic_intensity=2.0,
    )
    try:
        env.reset(seed=12_345)
        background = [
            vehicle
            for vehicle in env.highway.road.vehicles
            if vehicle is not env.highway.vehicle
        ]
        vehicle = background[0]
        assert isinstance(vehicle, RandomTrafficVehicle)

        assert vehicle.traffic_intensity == 2.0
        assert vehicle.random_lane_change_rate_hz == pytest.approx(
            2.0 * vehicle._base_lane_change_rate_hz
        )
        assert vehicle.random_hard_brake_rate_hz == pytest.approx(
            2.0 * vehicle._base_hard_brake_rate_hz
        )
        assert vehicle.random_lane_front_gap_m >= vehicle.RANDOM_LANE_FRONT_GAP_M
        assert vehicle.random_lane_rear_gap_m >= vehicle.RANDOM_LANE_REAR_GAP_M
        assert vehicle.random_brake_rear_gap_m >= vehicle.RANDOM_BRAKE_REAR_GAP_M
    finally:
        env.close()


def test_background_vehicle_overload_applies_to_a_light_flow_seed() -> None:
    env = make_env(
        "flow_easy",
        "safety_v2",
        randomize_background_traffic=True,
        background_traffic_intensity=5.0,
        background_vehicle_overload=True,
    )
    try:
        _observation, _info = env.reset(seed=12_345)
        background = [
            vehicle
            for vehicle in env.highway.road.vehicles
            if vehicle is not env.highway.vehicle
        ]

        assert len(background) == OVERLOAD_BACKGROUND_VEHICLES
        assert (
            env.highway.config["vehicles_density"]
            >= OVERLOAD_VEHICLE_DENSITY
        )
        assert all(
            isinstance(vehicle, RandomTrafficVehicle)
            and vehicle.traffic_intensity == 5.0
            for vehicle in background
        )
    finally:
        env.close()


def test_background_vehicle_count_overrides_overload_default() -> None:
    env = make_env(
        "flow_easy",
        "safety_v2",
        randomize_background_traffic=True,
        background_traffic_intensity=1.0,
        background_vehicle_overload=True,
        background_vehicle_count=20,
    )
    try:
        _observation, _info = env.reset(seed=12_345)
        background = [
            vehicle
            for vehicle in env.highway.road.vehicles
            if vehicle is not env.highway.vehicle
        ]

        assert len(background) == 20
        assert all(
            isinstance(vehicle, RandomTrafficVehicle)
            and vehicle.traffic_intensity == 1.0
            for vehicle in background
        )
    finally:
        env.close()


def test_random_background_lane_change_uses_an_adjacent_lane() -> None:
    env = make_env(
        "flow_easy",
        "safety_v2",
        randomize_background_traffic=True,
    )
    try:
        env.reset(seed=12_345)
        background = [
            vehicle
            for vehicle in env.highway.road.vehicles
            if vehicle is not env.highway.vehicle
        ]
        changing_vehicle = background[0]
        assert isinstance(changing_vehicle, RandomTrafficVehicle)
        original_lane = changing_vehicle.lane_index
        changing_vehicle.random_lane_front_gap_m = 0.0
        changing_vehicle.random_lane_rear_gap_m = 0.0

        started = changing_vehicle._start_random_lane_change()

        assert started is True
        assert changing_vehicle.target_lane_index != original_lane
        assert (
            abs(changing_vehicle.target_lane_index[2] - original_lane[2]) == 1
        )
    finally:
        env.close()


def test_model_observation_mode_is_inferred_from_saved_space() -> None:
    model = SimpleNamespace(
        observation_space=SimpleNamespace(shape=(LANE_SAFETY_OBSERVATION_SIZE,))
    )
    policy = SB3Policy(model)  # type: ignore[arg-type]

    assert policy.observation_mode == "lane_safety"


def test_signal_aware_observation_exposes_left_and_right_intent() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_v2",
        observation_mode="lane_safety_signals",
    )
    try:
        observation, _info = env.reset(seed=10_000)
        assert observation.shape == (SIGNAL_AWARE_OBSERVATION_SIZE,)
        assert observation[-2:].tolist() == [0.0, 0.0]

        actions = env.unwrapped.action_type.actions_indexes
        observation, _reward, _terminated, _truncated, info = env.step(
            actions["LANE_LEFT"]
        )

        assert observation[-2:].tolist() == [1.0, 0.0]
        assert info["turn_signal"]["direction"] == "left"
        assert info["safety_shield"]["reason"] == "signal_lead_in"
    finally:
        env.close()


def test_signal_aware_model_observation_mode_is_inferred() -> None:
    model = SimpleNamespace(
        observation_space=SimpleNamespace(shape=(SIGNAL_AWARE_OBSERVATION_SIZE,))
    )
    policy = SB3Policy(model)  # type: ignore[arg-type]

    assert policy.observation_mode == "lane_safety_signals"


def test_auto_observation_mode_uses_capability_not_class_identity() -> None:
    reloaded_policy = SimpleNamespace(observation_mode="lane_safety_signals")

    assert (
        resolve_observation_mode(reloaded_policy, "auto")  # type: ignore[arg-type]
        == "lane_safety_signals"
    )


def test_v2_lane_safety_shape_remains_checkpoint_compatible() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_v2",
        observation_mode="lane_safety",
    )
    try:
        observation, _info = env.reset(seed=10_000)

        assert observation.shape == (LANE_SAFETY_OBSERVATION_SIZE,)
        assert observation.shape != (SIGNAL_AWARE_OBSERVATION_SIZE,)
    finally:
        env.close()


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


def test_maximum_safety_supervisor_emergency_brakes_inside_buffer() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_max",
        maximum_safety_supervisor=True,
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
        lead_vehicle.position[0] = ego.position[0] + 9.5
        lead_vehicle.speed = ego.speed - 1.0
        faster = highway.action_type.actions_indexes["FASTER"]
        idle = highway.action_type.actions_indexes["IDLE"]
        prior_target_speed = float(ego.target_speed)

        _observation, _reward, _terminated, _truncated, info = env.step(faster)

        assert info["maximum_safety_supervisor"]["enabled"] is True
        assert info["following_controller"]["response_gap_m"] == 20.0
        assert info["following_controller"]["target_gap_m"] == 7.5
        assert info["following_controller"]["minimum_gap_m"] == 5.0
        assert info["safety_shield"]["reason"] == "maximum_emergency_brake"
        assert info["safety_shield"]["dangerous_intervention"] is True
        assert info["safety_shield"]["effective_action"] == idle
        assert float(ego.target_speed) <= prior_target_speed - 3.0
        assert info["reward_components"]["supervisor_intervention"] == 1.0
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


def test_fastest_safe_route_selects_best_open_lane_instead_of_braking() -> None:
    env = make_env(
        "same_direction_flow",
        "flow_safe_max",
        maximum_safety_supervisor=True,
        lane_change_strategy="fastest_safe_route",
    )
    try:
        observation, _info = env.reset(seed=10_000)
        highway = env.unwrapped
        ego = highway.vehicle
        current_lane = int(ego.lane_index[2])
        left_lane = current_lane - 1
        right_lane = current_lane + 1
        lane_vehicles = {
            lane: [
                vehicle
                for vehicle in highway.road.vehicles
                if vehicle is not ego and int(vehicle.lane_index[2]) == lane
            ]
            for lane in range(3)
        }
        for lane, vehicles in lane_vehicles.items():
            for index, vehicle in enumerate(vehicles):
                vehicle.position[0] = (
                    ego.position[0] + 140.0 + lane * 10.0 + index * 5.0
                )
                vehicle.speed = ego.speed
        lane_vehicles[current_lane][0].position[0] = ego.position[0] + 25.0
        lane_vehicles[current_lane][0].speed = ego.speed - 5.0
        lane_vehicles[left_lane][0].position[0] = ego.position[0] + 90.0
        lane_vehicles[right_lane][0].position[0] = ego.position[0] + 45.0

        slower = highway.action_type.actions_indexes["SLOWER"]
        lane_left = highway.action_type.actions_indexes["LANE_LEFT"]
        policy = LaneStrategyPolicy(
            FixedActionPolicy(slower),
            strategy="fastest_safe_route",
        )

        action = policy.action(observation, env)
        _observation, _reward, _terminated, _truncated, info = env.step(action)

        assert action == lane_left
        assert info["safety_shield"]["effective_action"] == lane_left
        assert info["safety_shield"]["intervened"] is False
        assert info["lane_change_guard"]["strategy"] == "fastest_safe_route"
    finally:
        env.close()


def test_manual_lane_button_request_can_change_an_open_lane() -> None:
    env = make_env(
        "same_direction_flow",
        "flow_safe_max",
        maximum_safety_supervisor=True,
        lane_change_strategy="manual",
    )
    try:
        observation, _info = env.reset(seed=10_000)
        highway = env.unwrapped
        ego = highway.vehicle
        current_lane = int(ego.lane_index[2])
        target_lane = current_lane - 1
        for lane in range(3):
            for index, vehicle in enumerate(
                vehicle
                for vehicle in highway.road.vehicles
                if vehicle is not ego and int(vehicle.lane_index[2]) == lane
            ):
                vehicle.position[0] = (
                    ego.position[0] + 120.0 + lane * 10.0 + index * 5.0
                )
                vehicle.speed = ego.speed

        idle = highway.action_type.actions_indexes["IDLE"]
        lane_left = highway.action_type.actions_indexes["LANE_LEFT"]
        policy = LaneStrategyPolicy(
            FixedActionPolicy(idle),
            strategy="manual",
            manual_direction="left",
        )

        action = policy.action(observation, env)
        _observation, _reward, _terminated, _truncated, info = env.step(action)

        assert target_lane >= 0
        assert action == lane_left
        assert info["safety_shield"]["effective_action"] == lane_left
        assert info["safety_shield"]["intervened"] is False
        assert info["lane_change_guard"]["strategy"] == "manual"
    finally:
        env.close()


def test_manual_keep_lane_button_suppresses_model_lane_change() -> None:
    env = make_env(
        "same_direction_flow",
        "flow_safe_max",
        maximum_safety_supervisor=True,
        lane_change_strategy="manual",
    )
    try:
        observation, _info = env.reset(seed=10_000)
        highway = env.unwrapped
        lane_left = highway.action_type.actions_indexes["LANE_LEFT"]
        idle = highway.action_type.actions_indexes["IDLE"]
        policy = LaneStrategyPolicy(
            FixedActionPolicy(lane_left),
            strategy="manual",
            manual_direction="keep",
        )

        assert policy.action(observation, env) == idle
    finally:
        env.close()


def test_manual_dashboard_session_advances_without_resetting() -> None:
    session = make_manual_drive_session()
    try:
        original_env = session.env
        original_x = float(session.highway.vehicle.position[0])

        assert session.command("keep") == "Keeping lane"
        assert session.env is original_env
        assert session.metrics()["steps"] == 1
        assert float(session.highway.vehicle.position[0]) > original_x
    finally:
        session.close()


def test_live_manual_rendering_keeps_model_at_original_decision_rate() -> None:
    session = make_manual_drive_session()
    try:
        assert session.riskdrive.policy_frequency == 15
        assert isinstance(session.policy, FixedActionPolicy)

        for _ in range(6):
            session.tick()

        assert session.metrics()["steps"] == 6
        assert session.policy.calls == 2
    finally:
        session.close()


def test_manual_dashboard_safe_lane_button_controls_same_session() -> None:
    session = make_manual_drive_session()
    try:
        original_env = session.env
        highway = session.highway
        ego = highway.vehicle
        start_lane = int(ego.lane_index[2])
        target_lane = start_lane + 1
        for index, vehicle in enumerate(
            vehicle
            for vehicle in highway.road.vehicles
            if vehicle is not ego
        ):
            vehicle.position[0] = float(ego.position[0]) + 100.0 + index * 5.0
            vehicle.speed = ego.speed

        status = session.command("right")

        assert status in {"Lane change accepted", "Lane change in progress"}
        assert session.env is original_env
        assert int(ego.target_lane_index[2]) == target_lane
        assert session.metrics()["steps"] >= 1
    finally:
        session.close()


def test_manual_dashboard_rejects_right_edge_without_advancing() -> None:
    session = make_manual_drive_session()
    try:
        highway = session.highway
        ego = highway.vehicle
        rightmost_lane = int(highway.config["lanes_count"]) - 1
        rightmost_index = (
            ego.lane_index[0],
            ego.lane_index[1],
            rightmost_lane,
        )
        ego.lane_index = rightmost_index
        ego.target_lane_index = rightmost_index
        ego.position = highway.road.network.get_lane(rightmost_index).position(
            float(ego.position[0]),
            0.0,
        )

        assert session.command("right") == "cannot go further"
        assert session.metrics()["steps"] == 0
    finally:
        session.close()


def test_manual_dashboard_rejects_unsafe_lane_without_advancing() -> None:
    session = make_manual_drive_session()
    try:
        highway = session.highway
        ego = highway.vehicle
        target_lane = int(ego.lane_index[2]) + 1
        target_index = (
            ego.lane_index[0],
            ego.lane_index[1],
            target_lane,
        )
        blocking_vehicle = next(
            vehicle
            for vehicle in highway.road.vehicles
            if vehicle is not ego
        )
        blocking_vehicle.lane_index = target_index
        blocking_vehicle.target_lane_index = target_index
        blocking_vehicle.position = highway.road.network.get_lane(
            target_index
        ).position(float(ego.position[0]) + 5.0, 0.0)
        blocking_vehicle.speed = ego.speed

        assert session.command("right") == "Not safe lane change"
        assert session.metrics()["steps"] == 0
    finally:
        session.close()


def test_lane_strategy_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="strategy must be one of"):
        LaneStrategyPolicy(
            FixedActionPolicy(1),
            strategy="teleport",
        )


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


def test_smooth_following_uses_point_eight_mps_speed_steps() -> None:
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
        assert np.allclose(np.diff(target_speeds), 0.8)
    finally:
        env.close()


def test_maximum_supervisor_recovers_speed_gradually_on_open_road() -> None:
    env = make_env(
        "same_direction_flow",
        "flow_safe_max",
        maximum_safety_supervisor=True,
    )
    try:
        env.reset(seed=10_000)
        highway = env.unwrapped
        ego = highway.vehicle
        current_lane = int(ego.lane_index[2])
        for index, vehicle in enumerate(highway.road.vehicles):
            if vehicle is ego or int(vehicle.lane_index[2]) != current_lane:
                continue
            vehicle.position[0] = ego.position[0] + 120.0 + index * 5.0
            vehicle.speed = ego.speed
        ego.speed = 9.6
        ego.target_speed = 9.6

        idle = highway.action_type.actions_indexes["IDLE"]
        faster = highway.action_type.actions_indexes["FASTER"]
        _observation, _reward, _terminated, _truncated, info = env.step(idle)

        assert info["safety_shield"]["reason"] == "open_road_speed_recovery"
        assert info["safety_shield"]["dangerous_intervention"] is False
        assert info["safety_shield"]["effective_action"] == faster
        assert info["following_controller"]["normal_target_speed_step_mps"] == 0.8
        assert ego.KP_A == 1.0
        assert float(ego.target_speed) == pytest.approx(10.4)
    finally:
        env.close()


def test_maximum_supervisor_rejects_unnecessary_open_road_brake() -> None:
    env = make_env(
        "same_direction_flow",
        "flow_safe_max",
        maximum_safety_supervisor=True,
    )
    try:
        env.reset(seed=10_000)
        highway = env.unwrapped
        ego = highway.vehicle
        current_lane = int(ego.lane_index[2])
        for index, vehicle in enumerate(highway.road.vehicles):
            if vehicle is ego or int(vehicle.lane_index[2]) != current_lane:
                continue
            vehicle.position[0] = ego.position[0] + 120.0 + index * 5.0
            vehicle.speed = ego.speed

        slower = highway.action_type.actions_indexes["SLOWER"]
        idle = highway.action_type.actions_indexes["IDLE"]
        _observation, _reward, _terminated, _truncated, info = env.step(slower)

        assert info["safety_shield"]["reason"] == "unnecessary_brake_rejected"
        assert info["safety_shield"]["dangerous_intervention"] is False
        assert info["safety_shield"]["effective_action"] == idle
    finally:
        env.close()


def test_maximum_supervisor_allows_requested_slowing_when_lane_is_blocked() -> None:
    env = make_env(
        "same_direction_flow",
        "flow_safe_max",
        maximum_safety_supervisor=True,
    )
    try:
        env.reset(seed=10_000)
        highway = env.unwrapped
        ego = highway.vehicle
        current_lane = int(ego.lane_index[2])
        lead_vehicle = next(
            vehicle
            for vehicle in highway.road.vehicles
            if vehicle is not ego and int(vehicle.lane_index[2]) == current_lane
        )
        lead_vehicle.position[0] = ego.position[0] + 20.0
        lead_vehicle.speed = ego.speed

        slower = highway.action_type.actions_indexes["SLOWER"]
        _observation, _reward, _terminated, _truncated, info = env.step(slower)

        assert info["traffic_opportunity"]["current_lane_blocked"] is True
        assert info["safety_shield"]["intervened"] is False
        assert info["safety_shield"]["effective_action"] == slower
    finally:
        env.close()


def test_maximum_supervisor_removes_acceleration_limit_for_rear_threat() -> None:
    env = make_env(
        "same_direction_flow",
        "flow_safe_max",
        maximum_safety_supervisor=True,
    )
    try:
        env.reset(seed=10_000)
        highway = env.unwrapped
        ego = highway.vehicle
        current_lane = int(ego.lane_index[2])
        current_lane_vehicles = [
            vehicle
            for vehicle in highway.road.vehicles
            if vehicle is not ego and int(vehicle.lane_index[2]) == current_lane
        ]
        for index, vehicle in enumerate(current_lane_vehicles):
            vehicle.position[0] = ego.position[0] + 120.0 + index * 5.0
            vehicle.speed = ego.speed
        rear_vehicle = current_lane_vehicles[0]
        rear_vehicle.position[0] = ego.position[0] - 8.0
        rear_vehicle.speed = ego.speed + 8.0

        idle = highway.action_type.actions_indexes["IDLE"]
        faster = highway.action_type.actions_indexes["FASTER"]
        _observation, _reward, _terminated, _truncated, info = env.step(idle)

        assert info["safety_shield"]["reason"] == "rear_collision_escape"
        assert info["safety_shield"]["dangerous_intervention"] is True
        assert info["safety_shield"]["effective_action"] == faster
        assert ego.KP_A == pytest.approx(1.0 / 0.6)
        assert info["following_controller"][
            "rear_escape_acceleration_gain"
        ] == pytest.approx(1.0 / 0.6)
    finally:
        env.close()


def test_rear_threat_does_not_force_acceleration_into_blocked_traffic() -> None:
    env = make_env(
        "same_direction_flow",
        "flow_safe_max",
        maximum_safety_supervisor=True,
    )
    try:
        env.reset(seed=10_000)
        highway = env.unwrapped
        ego = highway.vehicle
        current_lane = int(ego.lane_index[2])
        current_lane_vehicles = [
            vehicle
            for vehicle in highway.road.vehicles
            if vehicle is not ego and int(vehicle.lane_index[2]) == current_lane
        ]
        lead_vehicle, rear_vehicle = current_lane_vehicles[:2]
        lead_vehicle.position[0] = ego.position[0] + 15.0
        lead_vehicle.speed = ego.speed
        rear_vehicle.position[0] = ego.position[0] - 8.0
        rear_vehicle.speed = ego.speed + 8.0
        for index, vehicle in enumerate(current_lane_vehicles[2:]):
            vehicle.position[0] = ego.position[0] + 120.0 + index * 5.0
            vehicle.speed = ego.speed

        idle = highway.action_type.actions_indexes["IDLE"]
        _observation, _reward, _terminated, _truncated, info = env.step(idle)

        assert info["traffic_opportunity"]["current_lane_blocked"] is True
        assert info["safety_shield"]["reason"] != "rear_collision_escape"
        assert ego.KP_A == 1.0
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


def test_collision_free_success_is_separate_from_flow_requirement() -> None:
    metrics = EpisodeMetrics(steps=10, speed_sum=100, collision=False)

    result = metrics.to_dict(
        policy_frequency=5,
        horizon_completed=True,
        minimum_success_speed_mps=17.5,
    )

    assert result["speed_requirement_met"] is False
    assert result["success"] is True
    assert result["flow_adjusted_success"] is False


def test_collision_prevents_both_success_measurements() -> None:
    metrics = EpisodeMetrics(steps=10, speed_sum=200, collision=True)

    result = metrics.to_dict(policy_frequency=5, horizon_completed=True)

    assert result["success"] is False
    assert result["flow_adjusted_success"] is False


def test_no_collision_counts_as_success_before_flow_qualification() -> None:
    metrics = EpisodeMetrics(steps=5, speed_sum=25, collision=False)

    result = metrics.to_dict(
        policy_frequency=5,
        horizon_completed=False,
        minimum_success_speed_mps=17.5,
    )

    assert result["success"] is True
    assert result["flow_adjusted_success"] is False


def test_gridlock_low_speed_can_complete_when_every_step_is_traffic_limited() -> None:
    metrics = EpisodeMetrics(
        steps=10,
        speed_sum=100,
        traffic_limited_steps=10,
    )

    result = metrics.to_dict(
        policy_frequency=5,
        horizon_completed=True,
        minimum_success_speed_mps=17.5,
    )

    assert result["average_speed_mps"] == 10.0
    assert result["traffic_limited_fraction"] == 1.0
    assert result["speed_opportunity_compliance"] == 1.0
    assert result["flow_adjusted_success"] is True


def test_open_road_low_speed_still_fails_flow_adjusted_success() -> None:
    metrics = EpisodeMetrics(
        steps=10,
        speed_sum=100,
        speed_opportunity_steps=10,
        speed_opportunity_met_steps=0,
        avoidable_slow_steps=10,
    )

    result = metrics.to_dict(
        policy_frequency=5,
        horizon_completed=True,
        minimum_success_speed_mps=17.5,
    )

    assert result["traffic_limited_fraction"] == 0.0
    assert result["speed_opportunity_compliance"] == 0.0
    assert result["avoidable_slow_steps"] == 10
    assert result["flow_adjusted_success"] is False


def test_traffic_opportunity_requires_a_safe_meaningfully_better_lane() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_max",
        maximum_safety_supervisor=True,
    )
    try:
        env.reset(seed=10_000)
        highway = env.highway
        ego = highway.vehicle
        background = [
            vehicle
            for vehicle in highway.road.vehicles
            if vehicle is not ego
        ]
        lane_leads = {
            lane: next(
                vehicle
                for vehicle in background
                if int(vehicle.lane_index[2]) == lane
            )
            for lane in range(3)
        }
        for index, vehicle in enumerate(background):
            vehicle.position[0] = ego.position[0] + 150.0 + index * 5.0
            vehicle.speed = ego.speed
        for vehicle in lane_leads.values():
            vehicle.position[0] = ego.position[0] + 20.0
            vehicle.speed = ego.speed - 5.0

        blocked = env._traffic_opportunity(env._state())

        assert blocked["current_lane_blocked"] is True
        assert blocked["safe_escape_lane_available"] is False
        assert blocked["traffic_limited"] is True

        current_lane = int(ego.lane_index[2])
        open_lane = current_lane - 1 if current_lane > 0 else current_lane + 1
        lane_leads[open_lane].position[0] = ego.position[0] + 100.0

        escapable = env._traffic_opportunity(env._state())

        assert escapable["current_lane_blocked"] is True
        assert escapable["safe_escape_lane_available"] is True
        assert escapable["traffic_limited"] is False
    finally:
        env.close()


def test_traffic_limited_step_is_exempt_from_speed_deficit_penalty() -> None:
    env = make_env(
        "same_direction_flow",
        "safety_max",
        maximum_safety_supervisor=True,
    )
    try:
        env.reset(seed=10_000)
        highway = env.highway
        ego = highway.vehicle
        ego.speed = 10.0
        ego.target_speed = 10.0
        background = [
            vehicle
            for vehicle in highway.road.vehicles
            if vehicle is not ego
        ]
        for index, vehicle in enumerate(background):
            vehicle.position[0] = ego.position[0] + 150.0 + index * 5.0
            vehicle.speed = 10.0
        for lane in range(3):
            lead = next(
                vehicle
                for vehicle in background
                if int(vehicle.lane_index[2]) == lane
            )
            lead.position[0] = ego.position[0] + 20.0
            lead.speed = 10.0
            if hasattr(lead, "target_speed"):
                lead.target_speed = 10.0
        idle = highway.action_type.actions_indexes["IDLE"]

        _observation, _reward, _terminated, _truncated, info = env.step(idle)

        assert info["traffic_opportunity"]["traffic_limited"] is True
        assert info["traffic_opportunity"]["flow_target_speed_mps"] == pytest.approx(
            10.0,
            abs=0.5,
        )
        assert info["reward_components"]["speed_deficit"] == 0.0
        assert info["reward_components"]["safe_speed"] >= 0.95
    finally:
        env.close()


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
