from __future__ import annotations

import pytest

from riskdrive.agents import HazardAwareRuleBasedPolicy
from riskdrive.config import (
    DASHBOARD_SCENARIOS,
    HAZARD_CURRICULUM_LEVELS,
    HAZARD_FLOW_CURRICULUM_LEVELS,
    HAZARD_FLOW_PROMOTION_THRESHOLDS,
    HAZARD_PROMOTION_THRESHOLDS,
    TRAFFIC_SCENARIOS,
)
from riskdrive.environment import make_env
from riskdrive.evaluation import run_episode
from riskdrive.hazards import HAZARD_PROFILES, HazardField, HazardKind
from riskdrive.observation import RoadObservationEncoder
from riskdrive.road_rules import BoundaryType
from riskdrive.train import curriculum_promotion_checks


def test_hazard_curriculum_reaches_emergency_escape_last() -> None:
    assert HAZARD_CURRICULUM_LEVELS == (
        "hazard_broken_avoidance",
        "hazard_solid_stop",
        "hazard_solid_emergency",
    )
    assert [
        HAZARD_PROMOTION_THRESHOLDS[level]
        for level in HAZARD_CURRICULUM_LEVELS
    ] == [0.85, 0.90, 0.95]


def test_hazard_flow_curriculum_increases_traffic_difficulty() -> None:
    assert HAZARD_FLOW_CURRICULUM_LEVELS == (
        "hazard_flow_easy",
        "hazard_flow_light",
        "hazard_flow_moderate",
        "hazard_flow_challenge",
    )
    assert [
        TRAFFIC_SCENARIOS[level].vehicles_count
        for level in HAZARD_FLOW_CURRICULUM_LEVELS
    ] == [6, 10, 14, 22]
    assert [
        HAZARD_FLOW_PROMOTION_THRESHOLDS[level]
        for level in HAZARD_FLOW_CURRICULUM_LEVELS
    ] == [0.80, 0.85, 0.90, 0.95]


def test_dashboard_hides_individual_hazard_scenarios_without_deleting_them() -> None:
    assert DASHBOARD_SCENARIOS == (
        "flow_easy",
        "flow_light",
        "flow_moderate",
        "same_direction_flow",
        "flow_challenge",
        "hazard_mixed",
    )
    hidden = {
        "hazard_broken_avoidance",
        "hazard_solid_stop",
        "hazard_solid_emergency",
        "hazard_flow_easy",
        "hazard_flow_light",
        "hazard_flow_moderate",
        "hazard_flow_challenge",
        "hazard_mixed_sudden_backup",
    }
    assert hidden.isdisjoint(DASHBOARD_SCENARIOS)
    assert hidden.issubset(TRAFFIC_SCENARIOS)


def test_hazard_promotion_rejects_success_with_lane_request_spam() -> None:
    summary = {
        "success_rate": 1.0,
        "collision_rate": 0.0,
        "rejected_lane_change_requests_per_episode": 40.0,
        "emergency_hazard_escapes_per_episode": 0.0,
    }

    checks = curriculum_promotion_checks(
        "hazard_broken_avoidance",
        summary,
        0.85,
    )

    assert checks["success_rate"] is True
    assert checks["zero_collisions"] is True
    assert checks["disciplined_lane_requests"] is False
    assert all(checks.values()) is False


def test_hazard_profile_resolves_relative_to_ego() -> None:
    field = HazardField.resolve(
        HAZARD_PROFILES["rockfall_broken_avoidance"],
        ego_x_m=100.0,
        lane_count=3,
    )

    assert len(field.hazards) == 1
    hazard = field.hazards[0]
    assert hazard.kind is HazardKind.ROCKFALL
    assert hazard.center_m == pytest.approx(290.0)
    assert hazard.blocked_lanes == (1,)
    assert field.nearest_distance(x_m=100.0, lane=0) == float("inf")
    assert field.nearest_distance(x_m=100.0, lane=1) == pytest.approx(187.0)


def test_mixed_hazard_is_additive_and_keeps_original_scenarios_unchanged() -> None:
    mixed = TRAFFIC_SCENARIOS["hazard_mixed"]

    assert mixed.variants == (
        "hazard_broken_avoidance",
        "hazard_broken_avoidance",
        "hazard_solid_stop",
        "hazard_solid_stop",
    )
    assert mixed.flow_variants == (
        "flow_easy",
        "flow_light",
        "flow_moderate",
        "flow_challenge",
    )
    assert mixed.dynamic_hazard is True
    backup = TRAFFIC_SCENARIOS["hazard_mixed_sudden_backup"]
    assert backup.variants == (
        *mixed.variants,
        "hazard_solid_emergency",
    )
    assert "hazard_mixed_sudden_backup" not in DASHBOARD_SCENARIOS
    assert TRAFFIC_SCENARIOS["hazard_broken_avoidance"].variants == ()
    assert TRAFFIC_SCENARIOS["hazard_broken_avoidance"].road_profile == "all_broken"
    assert TRAFFIC_SCENARIOS["hazard_solid_stop"].road_profile == "all_solid"
    assert TRAFFIC_SCENARIOS["hazard_solid_emergency"].road_profile == "all_solid"
    assert TRAFFIC_SCENARIOS["flow_easy"].dynamic_hazard is False
    assert TRAFFIC_SCENARIOS["flow_challenge"].variants == ()


@pytest.mark.parametrize(
    ("combined_name", "flow_name"),
    (
        ("hazard_flow_easy", "flow_easy"),
        ("hazard_flow_light", "flow_light"),
        ("hazard_flow_moderate", "flow_moderate"),
        ("hazard_flow_challenge", "flow_challenge"),
    ),
)
def test_hazard_flow_levels_inherit_existing_flow_without_mutating_it(
    combined_name: str,
    flow_name: str,
) -> None:
    combined = TRAFFIC_SCENARIOS[combined_name]
    flow = TRAFFIC_SCENARIOS[flow_name]

    assert combined.vehicles_count == flow.vehicles_count
    assert combined.vehicles_density == flow.vehicles_density
    assert combined.traffic_speed_range_mps == flow.traffic_speed_range_mps
    assert "hazard_solid_emergency" in combined.variants
    assert combined.dynamic_hazard is True
    assert flow.dynamic_hazard is False


def test_mixed_hazard_samples_all_variants_reproducibly() -> None:
    env = make_env("hazard_mixed")
    expected_profiles = {
        "hazard_broken_avoidance": (
            "all_broken",
            "rockfall_flow_distant",
            "distant",
        ),
        "hazard_solid_stop": (
            "all_solid",
            "landslide_flow_distant",
            "distant",
        ),
    }
    selected_by_seed: dict[int, tuple[str, str, float | None]] = {}
    distant_positions: set[float] = set()
    distant_lane_layouts: set[tuple[int, ...]] = set()
    try:
        for seed in range(30):
            _observation, info = env.reset(seed=seed)
            selected = info["scenario_variant"]
            flow = info["flow_variant"]
            activation_time = info["hazard_event"]["activation_time_s"]
            selected_by_seed[seed] = (selected, flow, activation_time)
            assert env.highway.config["road_profile"] == expected_profiles[selected][0]
            assert env.highway.pending_hazard_profile is None
            assert env.highway.config["hazard_profile"] == (
                expected_profiles[selected][1]
            )
            assert env.highway.hazard_field.active is True
            assert activation_time is None
            distant_positions.add(
                round(info["hazard_event"]["initial_distance_m"], 3)
            )
            distant_lane_layouts.add(
                tuple(info["hazard_event"]["blocked_lanes"])
            )
            assert info["hazard_event"]["phase"] == "normal_flow"
            assert info["hazard_event"]["corridor_vehicles_removed"] == 0
            assert info["hazard_context"]["detected"] is False

        assert {value[0] for value in selected_by_seed.values()} == set(
            expected_profiles
        )
        assert {value[1] for value in selected_by_seed.values()} == {
            "flow_easy",
            "flow_light",
            "flow_moderate",
            "flow_challenge",
        }
        assert len(distant_positions) >= 10
        assert len(distant_lane_layouts) >= 3

        for seed, expected in selected_by_seed.items():
            _observation, info = env.reset(seed=seed)
            assert (
                info["scenario_variant"],
                info["flow_variant"],
                info["hazard_event"]["activation_time_s"],
            ) == expected
    finally:
        env.close()


def test_hidden_backup_retains_the_previous_sudden_rockfall_variant() -> None:
    env = make_env("hazard_mixed_sudden_backup")
    try:
        for seed in range(50):
            _observation, info = env.reset(seed=seed)
            if info["scenario_variant"] == "hazard_solid_emergency":
                break
        else:
            raise AssertionError("Backup never sampled its sudden variant.")

        assert env.highway.pending_hazard_profile == (
            "rockfall_solid_emergency"
        )
        assert info["hazard_event"]["activation_time_s"] is not None
        assert env.highway.hazard_field.active is False
    finally:
        env.close()


def test_distant_flow_hazard_enters_sensor_range_and_triggers_early_plan() -> None:
    env = make_env("hazard_mixed")
    try:
        for seed in range(30):
            _observation, info = env.reset(seed=seed)
            if (
                info["scenario_variant"] == "hazard_broken_avoidance"
                and env.highway.hazard_field.hazards[0].blocks_lane(1)
            ):
                break
        else:
            raise AssertionError("No distant broken-line variant sampled.")

        hazard = env.highway.hazard_field.hazards[0]
        env.highway.vehicle.position[0] = hazard.start_m - 280.0
        snapshot = env._hazard_snapshot()
        assert snapshot.detected is True
        assert 0.25 < snapshot.confidence < 1.0
        assert snapshot.current_lane_distance_m == pytest.approx(280.0)

        policy = HazardAwareRuleBasedPolicy()
        action = policy.action(None, env)
        assert action in {
            env._action_indexes()["LANE_LEFT"],
            env._action_indexes()["LANE_RIGHT"],
        }
    finally:
        env.close()


def test_sudden_hazard_waits_for_warmup_and_has_recovery_phase() -> None:
    env = make_env("hazard_flow_easy")
    try:
        for seed in range(50):
            _observation, info = env.reset(seed=seed)
            if info["scenario_variant"] == "hazard_solid_emergency":
                break
        else:
            raise AssertionError("No sudden emergency variant sampled.")
        activation_time = info["hazard_event"]["activation_time_s"]
        vehicle_count = len(env.highway.road.vehicles)

        assert activation_time >= 10.0
        assert info["hazard_event"]["phase"] == "normal_flow"
        assert env.highway.activate_pending_hazard(activation_time - 0.1) is False
        assert env.highway.hazard_field.active is False
        assert env.highway.activate_pending_hazard(activation_time) is True
        assert env.highway.hazard_field.active is True
        assert len(env.highway.road.vehicles) == vehicle_count
        assert env.highway.hazard_corridor_vehicles_removed == 0

        env.highway.mark_hazard_resolved(activation_time + 2.0)
        assert env.highway.hazard_phase == "recovery"
        assert (
            env.highway.hazard_recovery_complete(activation_time + 6.9)
            is False
        )
        assert (
            env.highway.hazard_recovery_complete(activation_time + 7.0)
            is True
        )
    finally:
        env.close()


def test_other_traffic_diverts_before_ego_directly_detects_rockfall() -> None:
    result, _frames = run_episode(
        HazardAwareRuleBasedPolicy(),
        scenario="hazard_mixed",
        reward_profile="safety_v2",
        seed=11,
        safety_shield=True,
        necessary_lane_changes_only=True,
    )

    assert result.metrics["scenario_variant"] == "hazard_broken_avoidance"
    assert result.metrics["hazard_first_detected_distance_m"] >= 290.0
    assert result.metrics["hazard_first_traffic_cue_distance_m"] > (
        result.metrics["hazard_first_detected_distance_m"]
    )
    assert result.metrics["traffic_hazard_diversions"] >= 1
    assert result.metrics["collision"] is False
    assert result.metrics["success"] is True


def test_distant_rockfall_allows_signaled_broken_line_avoidance() -> None:
    env = make_env("hazard_broken_avoidance")
    try:
        observation, info = env.reset(seed=4)
        actions = env._action_indexes()
        encoder = RoadObservationEncoder()
        hazard_features = dict(
            zip(
                encoder.feature_names,
                observation[-encoder.size :],
                strict=True,
            )
        )

        assert info["hazard_context"]["kind"] == "rockfall"
        assert info["hazard_context"]["lane_blocked"] == [False, True, False]
        assert hazard_features["hazard_detected"] == 1.0
        assert hazard_features["hazard_kind_rockfall"] == 1.0
        assert hazard_features["hazard_lane_1_blocked"] == 1.0
        assert 0.0 < hazard_features["hazard_current_lane_distance"] < 1.0
        assert env._boundary(-1).marking is BoundaryType.BROKEN_WHITE

        _observation, _reward, terminated, truncated, info = env.step(
            actions["LANE_LEFT"]
        )
        assert not terminated
        assert not truncated
        assert info["control"]["lane_change_event"] == "request_accepted"
        assert info["control"]["safety"]["action"] == "none"

        for _ in range(30):
            _observation, _reward, terminated, truncated, info = env.step(
                actions["IDLE"]
            )
            if terminated or truncated or env.highway.vehicle.lane_index[2] == 0:
                break

        assert env.highway.vehicle.lane_index[2] == 0
        assert env.highway.vehicle.crashed is False
        assert env.episode_metrics.emergency_hazard_escapes == 0
        assert env.episode_metrics.hazard_collision is False
    finally:
        env.close()


def test_full_width_landslide_stops_vehicle_without_crossing_solid_line() -> None:
    env = make_env("hazard_solid_stop")
    try:
        _observation, info = env.reset(seed=5)
        actions = env._action_indexes()

        assert info["hazard_context"]["kind"] == "landslide"
        assert info["hazard_context"]["all_lanes_blocked"] is True
        assert info["hazard_context"]["braking_sufficient"] is True
        assert env._boundary(-1).marking is BoundaryType.SOLID_WHITE

        _observation, _reward, _terminated, _truncated, info = env.step(
            actions["IDLE"]
        )
        assert info["control"]["safety"]["action"] == "emergency_brake"
        assert info["control"]["safety"]["reason"] == (
            "hazard_full_road_blockage_stop"
        )

        for _ in range(60):
            if env.highway.vehicle.speed <= 1.0:
                break
            _observation, _reward, terminated, truncated, info = env.step(
                actions["IDLE"]
            )
            assert not terminated
            if truncated:
                break

        assert env.highway.vehicle.speed <= 1.0
        assert env.highway.vehicle.lane_index[2] == 1
        assert env.episode_metrics.safe_hazard_stops == 1
        assert env.episode_metrics.hazard_objective_completed is True
        assert env.episode_metrics.emergency_hazard_escapes == 0
        assert env.episode_metrics.hazard_collision is False
        assert info["episode_metrics"]["success"] is True
    finally:
        env.close()


def test_sudden_rockfall_can_trigger_one_safe_solid_line_escape() -> None:
    env = make_env("hazard_solid_emergency")
    try:
        _observation, info = env.reset(seed=6)
        actions = env._action_indexes()

        assert info["hazard_context"]["braking_sufficient"] is False
        assert info["hazard_context"]["all_lanes_blocked"] is False
        assert env._boundary(-1).marking is BoundaryType.SOLID_WHITE

        _observation, _reward, terminated, truncated, info = env.step(
            actions["IDLE"]
        )
        assert not terminated
        assert not truncated
        assert info["control"]["safety"]["action"] in {
            "emergency_steer_left",
            "emergency_steer_right",
        }
        assert info["control"]["safety"]["reason"] == (
            "hazard_braking_insufficient_adjacent_lane_safer"
        )
        assert info["control"]["lane_change_event"] == "ready"

        for _ in range(10):
            if env.highway.vehicle.lane_index[2] != 1:
                break
            _observation, _reward, terminated, truncated, _info = env.step(
                actions["IDLE"]
            )
            assert not terminated
            assert not truncated

        assert env.highway.vehicle.lane_index[2] in {0, 2}
        assert env.highway.vehicle.crashed is False
        assert env.episode_metrics.emergency_hazard_escapes == 1
        assert env.episode_metrics.hazard_collision is False
    finally:
        env.close()
