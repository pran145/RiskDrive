from __future__ import annotations

from collections import Counter

import pytest

from riskdrive.agents import HazardAwareRuleBasedPolicy
from riskdrive.config import DASHBOARD_SCENARIOS, TRAFFIC_SCENARIOS
from riskdrive.environment import make_env
from riskdrive.evaluation import run_episode


def test_legacy_rear_end_risk_is_preserved_but_hidden() -> None:
    scenario = TRAFFIC_SCENARIOS["rear_end_risk"]

    assert scenario.rear_end_risk is True
    assert scenario.rear_end_additive_actors is False
    assert scenario.rear_end_trigger_seconds == (1.5, 3.0)
    assert scenario.rear_end_collision_probability == pytest.approx(1.0)
    assert scenario.rear_end_near_miss_probability == pytest.approx(0.0)
    assert scenario.hazard_sensor_range_m == pytest.approx(320.0)
    assert "rear_end_risk" not in DASHBOARD_SCENARIOS
    assert TRAFFIC_SCENARIOS["flow_light"].rear_end_risk is False


def test_rear_end_flow_is_the_only_dashboard_rear_end_scenario() -> None:
    scenario = TRAFFIC_SCENARIOS["rear_end_flow"]

    assert scenario.rear_end_risk is True
    assert scenario.rear_end_additive_actors is False
    assert scenario.rear_end_flow_integrated is True
    assert scenario.rear_end_trigger_seconds == (3.0, 5.0)
    assert scenario.rear_end_distance_range_m == (190.0, 230.0)
    assert scenario.road_profile == "all_broken"
    assert scenario.flow_variants == (
        "flow_moderate",
        "same_direction_flow",
        "flow_challenge",
    )
    assert scenario.flow_vehicle_count_bonus == 4
    assert DASHBOARD_SCENARIOS.count("rear_end_flow") == 1


def test_rear_end_flow_uses_two_normal_flow_slots_as_crash_actors() -> None:
    scenario = TRAFFIC_SCENARIOS["rear_end_flow"]
    env = make_env("rear_end_flow")
    seen_flows: set[str] = set()
    try:
        for seed in range(30):
            _observation, info = env.reset(seed=seed)
            flow_name = str(info["flow_variant"])
            seen_flows.add(flow_name)
            flow = TRAFFIC_SCENARIOS[flow_name]
            actors = [
                vehicle
                for vehicle in env.highway.road.vehicles
                if hasattr(vehicle, "riskdrive_rear_end_actor")
            ]
            cluster = [
                vehicle
                for vehicle in env.highway.road.vehicles
                if getattr(
                    vehicle,
                    "riskdrive_rear_end_flow_cluster",
                    False,
                )
            ]

            assert len(actors) == 2
            assert len(cluster) == 10
            assert len(env.highway.road.vehicles) == (
                flow.vehicles_count + scenario.flow_vehicle_count_bonus + 1
            )
            leader_x = float(
                next(
                    actor
                    for actor in actors
                    if actor.riskdrive_rear_end_actor == "leader"
                ).position[0]
            )
            assert {int(vehicle.lane_index[2]) for vehicle in cluster} == {
                0,
                2,
            }
            assert all(
                abs(float(vehicle.position[0]) - leader_x) <= 155.1
                for vehicle in cluster
            )
            assert all(vehicle.enable_lane_change is False for vehicle in cluster)
            assert all(getattr(actor, "color", None) is None for actor in actors)
            assert (
                env.highway.config["other_vehicles_type"]
                == "riskdrive.road_environment.HazardAwareIDMVehicle"
            )
            assert env.highway.road_profile.name == "all_broken"

        assert seen_flows == set(scenario.flow_variants)
    finally:
        env.close()


def test_integrated_flow_crash_becomes_a_hazard_at_impact() -> None:
    env = make_env("rear_end_flow")
    try:
        _observation, info = env.reset(seed=2)
        idle = env.highway.action_type.actions_indexes["IDLE"]

        for _step in range(150):
            _observation, _reward, terminated, truncated, info = env.step(idle)
            event = info["rear_end_event"]
            if event["phase"] == "post_impact":
                break
            assert not (terminated or truncated)

        assert event["phase"] == "post_impact"
        assert event["npc_collision"] is True
        assert event["wreck_active"] is True
        assert event["settled_at_s"] is None
        assert info["hazard_context"]["detected"] is True
        assert info["hazard_context"]["kind"] == "debris"
    finally:
        env.close()


def test_rear_end_flow_replay_contains_visible_crash_timeline() -> None:
    env = make_env(
        "rear_end_flow",
        render_mode="rgb_array",
        render_camera="roadside",
        safety_shield=True,
        necessary_lane_changes_only=True,
    )
    try:
        observation, info = env.reset(seed=0)
        policy = HazardAwareRuleBasedPolicy()
        phase_steps: Counter[str] = Counter()
        initial_distance_m = float(info["rear_end_event"]["ego_distance_m"])
        impact_distance_m: float | None = None
        nearby_flow_at_impact: int | None = None

        for _step in range(225):
            action = policy.action(observation, env)
            observation, _reward, terminated, truncated, info = env.step(action)
            event = info["rear_end_event"]
            phase_steps[str(event["phase"])] += 1
            if event["impact_at_s"] is not None and impact_distance_m is None:
                impact_distance_m = float(event["ego_distance_m"])
                actors = [
                    vehicle
                    for vehicle in env.highway.road.vehicles
                    if hasattr(vehicle, "riskdrive_rear_end_actor")
                ]
                wreck_x = sum(
                    float(actor.position[0]) for actor in actors
                ) / len(actors)
                nearby_flow_at_impact = sum(
                    1
                    for vehicle in env.highway.road.vehicles
                    if getattr(
                        vehicle,
                        "riskdrive_rear_end_flow_cluster",
                        False,
                    )
                    and abs(float(vehicle.position[0]) - wreck_x) <= 170.0
                    and float(vehicle.speed) >= 15.0
                    and not vehicle.crashed
                )
            if terminated or truncated:
                break

        assert env.highway.config["scaling"] == pytest.approx(5.0)
        assert 170.0 <= initial_distance_m <= 230.0
        assert impact_distance_m is not None
        assert 90.0 <= impact_distance_m <= 225.0
        assert nearby_flow_at_impact is not None
        assert nearby_flow_at_impact >= 8
        assert phase_steps["monitoring"] >= 10
        assert phase_steps["active"] >= 10
        assert phase_steps["post_impact"] >= 3
        assert phase_steps["collision"] >= 1
        assert info["episode_metrics"]["rear_end_npc_collision"] is True
        assert info["episode_metrics"]["rear_end_ego_involved"] is False
        assert info["episode_metrics"]["collision"] is False
    finally:
        env.close()


@pytest.mark.parametrize("seed", (0, 1, 6))
def test_integrated_flow_policy_avoids_or_stops_for_same_lane_crash(
    seed: int,
) -> None:
    result, _frames = run_episode(
        HazardAwareRuleBasedPolicy(),
        scenario="rear_end_flow",
        reward_profile="safety_v2",
        seed=seed,
        safety_shield=True,
        necessary_lane_changes_only=True,
    )

    assert result.metrics["rear_end_event_lane"] == 1
    assert result.metrics["rear_end_npc_collision"] is True
    assert result.metrics["rear_end_ego_involved"] is False
    assert result.metrics["collision"] is False
    assert (
        result.metrics["lane_changes"] >= 1
        or result.metrics["safe_hazard_stops"] >= 1
    )
    assert result.metrics["hazard_objective_completed"] is True


def test_rear_end_layout_is_seeded_and_variable() -> None:
    env = make_env("rear_end_risk")
    lanes: set[int] = set()
    first_pass: dict[int, tuple[object, ...]] = {}
    try:
        for seed in range(30):
            _observation, info = env.reset(seed=seed)
            event = info["rear_end_event"]
            signature = (
                event["mode"],
                event["lane"],
                event["trigger_time_s"],
                event["reaction_delay_s"],
                event["initial_leader_distance_m"],
                event["initial_pair_gap_m"],
            )
            first_pass[seed] = signature
            lanes.add(int(event["lane"]))

            assert event["phase"] == "monitoring"
            assert event["mode"] == "collision"
            assert 1.5 <= float(event["trigger_time_s"]) <= 3.0
            assert 260.0 <= float(event["initial_leader_distance_m"]) <= 320.0
            assert 10.0 <= float(event["initial_pair_gap_m"]) <= 14.0
            assert float(event["ego_distance_m"]) > 240.0
            actors = [
                vehicle
                for vehicle in env.highway.road.vehicles
                if hasattr(vehicle, "riskdrive_rear_end_actor")
            ]
            assert {actor.riskdrive_rear_end_actor for actor in actors} == {
                "leader",
                "follower",
            }
            assert {int(actor.lane_index[2]) for actor in actors} == {
                int(event["lane"])
            }

        assert lanes == {0, 1, 2}

        for seed, expected in first_pass.items():
            _observation, info = env.reset(seed=seed)
            event = info["rear_end_event"]
            assert (
                event["mode"],
                event["lane"],
                event["trigger_time_s"],
                event["reaction_delay_s"],
                event["initial_leader_distance_m"],
                event["initial_pair_gap_m"],
            ) == expected
    finally:
        env.close()


@pytest.mark.parametrize("seed", (0, 1, 2, 4, 6))
def test_rear_end_collision_becomes_stationary_wreck(seed: int) -> None:
    env = make_env("rear_end_risk")
    try:
        _observation, _info = env.reset(seed=seed)
        initial_vehicle_count = len(env.highway.road.vehicles)
        idle = env.highway.action_type.actions_indexes["IDLE"]
        wreck_positions: tuple[float, float] | None = None
        wreck_lateral_positions: tuple[float, float] | None = None
        phases: list[str] = []
        actor_tracks: dict[str, list[float]] = {"leader": [], "follower": []}
        impact_distance_m: float | None = None
        settled_distance_m: float | None = None
        post_impact_gap_m: float | None = None
        actors = [
            vehicle
            for vehicle in env.highway.road.vehicles
            if hasattr(vehicle, "riskdrive_rear_end_actor")
        ]
        assert actors[0].color != actors[1].color
        for _step in range(225):
            _observation, _reward, terminated, truncated, info = env.step(idle)
            actors = [
                vehicle
                for vehicle in env.highway.road.vehicles
                if hasattr(vehicle, "riskdrive_rear_end_actor")
            ]
            assert all(float(actor.speed) >= 0.0 for actor in actors)
            event = info["rear_end_event"]
            phase = str(event["phase"])
            if not phases or phases[-1] != phase:
                phases.append(phase)
            for actor in actors:
                actor_tracks[str(actor.riskdrive_rear_end_actor)].append(
                    float(actor.position[0])
                )
            if phase == "post_impact":
                assert float(actors[0].speed) == pytest.approx(
                    float(actors[1].speed)
                )
                if impact_distance_m is None:
                    impact_distance_m = float(event["ego_distance_m"])
                    post_impact_gap_m = float(event["pair_gap_m"])
            if event["wreck_active"]:
                wreck_positions = tuple(
                    float(actor.position[0]) for actor in actors
                )
                wreck_lateral_positions = tuple(
                    float(actor.position[1]) for actor in actors
                )
                settled_distance_m = float(event["ego_distance_m"])
                break
            assert not (terminated or truncated)

        assert phases == ["monitoring", "active", "post_impact", "collision"]
        assert impact_distance_m is not None
        assert settled_distance_m is not None
        assert impact_distance_m > settled_distance_m > 190.0
        assert post_impact_gap_m is not None
        assert 4.0 <= post_impact_gap_m <= 5.01
        for track in actor_tracks.values():
            movements = [
                current - previous
                for previous, current in zip(track, track[1:], strict=False)
            ]
            assert all(0.0 <= movement <= 6.0 for movement in movements)
        assert wreck_positions is not None
        assert wreck_lateral_positions is not None
        assert info["rear_end_event"]["npc_collision"] is True
        assert info["rear_end_event"]["wreck_blocked_lanes"] == [
            info["rear_end_event"]["lane"]
        ]
        assert info["hazard_context"]["detected"] is True
        assert info["hazard_context"]["kind"] == "debris"
        assert len(env.highway.road.vehicles) == initial_vehicle_count
        assert abs(wreck_positions[0] - wreck_positions[1]) <= actors[0].LENGTH
        assert abs(
            wreck_lateral_positions[0] - wreck_lateral_positions[1]
        ) == pytest.approx(0.0)
        assert float(actors[0].heading) == pytest.approx(
            float(actors[1].heading)
        )
        settling_duration_s = (
            float(info["rear_end_event"]["settled_at_s"])
            - float(info["rear_end_event"]["impact_at_s"])
        )
        assert 0.75 <= settling_duration_s <= 2.0

        for _step in range(30):
            _observation, _reward, _terminated, _truncated, _info = env.step(idle)
        assert tuple(float(actor.position[0]) for actor in actors) == pytest.approx(
            wreck_positions
        )
        assert tuple(float(actor.position[1]) for actor in actors) == pytest.approx(
            wreck_lateral_positions
        )
        assert [float(actor.speed) for actor in actors] == [0.0, 0.0]
    finally:
        env.close()


@pytest.mark.parametrize("seed", (0, 2, 4, 6))
def test_hazard_aware_policy_avoids_rear_end_wreck(seed: int) -> None:
    result, _frames = run_episode(
        HazardAwareRuleBasedPolicy(),
        scenario="rear_end_risk",
        reward_profile="safety_v2",
        seed=seed,
        safety_shield=True,
        necessary_lane_changes_only=True,
    )

    assert result.metrics["rear_end_event_mode"] == "collision"
    assert result.metrics["rear_end_npc_collision"] is True
    assert result.metrics["rear_end_ego_involved"] is False
    assert result.metrics["collision"] is False


def test_existing_flow_does_not_create_rear_end_actors() -> None:
    env = make_env("flow_light")
    try:
        _observation, info = env.reset(seed=0)
        assert "rear_end_event" not in info
        assert not any(
            hasattr(vehicle, "riskdrive_rear_end_actor")
            for vehicle in env.highway.road.vehicles
        )
    finally:
        env.close()
