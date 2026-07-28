from __future__ import annotations

import pytest

from riskdrive.agents import RuleBasedPolicy
from riskdrive.config import DASHBOARD_SCENARIOS, TRAFFIC_SCENARIOS
from riskdrive.environment import make_env
from riskdrive.evaluation import run_episode


def test_rear_end_risk_is_one_additive_dashboard_scenario() -> None:
    scenario = TRAFFIC_SCENARIOS["rear_end_risk"]

    assert scenario.rear_end_risk is True
    assert scenario.rear_end_trigger_seconds == (5.0, 12.0)
    assert scenario.rear_end_collision_probability == pytest.approx(0.55)
    assert scenario.rear_end_near_miss_probability == pytest.approx(0.30)
    assert DASHBOARD_SCENARIOS.count("rear_end_risk") == 1
    assert TRAFFIC_SCENARIOS["flow_light"].rear_end_risk is False


def test_rear_end_layout_and_outcome_are_seeded_and_variable() -> None:
    env = make_env("rear_end_risk")
    outcomes: set[str] = set()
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
            outcomes.add(str(event["mode"]))
            lanes.add(int(event["lane"]))

            assert event["phase"] == "monitoring"
            assert 5.0 <= float(event["trigger_time_s"]) <= 12.0
            assert 120.0 <= float(event["initial_leader_distance_m"]) <= 180.0
            assert float(event["ego_distance_m"]) > 80.0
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

        assert outcomes == {"collision", "near_miss", "no_event"}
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


@pytest.mark.parametrize(
    ("seed", "mode", "npc_collision"),
    (
        (0, "near_miss", False),
        (1, "collision", True),
        (4, "no_event", False),
    ),
)
def test_rear_end_outcome_modes_execute(
    seed: int,
    mode: str,
    npc_collision: bool,
) -> None:
    result, _frames = run_episode(
        RuleBasedPolicy(),
        scenario="rear_end_risk",
        reward_profile="safety_v2",
        seed=seed,
        safety_shield=True,
        necessary_lane_changes_only=True,
    )

    assert result.metrics["rear_end_event_mode"] == mode
    assert result.metrics["rear_end_npc_collision"] is npc_collision
    assert result.metrics["rear_end_ego_involved"] is False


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
