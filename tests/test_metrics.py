from __future__ import annotations

from types import SimpleNamespace

from riskdrive.metrics import EpisodeMetrics, observe_driving_state, serializable_state


def vehicle(x: float, speed: float, lane: int) -> SimpleNamespace:
    return SimpleNamespace(
        position=(x, lane * 4.0),
        speed=speed,
        lane_index=("a", "b", lane),
    )


def test_time_to_collision_and_near_collision() -> None:
    ego = vehicle(100, 25, 1)
    slower_car = vehicle(112, 20, 1)
    adjacent_car = vehicle(103, 10, 2)

    state = observe_driving_state(
        ego,
        [ego, slower_car, adjacent_car],
        near_gap_m=8.0,
        near_ttc_s=3.0,
    )

    assert state.nearest_ahead_gap == 12
    assert state.time_to_collision == 2.4
    assert state.near_collision is True


def test_adjacent_lane_does_not_affect_gap() -> None:
    ego = vehicle(100, 25, 1)
    adjacent_car = vehicle(101, 5, 2)
    state = observe_driving_state(
        ego,
        [ego, adjacent_car],
        near_gap_m=8.0,
        near_ttc_s=2.0,
    )
    assert serializable_state(state)["nearest_ahead_gap"] is None
    assert state.near_collision is False


def test_episode_summary() -> None:
    metrics = EpisodeMetrics(
        steps=10,
        speed_sum=200,
        collision=False,
        shield_interventions=3,
        dangerous_supervisor_interventions=1,
        routine_supervisor_interventions=2,
        initial_background_vehicles_ahead=8,
        initial_background_vehicles_behind=4,
        initial_rear_catchup_vehicles=2,
    )
    result = metrics.to_dict(policy_frequency=5, horizon_completed=True)
    assert result["duration_seconds"] == 2
    assert result["average_speed_mps"] == 20
    assert result["dangerous_supervisor_interventions"] == 1
    assert result["routine_supervisor_interventions"] == 2
    assert result["initial_background_vehicles_ahead"] == 8
    assert result["initial_background_vehicles_behind"] == 4
    assert result["initial_rear_catchup_vehicles"] == 2
    assert result["initial_ahead_traffic_present"] is True
    assert result["initial_rear_traffic_present"] is True
    assert result["success"] is True
