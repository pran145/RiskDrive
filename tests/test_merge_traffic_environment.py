from __future__ import annotations

import numpy as np
import pytest

from riskdrive.merge.environment import MergeTrafficEnv
from riskdrive.merge.traffic import (
    MERGE_CURRICULUM_LEVELS,
    MERGE_TRAFFIC_LEVELS,
)


def _flow_vehicles(env: MergeTrafficEnv) -> list:
    return [
        vehicle
        for vehicle in env.road.vehicles
        if getattr(vehicle, "riskdrive_merge_flow", False)
    ]


def test_merge_traffic_levels_are_new_and_increasing() -> None:
    assert MERGE_CURRICULUM_LEVELS == (
        "merge_easy",
        "merge_light",
        "merge_moderate",
        "merge_dense",
        "merge_extreme",
    )
    counts = [
        MERGE_TRAFFIC_LEVELS[name].npc_count
        for name in MERGE_CURRICULUM_LEVELS
    ]
    spacings = [
        MERGE_TRAFFIC_LEVELS[name].longitudinal_spacing_m
        for name in MERGE_CURRICULUM_LEVELS
    ]

    assert counts == sorted(counts)
    assert spacings == sorted(spacings, reverse=True)


def test_merge_controller_has_extra_low_and_high_speed_targets() -> None:
    env = MergeTrafficEnv({"traffic_level": "merge_extreme"})
    try:
        env.reset(seed=1)

        assert list(env.action_type.target_speeds) == [
            15.0,
            20.0,
            25.0,
            30.0,
            33.0,
        ]
    finally:
        env.close()


@pytest.mark.parametrize("level_name", MERGE_CURRICULUM_LEVELS)
def test_reset_places_ego_on_ramp_and_npcs_on_mainline(
    level_name: str,
) -> None:
    env = MergeTrafficEnv({"traffic_level": level_name})
    try:
        observation, info = env.reset(seed=120)
        flow = _flow_vehicles(env)
        level = MERGE_TRAFFIC_LEVELS[level_name]

        assert observation.shape == env.observation_space.shape
        assert observation.shape == (34,)
        assert observation.dtype == np.float32
        assert env.vehicle.lane_index == ("ramp_start", "shared_start", 0)
        assert float(env.vehicle.speed) == pytest.approx(12.0)
        assert info["on_ramp"] is True
        assert info["merge_zone"] == "ramp_approach"
        assert info["merge_allowed"] is False
        assert info["traffic_level"] == level_name
        assert info["flow_vehicle_count"] == level.npc_count
        assert info["training_reward_enabled"] is False
        assert len(flow) == level.npc_count
        assert len(env.road.vehicles) == level.npc_count + 1
        assert {int(vehicle.lane_index[2]) for vehicle in flow} == {0, 1, 2}
        assert all(float(vehicle.speed) > 0.0 for vehicle in flow)
        assert all(abs(float(vehicle.heading)) < 1e-6 for vehicle in flow)
        assert all(vehicle.route[-1][1] == "road_end" for vehicle in flow)
    finally:
        env.close()


def test_merge_flow_layout_is_seeded_and_reproducible() -> None:
    env = MergeTrafficEnv({"traffic_level": "merge_moderate"})
    try:
        signatures: list[tuple[tuple[object, ...], ...]] = []
        for _ in range(2):
            env.reset(seed=451)
            signatures.append(
                tuple(
                    (
                        int(vehicle.riskdrive_merge_slot),
                        vehicle.lane_index,
                        round(float(vehicle.position[0]), 6),
                        round(float(vehicle.speed), 6),
                    )
                    for vehicle in _flow_vehicles(env)
                )
            )
        assert signatures[0] == signatures[1]
    finally:
        env.close()


def test_mainline_flow_keeps_moving_forward_without_disappearing() -> None:
    env = MergeTrafficEnv({"traffic_level": "merge_dense"})
    try:
        _observation, _info = env.reset(seed=812)
        initial_flow = _flow_vehicles(env)
        initial_positions = {
            int(vehicle.riskdrive_merge_slot): float(vehicle.position[0])
            for vehicle in initial_flow
        }
        idle = env.action_type.actions_indexes["IDLE"]

        for _ in range(25):
            _observation, reward, terminated, truncated, info = env.step(idle)
            assert reward == pytest.approx(0.0)
            assert not terminated
            assert not truncated

        final_flow = _flow_vehicles(env)
        final_positions = {
            int(vehicle.riskdrive_merge_slot): float(vehicle.position[0])
            for vehicle in final_flow
        }
        assert set(final_positions) == set(initial_positions)
        assert info["flow_vehicle_count"] == len(initial_flow)
        assert all(
            final_positions[slot] > initial_positions[slot]
            for slot in initial_positions
        )
        assert all(float(vehicle.speed) >= 0.0 for vehicle in final_flow)
        assert not any(vehicle.crashed for vehicle in final_flow)
        assert all(
            int(vehicle.target_lane_index[2])
            <= env.road_spec.rightmost_highway_lane_id
            for vehicle in final_flow
        )
    finally:
        env.close()


def test_denser_levels_create_smaller_same_lane_starting_gaps() -> None:
    def median_gap(level_name: str) -> float:
        env = MergeTrafficEnv({"traffic_level": level_name})
        try:
            env.reset(seed=99)
            gaps: list[float] = []
            for lane_id in range(3):
                positions = sorted(
                    float(vehicle.position[0])
                    for vehicle in _flow_vehicles(env)
                    if int(vehicle.lane_index[2]) == lane_id
                )
                gaps.extend(np.diff(positions).tolist())
            return float(np.median(gaps))
        finally:
            env.close()

    assert median_gap("merge_dense") < median_gap("merge_moderate")
    assert median_gap("merge_moderate") < median_gap("merge_light")
    assert median_gap("merge_light") < median_gap("merge_easy")
    assert median_gap("merge_extreme") < median_gap("merge_dense")


def test_extreme_flow_has_seeded_independent_headways_and_wider_speeds() -> None:
    env = MergeTrafficEnv({"traffic_level": "merge_extreme"})
    try:
        env.reset(seed=404)
        flow = _flow_vehicles(env)
        level = MERGE_TRAFFIC_LEVELS["merge_extreme"]
        headways = [
            float(vehicle.riskdrive_merge_spawn_headway_m)
            for vehicle in flow
            if vehicle.riskdrive_merge_spawn_headway_m is not None
        ]
        speeds = [float(vehicle.speed) for vehicle in flow]

        assert len(flow) == 51
        assert len(headways) == 48
        assert np.std(headways) > 5.0
        assert min(headways) >= level.random_headway_range_m[0]
        assert max(headways) <= level.random_headway_range_m[1]
        assert {
            lane_id: sum(
                int(vehicle.lane_index[2]) == lane_id for vehicle in flow
            )
            for lane_id in range(3)
        } == {0: 17, 1: 17, 2: 17}
        assert min(speeds) >= level.speed_range_mps[0]
        assert max(speeds) <= level.speed_range_mps[1]
        assert max(speeds) - min(speeds) > 8.0
    finally:
        env.close()


def test_extreme_flow_changes_layout_across_seeds() -> None:
    env = MergeTrafficEnv({"traffic_level": "merge_extreme"})
    try:
        layouts = []
        for seed in (1, 2, 3):
            env.reset(seed=seed)
            layouts.append(
                tuple(
                    (
                        int(vehicle.lane_index[2]),
                        round(float(vehicle.position[0]), 3),
                        round(float(vehicle.speed), 3),
                    )
                    for vehicle in _flow_vehicles(env)
                )
            )

        assert len(set(layouts)) == len(layouts)
    finally:
        env.close()


def test_extreme_npcs_never_enter_the_on_ramp_lane() -> None:
    env = MergeTrafficEnv({"traffic_level": "merge_extreme"})
    try:
        env.reset(seed=2)
        idle = env.action_type.actions_indexes["IDLE"]

        for _step in range(80):
            _observation, _reward, terminated, truncated, _info = env.step(
                idle
            )
            assert not terminated
            assert not truncated
            assert all(
                int(vehicle.target_lane_index[2])
                <= env.road_spec.rightmost_highway_lane_id
                for vehicle in _flow_vehicles(env)
            )
        assert not any(
            vehicle.crashed for vehicle in _flow_vehicles(env)
        )
    finally:
        env.close()


def test_unknown_merge_traffic_level_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown merge traffic level"):
        MergeTrafficEnv({"traffic_level": "legacy_dense"})
