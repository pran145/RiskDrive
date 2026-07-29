from __future__ import annotations

import numpy as np
import pytest

from riskdrive.merge.environment import MergeTrafficEnv
from riskdrive.merge.observation_v2 import MergeObservationV2Type


def test_v2_observation_adds_cut_in_motion_without_changing_v1() -> None:
    v1 = MergeTrafficEnv(
        {
            "traffic_level": "merge_extreme",
            "merge_observation_version": "v1",
        }
    )
    v2 = MergeTrafficEnv(
        {
            "traffic_level": "merge_extreme",
            "merge_observation_version": "v2",
        }
    )
    try:
        v1_observation, _info = v1.reset(seed=12)
        v2_observation, _info = v2.reset(seed=12)

        assert v1_observation.shape == (34,)
        assert v2_observation.shape == (42,)
        assert v2_observation.dtype == np.float32
        gap_index = v2.observation_type.encoder.feature_names.index(
            "gap_acceptable"
        )
        np.testing.assert_allclose(
            np.delete(v2_observation[:34], gap_index),
            np.delete(v1_observation, gap_index),
        )
        assert isinstance(v2.observation_type, MergeObservationV2Type)
        assert v2.observation_space.contains(v2_observation)
    finally:
        v1.close()
        v2.close()


def test_v2_reports_physical_rightward_motion_from_adjacent_lane() -> None:
    env = MergeTrafficEnv(
        {
            "traffic_level": "merge_extreme",
            "merge_observation_version": "v2",
        }
    )
    try:
        env.reset(seed=33)
        ego = env.vehicle
        ego.position[0] = 300.0
        adjacent_vehicles = [
            vehicle
            for vehicle in env.road.vehicles
            if getattr(vehicle, "riskdrive_merge_flow", False)
            and int(vehicle.lane_index[2])
            == env.road_spec.rightmost_highway_lane_id - 1
        ]
        adjacent, *other_adjacent = adjacent_vehicles
        adjacent.position[0] = 330.0
        adjacent.speed = 24.0
        adjacent.heading = 0.1
        for index, vehicle in enumerate(other_adjacent):
            vehicle.position[0] = 700.0 + index * 20.0

        observation = env.observation_type.observe()
        snapshot = env.observation_type.last_snapshot

        assert snapshot is not None
        assert snapshot.adjacent_front_present is True
        assert snapshot.adjacent_front_gap_m == pytest.approx(30.0)
        assert snapshot.adjacent_front_rightward_speed_mps == pytest.approx(
            24.0 * np.sin(0.1)
        )
        assert observation.shape == (42,)
        assert observation[-1] == pytest.approx(0.0)
        assert observation[-5] > 0.0
    finally:
        env.close()


def test_v2_marks_nearby_adjacent_vehicle_as_cut_in_conflict() -> None:
    env = MergeTrafficEnv(
        {
            "traffic_level": "merge_light",
            "merge_observation_version": "v2",
        }
    )
    try:
        env.reset(seed=12)
        ego = env.vehicle
        ego.position[0] = 350.0
        target_lane = env.road_spec.rightmost_highway_lane_id
        adjacent_lane = target_lane - 1
        for vehicle in env.road.vehicles:
            if not getattr(vehicle, "riskdrive_merge_flow", False):
                continue
            if int(vehicle.lane_index[2]) == target_lane:
                vehicle.position[0] += 500.0
        adjacent_vehicles = [
            vehicle
            for vehicle in env.road.vehicles
            if getattr(vehicle, "riskdrive_merge_flow", False)
            and int(vehicle.lane_index[2]) == adjacent_lane
        ]
        adjacent, *other_adjacent = adjacent_vehicles
        adjacent.position[0] = 362.0
        for index, vehicle in enumerate(other_adjacent):
            vehicle.position[0] = 700.0 + index * 20.0

        env.observation_type.observe()
        snapshot = env.observation_type.last_snapshot

        assert snapshot is not None
        assert snapshot.front_gap_sufficient is True
        assert snapshot.rear_gap_sufficient is True
        assert snapshot.adjacent_front_gap_m == pytest.approx(12.0)
        assert snapshot.gap_acceptable is False
    finally:
        env.close()


def test_unknown_merge_observation_version_is_rejected() -> None:
    with pytest.raises(ValueError, match="observation version"):
        MergeTrafficEnv({"merge_observation_version": "future"})
