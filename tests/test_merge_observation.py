from __future__ import annotations

import numpy as np
import pytest

from riskdrive.merge.environment import MergeTrafficEnv
from riskdrive.merge.observation import (
    MergeObservationEncoder,
    MergeObservationType,
)


def _feature_values(
    env: MergeTrafficEnv,
    observation: np.ndarray,
) -> dict[str, float]:
    observation_type = env.observation_type
    assert isinstance(observation_type, MergeObservationType)
    return dict(
        zip(
            observation_type.encoder.feature_names,
            observation,
            strict=True,
        )
    )


def test_merge_observation_has_stable_named_normalized_shape() -> None:
    env = MergeTrafficEnv({"traffic_level": "merge_moderate"})
    try:
        observation, info = env.reset(seed=91)
        encoder = MergeObservationEncoder()
        values = _feature_values(env, observation)

        assert encoder.size == 34
        assert observation.shape == (encoder.size,)
        assert observation.dtype == np.float32
        assert np.all(observation >= -1.0)
        assert np.all(observation <= 1.0)
        assert values["zone_ramp_approach"] == 1.0
        assert values["on_ramp"] == 1.0
        assert values["merge_allowed"] == 0.0
        assert values["ego_speed"] == pytest.approx(12.0 / 35.0)
        assert info["merge_observation"]["zone"] == "ramp_approach"
        assert "future_gap" not in encoder.feature_names
        assert "will_yield" not in encoder.feature_names
    finally:
        env.close()


@pytest.mark.parametrize(
    "level_name",
    (
        "merge_easy",
        "merge_light",
        "merge_moderate",
        "merge_dense",
        "merge_extreme",
    ),
)
@pytest.mark.parametrize("seed", (0, 17, 105))
def test_merge_observation_shape_is_fixed_across_levels_and_seeds(
    level_name: str,
    seed: int,
) -> None:
    env = MergeTrafficEnv({"traffic_level": level_name})
    try:
        observation, _info = env.reset(seed=seed)
        assert observation.shape == (34,)
        assert env.observation_space.contains(observation)
    finally:
        env.close()


def test_target_lane_sensor_reports_front_rear_gap_speed_and_ttc() -> None:
    env = MergeTrafficEnv({"traffic_level": "merge_moderate"})
    try:
        _observation, _info = env.reset(seed=42)
        ego = env.vehicle
        ego.position[0] = 25.0
        ego.speed = 12.0
        target_lane_vehicles = [
            vehicle
            for vehicle in env.road.vehicles
            if getattr(vehicle, "riskdrive_merge_flow", False)
            and int(vehicle.lane_index[2])
            == env.road_spec.rightmost_highway_lane_id
        ]
        assert len(target_lane_vehicles) >= 2
        front, rear, *others = target_lane_vehicles
        front.position[0] = 75.0
        front.speed = 10.0
        rear.position[0] = -25.0
        rear.speed = 20.0
        for index, vehicle in enumerate(others):
            vehicle.position[0] = 500.0 + index * 20.0

        observation_type = env.observation_type
        assert isinstance(observation_type, MergeObservationType)
        observation = observation_type.observe()
        snapshot = observation_type.last_snapshot
        assert snapshot is not None
        values = _feature_values(env, observation)

        assert snapshot.front_present is True
        assert snapshot.front_gap_m == pytest.approx(50.0)
        assert snapshot.front_relative_speed_mps == pytest.approx(-2.0)
        assert snapshot.front_ttc_s == pytest.approx(25.0)
        assert snapshot.rear_present is True
        assert snapshot.rear_gap_m == pytest.approx(50.0)
        assert snapshot.rear_relative_speed_mps == pytest.approx(8.0)
        assert snapshot.rear_ttc_s == pytest.approx(6.25)
        assert snapshot.gap_acceptable is True
        assert values["front_gap"] == pytest.approx(0.25)
        assert values["rear_gap"] == pytest.approx(0.25)
        assert values["rear_ttc"] == pytest.approx(0.625)
    finally:
        env.close()


def test_fast_close_rear_vehicle_marks_current_gap_unsafe() -> None:
    env = MergeTrafficEnv({"traffic_level": "merge_dense"})
    try:
        _observation, _info = env.reset(seed=9)
        ego = env.vehicle
        ego.position[0] = 25.0
        ego.speed = 12.0
        target_lane_vehicles = [
            vehicle
            for vehicle in env.road.vehicles
            if getattr(vehicle, "riskdrive_merge_flow", False)
            and int(vehicle.lane_index[2])
            == env.road_spec.rightmost_highway_lane_id
        ]
        rear = target_lane_vehicles[0]
        rear.position[0] = 15.0
        rear.speed = 28.0
        for index, vehicle in enumerate(target_lane_vehicles[1:]):
            vehicle.position[0] = 200.0 + index * 30.0

        observation_type = env.observation_type
        assert isinstance(observation_type, MergeObservationType)
        observation_type.observe()
        snapshot = observation_type.last_snapshot

        assert snapshot is not None
        assert snapshot.rear_gap_m == pytest.approx(10.0)
        assert snapshot.rear_ttc_s == pytest.approx(0.625)
        assert snapshot.rear_gap_sufficient is False
        assert snapshot.gap_acceptable is False
    finally:
        env.close()
