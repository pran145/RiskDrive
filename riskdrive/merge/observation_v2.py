"""Cut-in-aware current-state observation for the Extreme merge learner."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from gymnasium import spaces

from riskdrive.merge.observation import (
    MergeObservationEncoder,
    MergeObservationSnapshot,
    MergeObservationType,
)


class MergeObservationV2Encoder:
    """Extend V1 with physical motion from the lane left of the target lane."""

    MAX_GAP_M = 200.0
    MAX_RELATIVE_SPEED_MPS = 15.0
    MAX_LATERAL_SPEED_MPS = 5.0
    SENSOR_RANGE_M = 300.0
    ADJACENT_CUT_IN_BUFFER_M = 13.0

    feature_names: tuple[str, ...] = (
        *MergeObservationEncoder.feature_names,
        "adjacent_front_present",
        "adjacent_front_gap",
        "adjacent_front_relative_speed",
        "adjacent_front_rightward_speed",
        "adjacent_rear_present",
        "adjacent_rear_gap",
        "adjacent_rear_relative_speed",
        "adjacent_rear_rightward_speed",
    )

    def __init__(self) -> None:
        self.base_encoder = MergeObservationEncoder()

    @property
    def size(self) -> int:
        return len(self.feature_names)

    def snapshot(self, env: Any) -> MergeObservationSnapshot:
        base = self.base_encoder.snapshot(env)
        ego = env.vehicle
        ego_x = float(ego.position[0])
        ego_speed = float(ego.speed)
        adjacent_lane = env.road_spec.rightmost_highway_lane_id - 1
        adjacent_traffic = [
            vehicle
            for vehicle in env.road.vehicles
            if vehicle is not ego
            and bool(getattr(vehicle, "riskdrive_merge_flow", False))
            and int(vehicle.lane_index[2]) == adjacent_lane
            and abs(float(vehicle.position[0]) - ego_x)
            <= self.SENSOR_RANGE_M
        ]
        ahead = [
            vehicle
            for vehicle in adjacent_traffic
            if float(vehicle.position[0]) >= ego_x
        ]
        behind = [
            vehicle
            for vehicle in adjacent_traffic
            if float(vehicle.position[0]) < ego_x
        ]
        front = (
            min(ahead, key=lambda vehicle: float(vehicle.position[0]))
            if ahead
            else None
        )
        rear = (
            max(behind, key=lambda vehicle: float(vehicle.position[0]))
            if behind
            else None
        )
        front_gap = (
            max(float(front.position[0]) - ego_x, 0.0)
            if front is not None
            else None
        )
        rear_gap = (
            max(ego_x - float(rear.position[0]), 0.0)
            if rear is not None
            else None
        )
        adjacent_clear = (
            (
                front_gap is None
                or front_gap >= self.ADJACENT_CUT_IN_BUFFER_M
            )
            and (
                rear_gap is None
                or rear_gap >= self.ADJACENT_CUT_IN_BUFFER_M
            )
        )
        return replace(
            base,
            gap_acceptable=base.gap_acceptable and adjacent_clear,
            adjacent_front_present=front is not None,
            adjacent_front_gap_m=front_gap,
            adjacent_front_relative_speed_mps=(
                float(front.speed) - ego_speed
                if front is not None
                else None
            ),
            adjacent_front_rightward_speed_mps=(
                float(front.speed * np.sin(front.heading))
                if front is not None
                else None
            ),
            adjacent_rear_present=rear is not None,
            adjacent_rear_gap_m=rear_gap,
            adjacent_rear_relative_speed_mps=(
                float(rear.speed) - ego_speed
                if rear is not None
                else None
            ),
            adjacent_rear_rightward_speed_mps=(
                float(rear.speed * np.sin(rear.heading))
                if rear is not None
                else None
            ),
        )

    @staticmethod
    def _normalized_clearance(value: float | None) -> float:
        if value is None:
            return 1.0
        return float(np.clip(value / 200.0, 0.0, 1.0))

    @staticmethod
    def _normalized_motion(
        value: float | None,
        maximum: float,
    ) -> float:
        if value is None:
            return 0.0
        return float(np.clip(value / maximum, -1.0, 1.0))

    def encode(self, snapshot: MergeObservationSnapshot) -> np.ndarray:
        base = self.base_encoder.encode(snapshot)
        extra = np.asarray(
            [
                float(snapshot.adjacent_front_present),
                self._normalized_clearance(
                    snapshot.adjacent_front_gap_m
                ),
                self._normalized_motion(
                    snapshot.adjacent_front_relative_speed_mps,
                    self.MAX_RELATIVE_SPEED_MPS,
                ),
                self._normalized_motion(
                    snapshot.adjacent_front_rightward_speed_mps,
                    self.MAX_LATERAL_SPEED_MPS,
                ),
                float(snapshot.adjacent_rear_present),
                self._normalized_clearance(
                    snapshot.adjacent_rear_gap_m
                ),
                self._normalized_motion(
                    snapshot.adjacent_rear_relative_speed_mps,
                    self.MAX_RELATIVE_SPEED_MPS,
                ),
                self._normalized_motion(
                    snapshot.adjacent_rear_rightward_speed_mps,
                    self.MAX_LATERAL_SPEED_MPS,
                ),
            ],
            dtype=np.float32,
        )
        encoded = np.concatenate((base, extra), dtype=np.float32)
        if encoded.shape != (self.size,):
            raise RuntimeError(
                f"Merge V2 observation has shape {encoded.shape}; "
                f"expected {(self.size,)}."
            )
        return encoded


class MergeObservationV2Type(MergeObservationType):
    """HighwayEnv adapter exposing the new 42-value observation."""

    def __init__(self, env: Any, **kwargs: object) -> None:
        super().__init__(env, **kwargs)
        self.encoder = MergeObservationV2Encoder()
        self.last_snapshot: MergeObservationSnapshot | None = None

    def space(self) -> spaces.Box:
        return spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.encoder.size,),
            dtype=np.float32,
        )
