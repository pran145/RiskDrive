"""Fixed-size current-state observation for the isolated merge learner."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

import numpy as np
from gymnasium import spaces
from highway_env.envs.common.observation import ObservationType

from riskdrive.merge.control import MergePhase
from riskdrive.merge.geometry import MergeRoadSpec, MergeZone


@dataclass(frozen=True)
class MergeObservationSnapshot:
    """Raw, human-readable merge sensor values at one policy step."""

    zone: MergeZone
    on_ramp: bool
    merge_allowed: bool
    ego_speed_mps: float
    mainline_mean_speed_mps: float
    speed_error_mps: float
    distance_to_merge_start_m: float
    distance_to_merge_end_m: float
    distance_to_taper_end_m: float
    front_present: bool
    front_gap_m: float | None
    front_relative_speed_mps: float | None
    front_ttc_s: float | None
    rear_present: bool
    rear_gap_m: float | None
    rear_relative_speed_mps: float | None
    rear_ttc_s: float | None
    front_gap_sufficient: bool
    rear_gap_sufficient: bool
    gap_acceptable: bool
    signal_on: bool
    signal_progress: float
    merge_phase: MergePhase
    adjacent_front_present: bool = False
    adjacent_front_gap_m: float | None = None
    adjacent_front_relative_speed_mps: float | None = None
    adjacent_front_rightward_speed_mps: float | None = None
    adjacent_rear_present: bool = False
    adjacent_rear_gap_m: float | None = None
    adjacent_rear_relative_speed_mps: float | None = None
    adjacent_rear_rightward_speed_mps: float | None = None

    def to_dict(self) -> dict[str, object]:
        values = asdict(self)
        values["zone"] = self.zone.value
        values["merge_phase"] = self.merge_phase.value
        return values


class MergeObservationEncoder:
    """Sense present traffic and encode it without privileged future state."""

    MAX_SPEED_MPS = 35.0
    MAX_RELATIVE_SPEED_MPS = 15.0
    MAX_GAP_M = 200.0
    MAX_TTC_S = 10.0
    FRONT_MIN_GAP_M = 12.0
    FRONT_HEADWAY_S = 1.2
    REAR_MIN_GAP_M = 10.0
    REAR_HEADWAY_S = 1.0
    SENSOR_RANGE_M = 300.0

    feature_names: tuple[str, ...] = (
        *(f"zone_{zone.value}" for zone in MergeZone),
        "ego_speed",
        "mainline_mean_speed",
        "speed_error",
        "on_ramp",
        "merge_allowed",
        "distance_to_merge_start",
        "distance_to_merge_end",
        "distance_to_taper_end",
        "front_present",
        "front_gap",
        "front_relative_speed",
        "front_ttc",
        "rear_present",
        "rear_gap",
        "rear_relative_speed",
        "rear_ttc",
        "front_gap_sufficient",
        "rear_gap_sufficient",
        "gap_acceptable",
        "signal_on",
        "signal_progress",
        *(f"phase_{phase.value}" for phase in MergePhase),
    )

    @property
    def size(self) -> int:
        return len(self.feature_names)

    @staticmethod
    def _normalized_clearance(
        value: float | None,
        maximum: float,
    ) -> float:
        if value is None or not isfinite(value):
            return 1.0
        return float(np.clip(value / maximum, 0.0, 1.0))

    @staticmethod
    def _ttc(
        gap_m: float | None,
        closing_speed_mps: float,
    ) -> float | None:
        if gap_m is None or closing_speed_mps <= 0.0:
            return None
        return gap_m / closing_speed_mps

    def snapshot(self, env: Any) -> MergeObservationSnapshot:
        spec: MergeRoadSpec = env.road_spec
        ego = env.vehicle
        ego_x = float(ego.position[0])
        ego_speed = max(float(ego.speed), 0.0)
        on_ramp = bool(env._ego_on_ramp())
        zone = spec.zone_at(ego_x, on_ramp=on_ramp)
        target_lane = spec.rightmost_highway_lane_id

        target_traffic = [
            vehicle
            for vehicle in env.road.vehicles
            if vehicle is not ego
            and bool(getattr(vehicle, "riskdrive_merge_flow", False))
            and int(vehicle.lane_index[2]) == target_lane
            and abs(float(vehicle.position[0]) - ego_x) <= self.SENSOR_RANGE_M
        ]
        ahead = [
            vehicle
            for vehicle in target_traffic
            if float(vehicle.position[0]) >= ego_x
        ]
        behind = [
            vehicle
            for vehicle in target_traffic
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
        front_relative_speed = (
            float(front.speed) - ego_speed if front is not None else None
        )
        rear_relative_speed = (
            float(rear.speed) - ego_speed if rear is not None else None
        )
        front_ttc = self._ttc(
            front_gap,
            -front_relative_speed if front_relative_speed is not None else 0.0,
        )
        rear_ttc = self._ttc(
            rear_gap,
            rear_relative_speed if rear_relative_speed is not None else 0.0,
        )

        nearby_speeds = [
            float(vehicle.speed)
            for vehicle in env.road.vehicles
            if vehicle is not ego
            and bool(getattr(vehicle, "riskdrive_merge_flow", False))
            and abs(float(vehicle.position[0]) - ego_x) <= self.SENSOR_RANGE_M
        ]
        if nearby_speeds:
            mainline_mean_speed = float(np.mean(nearby_speeds))
        elif env.active_traffic_level is not None:
            low, high = env.active_traffic_level.speed_range_mps
            mainline_mean_speed = 0.5 * (low + high)
        else:
            mainline_mean_speed = 0.0

        front_required = self.FRONT_MIN_GAP_M + self.FRONT_HEADWAY_S * ego_speed
        rear_speed = float(rear.speed) if rear is not None else 0.0
        rear_required = self.REAR_MIN_GAP_M + self.REAR_HEADWAY_S * rear_speed
        front_gap_sufficient = (
            front_gap is None or front_gap >= front_required
        )
        rear_gap_sufficient = rear_gap is None or rear_gap >= rear_required
        controller = getattr(env, "merge_controller", None)
        if controller is None:
            signal_on = False
            signal_progress = 0.0
            merge_phase = MergePhase.APPROACH
        else:
            signal_on = bool(controller.signal_on)
            signal_progress = float(
                controller.signal_progress(
                    elapsed_s=float(env.time),
                    x_m=ego_x,
                )
            )
            merge_phase = controller.phase

        return MergeObservationSnapshot(
            zone=zone,
            on_ramp=on_ramp,
            merge_allowed=on_ramp and spec.merge_allowed(ego_x),
            ego_speed_mps=ego_speed,
            mainline_mean_speed_mps=mainline_mean_speed,
            speed_error_mps=ego_speed - mainline_mean_speed,
            distance_to_merge_start_m=max(
                spec.merge_window_start_m - ego_x,
                0.0,
            ),
            distance_to_merge_end_m=max(
                spec.merge_window_end_m - ego_x,
                0.0,
            ),
            distance_to_taper_end_m=(
                spec.distance_to_taper_end(ego_x) if on_ramp else 0.0
            ),
            front_present=front is not None,
            front_gap_m=front_gap,
            front_relative_speed_mps=front_relative_speed,
            front_ttc_s=front_ttc,
            rear_present=rear is not None,
            rear_gap_m=rear_gap,
            rear_relative_speed_mps=rear_relative_speed,
            rear_ttc_s=rear_ttc,
            front_gap_sufficient=front_gap_sufficient,
            rear_gap_sufficient=rear_gap_sufficient,
            gap_acceptable=front_gap_sufficient and rear_gap_sufficient,
            signal_on=signal_on,
            signal_progress=signal_progress,
            merge_phase=merge_phase,
        )

    def encode(self, snapshot: MergeObservationSnapshot) -> np.ndarray:
        zone_values = [float(snapshot.zone is zone) for zone in MergeZone]
        front_relative_speed = (
            snapshot.front_relative_speed_mps
            if snapshot.front_relative_speed_mps is not None
            else 0.0
        )
        rear_relative_speed = (
            snapshot.rear_relative_speed_mps
            if snapshot.rear_relative_speed_mps is not None
            else 0.0
        )
        values = [
            *zone_values,
            float(
                np.clip(
                    snapshot.ego_speed_mps / self.MAX_SPEED_MPS,
                    0.0,
                    1.0,
                )
            ),
            float(
                np.clip(
                    snapshot.mainline_mean_speed_mps / self.MAX_SPEED_MPS,
                    0.0,
                    1.0,
                )
            ),
            float(
                np.clip(
                    snapshot.speed_error_mps / self.MAX_RELATIVE_SPEED_MPS,
                    -1.0,
                    1.0,
                )
            ),
            float(snapshot.on_ramp),
            float(snapshot.merge_allowed),
            self._normalized_clearance(
                snapshot.distance_to_merge_start_m,
                350.0,
            ),
            self._normalized_clearance(
                snapshot.distance_to_merge_end_m,
                650.0,
            ),
            self._normalized_clearance(
                snapshot.distance_to_taper_end_m,
                750.0,
            ),
            float(snapshot.front_present),
            self._normalized_clearance(
                snapshot.front_gap_m,
                self.MAX_GAP_M,
            ),
            float(
                np.clip(
                    front_relative_speed / self.MAX_RELATIVE_SPEED_MPS,
                    -1.0,
                    1.0,
                )
            ),
            self._normalized_clearance(
                snapshot.front_ttc_s,
                self.MAX_TTC_S,
            ),
            float(snapshot.rear_present),
            self._normalized_clearance(
                snapshot.rear_gap_m,
                self.MAX_GAP_M,
            ),
            float(
                np.clip(
                    rear_relative_speed / self.MAX_RELATIVE_SPEED_MPS,
                    -1.0,
                    1.0,
                )
            ),
            self._normalized_clearance(
                snapshot.rear_ttc_s,
                self.MAX_TTC_S,
            ),
            float(snapshot.front_gap_sufficient),
            float(snapshot.rear_gap_sufficient),
            float(snapshot.gap_acceptable),
            float(snapshot.signal_on),
            float(np.clip(snapshot.signal_progress, 0.0, 1.0)),
            *(float(snapshot.merge_phase is phase) for phase in MergePhase),
        ]
        encoded = np.asarray(values, dtype=np.float32)
        if encoded.shape != (self.size,):
            raise RuntimeError(
                f"Merge observation has shape {encoded.shape}; "
                f"expected {(self.size,)}."
            )
        return encoded


class MergeObservationType(ObservationType):
    """HighwayEnv adapter around the standalone merge encoder."""

    def __init__(self, env: Any, **kwargs: object) -> None:
        del kwargs
        super().__init__(env)
        self.encoder = MergeObservationEncoder()
        self.last_snapshot: MergeObservationSnapshot | None = None

    def space(self) -> spaces.Box:
        return spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.encoder.size,),
            dtype=np.float32,
        )

    def observe(self) -> np.ndarray:
        if self.env.road is None or not self.env.controlled_vehicles:
            self.last_snapshot = None
            return np.zeros(self.encoder.size, dtype=np.float32)
        self.last_snapshot = self.encoder.snapshot(self.env)
        return self.encoder.encode(self.last_snapshot)
