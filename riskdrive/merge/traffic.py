"""Traffic levels for the standalone on-ramp merge environment."""

from __future__ import annotations

from dataclasses import dataclass

from highway_env.vehicle.behavior import IDMVehicle


class MergeFlowVehicle(IDMVehicle):
    """IDM flow vehicle that never mistakes the on-ramp for a passing lane."""

    maximum_highway_lane_id: int = 2

    def change_lane_policy(self) -> None:
        if int(self.target_lane_index[2]) > self.maximum_highway_lane_id:
            self.target_lane_index = self.lane_index
        super().change_lane_policy()
        if int(self.target_lane_index[2]) > self.maximum_highway_lane_id:
            self.target_lane_index = self.lane_index


@dataclass(frozen=True)
class MergeTrafficLevel:
    """Seedable mainline flow parameters, independent of legacy scenarios."""

    name: str
    npc_count: int
    longitudinal_spacing_m: float
    speed_range_mps: tuple[float, float]
    longitudinal_jitter_m: float = 0.0

    def __post_init__(self) -> None:
        if self.npc_count <= 0:
            raise ValueError("A merge traffic level requires at least one NPC.")
        if self.longitudinal_spacing_m <= 0:
            raise ValueError("Traffic spacing must be positive.")
        if self.longitudinal_jitter_m < 0:
            raise ValueError("Traffic spacing jitter must not be negative.")
        if self.longitudinal_jitter_m > 0.4 * self.longitudinal_spacing_m:
            raise ValueError(
                "Traffic spacing jitter must preserve ordered flow."
            )
        low, high = self.speed_range_mps
        if low <= 0 or high < low:
            raise ValueError("Traffic speed range must be positive and ordered.")


MERGE_TRAFFIC_LEVELS: dict[str, MergeTrafficLevel] = {
    "merge_easy": MergeTrafficLevel(
        name="merge_easy",
        npc_count=9,
        longitudinal_spacing_m=240.0,
        speed_range_mps=(23.0, 25.0),
    ),
    "merge_light": MergeTrafficLevel(
        name="merge_light",
        npc_count=15,
        longitudinal_spacing_m=155.0,
        speed_range_mps=(22.5, 26.0),
    ),
    "merge_moderate": MergeTrafficLevel(
        name="merge_moderate",
        npc_count=24,
        longitudinal_spacing_m=105.0,
        speed_range_mps=(22.0, 27.0),
    ),
    "merge_dense": MergeTrafficLevel(
        name="merge_dense",
        npc_count=33,
        longitudinal_spacing_m=75.0,
        speed_range_mps=(21.0, 28.0),
    ),
    "merge_extreme": MergeTrafficLevel(
        name="merge_extreme",
        npc_count=42,
        longitudinal_spacing_m=72.0,
        speed_range_mps=(20.0, 29.5),
        longitudinal_jitter_m=8.0,
    ),
}

MERGE_CURRICULUM_LEVELS: tuple[str, ...] = tuple(MERGE_TRAFFIC_LEVELS)
