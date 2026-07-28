"""Road geometry for an isolated small-road-to-highway merge scenario."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from highway_env.road.lane import LineType, StraightLane
from highway_env.road.road import RoadNetwork


class MergeZone(str, Enum):
    """Semantic sections of the new merge road."""

    RAMP_APPROACH = "ramp_approach"
    ACCELERATION = "acceleration"
    MERGE_WINDOW = "merge_window"
    TAPER_DEADLINE = "taper_deadline"
    MAINLINE = "mainline"


@dataclass(frozen=True)
class MergeRoadSpec:
    """Dimensions and rules for the standalone merge road."""

    lane_width_m: float = 4.0
    highway_lanes: int = 3
    ramp_lane_id: int = 3
    highway_start_x_m: float = -500.0
    ramp_start_x_m: float = 0.0
    ramp_start_y_m: float = 16.0
    shared_road_start_m: float = 250.0
    merge_window_start_m: float = 350.0
    merge_window_end_m: float = 650.0
    taper_end_m: float = 750.0
    road_end_m: float = 1_500.0
    highway_speed_limit_mps: float = 30.0
    ramp_speed_limit_mps: float = 22.0

    def __post_init__(self) -> None:
        boundaries = (
            self.ramp_start_x_m,
            self.shared_road_start_m,
            self.merge_window_start_m,
            self.merge_window_end_m,
            self.taper_end_m,
            self.road_end_m,
        )
        if any(
            right <= left
            for left, right in zip(boundaries, boundaries[1:], strict=False)
        ):
            raise ValueError("Merge road boundaries must be strictly increasing.")
        if self.highway_start_x_m >= self.shared_road_start_m:
            raise ValueError("The highway must begin before the shared road.")
        if self.highway_lanes != 3:
            raise ValueError("The first merge scenario requires three highway lanes.")
        if self.ramp_lane_id != self.highway_lanes:
            raise ValueError("The ramp must be adjacent to the rightmost highway lane.")

    @property
    def rightmost_highway_lane_id(self) -> int:
        return self.highway_lanes - 1

    @property
    def ramp_join_y_m(self) -> float:
        return self.ramp_lane_id * self.lane_width_m

    def zone_at(self, x_m: float, *, on_ramp: bool) -> MergeZone:
        """Return the semantic road zone without exposing future traffic."""

        if not on_ramp:
            return MergeZone.MAINLINE
        if x_m < self.shared_road_start_m:
            return MergeZone.RAMP_APPROACH
        if x_m < self.merge_window_start_m:
            return MergeZone.ACCELERATION
        if x_m < self.merge_window_end_m:
            return MergeZone.MERGE_WINDOW
        return MergeZone.TAPER_DEADLINE

    def merge_allowed(self, x_m: float) -> bool:
        """Allow one ramp-to-highway crossing only inside the dashed window."""

        return self.merge_window_start_m <= x_m < self.merge_window_end_m

    def distance_to_taper_end(self, x_m: float) -> float:
        return max(self.taper_end_m - x_m, 0.0)


def _mainline_types(
    lane_id: int,
    lane_count: int,
    *,
    right_boundary: LineType | None = None,
) -> tuple[LineType, LineType]:
    left = LineType.CONTINUOUS_LINE if lane_id == 0 else LineType.STRIPED
    if right_boundary is not None and lane_id == lane_count - 1:
        right = right_boundary
    else:
        right = (
            LineType.CONTINUOUS_LINE
            if lane_id == lane_count - 1
            else LineType.STRIPED
        )
    return left, right


def _add_highway_section(
    network: RoadNetwork,
    *,
    start_node: str,
    end_node: str,
    start_x_m: float,
    end_x_m: float,
    spec: MergeRoadSpec,
    include_ramp: bool,
    merge_boundary: LineType,
) -> None:
    lane_count = spec.highway_lanes + int(include_ramp)
    for lane_id in range(spec.highway_lanes):
        right_boundary = (
            merge_boundary
            if include_ramp and lane_id == spec.rightmost_highway_lane_id
            else None
        )
        network.add_lane(
            start_node,
            end_node,
            StraightLane(
                np.array([start_x_m, lane_id * spec.lane_width_m]),
                np.array([end_x_m, lane_id * spec.lane_width_m]),
                width=spec.lane_width_m,
                line_types=_mainline_types(
                    lane_id,
                    spec.highway_lanes,
                    right_boundary=right_boundary,
                ),
                speed_limit=spec.highway_speed_limit_mps,
            ),
        )

    if include_ramp:
        network.add_lane(
            start_node,
            end_node,
            StraightLane(
                np.array([start_x_m, spec.ramp_join_y_m]),
                np.array([end_x_m, spec.ramp_join_y_m]),
                width=spec.lane_width_m,
                line_types=(
                    merge_boundary,
                    LineType.CONTINUOUS_LINE,
                ),
                speed_limit=spec.ramp_speed_limit_mps,
            ),
        )

    assert lane_count == len(network.graph[start_node][end_node])


def build_merge_road_network(
    spec: MergeRoadSpec | None = None,
) -> RoadNetwork:
    """Build a three-lane highway plus a separate ramp and merge window."""

    spec = spec or MergeRoadSpec()
    network = RoadNetwork()

    _add_highway_section(
        network,
        start_node="main_start",
        end_node="shared_start",
        start_x_m=spec.highway_start_x_m,
        end_x_m=spec.shared_road_start_m,
        spec=spec,
        include_ramp=False,
        merge_boundary=LineType.CONTINUOUS_LINE,
    )

    network.add_lane(
        "ramp_start",
        "shared_start",
        StraightLane(
            np.array([spec.ramp_start_x_m, spec.ramp_start_y_m]),
            np.array([spec.shared_road_start_m, spec.ramp_join_y_m]),
            width=spec.lane_width_m,
            line_types=(
                LineType.CONTINUOUS_LINE,
                LineType.CONTINUOUS_LINE,
            ),
            speed_limit=spec.ramp_speed_limit_mps,
        ),
    )

    _add_highway_section(
        network,
        start_node="shared_start",
        end_node="merge_start",
        start_x_m=spec.shared_road_start_m,
        end_x_m=spec.merge_window_start_m,
        spec=spec,
        include_ramp=True,
        merge_boundary=LineType.CONTINUOUS_LINE,
    )
    _add_highway_section(
        network,
        start_node="merge_start",
        end_node="merge_end",
        start_x_m=spec.merge_window_start_m,
        end_x_m=spec.merge_window_end_m,
        spec=spec,
        include_ramp=True,
        merge_boundary=LineType.STRIPED,
    )
    _add_highway_section(
        network,
        start_node="merge_end",
        end_node="taper_end",
        start_x_m=spec.merge_window_end_m,
        end_x_m=spec.taper_end_m,
        spec=spec,
        include_ramp=True,
        merge_boundary=LineType.STRIPED,
    )
    _add_highway_section(
        network,
        start_node="taper_end",
        end_node="road_end",
        start_x_m=spec.taper_end_m,
        end_x_m=spec.road_end_m,
        spec=spec,
        include_ramp=False,
        merge_boundary=LineType.CONTINUOUS_LINE,
    )
    return network
