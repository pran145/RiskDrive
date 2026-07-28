"""HighwayEnv road with position-dependent markings and rule context."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from highway_env import utils
from highway_env.envs.highway_env import HighwayEnvFast
from highway_env.road.lane import LineType, StraightLane
from highway_env.road.road import Road, RoadNetwork
from highway_env.utils import near_split
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Obstacle

from riskdrive.hazards import HAZARD_PROFILES, HazardField, HazardProfile, RoadHazard
from riskdrive.road_rules import BoundaryType, RoadBoundary, RoadZone


@dataclass(frozen=True)
class RoadSegment:
    """One longitudinal section with a shared internal lane marking."""

    start_m: float
    end_m: float
    internal_marking: BoundaryType
    zone: RoadZone = RoadZone.NORMAL
    lane_control_open: bool = True
    tunnel_lane_change_allowed: bool = False

    def contains(self, x_m: float) -> bool:
        return self.start_m <= x_m < self.end_m


@dataclass(frozen=True)
class RoadProfile:
    """Ordered, contiguous road segments used to build a simulation road."""

    name: str
    segments: tuple[RoadSegment, ...]

    def __post_init__(self) -> None:
        if not self.segments:
            raise ValueError("A road profile must contain at least one segment.")
        previous_end = self.segments[0].start_m
        for segment in self.segments:
            if segment.start_m != previous_end or segment.end_m <= segment.start_m:
                raise ValueError("Road segments must be positive and contiguous.")
            previous_end = segment.end_m

    def segment_at(self, x_m: float) -> RoadSegment:
        for segment in self.segments:
            if segment.contains(x_m):
                return segment
        if x_m < self.segments[0].start_m:
            return self.segments[0]
        return self.segments[-1]


ROAD_PROFILES: dict[str, RoadProfile] = {
    "all_broken": RoadProfile(
        name="all_broken",
        segments=(
            RoadSegment(0.0, 10_000.0, BoundaryType.BROKEN_WHITE),
        ),
    ),
    "all_solid": RoadProfile(
        name="all_solid",
        segments=(
            RoadSegment(0.0, 10_000.0, BoundaryType.SOLID_WHITE),
        ),
    ),
    "mixed_markings": RoadProfile(
        name="mixed_markings",
        segments=(
            RoadSegment(0.0, 350.0, BoundaryType.BROKEN_WHITE),
            RoadSegment(350.0, 600.0, BoundaryType.SOLID_WHITE),
            RoadSegment(
                600.0,
                950.0,
                BoundaryType.SOLID_WHITE,
                zone=RoadZone.TUNNEL,
            ),
            RoadSegment(950.0, 10_000.0, BoundaryType.BROKEN_WHITE),
        ),
    ),
}


class HazardObstacle(Obstacle):
    """A collidable simulator object linked to semantic hazard metadata."""

    def __init__(
        self,
        road: Road,
        hazard: RoadHazard,
        position: np.ndarray,
        heading: float,
    ) -> None:
        self.LENGTH = hazard.length_m
        self.WIDTH = hazard.width_m
        self.riskdrive_hazard = hazard
        super().__init__(road, position, heading, speed=0.0)


def _visual_line_type(marking: BoundaryType) -> int:
    if marking in {
        BoundaryType.NONE,
        BoundaryType.ROAD_EDGE,
        BoundaryType.PHYSICAL_BARRIER,
    }:
        return LineType.NONE
    if marking in {BoundaryType.BROKEN_WHITE, BoundaryType.DOTTED_EXTENSION}:
        return LineType.STRIPED
    return LineType.CONTINUOUS_LINE


class RiskDriveHighwayEnv(HighwayEnvFast):
    """A straight, connected highway whose line rules vary by position."""

    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config.update(
            {
                "road_profile": "mixed_markings",
                "hazard_profile": "none",
                "scenario_variants": (),
                "flow_variants": (),
                "dynamic_hazard": False,
                "hazard_warmup_seconds": (0.0, 0.0),
                "hazard_recovery_seconds": 0.0,
                "hazard_sensor_range_m": None,
                "speed_limit": 30.0,
            }
        )
        return config

    def _reset(self) -> None:
        """Select reproducible flow and hazard variants before building the road."""

        flow_variants = tuple(self.config.get("flow_variants", ()))
        self.active_flow_variant: str | None = None
        if flow_variants:
            flow = flow_variants[int(self.np_random.integers(len(flow_variants)))]
            for key in (
                "vehicles_count",
                "vehicles_density",
                "initial_lane_id",
                "traffic_speed_range_mps",
                "other_vehicles_type",
            ):
                self.config[key] = flow[key]
            self.active_flow_variant = str(flow["name"])
        elif (
            bool(self.config.get("dynamic_hazard", False))
            and str(self.config.get("scenario_name", "")).startswith(
                "hazard_flow_"
            )
        ):
            self.active_flow_variant = str(self.config["scenario_name"])[
                len("hazard_") :
            ]

        variants = tuple(self.config.get("scenario_variants", ()))
        self.active_scenario_variant: str | None = None
        planned_hazard_profile: str | None = None
        hazard_spawn_mode = "static"
        if variants:
            selected = variants[int(self.np_random.integers(len(variants)))]
            self.config["road_profile"] = selected["road_profile"]
            planned_hazard_profile = str(selected["hazard_profile"])
            hazard_spawn_mode = str(selected.get("spawn_mode", "static"))
            self.active_scenario_variant = str(selected["name"])

        self.dynamic_hazard_enabled = bool(self.config.get("dynamic_hazard", False))
        self.pending_hazard_profile = (
            planned_hazard_profile
            if self.dynamic_hazard_enabled and hazard_spawn_mode == "sudden"
            else None
        )
        if planned_hazard_profile is not None:
            self.config["hazard_profile"] = (
                "none"
                if self.pending_hazard_profile is not None
                else planned_hazard_profile
            )
        warmup_min, warmup_max = self.config.get(
            "hazard_warmup_seconds",
            (0.0, 0.0),
        )
        self.hazard_activation_time_s: float | None = (
            float(self.np_random.uniform(warmup_min, warmup_max))
            if self.pending_hazard_profile is not None
            else None
        )
        self.hazard_activated_at_s: float | None = None
        self.hazard_resolved_at_s: float | None = None
        self.hazard_phase = (
            "normal_flow"
            if self.dynamic_hazard_enabled
            else "static"
        )
        self.hazard_corridor_vehicles_removed = 0
        super()._reset()

    def _remove_vehicles_from_hazard_corridor(
        self,
        field: HazardField,
    ) -> int:
        """Reserve a deterministic response corridor around a spawned hazard."""

        if not field.hazards:
            return 0
        ego = self.vehicle
        ego_x = float(ego.position[0])
        corridor_end = max(hazard.end_m for hazard in field.hazards) + 25.0
        kept = []
        removed = 0
        for vehicle in self.road.vehicles:
            if vehicle is ego:
                kept.append(vehicle)
                continue
            vehicle_x = float(vehicle.position[0])
            if ego_x - 30.0 <= vehicle_x <= corridor_end:
                removed += 1
            else:
                kept.append(vehicle)
        self.road.vehicles = kept
        return removed

    def activate_pending_hazard(self, elapsed_seconds: float) -> bool:
        """Spawn the selected hazard after normal flow and reserve response space."""

        if (
            self.hazard_phase != "normal_flow"
            or self.pending_hazard_profile is None
            or (
                self.hazard_activation_time_s is not None
                and elapsed_seconds < self.hazard_activation_time_s
            )
        ):
            return False
        profile = HAZARD_PROFILES[self.pending_hazard_profile]
        field = HazardField.resolve(
            profile,
            ego_x_m=float(self.vehicle.position[0]),
            lane_count=int(self.config["lanes_count"]),
        )
        self.hazard_corridor_vehicles_removed = (
            self._remove_vehicles_from_hazard_corridor(field)
        )
        self.hazard_field = field
        self._create_hazard_obstacles(field)
        self.config["hazard_profile"] = self.pending_hazard_profile
        self.hazard_activated_at_s = elapsed_seconds
        self.hazard_phase = "hazard_active"
        return True

    def note_hazard_detected(self) -> None:
        if self.dynamic_hazard_enabled and self.hazard_phase == "normal_flow":
            self.hazard_phase = "planning"

    def mark_hazard_resolved(self, elapsed_seconds: float) -> None:
        if self.dynamic_hazard_enabled and self.hazard_phase == "hazard_active":
            self.hazard_resolved_at_s = elapsed_seconds
            self.hazard_phase = "recovery"

    def hazard_recovery_complete(self, elapsed_seconds: float) -> bool:
        if self.hazard_resolved_at_s is None:
            return False
        recovery_seconds = float(self.config.get("hazard_recovery_seconds", 0.0))
        return elapsed_seconds - self.hazard_resolved_at_s >= recovery_seconds

    def dynamic_hazard_context(self) -> dict[str, str | float | int | None]:
        """Return state-machine telemetry for dashboards and evaluation."""

        return {
            "phase": self.hazard_phase,
            "flow_variant": self.active_flow_variant,
            "hazard_variant": self.active_scenario_variant,
            "activation_time_s": self.hazard_activation_time_s,
            "activated_at_s": self.hazard_activated_at_s,
            "resolved_at_s": self.hazard_resolved_at_s,
            "corridor_vehicles_removed": self.hazard_corridor_vehicles_removed,
        }

    @property
    def road_profile(self) -> RoadProfile:
        profile_name = str(self.config["road_profile"])
        try:
            return ROAD_PROFILES[profile_name]
        except KeyError as error:
            raise ValueError(f"Unknown road profile: {profile_name}") from error

    @property
    def hazard_profile(self) -> HazardProfile:
        profile_name = str(self.config["hazard_profile"])
        try:
            return HAZARD_PROFILES[profile_name]
        except KeyError as error:
            raise ValueError(f"Unknown hazard profile: {profile_name}") from error

    def _create_road(self) -> None:
        network = RoadNetwork()
        lane_count = int(self.config["lanes_count"])
        speed_limit = float(self.config["speed_limit"])

        for index, segment in enumerate(self.road_profile.segments):
            start_node = f"s{index}"
            end_node = f"s{index + 1}"
            internal_line = _visual_line_type(segment.internal_marking)
            for lane_id in range(lane_count):
                line_types = (
                    LineType.CONTINUOUS_LINE if lane_id == 0 else internal_line,
                    (
                        LineType.CONTINUOUS_LINE
                        if lane_id == lane_count - 1
                        else LineType.NONE
                    ),
                )
                network.add_lane(
                    start_node,
                    end_node,
                    StraightLane(
                        np.array([segment.start_m, lane_id * StraightLane.DEFAULT_WIDTH]),
                        np.array([segment.end_m, lane_id * StraightLane.DEFAULT_WIDTH]),
                        line_types=line_types,
                        speed_limit=speed_limit,
                    ),
                )

        self.road = Road(
            network=network,
            np_random=self.np_random,
            record_history=self.config["show_trajectories"],
            neighbour_vehicles_connected_lanes=self.config[
                "neighbour_vehicles_connected_lanes"
            ],
        )

    def _create_vehicles(self) -> None:
        """Spawn the ego on the first segment so it encounters every rule zone."""

        other_vehicles_type = utils.class_from_path(self.config["other_vehicles_type"])
        other_per_controlled = near_split(
            self.config["vehicles_count"],
            num_bins=self.config["controlled_vehicles"],
        )

        self.controlled_vehicles = []
        for others in other_per_controlled:
            vehicle = Vehicle.create_random(
                self.road,
                speed=25.0,
                lane_from="s0",
                lane_to="s1",
                lane_id=self.config["initial_lane_id"],
                spacing=self.config["ego_spacing"],
            )
            vehicle = self.action_type.vehicle_class(
                self.road,
                vehicle.position,
                vehicle.heading,
                vehicle.speed,
            )
            self.controlled_vehicles.append(vehicle)
            self.road.vehicles.append(vehicle)

            for _ in range(others):
                other = other_vehicles_type.create_random(
                    self.road,
                    spacing=1 / self.config["vehicles_density"],
                )
                other.randomize_behavior()
                self.road.vehicles.append(other)

        self._create_hazards()

    def _lane_index_at(self, x_m: float, lane_id: int) -> tuple[str, str, int]:
        segment = self.road_profile.segment_at(x_m)
        segment_index = self.road_profile.segments.index(segment)
        return (f"s{segment_index}", f"s{segment_index + 1}", lane_id)

    def _create_hazards(self) -> None:
        """Resolve profile-relative hazards and create physical colliders."""

        ego_x = float(self.vehicle.position[0])
        lane_count = int(self.config["lanes_count"])
        self.hazard_field = HazardField.resolve(
            self.hazard_profile,
            ego_x_m=ego_x,
            lane_count=lane_count,
        )
        self._create_hazard_obstacles(self.hazard_field)

    def _create_hazard_obstacles(self, field: HazardField) -> None:
        for hazard in field.hazards:
            for lane_id in hazard.blocked_lanes:
                lane_index = self._lane_index_at(hazard.center_m, lane_id)
                lane = self.road.network.get_lane(lane_index)
                longitudinal = hazard.center_m - float(lane.start[0])
                obstacle = HazardObstacle(
                    self.road,
                    hazard,
                    lane.position(longitudinal, 0.0),
                    lane.heading_at(longitudinal),
                )
                self.road.objects.append(obstacle)

    def hazard_context(
        self,
        *,
        x_m: float,
        speed_mps: float,
        current_lane: int,
        emergency_deceleration_mps2: float,
        stopping_buffer_m: float,
    ) -> dict:
        """Return JSON-ready hazard sensing for telemetry and dashboards."""

        return self.hazard_field.snapshot(
            x_m=x_m,
            speed_mps=speed_mps,
            current_lane=current_lane,
            lane_count=int(self.config["lanes_count"]),
            emergency_deceleration_mps2=emergency_deceleration_mps2,
            stopping_buffer_m=stopping_buffer_m,
            sensor_range_m=self.config.get("hazard_sensor_range_m"),
        ).to_dict()

    def boundary_at(
        self,
        x_m: float,
        current_lane: int,
        direction: int,
    ) -> RoadBoundary:
        """Return the boundary crossed by one left/right adjacent-lane action."""

        lane_count = int(self.config["lanes_count"])
        target_lane = current_lane + int(direction)
        if target_lane < 0 or target_lane >= lane_count:
            return RoadBoundary(
                BoundaryType.ROAD_EDGE,
                adjacent_drivable=False,
            )

        segment = self.road_profile.segment_at(x_m)
        return RoadBoundary(
            marking=segment.internal_marking,
            zone=segment.zone,
            adjacent_same_direction=True,
            adjacent_drivable=segment.lane_control_open,
            lane_control_open=segment.lane_control_open,
            tunnel_lane_change_allowed=segment.tunnel_lane_change_allowed,
        )

    def road_context(self, x_m: float) -> dict[str, str | bool | float]:
        """Return JSON-ready road context for telemetry and dashboards."""

        segment = self.road_profile.segment_at(x_m)
        return {
            "profile": self.road_profile.name,
            "segment_start_m": segment.start_m,
            "segment_end_m": segment.end_m,
            "marking": segment.internal_marking.value,
            "zone": segment.zone.value,
            "lane_control_open": segment.lane_control_open,
            "tunnel_lane_change_allowed": segment.tunnel_lane_change_allowed,
        }

    def apply_emergency_deceleration(self, deceleration_mps2: float) -> None:
        """Set a one-step target that yields the requested controller deceleration."""

        vehicle = self.vehicle
        gain = float(getattr(vehicle, "KP_A", 1.0))
        vehicle.target_speed = max(
            float(vehicle.speed) - max(deceleration_mps2, 0.0) / max(gain, 0.01),
            0.0,
        )
