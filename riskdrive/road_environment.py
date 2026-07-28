"""HighwayEnv road with position-dependent markings and rule context."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from highway_env import utils
from highway_env.envs.highway_env import HighwayEnvFast
from highway_env.road.lane import LineType, StraightLane
from highway_env.road.road import Road, RoadNetwork
from highway_env.utils import near_split
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Obstacle

from riskdrive.hazards import (
    HAZARD_PROFILES,
    HazardField,
    HazardKind,
    HazardProfile,
    RoadHazard,
)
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


class HazardAwareIDMVehicle(IDMVehicle):
    """IDM traffic that diverts around visible lane-blocking road hazards."""

    HAZARD_PERCEPTION_DISTANCE_M = 360.0
    HAZARD_FRONT_GAP_M = 24.0
    HAZARD_REAR_GAP_M = 16.0

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.riskdrive_hazard_diversion = False

    def _visible_blocking_hazard(self) -> RoadHazard | None:
        lane = int(self.lane_index[2])
        x_m = float(self.position[0])
        candidates: list[RoadHazard] = []
        road_entities = tuple(self.road.objects) + tuple(self.road.vehicles)
        for road_entity in road_entities:
            if road_entity is self:
                continue
            hazard = getattr(road_entity, "riskdrive_hazard", None)
            if (
                isinstance(hazard, RoadHazard)
                and hazard.blocks_lane(lane)
                and 0.0 <= hazard.start_m - x_m
                <= self.HAZARD_PERCEPTION_DISTANCE_M
            ):
                candidates.append(hazard)
        if not candidates:
            return None
        return min(candidates, key=lambda hazard: hazard.start_m - x_m)

    def _target_lane_is_safe(
        self,
        target_lane_index: tuple[str, str, int],
    ) -> bool:
        front, rear = self.road.neighbour_vehicles(self, target_lane_index)
        front_gap = (
            float(front.position[0] - self.position[0])
            if front is not None
            else float("inf")
        )
        rear_gap = (
            float(self.position[0] - rear.position[0])
            if rear is not None
            else float("inf")
        )
        return (
            front_gap >= self.HAZARD_FRONT_GAP_M
            and rear_gap >= self.HAZARD_REAR_GAP_M
        )

    def _hazard_diversion_target(
        self,
        hazard: RoadHazard,
    ) -> tuple[str, str, int] | None:
        lane_index = self.lane_index
        lane_id = int(lane_index[2])
        lane_count = len(self.road.network.graph[lane_index[0]][lane_index[1]])
        candidates: list[tuple[float, tuple[str, str, int]]] = []
        for target_lane in (lane_id - 1, lane_id + 1):
            if (
                target_lane < 0
                or target_lane >= lane_count
                or hazard.blocks_lane(target_lane)
            ):
                continue
            target_index = (lane_index[0], lane_index[1], target_lane)
            if not self._target_lane_is_safe(target_index):
                continue
            front, _rear = self.road.neighbour_vehicles(self, target_index)
            front_gap = (
                float(front.position[0] - self.position[0])
                if front is not None
                else float("inf")
            )
            candidates.append((front_gap, target_index))
        if not candidates:
            return None
        return max(candidates, key=lambda item: item[0])[1]

    def act(self, action: dict | str | None = None) -> None:
        del action
        hazard = self._visible_blocking_hazard()
        target = (
            self._hazard_diversion_target(hazard)
            if hazard is not None
            else None
        )
        if target is None:
            super().act()
            return

        self.target_lane_index = target
        self.riskdrive_hazard_diversion = True
        lane_change_enabled = self.enable_lane_change
        self.enable_lane_change = False
        try:
            super().act()
        finally:
            self.enable_lane_change = lane_change_enabled


class RearEndActorVehicle(IDMVehicle):
    """Forward-only actor with a shared-speed post-impact settling phase."""

    POST_IMPACT_DECELERATION_MPS2 = 7.0

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.riskdrive_post_impact = False
        self.riskdrive_wreck = False

    def begin_post_impact(self, shared_speed_mps: float) -> None:
        self.riskdrive_post_impact = True
        self.crashed = True
        self.speed = max(float(shared_speed_mps), 0.0)
        self.target_speed = 0.0
        self.action = {"steering": 0.0, "acceleration": 0.0}

    def mark_as_wreck(self, hazard: RoadHazard) -> None:
        self.riskdrive_post_impact = False
        self.riskdrive_wreck = True
        self.riskdrive_hazard = hazard
        self.crashed = True
        self.speed = 0.0
        self.target_speed = 0.0
        self.action = {"steering": 0.0, "acceleration": 0.0}

    def step(self, dt: float) -> None:
        if self.riskdrive_wreck:
            self.speed = 0.0
            self.action = {"steering": 0.0, "acceleration": 0.0}
            self.on_state_update()
            return
        if self.riskdrive_post_impact:
            direction = np.array(
                [np.cos(self.heading), np.sin(self.heading)],
                dtype=float,
            )
            self.position += direction * self.speed * dt
            self.speed = max(
                self.speed - self.POST_IMPACT_DECELERATION_MPS2 * dt,
                0.0,
            )
            self.on_state_update()
            return
        super().step(dt)
        self.speed = max(float(self.speed), 0.0)


class RearEndLeaderVehicle(RearEndActorVehicle):
    """Lead actor that performs a seeded hard-braking maneuver."""

    EMERGENCY_DECELERATION_MPS2 = 8.0

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.enable_lane_change = False
        self.riskdrive_rear_end_actor = "leader"
        self.riskdrive_hard_braking = False

    def begin_hard_braking(self) -> None:
        self.riskdrive_hard_braking = True

    def act(self, action: dict | str | None = None) -> None:
        del action
        if not self.riskdrive_hard_braking:
            super().act()
            return
        steering = self.steering_control(self.lane_index)
        Vehicle.act(
            self,
            {
                "steering": steering,
                "acceleration": -self.EMERGENCY_DECELERATION_MPS2,
            },
        )


class RearEndFollowerVehicle(RearEndActorVehicle):
    """Follower with a configurable period of delayed braking response."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.enable_lane_change = False
        self.riskdrive_rear_end_actor = "follower"
        self.riskdrive_response_started = False
        self.riskdrive_reaction_delay_s = 0.0
        self.riskdrive_post_delay_deceleration_mps2: float | None = None

    def begin_delayed_response(
        self,
        delay_seconds: float,
        *,
        post_delay_deceleration_mps2: float | None = None,
    ) -> None:
        self.riskdrive_response_started = True
        self.riskdrive_reaction_delay_s = max(delay_seconds, 0.0)
        self.riskdrive_post_delay_deceleration_mps2 = (
            post_delay_deceleration_mps2
        )

    def act(self, action: dict | str | None = None) -> None:
        del action
        if not self.riskdrive_response_started:
            super().act()
            return
        steering = self.steering_control(self.lane_index)
        if self.riskdrive_reaction_delay_s > 0.0:
            self.riskdrive_reaction_delay_s = max(
                self.riskdrive_reaction_delay_s - 1.0 / 15.0,
                0.0,
            )
            Vehicle.act(
                self,
                {
                    "steering": steering,
                    "acceleration": 0.0,
                },
            )
            return
        if self.riskdrive_post_delay_deceleration_mps2 is None:
            Vehicle.act(
                self,
                {
                    "steering": steering,
                    "acceleration": 0.0,
                },
            )
            return
        Vehicle.act(
            self,
            {
                "steering": steering,
                "acceleration": (
                    -self.riskdrive_post_delay_deceleration_mps2
                ),
            },
        )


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
                "hazard_appearance_modes": (),
                "scenario_variants": (),
                "flow_variants": (),
                "dynamic_hazard": False,
                "hazard_warmup_seconds": (0.0, 0.0),
                "hazard_recovery_seconds": 0.0,
                "hazard_sensor_range_m": None,
                "rear_end_risk": False,
                "rear_end_additive_actors": False,
                "rear_end_flow_integrated": False,
                "rear_end_trigger_seconds": (0.0, 0.0),
                "rear_end_distance_range_m": (260.0, 320.0),
                "rear_end_collision_probability": 0.0,
                "rear_end_near_miss_probability": 0.0,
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
        self.hazard_appearance_mode: str | None = None
        planned_hazard_profile: str | None = None
        hazard_spawn_mode = "static"
        if variants:
            selected = variants[int(self.np_random.integers(len(variants)))]
            self.config["road_profile"] = selected["road_profile"]
            planned_hazard_profile = str(selected["hazard_profile"])
            hazard_spawn_mode = str(selected.get("spawn_mode", "static"))
            self.active_scenario_variant = str(selected["name"])
            self.hazard_appearance_mode = str(
                selected.get("appearance_mode", selected["name"])
            )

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
        self.hazard_spawn_delays = 0
        self.hazard_initial_distance_m: float | None = None
        self.hazard_blocked_lanes: list[int] = []
        self.rear_end_event_enabled = bool(
            self.config.get("rear_end_risk", False)
        )
        self.rear_end_flow_integrated = bool(
            self.config.get("rear_end_flow_integrated", False)
        )
        self.rear_end_event_mode: str | None = None
        self.rear_end_event_lane: int | None = None
        self.rear_end_trigger_time_s: float | None = None
        self.rear_end_triggered_at_s: float | None = None
        self.rear_end_impact_at_s: float | None = None
        self.rear_end_settled_at_s: float | None = None
        self.rear_end_reaction_delay_s = 0.0
        self.rear_end_leader_distance_m = 0.0
        self.rear_end_initial_gap_m = 0.0
        self.rear_end_phase = "disabled"
        self.rear_end_collision_detected = False
        self.rear_end_wreck: RoadHazard | None = None
        self.rear_end_leader: RearEndLeaderVehicle | None = None
        self.rear_end_follower: RearEndFollowerVehicle | None = None
        if self.rear_end_event_enabled:
            collision_probability = float(
                self.config.get("rear_end_collision_probability", 0.0)
            )
            near_miss_probability = float(
                self.config.get("rear_end_near_miss_probability", 0.0)
            )
            draw = float(self.np_random.random())
            if draw < collision_probability:
                self.rear_end_event_mode = "collision"
                self.rear_end_reaction_delay_s = float(
                    self.np_random.uniform(1.8, 2.3)
                )
                self.rear_end_initial_gap_m = float(
                    self.np_random.uniform(10.0, 14.0)
                )
            elif draw < collision_probability + near_miss_probability:
                self.rear_end_event_mode = "near_miss"
                self.rear_end_reaction_delay_s = float(
                    self.np_random.uniform(0.0, 0.10)
                )
                self.rear_end_initial_gap_m = float(
                    self.np_random.uniform(35.0, 45.0)
                )
            else:
                self.rear_end_event_mode = "no_event"
                self.rear_end_initial_gap_m = float(
                    self.np_random.uniform(24.0, 35.0)
                )
            trigger_min, trigger_max = self.config.get(
                "rear_end_trigger_seconds",
                (0.0, 0.0),
            )
            self.rear_end_trigger_time_s = float(
                self.np_random.uniform(trigger_min, trigger_max)
            )
            self.rear_end_event_lane = int(
                self.np_random.integers(int(self.config["lanes_count"]))
            )
            distance_min, distance_max = self.config.get(
                "rear_end_distance_range_m",
                (260.0, 320.0),
            )
            self.rear_end_leader_distance_m = float(
                self.np_random.uniform(distance_min, distance_max)
            )
            self.rear_end_phase = "monitoring"
        super()._reset()

    def _hazard_spawn_is_clear(
        self,
        field: HazardField,
        clearance_m: float = 15.0,
    ) -> bool:
        """Avoid materializing a sudden obstacle on top of an existing car."""

        ego = self.vehicle
        for vehicle in self.road.vehicles:
            if vehicle is ego:
                continue
            lane_id = int(vehicle.lane_index[2])
            vehicle_x = float(vehicle.position[0])
            if any(
                hazard.blocks_lane(lane_id)
                and hazard.start_m - clearance_m
                <= vehicle_x
                <= hazard.end_m + clearance_m
                for hazard in field.hazards
            ):
                return False
        return True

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
            np_random=self.np_random,
        )
        if not self._hazard_spawn_is_clear(field):
            self.hazard_spawn_delays += 1
            return False
        self.hazard_field = field
        self._record_hazard_layout(field)
        self._create_hazard_obstacles(field)
        self.config["hazard_profile"] = self.pending_hazard_profile
        self.hazard_activated_at_s = elapsed_seconds
        self.hazard_phase = "hazard_active"
        return True

    def note_hazard_detected(self) -> None:
        if self.dynamic_hazard_enabled and self.hazard_phase == "normal_flow":
            self.hazard_phase = "planning"

    def mark_hazard_resolved(self, elapsed_seconds: float) -> None:
        if (
            self.dynamic_hazard_enabled
            and self.hazard_phase in {"planning", "hazard_active"}
        ):
            self.hazard_resolved_at_s = elapsed_seconds
            self.hazard_phase = "recovery"

    def hazard_recovery_complete(self, elapsed_seconds: float) -> bool:
        if self.hazard_resolved_at_s is None:
            return False
        recovery_seconds = float(self.config.get("hazard_recovery_seconds", 0.0))
        return elapsed_seconds - self.hazard_resolved_at_s >= recovery_seconds

    def dynamic_hazard_context(self) -> dict[str, object]:
        """Return state-machine telemetry for dashboards and evaluation."""

        return {
            "phase": self.hazard_phase,
            "flow_variant": self.active_flow_variant,
            "hazard_variant": self.active_scenario_variant,
            "appearance_mode": self.hazard_appearance_mode,
            "activation_time_s": self.hazard_activation_time_s,
            "activated_at_s": self.hazard_activated_at_s,
            "resolved_at_s": self.hazard_resolved_at_s,
            "corridor_vehicles_removed": self.hazard_corridor_vehicles_removed,
            "spawn_delays": self.hazard_spawn_delays,
            "initial_distance_m": (
                self.hazard_initial_distance_m
                if self.hazard_initial_distance_m is not None
                else None
            ),
            "blocked_lanes": self.hazard_blocked_lanes,
        }

    def _record_hazard_layout(self, field: HazardField) -> None:
        if not field.hazards:
            return
        ego_x = float(self.vehicle.position[0])
        self.hazard_initial_distance_m = min(
            hazard.start_m - ego_x for hazard in field.hazards
        )
        self.hazard_blocked_lanes = sorted(
            {
                lane
                for hazard in field.hazards
                for lane in hazard.blocked_lanes
            }
        )

    def update_rear_end_event(self, elapsed_seconds: float) -> None:
        """Advance the seeded front-vehicle risk event without leaking it to policy."""

        if not self.rear_end_event_enabled:
            return
        if self.rear_end_phase == "monitoring":
            assert self.rear_end_trigger_time_s is not None
            if elapsed_seconds < self.rear_end_trigger_time_s:
                return
            if self.rear_end_event_mode == "no_event":
                self.rear_end_phase = "no_event"
                return
            assert self.rear_end_leader is not None
            assert self.rear_end_follower is not None
            self.rear_end_leader.begin_hard_braking()
            self.rear_end_follower.begin_delayed_response(
                self.rear_end_reaction_delay_s,
                post_delay_deceleration_mps2=(
                    RearEndLeaderVehicle.EMERGENCY_DECELERATION_MPS2
                    if self.rear_end_event_mode == "near_miss"
                    else None
                ),
            )
            self.rear_end_triggered_at_s = elapsed_seconds
            self.rear_end_phase = "active"
        if self.rear_end_phase == "post_impact":
            assert self.rear_end_leader is not None
            assert self.rear_end_follower is not None
            if self.rear_end_flow_integrated:
                self._refresh_rear_end_wreck()
            if max(
                float(self.rear_end_leader.speed),
                float(self.rear_end_follower.speed),
            ) <= 0.5:
                self._register_rear_end_wreck()
                self.rear_end_settled_at_s = elapsed_seconds
                self.rear_end_phase = "collision"
            return
        if self.rear_end_phase != "active":
            return
        if self._rear_end_pair_is_colliding():
            assert self.rear_end_leader is not None
            assert self.rear_end_follower is not None
            self.rear_end_collision_detected = True
            shared_speed = 0.5 * (
                max(float(self.rear_end_leader.speed), 0.0)
                + max(float(self.rear_end_follower.speed), 0.0)
            )
            self.rear_end_leader.begin_post_impact(shared_speed)
            self.rear_end_follower.begin_post_impact(shared_speed)
            if self.rear_end_flow_integrated:
                self._refresh_rear_end_wreck()
            self.rear_end_impact_at_s = elapsed_seconds
            self.rear_end_phase = "post_impact"
        elif (
            self.rear_end_event_mode == "near_miss"
            and self.rear_end_triggered_at_s is not None
            and elapsed_seconds - self.rear_end_triggered_at_s >= 4.0
        ):
            self.rear_end_phase = "near_miss"

    def _rear_end_pair_is_colliding(self) -> bool:
        if self.rear_end_leader is None or self.rear_end_follower is None:
            return False
        return bool(
            self.rear_end_leader.crashed
            and self.rear_end_follower.crashed
            and self.rear_end_leader._is_colliding(
                self.rear_end_follower,
                0.0,
            )[0]
        )

    def _rear_end_pair_collided(self) -> bool:
        return self.rear_end_collision_detected

    def _register_rear_end_wreck(self) -> None:
        if (
            self.rear_end_leader is None
            or self.rear_end_follower is None
        ):
            return
        wreck = self._refresh_rear_end_wreck()
        for actor in (self.rear_end_leader, self.rear_end_follower):
            actor.mark_as_wreck(wreck)

    def _refresh_rear_end_wreck(self) -> RoadHazard:
        """Track the two crashed flow vehicles as one dynamic road hazard."""

        assert self.rear_end_leader is not None
        assert self.rear_end_follower is not None
        actors = (self.rear_end_leader, self.rear_end_follower)
        half_length = max(float(actor.LENGTH) for actor in actors) / 2.0
        wreck = RoadHazard(
            identifier="rear-end-wreck",
            kind=HazardKind.DEBRIS,
            start_m=min(float(actor.position[0]) for actor in actors) - half_length,
            end_m=max(float(actor.position[0]) for actor in actors) + half_length,
            blocked_lanes=tuple(
                sorted({int(actor.lane_index[2]) for actor in actors})
            ),
            width_m=max(float(actor.WIDTH) for actor in actors),
            dynamic=True,
            confidence=1.0,
        )
        self.rear_end_wreck = wreck
        other_hazards = tuple(
            hazard
            for hazard in self.hazard_field.hazards
            if hazard.identifier != wreck.identifier
        )
        self.hazard_field = HazardField((*other_hazards, wreck))
        for actor in actors:
            actor.riskdrive_hazard = wreck
        return wreck

    def _ego_collided_with_rear_end_actor(self) -> bool:
        if not bool(getattr(self.vehicle, "crashed", False)):
            return False
        return any(
            actor is not None
            and bool(self.vehicle._is_colliding(actor, 0.0)[0])
            for actor in (self.rear_end_leader, self.rear_end_follower)
        )

    def rear_end_event_context(self) -> dict[str, object]:
        """Return JSON-ready event telemetry; it is not part of policy observation."""

        pair_gap_m = None
        ego_distance_m = None
        if self.rear_end_leader is not None and self.rear_end_follower is not None:
            pair_gap_m = float(
                self.rear_end_leader.position[0]
                - self.rear_end_follower.position[0]
            )
            ego_distance_m = float(
                self.rear_end_follower.position[0] - self.vehicle.position[0]
            )
        return {
            "enabled": self.rear_end_event_enabled,
            "phase": self.rear_end_phase,
            "mode": self.rear_end_event_mode,
            "lane": self.rear_end_event_lane,
            "trigger_time_s": self.rear_end_trigger_time_s,
            "triggered_at_s": self.rear_end_triggered_at_s,
            "impact_at_s": self.rear_end_impact_at_s,
            "settled_at_s": self.rear_end_settled_at_s,
            "reaction_delay_s": self.rear_end_reaction_delay_s,
            "initial_leader_distance_m": self.rear_end_leader_distance_m,
            "initial_pair_gap_m": self.rear_end_initial_gap_m,
            "pair_gap_m": pair_gap_m,
            "ego_distance_m": ego_distance_m,
            "npc_collision": self._rear_end_pair_collided(),
            "ego_involved": self._ego_collided_with_rear_end_actor(),
            "wreck_active": self.rear_end_wreck is not None,
            "wreck_start_m": (
                self.rear_end_wreck.start_m
                if self.rear_end_wreck is not None
                else None
            ),
            "wreck_blocked_lanes": (
                list(self.rear_end_wreck.blocked_lanes)
                if self.rear_end_wreck is not None
                else []
            ),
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
        hazard_created_before_traffic = False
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

            rear_end_actor_count = 0
            rear_end_cluster_count = 0
            if self.rear_end_event_enabled:
                self._create_rear_end_pair()
                # Integrated actors consume two ordinary Flow vehicle slots;
                # legacy additive scenarios may explicitly place them on top.
                rear_end_actor_count = (
                    0
                    if bool(self.config.get("rear_end_additive_actors", False))
                    else 2
                )
                if self.rear_end_flow_integrated:
                    rear_end_cluster_count = self._create_rear_end_flow_cluster(
                        other_vehicles_type,
                        available_slots=max(others - rear_end_actor_count, 0),
                    )

            if self.dynamic_hazard_enabled and self.pending_hazard_profile is None:
                self._create_hazards()
                hazard_created_before_traffic = True

            for _ in range(
                max(
                    others
                    - rear_end_actor_count
                    - rear_end_cluster_count,
                    0,
                )
            ):
                for _attempt in range(25):
                    other = other_vehicles_type.create_random(
                        self.road,
                        spacing=1 / self.config["vehicles_density"],
                    )
                    if not self._vehicle_overlaps_hazard(other):
                        break
                if self._vehicle_overlaps_hazard(other):
                    continue
                other.randomize_behavior()
                self.road.vehicles.append(other)

        if not hazard_created_before_traffic:
            self._create_hazards()

    def _create_rear_end_pair(self) -> None:
        assert self.rear_end_event_lane is not None
        ego_x = float(self.vehicle.position[0])
        lane_index = ("s0", "s1", self.rear_end_event_lane)
        lane = self.road.network.get_lane(lane_index)
        leader_x = ego_x + self.rear_end_leader_distance_m
        follower_x = leader_x - self.rear_end_initial_gap_m
        speed = float(self.np_random.uniform(23.0, 26.0))
        leader = RearEndLeaderVehicle(
            self.road,
            lane.position(leader_x, 0.0),
            lane.heading_at(leader_x),
            speed,
        )
        follower = RearEndFollowerVehicle(
            self.road,
            lane.position(follower_x, 0.0),
            lane.heading_at(follower_x),
            speed,
        )
        leader.target_speed = speed
        follower.target_speed = speed
        if not self.rear_end_flow_integrated:
            leader.color = (85, 160, 235)
            follower.color = (235, 190, 70)
        self.rear_end_leader = leader
        self.rear_end_follower = follower
        self.road.vehicles.extend((leader, follower))

    def _create_rear_end_flow_cluster(
        self,
        vehicle_type: type[Vehicle],
        *,
        available_slots: int,
    ) -> int:
        """Place ordinary flow traffic around, but clear of, the crash pair."""

        assert self.rear_end_leader is not None
        leader_x = float(self.rear_end_leader.position[0])
        layouts = (
            (0, -100.0),
            (2, -80.0),
            (0, -45.0),
            (2, -25.0),
            (0, 25.0),
            (2, 45.0),
            (0, 80.0),
            (2, 100.0),
            (0, 135.0),
            (2, 155.0),
        )
        configured_low, configured_high = self.config[
            "traffic_speed_range_mps"
        ]
        speed_low = max(float(configured_low), 23.0)
        speed_high = min(float(configured_high), 26.0)
        cluster_count = min(len(layouts), available_slots)
        for lane_id, offset_m in layouts[:cluster_count]:
            lane_index = ("s0", "s1", lane_id)
            lane = self.road.network.get_lane(lane_index)
            longitudinal = leader_x + offset_m
            pair_speed = float(self.rear_end_leader.target_speed)
            speed = float(
                np.clip(
                    pair_speed + self.np_random.uniform(-0.5, 0.5),
                    speed_low,
                    speed_high,
                )
            )
            vehicle = vehicle_type(
                self.road,
                lane.position(longitudinal, 0.0),
                lane.heading_at(longitudinal),
                speed,
                target_speed=speed,
                enable_lane_change=False,
            )
            vehicle.riskdrive_rear_end_flow_cluster = True
            self.road.vehicles.append(vehicle)
        return cluster_count

    def _vehicle_overlaps_hazard(
        self,
        vehicle: Vehicle,
        clearance_m: float = 20.0,
    ) -> bool:
        field = getattr(self, "hazard_field", HazardField())
        lane_id = int(vehicle.lane_index[2])
        vehicle_x = float(vehicle.position[0])
        return any(
            hazard.blocks_lane(lane_id)
            and hazard.start_m - clearance_m
            <= vehicle_x
            <= hazard.end_m + clearance_m
            for hazard in field.hazards
        )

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
            np_random=self.np_random,
        )
        self._record_hazard_layout(self.hazard_field)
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
