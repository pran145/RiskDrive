"""Semantic road hazards used by disaster-avoidance scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import inf, isfinite
from typing import Any


class HazardKind(str, Enum):
    """Natural-hazard debris represented by the first simulator increment."""

    ROCKFALL = "rockfall"
    LANDSLIDE = "landslide"
    DEBRIS = "debris"


@dataclass(frozen=True)
class HazardSpawn:
    """A hazard placement relative to the ego vehicle at episode reset."""

    identifier: str
    kind: HazardKind
    distance_ahead_m: float
    blocked_lanes: tuple[int, ...]
    distance_range_m: tuple[float, float] | None = None
    blocked_lane_options: tuple[tuple[int, ...], ...] = ()
    length_m: float = 6.0
    width_m: float = 3.0
    dynamic: bool = False
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.distance_ahead_m <= 0:
            raise ValueError("Hazards must spawn ahead of the ego vehicle.")
        if (
            self.distance_range_m is not None
            and (
                self.distance_range_m[0] <= 0
                or self.distance_range_m[1] < self.distance_range_m[0]
            )
        ):
            raise ValueError("Hazard distance range must be positive and ordered.")
        if not self.blocked_lanes:
            raise ValueError("A hazard must block at least one lane.")
        if any(not lanes for lanes in self.blocked_lane_options):
            raise ValueError("Every blocked-lane option must contain a lane.")
        if self.length_m <= 0 or self.width_m <= 0:
            raise ValueError("Hazard dimensions must be positive.")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Hazard confidence must be between 0 and 1.")


@dataclass(frozen=True)
class HazardProfile:
    """Named deterministic hazard layout for training and evaluation."""

    name: str
    spawns: tuple[HazardSpawn, ...] = ()


@dataclass(frozen=True)
class RoadHazard:
    """One resolved natural hazard with an absolute road footprint."""

    identifier: str
    kind: HazardKind
    start_m: float
    end_m: float
    blocked_lanes: tuple[int, ...]
    width_m: float
    dynamic: bool
    confidence: float

    @property
    def center_m(self) -> float:
        return (self.start_m + self.end_m) / 2.0

    @property
    def length_m(self) -> float:
        return self.end_m - self.start_m

    def blocks_lane(self, lane: int) -> bool:
        return lane in self.blocked_lanes

    def distance_ahead(self, x_m: float, lane: int) -> float:
        if not self.blocks_lane(lane) or self.end_m < x_m:
            return inf
        return max(self.start_m - x_m, 0.0)


@dataclass(frozen=True)
class HazardSnapshot:
    """Lane-level hazard sensing at one policy step."""

    kind: HazardKind | None
    current_lane_distance_m: float
    current_lane_ttc_s: float
    lane_distances_m: tuple[float, ...]
    lane_blocked: tuple[bool, ...]
    all_lanes_blocked: bool
    dynamic: bool
    confidence: float
    required_stopping_distance_m: float
    braking_sufficient: bool

    @property
    def detected(self) -> bool:
        return self.kind is not None

    def to_dict(self) -> dict[str, Any]:
        def finite_or_none(value: float) -> float | None:
            return value if isfinite(value) else None

        return {
            "detected": self.detected,
            "kind": self.kind.value if self.kind is not None else None,
            "current_lane_distance_m": finite_or_none(
                self.current_lane_distance_m
            ),
            "current_lane_ttc_s": finite_or_none(self.current_lane_ttc_s),
            "lane_distances_m": [
                finite_or_none(value) for value in self.lane_distances_m
            ],
            "lane_blocked": list(self.lane_blocked),
            "all_lanes_blocked": self.all_lanes_blocked,
            "dynamic": self.dynamic,
            "confidence": self.confidence,
            "required_stopping_distance_m": self.required_stopping_distance_m,
            "braking_sufficient": self.braking_sufficient,
        }


class HazardField:
    """Resolved hazards plus deterministic lane-level queries."""

    def __init__(self, hazards: tuple[RoadHazard, ...] = ()) -> None:
        self.hazards = hazards

    @classmethod
    def resolve(
        cls,
        profile: HazardProfile,
        *,
        ego_x_m: float,
        lane_count: int,
        np_random: Any | None = None,
    ) -> HazardField:
        hazards: list[RoadHazard] = []
        for spawn in profile.spawns:
            blocked_lanes = spawn.blocked_lanes
            if spawn.blocked_lane_options:
                option_index = (
                    int(np_random.integers(len(spawn.blocked_lane_options)))
                    if np_random is not None
                    else 0
                )
                blocked_lanes = spawn.blocked_lane_options[option_index]
            invalid_lanes = [
                lane
                for lane in blocked_lanes
                if lane < 0 or lane >= lane_count
            ]
            if invalid_lanes:
                raise ValueError(
                    f"Hazard {spawn.identifier!r} blocks invalid lanes "
                    f"{invalid_lanes} for a {lane_count}-lane road."
                )
            distance_ahead_m = spawn.distance_ahead_m
            if spawn.distance_range_m is not None:
                minimum, maximum = spawn.distance_range_m
                distance_ahead_m = (
                    float(np_random.uniform(minimum, maximum))
                    if np_random is not None
                    else (minimum + maximum) / 2.0
                )
            center_m = ego_x_m + distance_ahead_m
            hazards.append(
                RoadHazard(
                    identifier=spawn.identifier,
                    kind=spawn.kind,
                    start_m=center_m - spawn.length_m / 2.0,
                    end_m=center_m + spawn.length_m / 2.0,
                    blocked_lanes=blocked_lanes,
                    width_m=spawn.width_m,
                    dynamic=spawn.dynamic,
                    confidence=spawn.confidence,
                )
            )
        return cls(tuple(hazards))

    def nearest_distance(self, *, x_m: float, lane: int) -> float:
        return min(
            (
                hazard.distance_ahead(x_m, lane)
                for hazard in self.hazards
            ),
            default=inf,
        )

    @property
    def active(self) -> bool:
        return bool(self.hazards)

    def cleared(self, *, x_m: float, clearance_m: float = 10.0) -> bool:
        """Return whether the ego has passed every hazard by a safe margin."""

        return self.active and all(
            x_m >= hazard.end_m + clearance_m for hazard in self.hazards
        )

    def _nearest_current_hazard(
        self,
        *,
        x_m: float,
        lane: int,
    ) -> RoadHazard | None:
        candidates = [
            hazard
            for hazard in self.hazards
            if isfinite(hazard.distance_ahead(x_m, lane))
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda hazard: hazard.distance_ahead(x_m, lane))

    def _nearest_hazard_any_lane(self, *, x_m: float) -> RoadHazard | None:
        candidates = [hazard for hazard in self.hazards if hazard.end_m >= x_m]
        if not candidates:
            return None
        return min(candidates, key=lambda hazard: max(hazard.start_m - x_m, 0.0))

    def snapshot(
        self,
        *,
        x_m: float,
        speed_mps: float,
        current_lane: int,
        lane_count: int,
        emergency_deceleration_mps2: float,
        stopping_buffer_m: float,
        sensor_range_m: float | None = None,
    ) -> HazardSnapshot:
        lane_distances = tuple(
            self.nearest_distance(x_m=x_m, lane=lane)
            for lane in range(lane_count)
        )
        current_hazard = self._nearest_current_hazard(
            x_m=x_m,
            lane=current_lane,
        )
        reference_hazard = current_hazard or self._nearest_hazard_any_lane(
            x_m=x_m
        )
        reference_distance = (
            max(reference_hazard.start_m - x_m, 0.0)
            if reference_hazard is not None
            else inf
        )
        outside_sensor_range = (
            sensor_range_m is not None
            and reference_distance > sensor_range_m
        )
        if reference_hazard is None or outside_sensor_range:
            return HazardSnapshot(
                kind=None,
                current_lane_distance_m=inf,
                current_lane_ttc_s=inf,
                lane_distances_m=tuple(inf for _ in range(lane_count)),
                lane_blocked=tuple(False for _ in range(lane_count)),
                all_lanes_blocked=False,
                dynamic=False,
                confidence=0.0,
                required_stopping_distance_m=0.0,
                braking_sufficient=True,
            )

        lane_blocked = tuple(
            any(
                hazard.blocks_lane(lane)
                and hazard.end_m >= x_m
                and hazard.start_m <= reference_hazard.end_m
                and hazard.end_m >= reference_hazard.start_m
                for hazard in self.hazards
            )
            for lane in range(lane_count)
        )
        distance = (
            current_hazard.distance_ahead(x_m, current_lane)
            if current_hazard is not None
            else inf
        )
        speed = max(speed_mps, 0.0)
        ttc = distance / speed if speed > 0.01 else inf
        stopping_distance = (
            speed**2 / (2.0 * max(emergency_deceleration_mps2, 0.01))
            + stopping_buffer_m
        )
        confidence = reference_hazard.confidence
        if sensor_range_m is not None and sensor_range_m > 0.0:
            proximity = 1.0 - min(reference_distance / sensor_range_m, 1.0)
            confidence *= 0.25 + 0.75 * proximity
        return HazardSnapshot(
            kind=reference_hazard.kind,
            current_lane_distance_m=distance,
            current_lane_ttc_s=ttc,
            lane_distances_m=lane_distances,
            lane_blocked=lane_blocked,
            all_lanes_blocked=all(lane_blocked),
            dynamic=reference_hazard.dynamic,
            confidence=confidence,
            required_stopping_distance_m=stopping_distance,
            braking_sufficient=distance >= stopping_distance,
        )


HAZARD_PROFILES: dict[str, HazardProfile] = {
    "none": HazardProfile("none"),
    "rockfall_broken_avoidance": HazardProfile(
        "rockfall_broken_avoidance",
        (
            HazardSpawn(
                identifier="broken-lane-rockfall",
                kind=HazardKind.ROCKFALL,
                distance_ahead_m=190.0,
                blocked_lanes=(1,),
            ),
        ),
    ),
    "landslide_solid_stop": HazardProfile(
        "landslide_solid_stop",
        (
            HazardSpawn(
                identifier="solid-road-landslide",
                kind=HazardKind.LANDSLIDE,
                distance_ahead_m=65.0,
                blocked_lanes=(0, 1, 2),
                length_m=12.0,
                width_m=3.5,
            ),
        ),
    ),
    "rockfall_solid_emergency": HazardProfile(
        "rockfall_solid_emergency",
        (
            HazardSpawn(
                identifier="solid-lane-emergency-rockfall",
                kind=HazardKind.ROCKFALL,
                distance_ahead_m=32.0,
                blocked_lanes=(1,),
            ),
        ),
    ),
    "rockfall_flow_distant": HazardProfile(
        "rockfall_flow_distant",
        (
            HazardSpawn(
                identifier="distant-flow-rockfall",
                kind=HazardKind.ROCKFALL,
                distance_ahead_m=550.0,
                blocked_lanes=(1,),
                distance_range_m=(450.0, 650.0),
                blocked_lane_options=(
                    (0,),
                    (1,),
                    (2,),
                    (0, 1),
                    (1, 2),
                ),
            ),
        ),
    ),
    "rockfall_flow_persistent": HazardProfile(
        "rockfall_flow_persistent",
        (
            HazardSpawn(
                identifier="persistent-flow-rockfall",
                kind=HazardKind.ROCKFALL,
                distance_ahead_m=550.0,
                blocked_lanes=(1,),
                distance_range_m=(450.0, 650.0),
                blocked_lane_options=((0,), (1,), (2,)),
            ),
        ),
    ),
    "rockfall_flow_sudden": HazardProfile(
        "rockfall_flow_sudden",
        (
            HazardSpawn(
                identifier="sudden-flow-rockfall",
                kind=HazardKind.ROCKFALL,
                distance_ahead_m=145.0,
                blocked_lanes=(1,),
                distance_range_m=(110.0, 180.0),
                blocked_lane_options=((0,), (1,), (2,)),
                dynamic=True,
            ),
        ),
    ),
    "landslide_flow_distant": HazardProfile(
        "landslide_flow_distant",
        (
            HazardSpawn(
                identifier="distant-flow-landslide",
                kind=HazardKind.LANDSLIDE,
                distance_ahead_m=510.0,
                blocked_lanes=(0, 1, 2),
                distance_range_m=(420.0, 600.0),
                length_m=12.0,
                width_m=3.5,
            ),
        ),
    ),
}
