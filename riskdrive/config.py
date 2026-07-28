"""Central experiment configuration.

Keep environment and reward settings here so every agent is evaluated under the
same definitions. Dataclasses are frozen to prevent accidental mutation between
training runs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any


@dataclass(frozen=True)
class RewardWeights:
    """Weights for the interpretable RiskDrive reward components."""

    progress: float
    safe_speed: float
    speed_deficit: float
    safe_overtake: float
    collision: float
    near_collision: float
    unsafe_lane_change: float
    illegal_lane_change_request: float
    safety_intervention: float
    hard_braking: float
    overspeed: float
    completion_bonus: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


REWARD_PROFILES: dict[str, RewardWeights] = {
    "aggressive": RewardWeights(
        progress=0.55,
        safe_speed=0.35,
        speed_deficit=0.35,
        safe_overtake=0.30,
        collision=4.0,
        near_collision=0.10,
        unsafe_lane_change=0.20,
        illegal_lane_change_request=0.30,
        safety_intervention=0.15,
        hard_braking=0.02,
        overspeed=0.03,
        completion_bonus=0.0,
    ),
    "balanced": RewardWeights(
        progress=0.35,
        safe_speed=0.20,
        speed_deficit=0.25,
        safe_overtake=0.20,
        collision=7.0,
        near_collision=0.40,
        unsafe_lane_change=0.75,
        illegal_lane_change_request=1.00,
        safety_intervention=0.50,
        hard_braking=0.08,
        overspeed=0.12,
        completion_bonus=0.0,
    ),
    "cautious": RewardWeights(
        progress=0.22,
        safe_speed=0.12,
        speed_deficit=0.15,
        safe_overtake=0.08,
        collision=10.0,
        near_collision=0.90,
        unsafe_lane_change=1.25,
        illegal_lane_change_request=1.50,
        safety_intervention=0.80,
        hard_braking=0.12,
        overspeed=0.30,
        completion_bonus=0.0,
    ),
    "safety_v2": RewardWeights(
        progress=0.08,
        safe_speed=0.04,
        speed_deficit=0.06,
        safe_overtake=0.10,
        collision=45.0,
        near_collision=1.0,
        unsafe_lane_change=2.0,
        illegal_lane_change_request=2.0,
        safety_intervention=0.25,
        hard_braking=0.08,
        overspeed=0.20,
        completion_bonus=25.0,
    ),
}


@dataclass(frozen=True)
class TrafficScenario:
    """A reproducible HighwayEnv traffic configuration."""

    name: str
    vehicles_count: int
    vehicles_density: float
    duration_seconds: int = 40
    target_speed_mps: float = 25.0
    initial_lane_id: int | None = None
    traffic_speed_range_mps: tuple[float, float] | None = None
    road_profile: str = "mixed_markings"
    hazard_profile: str = "none"
    variants: tuple[str, ...] = ()
    hazard_appearance_modes: tuple[str, ...] = ()
    flow_variants: tuple[str, ...] = ()
    flow_vehicle_count_bonus: int = 0
    dynamic_hazard: bool = False
    hazard_warmup_seconds: tuple[float, float] = (0.0, 0.0)
    hazard_recovery_seconds: float = 0.0
    hazard_sensor_range_m: float | None = None
    rear_end_risk: bool = False
    rear_end_additive_actors: bool = False
    rear_end_flow_integrated: bool = False
    rear_end_trigger_seconds: tuple[float, float] = (0.0, 0.0)
    rear_end_distance_range_m: tuple[float, float] = (260.0, 320.0)
    rear_end_collision_probability: float = 0.0
    rear_end_near_miss_probability: float = 0.0
    other_vehicles_type: str = "highway_env.vehicle.behavior.IDMVehicle"
    description: str = ""

    def with_overrides(self, **changes: Any) -> TrafficScenario:
        return replace(self, **changes)


TRAFFIC_SCENARIOS: dict[str, TrafficScenario] = {
    "empty": TrafficScenario(
        name="empty",
        vehicles_count=1,
        vehicles_density=0.15,
        description="Nearly empty highway; learn lane keeping and speed control.",
    ),
    "light": TrafficScenario(
        name="light",
        vehicles_count=8,
        vehicles_density=0.55,
        description="Light, mostly predictable traffic.",
    ),
    "moderate": TrafficScenario(
        name="moderate",
        vehicles_count=18,
        vehicles_density=0.90,
        description="Moderate traffic with regular overtaking decisions.",
    ),
    "flow_easy": TrafficScenario(
        name="flow_easy",
        vehicles_count=6,
        vehicles_density=0.35,
        initial_lane_id=1,
        traffic_speed_range_mps=(24.0, 26.0),
        description="Introductory one-way flow with wide gaps and similar speeds.",
    ),
    "flow_light": TrafficScenario(
        name="flow_light",
        vehicles_count=10,
        vehicles_density=0.50,
        initial_lane_id=1,
        traffic_speed_range_mps=(23.0, 27.0),
        description="Light one-way flow with early passing opportunities.",
    ),
    "flow_moderate": TrafficScenario(
        name="flow_moderate",
        vehicles_count=14,
        vehicles_density=0.65,
        initial_lane_id=1,
        traffic_speed_range_mps=(22.0, 28.0),
        description="Moderate one-way flow with broader speed variation.",
    ),
    "same_direction_flow": TrafficScenario(
        name="same_direction_flow",
        vehicles_count=18,
        vehicles_density=0.75,
        initial_lane_id=1,
        traffic_speed_range_mps=(21.0, 27.0),
        description=(
            "One-way traffic with a center-lane ego start and safe passing room."
        ),
    ),
    "flow_challenge": TrafficScenario(
        name="flow_challenge",
        vehicles_count=22,
        vehicles_density=0.90,
        initial_lane_id=1,
        traffic_speed_range_mps=(20.0, 29.0),
        description="Held-out-style one-way flow with dense, varied traffic.",
    ),
    "rear_end_risk": TrafficScenario(
        name="rear_end_risk",
        vehicles_count=12,
        vehicles_density=0.60,
        duration_seconds=45,
        initial_lane_id=1,
        traffic_speed_range_mps=(22.0, 27.0),
        road_profile="all_broken",
        hazard_sensor_range_m=320.0,
        rear_end_risk=True,
        rear_end_trigger_seconds=(1.5, 3.0),
        rear_end_collision_probability=1.0,
        rear_end_near_miss_probability=0.0,
        other_vehicles_type=(
            "riskdrive.road_environment.HazardAwareIDMVehicle"
        ),
        description=(
            "Two distant forward-moving NPCs collide with each other, settle "
            "into a stationary wreck, and become an obstacle for approaching "
            "traffic."
        ),
    ),
    "rear_end_flow": TrafficScenario(
        name="rear_end_flow",
        vehicles_count=14,
        vehicles_density=0.65,
        duration_seconds=45,
        initial_lane_id=1,
        traffic_speed_range_mps=(22.0, 28.0),
        road_profile="all_broken",
        flow_variants=(
            "flow_moderate",
            "same_direction_flow",
            "flow_challenge",
        ),
        flow_vehicle_count_bonus=4,
        hazard_sensor_range_m=320.0,
        rear_end_risk=True,
        rear_end_flow_integrated=True,
        rear_end_trigger_seconds=(3.0, 5.0),
        rear_end_distance_range_m=(190.0, 230.0),
        rear_end_collision_probability=1.0,
        rear_end_near_miss_probability=0.0,
        other_vehicles_type=(
            "riskdrive.road_environment.HazardAwareIDMVehicle"
        ),
        description=(
            "Two visible vehicles in a moderate-to-dense same-direction flow "
            "suddenly collide ahead and become a wreck to avoid."
        ),
    ),
    "dense": TrafficScenario(
        name="dense",
        vehicles_count=30,
        vehicles_density=1.25,
        description="Dense traffic used for direct-training comparison.",
    ),
    "aggressive": TrafficScenario(
        name="aggressive",
        vehicles_count=30,
        vehicles_density=1.30,
        other_vehicles_type="highway_env.vehicle.behavior.AggressiveVehicle",
        description="Dense traffic populated by aggressive surrounding drivers.",
    ),
    "unseen_dense": TrafficScenario(
        name="unseen_dense",
        vehicles_count=40,
        vehicles_density=1.50,
        duration_seconds=50,
        description="Held-out denser traffic for generalization testing.",
    ),
    "different_speed_limit": TrafficScenario(
        name="different_speed_limit",
        vehicles_count=24,
        vehicles_density=1.05,
        target_speed_mps=20.0,
        description="Held-out lower target speed.",
    ),
    "hazard_broken_avoidance": TrafficScenario(
        name="hazard_broken_avoidance",
        vehicles_count=0,
        vehicles_density=1.0,
        initial_lane_id=1,
        road_profile="all_broken",
        hazard_profile="rockfall_broken_avoidance",
        description=(
            "A distant center-lane rockfall with legal signaled escape lanes."
        ),
    ),
    "hazard_solid_stop": TrafficScenario(
        name="hazard_solid_stop",
        vehicles_count=0,
        vehicles_density=1.0,
        initial_lane_id=1,
        road_profile="all_solid",
        hazard_profile="landslide_solid_stop",
        description=(
            "A full-road landslide on solid markings with enough room to stop."
        ),
    ),
    "hazard_solid_emergency": TrafficScenario(
        name="hazard_solid_emergency",
        vehicles_count=0,
        vehicles_density=1.0,
        initial_lane_id=1,
        road_profile="all_solid",
        hazard_profile="rockfall_solid_emergency",
        description=(
            "A sudden center-lane rockfall requiring one verified emergency escape."
        ),
    ),
}

HAZARD_VARIANTS: tuple[str, ...] = (
    "hazard_broken_avoidance",
    "hazard_solid_stop",
    "hazard_solid_emergency",
)

FLOW_HAZARD_VARIANTS: tuple[str, ...] = (
    "hazard_broken_avoidance",
    "hazard_broken_avoidance",
    "hazard_solid_stop",
    "hazard_solid_stop",
    "hazard_solid_emergency",
)


def _hazard_flow_scenario(
    flow_name: str,
    *,
    warmup_seconds: tuple[float, float],
) -> TrafficScenario:
    """Create an additive dynamic-hazard version of an existing flow level."""

    flow = TRAFFIC_SCENARIOS[flow_name]
    return flow.with_overrides(
        name=f"hazard_{flow_name}",
        variants=FLOW_HAZARD_VARIANTS,
        dynamic_hazard=True,
        hazard_warmup_seconds=warmup_seconds,
        hazard_recovery_seconds=5.0,
        hazard_sensor_range_m=300.0,
        other_vehicles_type=(
            "riskdrive.road_environment.HazardAwareIDMVehicle"
        ),
        description=(
            f"{flow.description} A seeded distant hazard enters the sensor "
            "envelope during flow, or a rare sudden rockfall appears later."
        ),
    )


TRAFFIC_SCENARIOS.update(
    {
        "hazard_flow_easy": _hazard_flow_scenario(
            "flow_easy",
            warmup_seconds=(10.0, 14.0),
        ),
        "hazard_flow_light": _hazard_flow_scenario(
            "flow_light",
            warmup_seconds=(9.0, 13.0),
        ),
        "hazard_flow_moderate": _hazard_flow_scenario(
            "flow_moderate",
            warmup_seconds=(8.0, 12.0),
        ),
        "hazard_flow_challenge": _hazard_flow_scenario(
            "flow_challenge",
            warmup_seconds=(7.0, 11.0),
        ),
        "hazard_mixed": TrafficScenario(
            name="hazard_mixed",
            vehicles_count=14,
            vehicles_density=0.65,
            initial_lane_id=1,
            traffic_speed_range_mps=(22.0, 28.0),
            hazard_appearance_modes=(
                "persistent_rockfall",
                "sudden_rockfall",
            ),
            flow_variants=(
                "flow_easy",
                "flow_light",
                "flow_moderate",
                "flow_challenge",
            ),
            dynamic_hazard=True,
            hazard_warmup_seconds=(8.0, 12.0),
            hazard_recovery_seconds=5.0,
            hazard_sensor_range_m=300.0,
            other_vehicles_type=(
                "riskdrive.road_environment.HazardAwareIDMVehicle"
            ),
            description=(
                "A seeded composite that samples a flow difficulty and then "
                "chooses equally between persistent and sudden rockfall."
            ),
        ),
    }
)

LEGACY_CURRICULUM_LEVELS: tuple[str, ...] = (
    "empty",
    "light",
    "moderate",
    "dense",
    "aggressive",
)

FLOW_CURRICULUM_LEVELS: tuple[str, ...] = (
    "flow_easy",
    "flow_light",
    "flow_moderate",
    "same_direction_flow",
    "flow_challenge",
)

FLOW_PROMOTION_THRESHOLDS: dict[str, float] = {
    "flow_easy": 0.80,
    "flow_light": 0.85,
    "flow_moderate": 0.90,
    "same_direction_flow": 0.93,
    "flow_challenge": 0.95,
}

HAZARD_CURRICULUM_LEVELS: tuple[str, ...] = (
    "hazard_broken_avoidance",
    "hazard_solid_stop",
    "hazard_solid_emergency",
)

HAZARD_PROMOTION_THRESHOLDS: dict[str, float] = {
    "hazard_broken_avoidance": 0.85,
    "hazard_solid_stop": 0.90,
    "hazard_solid_emergency": 0.95,
}

HAZARD_FLOW_CURRICULUM_LEVELS: tuple[str, ...] = (
    "hazard_flow_easy",
    "hazard_flow_light",
    "hazard_flow_moderate",
    "hazard_flow_challenge",
)

HAZARD_FLOW_PROMOTION_THRESHOLDS: dict[str, float] = {
    "hazard_flow_easy": 0.80,
    "hazard_flow_light": 0.85,
    "hazard_flow_moderate": 0.90,
    "hazard_flow_challenge": 0.95,
}

DASHBOARD_SCENARIOS: tuple[str, ...] = (
    *FLOW_CURRICULUM_LEVELS,
    "hazard_mixed",
    "rear_end_flow",
)

CURRICULUM_LEVELS = FLOW_CURRICULUM_LEVELS

OBSERVATION_MODES: tuple[str, ...] = (
    "kinematics",
    "lane_safety",
    "road_rules",
)
LANE_SAFETY_OBSERVATION_SIZE = 19


def highway_config(scenario: TrafficScenario) -> dict[str, Any]:
    """Translate a scenario into a HighwayEnv configuration dictionary."""

    config = {
        "scenario_name": scenario.name,
        "lanes_count": 3,
        "vehicles_count": scenario.vehicles_count,
        "vehicles_density": scenario.vehicles_density,
        "duration": scenario.duration_seconds,
        "initial_lane_id": scenario.initial_lane_id,
        "controlled_vehicles": 1,
        "ego_spacing": 2,
        "collision_reward": 0.0,
        "right_lane_reward": 0.0,
        "high_speed_reward": 0.0,
        "lane_change_reward": 0.0,
        "normalize_reward": False,
        "offroad_terminal": True,
        "simulation_frequency": 15,
        "policy_frequency": 5,
        "other_vehicles_type": scenario.other_vehicles_type,
        "traffic_speed_range_mps": scenario.traffic_speed_range_mps,
        "road_profile": scenario.road_profile,
        "hazard_profile": scenario.hazard_profile,
        "hazard_appearance_modes": scenario.hazard_appearance_modes,
        "dynamic_hazard": scenario.dynamic_hazard,
        "hazard_warmup_seconds": scenario.hazard_warmup_seconds,
        "hazard_recovery_seconds": scenario.hazard_recovery_seconds,
        "hazard_sensor_range_m": scenario.hazard_sensor_range_m,
        "rear_end_risk": scenario.rear_end_risk,
        "rear_end_additive_actors": scenario.rear_end_additive_actors,
        "rear_end_flow_integrated": scenario.rear_end_flow_integrated,
        "rear_end_trigger_seconds": scenario.rear_end_trigger_seconds,
        "rear_end_distance_range_m": scenario.rear_end_distance_range_m,
        "rear_end_collision_probability": (
            scenario.rear_end_collision_probability
        ),
        "rear_end_near_miss_probability": (
            scenario.rear_end_near_miss_probability
        ),
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 10,
            "features": ["presence", "x", "y", "vx", "vy"],
            "features_range": {
                "x": [-100, 100],
                "y": [-100, 100],
                "vx": [-30, 30],
                "vy": [-30, 30],
            },
            "absolute": False,
            "order": "sorted",
            "normalize": True,
            "clip": True,
            "see_behind": True,
        },
        "action": {
            "type": "DiscreteMetaAction",
            "longitudinal": True,
            "lateral": True,
        },
    }
    if scenario.hazard_appearance_modes:
        appearance_profiles = {
            "persistent_rockfall": (
                "all_broken",
                "rockfall_flow_persistent",
                "static",
            ),
            "sudden_rockfall": (
                "all_broken",
                "rockfall_flow_sudden",
                "sudden",
            ),
        }
        config["scenario_variants"] = tuple(
            {
                "name": appearance_mode,
                "appearance_mode": appearance_mode,
                "road_profile": appearance_profiles[appearance_mode][0],
                "hazard_profile": appearance_profiles[appearance_mode][1],
                "spawn_mode": appearance_profiles[appearance_mode][2],
            }
            for appearance_mode in scenario.hazard_appearance_modes
        )
    elif scenario.variants:
        flow_profile_overrides = {
            "hazard_broken_avoidance": (
                "rockfall_flow_distant",
                "distant",
            ),
            "hazard_solid_stop": (
                "landslide_flow_distant",
                "distant",
            ),
            "hazard_solid_emergency": (
                "rockfall_solid_emergency",
                "sudden",
            ),
        }
        config["scenario_variants"] = tuple(
            {
                "name": variant_name,
                "road_profile": TRAFFIC_SCENARIOS[variant_name].road_profile,
                "hazard_profile": (
                    flow_profile_overrides[variant_name][0]
                    if scenario.dynamic_hazard
                    else TRAFFIC_SCENARIOS[variant_name].hazard_profile
                ),
                "spawn_mode": (
                    flow_profile_overrides[variant_name][1]
                    if scenario.dynamic_hazard
                    else "static"
                ),
            }
            for variant_name in scenario.variants
        )
    if scenario.flow_variants:
        config["flow_variants"] = tuple(
            {
                "name": flow_name,
                "vehicles_count": (
                    TRAFFIC_SCENARIOS[flow_name].vehicles_count
                    + scenario.flow_vehicle_count_bonus
                ),
                "vehicles_density": TRAFFIC_SCENARIOS[flow_name].vehicles_density,
                "initial_lane_id": TRAFFIC_SCENARIOS[flow_name].initial_lane_id,
                "traffic_speed_range_mps": TRAFFIC_SCENARIOS[
                    flow_name
                ].traffic_speed_range_mps,
                "other_vehicles_type": TRAFFIC_SCENARIOS[
                    flow_name
                ].other_vehicles_type
                if not (scenario.dynamic_hazard or scenario.rear_end_risk)
                else "riskdrive.road_environment.HazardAwareIDMVehicle",
            }
            for flow_name in scenario.flow_variants
        )
    return config
