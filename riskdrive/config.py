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
    hard_braking: float
    overspeed: float
    supervisor_intervention: float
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
        hard_braking=0.02,
        overspeed=0.03,
        supervisor_intervention=0.05,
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
        hard_braking=0.08,
        overspeed=0.12,
        supervisor_intervention=0.20,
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
        hard_braking=0.12,
        overspeed=0.30,
        supervisor_intervention=0.50,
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
        hard_braking=0.08,
        overspeed=0.20,
        supervisor_intervention=1.0,
        completion_bonus=25.0,
    ),
    "safety_max": RewardWeights(
        progress=0.05,
        safe_speed=0.03,
        speed_deficit=0.05,
        safe_overtake=0.02,
        collision=100.0,
        near_collision=3.0,
        unsafe_lane_change=5.0,
        hard_braking=0.40,
        overspeed=0.50,
        supervisor_intervention=3.0,
        completion_bonus=40.0,
    ),
    "flow_safe_max": RewardWeights(
        progress=0.12,
        safe_speed=0.10,
        speed_deficit=0.25,
        safe_overtake=0.30,
        collision=150.0,
        near_collision=4.0,
        unsafe_lane_change=8.0,
        hard_braking=0.35,
        overspeed=0.75,
        supervisor_intervention=1.0,
        completion_bonus=50.0,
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
    controlled_speed_targets_mps: tuple[float, ...] | None = None
    minimum_success_speed_ratio: float | None = None
    adaptive_speed_assist: bool = False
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
        target_speed_mps=25.0,
        initial_lane_id=1,
        traffic_speed_range_mps=(24.0, 26.0),
        description="Introductory one-way flow with wide gaps and similar speeds.",
    ),
    "flow_light": TrafficScenario(
        name="flow_light",
        vehicles_count=10,
        vehicles_density=0.50,
        target_speed_mps=25.0,
        initial_lane_id=1,
        traffic_speed_range_mps=(23.0, 27.0),
        description="Light one-way flow with early passing opportunities.",
    ),
    "flow_moderate": TrafficScenario(
        name="flow_moderate",
        vehicles_count=14,
        vehicles_density=0.65,
        target_speed_mps=25.0,
        initial_lane_id=1,
        traffic_speed_range_mps=(22.0, 28.0),
        description="Moderate one-way flow with broader speed variation.",
    ),
    "same_direction_flow": TrafficScenario(
        name="same_direction_flow",
        vehicles_count=18,
        vehicles_density=0.75,
        target_speed_mps=25.0,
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
        target_speed_mps=25.0,
        initial_lane_id=1,
        traffic_speed_range_mps=(20.0, 29.0),
        description="Held-out-style one-way flow with dense, varied traffic.",
    ),
    "flow_overload": TrafficScenario(
        name="flow_overload",
        vehicles_count=45,
        vehicles_density=1.55,
        duration_seconds=60,
        target_speed_mps=25.0,
        initial_lane_id=1,
        traffic_speed_range_mps=(16.0, 30.0),
        controlled_speed_targets_mps=(15.0, 20.0, 25.0, 30.0),
        minimum_success_speed_ratio=0.65,
        adaptive_speed_assist=True,
        description=(
            "Extreme one-way congestion with tight spacing and large speed differences."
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
    "safety_sparse_1x": TrafficScenario(
        name="safety_sparse_1x",
        vehicles_count=2,
        vehicles_density=0.20,
        duration_seconds=60,
        initial_lane_id=1,
        traffic_speed_range_mps=(24.0, 26.0),
        description="Maximum-safety curriculum start: sparse randomized 1x flow.",
    ),
    "safety_light_1_5x": TrafficScenario(
        name="safety_light_1_5x",
        vehicles_count=6,
        vehicles_density=0.35,
        duration_seconds=60,
        initial_lane_id=1,
        traffic_speed_range_mps=(23.0, 27.0),
        description="Light randomized traffic at 1.5x stress.",
    ),
    "safety_moderate_2x": TrafficScenario(
        name="safety_moderate_2x",
        vehicles_count=12,
        vehicles_density=0.55,
        duration_seconds=60,
        initial_lane_id=1,
        traffic_speed_range_mps=(22.0, 28.0),
        description="Moderate randomized traffic at 2x stress.",
    ),
    "safety_busy_2_5x": TrafficScenario(
        name="safety_busy_2_5x",
        vehicles_count=20,
        vehicles_density=0.80,
        duration_seconds=60,
        initial_lane_id=1,
        traffic_speed_range_mps=(21.0, 29.0),
        description="Busy randomized traffic at 2.5x stress.",
    ),
    "safety_dense_3x": TrafficScenario(
        name="safety_dense_3x",
        vehicles_count=30,
        vehicles_density=1.10,
        duration_seconds=60,
        initial_lane_id=1,
        traffic_speed_range_mps=(20.0, 30.0),
        description="Dense randomized traffic at 3x stress.",
    ),
    "safety_heavy_4x": TrafficScenario(
        name="safety_heavy_4x",
        vehicles_count=40,
        vehicles_density=1.40,
        duration_seconds=60,
        initial_lane_id=1,
        traffic_speed_range_mps=(19.0, 30.0),
        description="Heavy randomized traffic at 4x stress.",
    ),
    "safety_overload_5x": TrafficScenario(
        name="safety_overload_5x",
        vehicles_count=50,
        vehicles_density=1.75,
        duration_seconds=60,
        initial_lane_id=1,
        traffic_speed_range_mps=(18.0, 30.0),
        description="Maximum-safety curriculum limit: 50-car randomized 5x flow.",
    ),
}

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

SAFETY_CURRICULUM_LEVELS: tuple[str, ...] = (
    "safety_sparse_1x",
    "safety_light_1_5x",
    "safety_moderate_2x",
    "safety_busy_2_5x",
    "safety_dense_3x",
    "safety_heavy_4x",
    "safety_overload_5x",
)

SAFETY_CURRICULUM_STRESS: dict[str, float] = {
    "safety_sparse_1x": 1.0,
    "safety_light_1_5x": 1.5,
    "safety_moderate_2x": 2.0,
    "safety_busy_2_5x": 2.5,
    "safety_dense_3x": 3.0,
    "safety_heavy_4x": 4.0,
    "safety_overload_5x": 5.0,
}

SAFETY_PROMOTION_THRESHOLDS: dict[str, float] = {
    "safety_sparse_1x": 0.90,
    "safety_light_1_5x": 0.92,
    "safety_moderate_2x": 0.93,
    "safety_busy_2_5x": 0.94,
    "safety_dense_3x": 0.95,
    "safety_heavy_4x": 0.95,
    "safety_overload_5x": 0.95,
}

QUALIFICATION_CURRICULUM_LEVELS: tuple[str, ...] = (
    "safety_sparse_1x",
    "safety_moderate_2x",
    "safety_dense_3x",
    "safety_heavy_4x",
    "safety_overload_5x",
)

QUALIFICATION_CURRICULUM_STRESS: dict[str, float] = {
    level: SAFETY_CURRICULUM_STRESS[level]
    for level in QUALIFICATION_CURRICULUM_LEVELS
}

QUALIFICATION_PROMOTION_THRESHOLDS: dict[str, float] = {
    level: SAFETY_PROMOTION_THRESHOLDS[level]
    for level in QUALIFICATION_CURRICULUM_LEVELS
}

# New curriculum runs use the safety-focused, same-direction progression.
CURRICULUM_LEVELS = FLOW_CURRICULUM_LEVELS

OBSERVATION_MODES: tuple[str, ...] = (
    "kinematics",
    "lane_safety",
    "lane_safety_signals",
)
LANE_SAFETY_OBSERVATION_SIZE = 19
SIGNAL_AWARE_OBSERVATION_SIZE = LANE_SAFETY_OBSERVATION_SIZE + 2


def highway_config(scenario: TrafficScenario) -> dict[str, Any]:
    """Translate a scenario into a HighwayEnv configuration dictionary."""

    return {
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
            **(
                {"target_speeds": scenario.controlled_speed_targets_mps}
                if scenario.controlled_speed_targets_mps is not None
                else {}
            ),
        },
    }
