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
}

CURRICULUM_LEVELS: tuple[str, ...] = (
    "empty",
    "light",
    "moderate",
    "dense",
    "aggressive",
)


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
        },
    }
