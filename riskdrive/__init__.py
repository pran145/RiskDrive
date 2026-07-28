"""RiskDrive: reinforcement-learning experiments for safer highway driving."""

from riskdrive.config import (
    REWARD_PROFILES,
    TRAFFIC_SCENARIOS,
    RewardWeights,
    TrafficScenario,
)
from riskdrive.hazards import HAZARD_PROFILES, HazardKind, RoadHazard

__all__ = [
    "REWARD_PROFILES",
    "TRAFFIC_SCENARIOS",
    "RewardWeights",
    "TrafficScenario",
    "HAZARD_PROFILES",
    "HazardKind",
    "RoadHazard",
]

__version__ = "0.1.0"
