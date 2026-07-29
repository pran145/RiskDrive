"""Independent on-ramp merge scenario components.

This package is intentionally isolated from RiskDrive's existing highway,
hazard, rear-end, agent, and training modules.
"""

from riskdrive.merge.control import (
    MergeActionController,
    MergeActionResolution,
    MergeDecision,
    MergePhase,
)
from riskdrive.merge.geometry import (
    MergeRoadSpec,
    MergeZone,
    build_merge_road_network,
)
from riskdrive.merge.observation import (
    MergeObservationEncoder,
    MergeObservationSnapshot,
    MergeObservationType,
)
from riskdrive.merge.traffic import (
    MERGE_CURRICULUM_LEVELS,
    MERGE_TRAFFIC_LEVELS,
    MergeTrafficLevel,
)

__all__ = [
    "MergeRoadSpec",
    "MergeObservationEncoder",
    "MergeObservationSnapshot",
    "MergeObservationType",
    "MergeActionController",
    "MergeActionResolution",
    "MergeDecision",
    "MergePhase",
    "MergeTrafficLevel",
    "MergeZone",
    "MERGE_CURRICULUM_LEVELS",
    "MERGE_TRAFFIC_LEVELS",
    "build_merge_road_network",
]
