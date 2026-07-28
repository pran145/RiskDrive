"""Independent on-ramp merge scenario components.

This package is intentionally isolated from RiskDrive's existing highway,
hazard, rear-end, agent, and training modules.
"""

from riskdrive.merge.geometry import (
    MergeRoadSpec,
    MergeZone,
    build_merge_road_network,
)

__all__ = [
    "MergeRoadSpec",
    "MergeZone",
    "build_merge_road_network",
]
