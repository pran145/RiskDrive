"""Independent signaling and legal-merge state machine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MergePhase(str, Enum):
    APPROACH = "approach"
    MATCH_SPEED = "match_speed"
    SIGNALING = "signaling"
    READY = "ready"
    MERGING = "merging"
    STABILIZING = "stabilizing"
    COMPLETE = "complete"
    FAILED = "failed"


class MergeDecision(str, Enum):
    APPLIED = "applied"
    SIGNAL_STARTED = "signal_started"
    SIGNAL_INCOMPLETE = "signal_incomplete"
    SOLID_BOUNDARY = "solid_boundary"
    UNSAFE_GAP = "unsafe_gap"
    RAMP_EDGE = "ramp_edge"
    STABILIZE_FIRST = "stabilize_first"
    ALREADY_COMPLETE = "already_complete"


@dataclass(frozen=True)
class MergeActionResolution:
    requested_action: str
    applied_action: str
    decision: MergeDecision


class MergeActionController:
    """Require signaling, a dashed boundary, and a safe current gap."""

    REQUIRED_SIGNAL_TIME_S = 1.0
    REQUIRED_SIGNAL_DISTANCE_M = 15.0
    STABILIZATION_TIME_S = 3.0

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.phase = MergePhase.APPROACH
        self.signal_on = False
        self.signal_started_at_s: float | None = None
        self.signal_started_at_x_m: float | None = None
        self.merge_committed = False
        self.stabilization_started_at_s: float | None = None
        self.last_resolution = MergeActionResolution(
            requested_action="IDLE",
            applied_action="IDLE",
            decision=MergeDecision.APPLIED,
        )

    def signal_progress(self, *, elapsed_s: float, x_m: float) -> float:
        if (
            not self.signal_on
            or self.signal_started_at_s is None
            or self.signal_started_at_x_m is None
        ):
            return 0.0
        time_progress = max(
            (elapsed_s - self.signal_started_at_s)
            / self.REQUIRED_SIGNAL_TIME_S,
            0.0,
        )
        distance_progress = max(
            (x_m - self.signal_started_at_x_m)
            / self.REQUIRED_SIGNAL_DISTANCE_M,
            0.0,
        )
        return min(time_progress, distance_progress, 1.0)

    def signal_ready(self, *, elapsed_s: float, x_m: float) -> bool:
        return self.signal_progress(elapsed_s=elapsed_s, x_m=x_m) >= 1.0

    def resolve(
        self,
        requested_action: str,
        *,
        elapsed_s: float,
        x_m: float,
        on_ramp: bool,
        merge_allowed: bool,
        gap_acceptable: bool,
        in_ramp_approach: bool,
    ) -> MergeActionResolution:
        if self.phase is MergePhase.FAILED:
            return self._record(
                requested_action,
                "IDLE",
                MergeDecision.STABILIZE_FIRST,
            )
        if self.phase is MergePhase.COMPLETE:
            decision = (
                MergeDecision.ALREADY_COMPLETE
                if requested_action in {"LANE_LEFT", "LANE_RIGHT"}
                else MergeDecision.APPLIED
            )
            applied = (
                "IDLE"
                if requested_action in {"LANE_LEFT", "LANE_RIGHT"}
                else requested_action
            )
            return self._record(requested_action, applied, decision)
        if self.phase in {MergePhase.MERGING, MergePhase.STABILIZING}:
            if requested_action in {"LANE_LEFT", "LANE_RIGHT"}:
                return self._record(
                    requested_action,
                    "IDLE",
                    MergeDecision.STABILIZE_FIRST,
                )
            return self._record(
                requested_action,
                requested_action,
                MergeDecision.APPLIED,
            )

        if not on_ramp:
            return self._record(
                requested_action,
                requested_action,
                MergeDecision.APPLIED,
            )
        if self.signal_on:
            self.phase = (
                MergePhase.READY
                if self.signal_ready(elapsed_s=elapsed_s, x_m=x_m)
                else MergePhase.SIGNALING
            )
        if requested_action == "LANE_RIGHT":
            return self._record(
                requested_action,
                "IDLE",
                MergeDecision.RAMP_EDGE,
            )
        if requested_action != "LANE_LEFT":
            if not self.signal_on:
                self.phase = (
                    MergePhase.APPROACH
                    if in_ramp_approach
                    else MergePhase.MATCH_SPEED
                )
            return self._record(
                requested_action,
                requested_action,
                MergeDecision.APPLIED,
            )

        if not self.signal_on:
            self.signal_on = True
            self.signal_started_at_s = elapsed_s
            self.signal_started_at_x_m = x_m
            self.phase = MergePhase.SIGNALING
            return self._record(
                requested_action,
                "IDLE",
                MergeDecision.SIGNAL_STARTED,
            )
        if not self.signal_ready(elapsed_s=elapsed_s, x_m=x_m):
            self.phase = MergePhase.SIGNALING
            return self._record(
                requested_action,
                "IDLE",
                MergeDecision.SIGNAL_INCOMPLETE,
            )
        self.phase = MergePhase.READY
        if not merge_allowed:
            return self._record(
                requested_action,
                "IDLE",
                MergeDecision.SOLID_BOUNDARY,
            )
        if not gap_acceptable:
            return self._record(
                requested_action,
                "IDLE",
                MergeDecision.UNSAFE_GAP,
            )

        self.merge_committed = True
        self.phase = MergePhase.MERGING
        return self._record(
            requested_action,
            "LANE_LEFT",
            MergeDecision.APPLIED,
        )

    def after_step(
        self,
        *,
        elapsed_s: float,
        x_m: float,
        on_ramp: bool,
        crashed: bool,
        taper_end_m: float,
    ) -> None:
        if crashed:
            self.phase = MergePhase.FAILED
            return
        if not self.merge_committed and x_m >= taper_end_m:
            self.phase = MergePhase.FAILED
            return
        if self.merge_committed and not on_ramp:
            if self.stabilization_started_at_s is None:
                self.stabilization_started_at_s = elapsed_s
            self.phase = MergePhase.STABILIZING
            if (
                elapsed_s - self.stabilization_started_at_s
                >= self.STABILIZATION_TIME_S
            ):
                self.phase = MergePhase.COMPLETE
                self.signal_on = False

    def telemetry(self, *, elapsed_s: float, x_m: float) -> dict[str, object]:
        return {
            "phase": self.phase.value,
            "signal_on": self.signal_on,
            "signal_progress": self.signal_progress(
                elapsed_s=elapsed_s,
                x_m=x_m,
            ),
            "merge_committed": self.merge_committed,
            "requested_action": self.last_resolution.requested_action,
            "applied_action": self.last_resolution.applied_action,
            "decision": self.last_resolution.decision.value,
        }

    def _record(
        self,
        requested_action: str,
        applied_action: str,
        decision: MergeDecision,
    ) -> MergeActionResolution:
        resolution = MergeActionResolution(
            requested_action=requested_action,
            applied_action=applied_action,
            decision=decision,
        )
        self.last_resolution = resolution
        return resolution
