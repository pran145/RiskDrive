"""Reward and terminal outcome rules for the isolated merge learner."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum

import numpy as np

from riskdrive.merge.control import MergeDecision, MergePhase
from riskdrive.merge.observation import MergeObservationSnapshot


class MergeTerminalReason(str, Enum):
    """Mutually exclusive episode outcomes used by the new merge learner."""

    RUNNING = "running"
    SUCCESS = "success"
    COLLISION = "collision"
    OFF_ROAD = "off_road"
    MISSED_TAPER = "missed_taper"
    TIME_LIMIT = "time_limit"


@dataclass(frozen=True)
class MergeRewardConfig:
    """Weights with terminal outcomes dominating all shaping signals."""

    success_reward: float = 100.0
    collision_penalty: float = -100.0
    off_road_penalty: float = -100.0
    missed_taper_penalty: float = -75.0
    time_limit_penalty: float = -50.0
    step_penalty: float = -0.01
    maximum_progress_reward: float = 0.02
    maximum_speed_match_reward: float = 0.04
    safe_gap_reward: float = 0.04
    unsafe_gap_penalty: float = -0.02
    signal_started_reward: float = 0.5
    legal_merge_reward: float = 2.0
    speed_error_scale_mps: float = 12.0
    progress_scale_m: float = 5.0
    solid_boundary_penalty: float = -0.5
    rejected_gap_penalty: float = -0.5
    premature_signal_penalty: float = -0.1
    ramp_edge_penalty: float = -0.5
    repeated_lane_change_penalty: float = -0.1


@dataclass(frozen=True)
class MergeRewardBreakdown:
    """Auditable reward components for one policy step."""

    terminal_reason: MergeTerminalReason
    terminal_reward: float = 0.0
    step_reward: float = 0.0
    progress_reward: float = 0.0
    speed_match_reward: float = 0.0
    gap_reward: float = 0.0
    signal_reward: float = 0.0
    merge_reward: float = 0.0
    action_penalty: float = 0.0

    @property
    def total(self) -> float:
        return float(
            self.terminal_reward
            + self.step_reward
            + self.progress_reward
            + self.speed_match_reward
            + self.gap_reward
            + self.signal_reward
            + self.merge_reward
            + self.action_penalty
        )

    def to_dict(self) -> dict[str, float | str]:
        values: dict[str, float | str] = asdict(self)
        values["terminal_reason"] = self.terminal_reason.value
        values["total"] = self.total
        return values


class MergeRewardCalculator:
    """Calculate bounded shaping from current and immediately prior state."""

    def __init__(self, config: MergeRewardConfig | None = None) -> None:
        self.config = config or MergeRewardConfig()

    def calculate(
        self,
        *,
        previous: MergeObservationSnapshot,
        current: MergeObservationSnapshot,
        longitudinal_progress_m: float,
        decision: MergeDecision,
        terminal_reason: MergeTerminalReason,
    ) -> MergeRewardBreakdown:
        """Return terminal-only reward at episode end, otherwise shaping."""

        terminal_reward = self._terminal_reward(terminal_reason)
        if terminal_reason is not MergeTerminalReason.RUNNING:
            return MergeRewardBreakdown(
                terminal_reason=terminal_reason,
                terminal_reward=terminal_reward,
            )

        progress = float(
            np.clip(
                longitudinal_progress_m / self.config.progress_scale_m,
                0.0,
                1.0,
            )
        )
        speed_alignment = float(
            np.clip(
                1.0
                - abs(current.speed_error_mps)
                / self.config.speed_error_scale_mps,
                0.0,
                1.0,
            )
        )
        signal_started = current.signal_on and not previous.signal_on
        legal_merge_started = (
            previous.merge_phase is MergePhase.READY
            and current.merge_phase
            in {MergePhase.MERGING, MergePhase.STABILIZING}
            and decision is MergeDecision.APPLIED
        )
        gap_reward = (
            self.config.safe_gap_reward
            if current.gap_acceptable
            else self.config.unsafe_gap_penalty
        )
        return MergeRewardBreakdown(
            terminal_reason=terminal_reason,
            step_reward=self.config.step_penalty,
            progress_reward=(
                progress * self.config.maximum_progress_reward
            ),
            speed_match_reward=(
                speed_alignment
                * self.config.maximum_speed_match_reward
            ),
            gap_reward=gap_reward,
            signal_reward=(
                self.config.signal_started_reward if signal_started else 0.0
            ),
            merge_reward=(
                self.config.legal_merge_reward
                if legal_merge_started
                else 0.0
            ),
            action_penalty=self._action_penalty(decision),
        )

    def _terminal_reward(self, reason: MergeTerminalReason) -> float:
        return {
            MergeTerminalReason.RUNNING: 0.0,
            MergeTerminalReason.SUCCESS: self.config.success_reward,
            MergeTerminalReason.COLLISION: self.config.collision_penalty,
            MergeTerminalReason.OFF_ROAD: self.config.off_road_penalty,
            MergeTerminalReason.MISSED_TAPER: (
                self.config.missed_taper_penalty
            ),
            MergeTerminalReason.TIME_LIMIT: self.config.time_limit_penalty,
        }[reason]

    def _action_penalty(self, decision: MergeDecision) -> float:
        return {
            MergeDecision.APPLIED: 0.0,
            MergeDecision.SIGNAL_STARTED: 0.0,
            MergeDecision.SIGNAL_INCOMPLETE: (
                self.config.premature_signal_penalty
            ),
            MergeDecision.SOLID_BOUNDARY: (
                self.config.solid_boundary_penalty
            ),
            MergeDecision.UNSAFE_GAP: self.config.rejected_gap_penalty,
            MergeDecision.RAMP_EDGE: self.config.ramp_edge_penalty,
            MergeDecision.STABILIZE_FIRST: (
                self.config.repeated_lane_change_penalty
            ),
            MergeDecision.ALREADY_COMPLETE: (
                self.config.repeated_lane_change_penalty
            ),
        }[decision]
