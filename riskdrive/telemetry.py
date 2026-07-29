"""Interpretable per-step telemetry for replays and dashboards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

ACTION_NAMES = {
    0: "Lane left",
    1: "Maintain",
    2: "Lane right",
    3: "Accelerate",
    4: "Brake",
}


@dataclass(frozen=True)
class StepTelemetry:
    """One policy decision aligned with the rendered frame after that decision."""

    step: int
    requested_action: int
    effective_action: int
    action_name: str
    reward: float
    state: dict[str, Any]
    reward_components: dict[str, float]
    guard_intervened: bool
    guard_reason: str | None
    turn_signal: str


def action_name(action: int) -> str:
    """Return a stable user-facing label for a discrete HighwayEnv action."""

    return ACTION_NAMES.get(action, f"Action {action}")


def risk_level(state: dict[str, Any]) -> str:
    """Classify the current same-lane risk from gap and TTC telemetry."""

    if state.get("near_collision"):
        return "Danger"
    time_to_collision = state.get("time_to_collision")
    ahead_gap = state.get("nearest_ahead_gap")
    if time_to_collision is not None and float(time_to_collision) < 2.5:
        return "Danger"
    if (
        time_to_collision is not None
        and float(time_to_collision) < 5.0
        or ahead_gap is not None
        and float(ahead_gap) < 20.0
    ):
        return "Caution"
    return "Safe"
