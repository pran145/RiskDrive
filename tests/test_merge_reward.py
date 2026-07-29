from __future__ import annotations

from dataclasses import replace

import pytest

from riskdrive.merge.control import MergeDecision, MergePhase
from riskdrive.merge.environment import MergeTrafficEnv
from riskdrive.merge.observation import MergeObservationType
from riskdrive.merge.reward import (
    MergeRewardCalculator,
    MergeTerminalReason,
)


@pytest.fixture
def observation_pair():
    env = MergeTrafficEnv({"traffic_level": "merge_easy"})
    try:
        env.reset(seed=5)
        observation_type = env.observation_type
        assert isinstance(observation_type, MergeObservationType)
        assert observation_type.last_snapshot is not None
        previous = observation_type.last_snapshot
        current = replace(
            previous,
            ego_speed_mps=previous.mainline_mean_speed_mps,
            speed_error_mps=0.0,
            gap_acceptable=True,
            signal_on=True,
        )
        yield previous, current
    finally:
        env.close()


@pytest.mark.parametrize(
    ("reason", "expected"),
    (
        (MergeTerminalReason.SUCCESS, 100.0),
        (MergeTerminalReason.COLLISION, -100.0),
        (MergeTerminalReason.OFF_ROAD, -100.0),
        (MergeTerminalReason.MISSED_TAPER, -75.0),
        (MergeTerminalReason.TIME_LIMIT, -50.0),
    ),
)
def test_terminal_outcomes_exclude_all_shaping(
    observation_pair,
    reason: MergeTerminalReason,
    expected: float,
) -> None:
    previous, current = observation_pair
    reward = MergeRewardCalculator().calculate(
        previous=previous,
        current=current,
        longitudinal_progress_m=100.0,
        decision=MergeDecision.SIGNAL_STARTED,
        terminal_reason=reason,
    )

    assert reward.total == pytest.approx(expected)
    assert reward.terminal_reward == pytest.approx(expected)
    assert reward.progress_reward == 0.0
    assert reward.speed_match_reward == 0.0
    assert reward.gap_reward == 0.0
    assert reward.signal_reward == 0.0
    assert reward.merge_reward == 0.0


def test_safe_progress_speed_match_and_signal_are_small_positive_hints(
    observation_pair,
) -> None:
    previous, current = observation_pair
    reward = MergeRewardCalculator().calculate(
        previous=previous,
        current=current,
        longitudinal_progress_m=5.0,
        decision=MergeDecision.SIGNAL_STARTED,
        terminal_reason=MergeTerminalReason.RUNNING,
    )

    assert reward.progress_reward == pytest.approx(0.02)
    assert reward.speed_match_reward == pytest.approx(0.04)
    assert reward.gap_reward == pytest.approx(0.04)
    assert reward.signal_reward == pytest.approx(0.5)
    assert 0.0 < reward.total < 1.0


def test_legal_merge_commit_receives_one_small_process_reward(
    observation_pair,
) -> None:
    previous, current = observation_pair
    previous = replace(previous, merge_phase=MergePhase.READY)
    current = replace(current, merge_phase=MergePhase.MERGING)

    reward = MergeRewardCalculator().calculate(
        previous=previous,
        current=current,
        longitudinal_progress_m=5.0,
        decision=MergeDecision.APPLIED,
        terminal_reason=MergeTerminalReason.RUNNING,
    )

    assert reward.merge_reward == pytest.approx(2.0)
    assert reward.total < 3.0


@pytest.mark.parametrize(
    "decision",
    (
        MergeDecision.SOLID_BOUNDARY,
        MergeDecision.UNSAFE_GAP,
        MergeDecision.RAMP_EDGE,
        MergeDecision.SIGNAL_INCOMPLETE,
        MergeDecision.STABILIZE_FIRST,
    ),
)
def test_rejected_or_repeated_lane_actions_are_penalized(
    observation_pair,
    decision: MergeDecision,
) -> None:
    previous, current = observation_pair
    current = replace(current, signal_on=previous.signal_on)
    reward = MergeRewardCalculator().calculate(
        previous=previous,
        current=current,
        longitudinal_progress_m=0.0,
        decision=decision,
        terminal_reason=MergeTerminalReason.RUNNING,
    )

    assert reward.action_penalty < 0.0


def test_environment_keeps_new_reward_disabled_by_default() -> None:
    env = MergeTrafficEnv({"traffic_level": "merge_easy"})
    try:
        env.reset(seed=2)
        idle = env.action_type.actions_indexes["IDLE"]

        _observation, reward, _terminated, _truncated, info = env.step(idle)

        assert reward == 0.0
        assert info["training_reward_enabled"] is False
        assert info["merge_reward"]["enabled"] is False
    finally:
        env.close()


def test_environment_can_explicitly_enable_auditable_reward() -> None:
    env = MergeTrafficEnv(
        {
            "traffic_level": "merge_easy",
            "training_reward_enabled": True,
        }
    )
    try:
        env.reset(seed=2)
        faster = env.action_type.actions_indexes["FASTER"]

        _observation, reward, terminated, truncated, info = env.step(faster)

        assert not terminated
        assert not truncated
        assert info["training_reward_enabled"] is True
        assert info["merge_reward"]["terminal_reason"] == "running"
        assert reward == pytest.approx(info["merge_reward"]["total"])
        assert reward != 0.0
    finally:
        env.close()


def test_success_is_terminal_only_when_training_reward_is_enabled() -> None:
    env = MergeTrafficEnv(
        {
            "traffic_level": "merge_easy",
            "training_reward_enabled": True,
        }
    )
    try:
        env.reset(seed=8)
        lane_index = (
            "merge_start",
            "merge_end",
            env.road_spec.rightmost_highway_lane_id,
        )
        lane = env.road.network.get_lane(lane_index)
        env.vehicle.position = lane.position(50.0, 0.0)
        env.vehicle.heading = lane.heading_at(50.0)
        env.vehicle.lane_index = lane_index
        env.vehicle.target_lane_index = lane_index
        env.vehicle.plan_route_to("road_end")
        env.merge_controller.merge_committed = True
        env.merge_controller.phase = MergePhase.STABILIZING
        env.merge_controller.stabilization_started_at_s = (
            float(env.time)
            - env.merge_controller.STABILIZATION_TIME_S
        )
        idle = env.action_type.actions_indexes["IDLE"]

        _observation, reward, terminated, _truncated, info = env.step(idle)

        assert terminated
        assert reward == pytest.approx(100.0)
        assert info["merge_reward"]["terminal_reason"] == "success"
        assert env.merge_controller.phase is MergePhase.COMPLETE
    finally:
        env.close()
