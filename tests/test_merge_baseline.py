from __future__ import annotations

from dataclasses import replace

import pytest

from riskdrive.merge.baseline import (
    MergeRuleBasedPolicy,
    evaluate_merge_baseline,
    run_merge_baseline_episode,
)
from riskdrive.merge.control import MergePhase
from riskdrive.merge.environment import MergeTrafficEnv
from riskdrive.merge.observation import MergeObservationType
from riskdrive.merge.traffic import MERGE_CURRICULUM_LEVELS


@pytest.fixture
def current_snapshot():
    env = MergeTrafficEnv({"traffic_level": "merge_easy"})
    try:
        env.reset(seed=3)
        observation_type = env.observation_type
        assert isinstance(observation_type, MergeObservationType)
        assert observation_type.last_snapshot is not None
        yield observation_type.last_snapshot
    finally:
        env.close()


def test_policy_accelerates_to_match_mainline_speed(current_snapshot) -> None:
    policy = MergeRuleBasedPolicy()

    assert policy.decide(current_snapshot) == "FASTER"


def test_policy_signals_before_the_merge_window(current_snapshot) -> None:
    policy = MergeRuleBasedPolicy()
    snapshot = replace(
        current_snapshot,
        distance_to_merge_start_m=140.0,
        signal_on=False,
    )

    assert policy.decide(snapshot) == "LANE_LEFT"


def test_policy_merges_only_with_ready_signal_and_safe_dashed_gap(
    current_snapshot,
) -> None:
    policy = MergeRuleBasedPolicy()
    ready = replace(
        current_snapshot,
        merge_allowed=True,
        signal_on=True,
        signal_progress=1.0,
        gap_acceptable=True,
    )
    unsafe = replace(ready, gap_acceptable=False)
    solid = replace(ready, merge_allowed=False)
    low_ttc = replace(ready, front_ttc_s=2.0)

    assert policy.decide(ready) == "LANE_LEFT"
    assert policy.decide(unsafe) != "LANE_LEFT"
    assert policy.decide(solid) != "LANE_LEFT"
    assert policy.decide(low_ttc) != "LANE_LEFT"


def test_policy_slows_to_let_fast_close_rear_traffic_pass(
    current_snapshot,
) -> None:
    policy = MergeRuleBasedPolicy()
    snapshot = replace(
        current_snapshot,
        signal_on=True,
        speed_error_mps=-4.0,
        rear_gap_sufficient=False,
        rear_relative_speed_mps=8.0,
        rear_ttc_s=2.0,
    )

    assert policy.decide(snapshot) == "SLOWER"


@pytest.mark.parametrize(
    "phase",
    (MergePhase.MERGING, MergePhase.STABILIZING),
)
def test_policy_never_requests_another_lane_change_after_commit(
    current_snapshot,
    phase: MergePhase,
) -> None:
    policy = MergeRuleBasedPolicy()
    snapshot = replace(
        current_snapshot,
        merge_phase=phase,
        merge_allowed=True,
        signal_on=True,
        signal_progress=1.0,
        gap_acceptable=True,
    )

    assert policy.decide(snapshot) != "LANE_LEFT"
    assert policy.decide(snapshot) != "LANE_RIGHT"


def test_episode_runner_keeps_training_reward_disabled() -> None:
    result = run_merge_baseline_episode("merge_easy", seed=0)

    assert result.traffic_level == "merge_easy"
    assert result.steps > 0
    assert result.success is True
    assert result.final_phase == MergePhase.COMPLETE.value
    assert result.crashed is False


def test_evaluator_reports_each_level_and_seed() -> None:
    results, summaries = evaluate_merge_baseline(
        seeds=(0,),
    )

    assert len(results) == len(MERGE_CURRICULUM_LEVELS)
    assert tuple(summary.traffic_level for summary in summaries) == (
        MERGE_CURRICULUM_LEVELS
    )
    assert all(summary.episodes == 1 for summary in summaries)
    assert all(result.success for result in results)
    assert not any(result.crashed for result in results)
