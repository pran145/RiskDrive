from __future__ import annotations

import pytest

from riskdrive.merge.control import (
    MergeActionController,
    MergeDecision,
    MergePhase,
)
from riskdrive.merge.environment import MergeTrafficEnv
from riskdrive.merge.observation import MergeObservationType


def test_first_left_request_starts_signal_without_lane_change() -> None:
    controller = MergeActionController()

    resolution = controller.resolve(
        "LANE_LEFT",
        elapsed_s=0.0,
        x_m=100.0,
        on_ramp=True,
        merge_allowed=False,
        gap_acceptable=True,
        in_ramp_approach=True,
    )

    assert resolution.applied_action == "IDLE"
    assert resolution.decision is MergeDecision.SIGNAL_STARTED
    assert controller.signal_on is True
    assert controller.phase is MergePhase.SIGNALING


def test_signal_requires_time_and_distance_before_becoming_ready() -> None:
    controller = MergeActionController()
    controller.resolve(
        "LANE_LEFT",
        elapsed_s=0.0,
        x_m=300.0,
        on_ramp=True,
        merge_allowed=False,
        gap_acceptable=True,
        in_ramp_approach=False,
    )

    assert controller.signal_progress(elapsed_s=2.0, x_m=307.0) < 1.0
    assert controller.signal_progress(elapsed_s=0.5, x_m=320.0) < 1.0
    assert controller.signal_ready(elapsed_s=1.0, x_m=315.0)


def test_solid_boundary_rejects_ready_merge_request() -> None:
    controller = MergeActionController()
    controller.resolve(
        "LANE_LEFT",
        elapsed_s=0.0,
        x_m=300.0,
        on_ramp=True,
        merge_allowed=False,
        gap_acceptable=True,
        in_ramp_approach=False,
    )

    resolution = controller.resolve(
        "LANE_LEFT",
        elapsed_s=1.5,
        x_m=320.0,
        on_ramp=True,
        merge_allowed=False,
        gap_acceptable=True,
        in_ramp_approach=False,
    )

    assert resolution.applied_action == "IDLE"
    assert resolution.decision is MergeDecision.SOLID_BOUNDARY
    assert controller.merge_committed is False


def test_dashed_boundary_still_rejects_unsafe_gap() -> None:
    controller = MergeActionController()
    controller.resolve(
        "LANE_LEFT",
        elapsed_s=0.0,
        x_m=360.0,
        on_ramp=True,
        merge_allowed=True,
        gap_acceptable=False,
        in_ramp_approach=False,
    )

    resolution = controller.resolve(
        "LANE_LEFT",
        elapsed_s=1.5,
        x_m=380.0,
        on_ramp=True,
        merge_allowed=True,
        gap_acceptable=False,
        in_ramp_approach=False,
    )

    assert resolution.applied_action == "IDLE"
    assert resolution.decision is MergeDecision.UNSAFE_GAP
    assert controller.phase is MergePhase.READY


def test_ready_safe_dashed_request_commits_exactly_one_lane_change() -> None:
    controller = MergeActionController()
    controller.resolve(
        "LANE_LEFT",
        elapsed_s=0.0,
        x_m=360.0,
        on_ramp=True,
        merge_allowed=True,
        gap_acceptable=True,
        in_ramp_approach=False,
    )
    resolution = controller.resolve(
        "LANE_LEFT",
        elapsed_s=1.5,
        x_m=380.0,
        on_ramp=True,
        merge_allowed=True,
        gap_acceptable=True,
        in_ramp_approach=False,
    )
    second_resolution = controller.resolve(
        "LANE_LEFT",
        elapsed_s=1.6,
        x_m=382.0,
        on_ramp=True,
        merge_allowed=True,
        gap_acceptable=True,
        in_ramp_approach=False,
    )

    assert resolution.applied_action == "LANE_LEFT"
    assert controller.merge_committed is True
    assert controller.phase is MergePhase.MERGING
    assert second_resolution.applied_action == "IDLE"
    assert second_resolution.decision is MergeDecision.STABILIZE_FIRST


def test_stabilization_must_finish_before_completion() -> None:
    controller = MergeActionController()
    controller.merge_committed = True
    controller.phase = MergePhase.MERGING

    controller.after_step(
        elapsed_s=5.0,
        x_m=450.0,
        on_ramp=False,
        crashed=False,
        taper_end_m=750.0,
    )
    assert controller.phase is MergePhase.STABILIZING
    controller.after_step(
        elapsed_s=7.9,
        x_m=520.0,
        on_ramp=False,
        crashed=False,
        taper_end_m=750.0,
    )
    assert controller.phase is MergePhase.STABILIZING
    controller.after_step(
        elapsed_s=8.0,
        x_m=522.0,
        on_ramp=False,
        crashed=False,
        taper_end_m=750.0,
    )
    assert controller.phase is MergePhase.COMPLETE
    assert controller.signal_on is False


def test_missing_taper_deadline_marks_merge_failed() -> None:
    controller = MergeActionController()

    controller.after_step(
        elapsed_s=20.0,
        x_m=750.0,
        on_ramp=True,
        crashed=False,
        taper_end_m=750.0,
    )

    assert controller.phase is MergePhase.FAILED


@pytest.mark.parametrize("action", ("IDLE", "FASTER", "SLOWER"))
def test_longitudinal_actions_remain_available_while_matching_speed(
    action: str,
) -> None:
    controller = MergeActionController()

    resolution = controller.resolve(
        action,
        elapsed_s=0.0,
        x_m=280.0,
        on_ramp=True,
        merge_allowed=False,
        gap_acceptable=False,
        in_ramp_approach=False,
    )

    assert resolution.applied_action == action
    assert resolution.decision is MergeDecision.APPLIED
    assert controller.phase is MergePhase.MATCH_SPEED


def _place_ego_on_shared_ramp(
    env: MergeTrafficEnv,
    *,
    x_m: float,
    speed_mps: float = 18.0,
) -> None:
    lane_index = ("shared_start", "merge_start", env.road_spec.ramp_lane_id)
    if x_m >= env.road_spec.merge_window_start_m:
        lane_index = (
            "merge_start",
            "merge_end",
            env.road_spec.ramp_lane_id,
        )
        longitudinal = x_m - env.road_spec.merge_window_start_m
    else:
        longitudinal = x_m - env.road_spec.shared_road_start_m
    lane = env.road.network.get_lane(lane_index)
    env.vehicle.position = lane.position(longitudinal, 0.0)
    env.vehicle.heading = lane.heading_at(longitudinal)
    env.vehicle.speed = speed_mps
    env.vehicle.lane_index = lane_index
    env.vehicle.target_lane_index = lane_index
    env.vehicle.plan_route_to("road_end")


def _make_signal_ready(env: MergeTrafficEnv) -> None:
    x_m = float(env.vehicle.position[0])
    env.merge_controller.signal_on = True
    env.merge_controller.signal_started_at_s = float(env.time) - 2.0
    env.merge_controller.signal_started_at_x_m = x_m - 30.0
    env.merge_controller.phase = MergePhase.SIGNALING


def test_environment_first_left_request_only_starts_signal() -> None:
    env = MergeTrafficEnv({"traffic_level": "merge_easy"})
    try:
        _observation, _info = env.reset(seed=4)
        initial_target = env.vehicle.target_lane_index
        left = env.action_type.actions_indexes["LANE_LEFT"]

        observation, reward, terminated, truncated, info = env.step(left)
        observation_type = env.observation_type

        assert reward == pytest.approx(0.0)
        assert not terminated
        assert not truncated
        assert env.vehicle.target_lane_index == initial_target
        assert info["merge_control"]["requested_action"] == "LANE_LEFT"
        assert info["merge_control"]["applied_action"] == "IDLE"
        assert info["merge_control"]["decision"] == "signal_started"
        assert info["merge_control"]["signal_on"] is True
        assert isinstance(observation_type, MergeObservationType)
        values = dict(
            zip(
                observation_type.encoder.feature_names,
                observation,
                strict=True,
            )
        )
        assert values["signal_on"] == 1.0
        assert info["merge_observation"]["merge_phase"] == "signaling"
    finally:
        env.close()


def test_environment_blocks_ready_signal_at_solid_boundary() -> None:
    env = MergeTrafficEnv({"traffic_level": "merge_easy"})
    try:
        env.reset(seed=7)
        _place_ego_on_shared_ramp(env, x_m=300.0)
        _make_signal_ready(env)
        initial_target = env.vehicle.target_lane_index
        left = env.action_type.actions_indexes["LANE_LEFT"]

        _observation, _reward, _terminated, _truncated, info = env.step(left)

        assert env.vehicle.target_lane_index == initial_target
        assert info["merge_control"]["applied_action"] == "IDLE"
        assert info["merge_control"]["decision"] == "solid_boundary"
        assert info["merge_control"]["merge_committed"] is False
    finally:
        env.close()


def test_environment_commits_one_safe_dashed_merge() -> None:
    env = MergeTrafficEnv({"traffic_level": "merge_light"})
    try:
        env.reset(seed=11)
        _place_ego_on_shared_ramp(env, x_m=400.0)
        _make_signal_ready(env)
        for vehicle in env.road.vehicles:
            if (
                getattr(vehicle, "riskdrive_merge_flow", False)
                and int(vehicle.lane_index[2])
                == env.road_spec.rightmost_highway_lane_id
            ):
                vehicle.position[0] = 1_000.0
        left = env.action_type.actions_indexes["LANE_LEFT"]

        _observation, _reward, _terminated, _truncated, info = env.step(left)
        first_target = env.vehicle.target_lane_index
        _observation, _reward, _terminated, _truncated, second_info = env.step(
            left
        )

        assert info["merge_control"]["applied_action"] == "LANE_LEFT"
        assert info["merge_control"]["merge_committed"] is True
        assert first_target[2] == env.road_spec.rightmost_highway_lane_id
        assert second_info["merge_control"]["applied_action"] == "IDLE"
        assert second_info["merge_control"]["decision"] == "stabilize_first"
        assert env.vehicle.target_lane_index == first_target
    finally:
        env.close()
