from __future__ import annotations

from highway_env.road.lane import LineType
from highway_env.vehicle.kinematics import Vehicle

from riskdrive.config import TrafficScenario
from riskdrive.environment import make_env
from riskdrive.observation import RoadObservationEncoder
from riskdrive.road_environment import RiskDriveHighwayEnv
from riskdrive.road_rules import BoundaryType, RoadZone


def no_traffic_scenario(road_profile: str = "all_broken") -> TrafficScenario:
    return TrafficScenario(
        name="test",
        vehicles_count=0,
        vehicles_density=1.0,
        duration_seconds=20,
        road_profile=road_profile,
    )


def place_ego(env: object, edge: tuple[str, str], lane_id: int, x_m: float) -> None:
    highway = env.highway
    lane_index = (*edge, lane_id)
    lane = highway.road.network.get_lane(lane_index)
    local_x = x_m - lane.start[0]
    ego = highway.vehicle
    ego.position = lane.position(local_x, 0.0)
    ego.heading = lane.heading_at(local_x)
    ego.lane_index = lane_index
    ego.target_lane_index = lane_index
    env._previous_state = env._state()
    env._last_control_x = x_m


def test_profile_renders_broken_then_solid_internal_lines() -> None:
    env = RiskDriveHighwayEnv(
        config={
            "lanes_count": 3,
            "vehicles_count": 0,
            "road_profile": "mixed_markings",
        }
    )
    try:
        broken_lane = env.road.network.get_lane(("s0", "s1", 1))
        solid_lane = env.road.network.get_lane(("s1", "s2", 1))
        tunnel_lane = env.road.network.get_lane(("s2", "s3", 1))

        assert broken_lane.line_types[0] == LineType.STRIPED
        assert solid_lane.line_types[0] == LineType.CONTINUOUS_LINE
        assert tunnel_lane.line_types[0] == LineType.CONTINUOUS_LINE
    finally:
        env.close()


def test_wrapper_appends_named_road_features_to_kinematics() -> None:
    env = make_env(no_traffic_scenario())
    try:
        observation, info = env.reset(seed=9)
        assert observation.shape == (50 + RoadObservationEncoder().size,)
        assert observation.shape == env.observation_space.shape
        assert info["observation_version"] == "road_rules_hazards_v2"
    finally:
        env.close()


def test_wrapper_can_expose_legacy_observation_for_old_models() -> None:
    env = make_env(no_traffic_scenario(), road_observation=False)
    try:
        observation, info = env.reset(seed=9)
        assert observation.shape == (10, 5)
        assert info["observation_version"] == "legacy_kinematics_v1"
    finally:
        env.close()


def test_boundary_context_changes_with_position() -> None:
    env = RiskDriveHighwayEnv(
        config={
            "lanes_count": 3,
            "vehicles_count": 0,
            "road_profile": "mixed_markings",
        }
    )
    try:
        assert env.boundary_at(100.0, 1, -1).marking is BoundaryType.BROKEN_WHITE
        assert env.boundary_at(400.0, 1, -1).marking is BoundaryType.SOLID_WHITE
        tunnel = env.boundary_at(700.0, 1, -1)
        assert tunnel.zone is RoadZone.TUNNEL
        assert tunnel.marking is BoundaryType.SOLID_WHITE
        assert env.boundary_at(100.0, 0, -1).marking is BoundaryType.ROAD_EDGE
    finally:
        env.close()


def test_wrapper_blocks_ordinary_lane_request_on_solid_line() -> None:
    env = make_env(no_traffic_scenario("mixed_markings"))
    try:
        env.reset(seed=1)
        place_ego(env, ("s1", "s2"), lane_id=1, x_m=400.0)
        left_action = env._action_indexes()["LANE_LEFT"]

        _observation, _reward, _terminated, _truncated, info = env.step(left_action)

        assert info["control"]["processed_action"] == env._action_indexes()["IDLE"]
        assert info["control"]["lane_change_event"] == "request_rejected"
        assert info["control"]["lane_change_request_rejected"] is True
        assert info["reward_components"]["illegal_lane_change_request"] == 1.0
        assert env.episode_metrics.rejected_lane_change_requests == 1
        assert env.episode_metrics.solid_line_requests == 1
        assert env.highway.vehicle.target_lane_index[2] == 1
    finally:
        env.close()


def test_high_speed_signal_emits_only_one_highwayenv_lane_command() -> None:
    env = make_env(no_traffic_scenario())
    try:
        env.reset(seed=2)
        place_ego(env, ("s0", "s1"), lane_id=1, x_m=100.0)
        actions = env._action_indexes()
        processed_lateral_actions = 0

        for requested_action in [actions["LANE_LEFT"], *([actions["IDLE"]] * 30)]:
            _observation, _reward, terminated, truncated, info = env.step(
                requested_action
            )
            processed_lateral_actions += int(
                info["control"]["processed_action"] == actions["LANE_LEFT"]
            )
            if terminated or truncated:
                break

        assert processed_lateral_actions == 1
        assert env.highway.vehicle.target_lane_index[2] == 0
    finally:
        env.close()


def test_safety_supervisor_can_escape_across_same_direction_solid_line() -> None:
    env = make_env(no_traffic_scenario("mixed_markings"))
    try:
        env.reset(seed=3)
        place_ego(env, ("s1", "s2"), lane_id=1, x_m=400.0)
        lane = env.highway.road.network.get_lane(("s1", "s2", 1))
        stopped_vehicle = Vehicle(
            env.highway.road,
            lane.position(55.0, 0.0),
            lane.heading_at(55.0),
            speed=0.0,
        )
        env.highway.road.vehicles.append(stopped_vehicle)

        _observation, _reward, _terminated, _truncated, info = env.step(
            env._action_indexes()["IDLE"]
        )

        assert info["control"]["safety"]["action"] in {
            "emergency_steer_left",
            "emergency_steer_right",
        }
        assert info["control"]["processed_action"] in {
            env._action_indexes()["LANE_LEFT"],
            env._action_indexes()["LANE_RIGHT"],
        }
        assert info["reward_components"]["safety_intervention"] == 1.0
        assert env.episode_metrics.safety_intervention_steps == 1
        assert env.episode_metrics.emergency_steers == 1
        assert env.highway.vehicle.target_speed < env.highway.vehicle.speed
    finally:
        env.close()
