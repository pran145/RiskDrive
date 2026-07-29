"""Standalone traffic-only environment for the future merge learner."""

from __future__ import annotations

from typing import Any

import numpy as np
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.road.road import Road
from highway_env.vehicle.kinematics import Vehicle

from riskdrive.merge.control import MergeActionController, MergePhase
from riskdrive.merge.geometry import MergeRoadSpec, build_merge_road_network
from riskdrive.merge.observation import MergeObservationType
from riskdrive.merge.observation_v2 import MergeObservationV2Type
from riskdrive.merge.reward import (
    MergeRewardCalculator,
    MergeTerminalReason,
)
from riskdrive.merge.traffic import (
    MERGE_TRAFFIC_LEVELS,
    MergeFlowVehicle,
    MergeTrafficLevel,
)


class MergeTrafficEnv(AbstractEnv):
    """Place an untrained ego on a ramp beside forward mainline traffic.

    This environment intentionally has no learning reward yet. It exists to
    validate road topology and surrounding flow before observations, safety
    rules, rewards, or a new training pipeline are added.
    """

    @classmethod
    def default_config(cls) -> dict[str, Any]:
        config = super().default_config()
        config.update(
            {
                "observation": {
                    "type": "Kinematics",
                    "vehicles_count": 15,
                    "features": ["presence", "x", "y", "vx", "vy"],
                    "absolute": False,
                    "normalize": True,
                },
                "action": {
                    "type": "DiscreteMetaAction",
                    "target_speeds": [15.0, 20.0, 25.0, 30.0, 33.0],
                },
                "traffic_level": "merge_easy",
                "duration": 30,
                "simulation_frequency": 15,
                "policy_frequency": 5,
                "ego_initial_longitudinal_m": 25.0,
                "ego_initial_speed_mps": 12.0,
                "screen_width": 1_000,
                "screen_height": 320,
                "centering_position": [0.35, 0.62],
                "scaling": 4.5,
                "show_trajectories": False,
                "offroad_terminal": True,
                "training_reward_enabled": False,
                "merge_observation_version": "v1",
            }
        )
        return config

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        render_mode: str | None = None,
    ) -> None:
        self.road_spec = MergeRoadSpec()
        self.active_traffic_level: MergeTrafficLevel | None = None
        self.merge_controller = MergeActionController()
        self.merge_reward = MergeRewardCalculator()
        super().__init__(config=config, render_mode=render_mode)

    def _reset(self) -> None:
        self.merge_controller.reset()
        self._create_road()
        self._create_vehicles()

    def define_spaces(self) -> None:
        super().define_spaces()
        observation_version = str(
            self.config["merge_observation_version"]
        )
        if observation_version == "v1":
            self.observation_type = MergeObservationType(self)
        elif observation_version == "v2":
            self.observation_type = MergeObservationV2Type(self)
        else:
            raise ValueError(
                "Unknown merge observation version "
                f"{observation_version!r}; choose 'v1' or 'v2'."
            )
        self.observation_space = self.observation_type.space()

    def _create_road(self) -> None:
        self.road = Road(
            network=build_merge_road_network(self.road_spec),
            np_random=self.np_random,
            record_history=bool(self.config["show_trajectories"]),
        )

    def _create_vehicles(self) -> None:
        level_name = str(self.config["traffic_level"])
        try:
            level = MERGE_TRAFFIC_LEVELS[level_name]
        except KeyError as error:
            options = ", ".join(MERGE_TRAFFIC_LEVELS)
            raise ValueError(
                f"Unknown merge traffic level {level_name!r}; choose {options}."
            ) from error
        self.active_traffic_level = level

        initial_ego = Vehicle.make_on_lane(
            self.road,
            ("ramp_start", "shared_start", 0),
            longitudinal=float(self.config["ego_initial_longitudinal_m"]),
            speed=float(self.config["ego_initial_speed_mps"]),
        )
        ego = self.action_type.vehicle_class(
            self.road,
            initial_ego.position,
            initial_ego.heading,
            initial_ego.speed,
        )
        ego.plan_route_to("road_end")
        self.controlled_vehicles = [ego]
        self.road.vehicles.append(ego)

        if level.random_headway_range_m is not None:
            self._create_randomized_flow(level)
            return

        lane_rotation = int(
            self.np_random.integers(self.road_spec.highway_lanes)
        )
        for index in range(level.npc_count):
            group = index // self.road_spec.highway_lanes
            lane_id = (
                index + lane_rotation
            ) % self.road_spec.highway_lanes
            longitudinal_jitter_m = (
                float(
                    self.np_random.uniform(
                        -level.longitudinal_jitter_m,
                        level.longitudinal_jitter_m,
                    )
                )
                if level.longitudinal_jitter_m > 0.0
                else 0.0
            )
            global_x = (
                self.road_spec.highway_start_x_m
                + 80.0
                + group * level.longitudinal_spacing_m
                + lane_id * 9.0
                + longitudinal_jitter_m
            )
            self._create_flow_vehicle(
                level=level,
                slot=index,
                lane_id=lane_id,
                global_x_m=global_x,
                spawn_jitter_m=longitudinal_jitter_m,
                spawn_headway_m=None,
            )

    def _create_randomized_flow(self, level: MergeTrafficLevel) -> None:
        """Build independent seeded headway sequences for each highway lane."""

        headway_range = level.random_headway_range_m
        offset_range = level.random_start_offset_range_m
        if headway_range is None or offset_range is None:
            raise RuntimeError("Random flow requires both configured ranges.")

        lane_order = self.np_random.permutation(
            self.road_spec.highway_lanes
        ).tolist()
        per_lane = level.npc_count // self.road_spec.highway_lanes
        remainder = level.npc_count % self.road_spec.highway_lanes
        slot = 0
        for order_index, lane_id in enumerate(lane_order):
            lane_vehicle_count = per_lane + int(order_index < remainder)
            global_x = (
                self.road_spec.highway_start_x_m
                + float(self.np_random.uniform(*offset_range))
            )
            for lane_position in range(lane_vehicle_count):
                headway_m: float | None = None
                if lane_position:
                    headway_m = float(
                        self.np_random.uniform(*headway_range)
                    )
                    global_x += headway_m
                self._create_flow_vehicle(
                    level=level,
                    slot=slot,
                    lane_id=int(lane_id),
                    global_x_m=global_x,
                    spawn_jitter_m=0.0,
                    spawn_headway_m=headway_m,
                )
                slot += 1
        if slot != level.npc_count:
            raise RuntimeError(
                f"Created {slot} flow vehicles; expected {level.npc_count}."
            )

    def _create_flow_vehicle(
        self,
        *,
        level: MergeTrafficLevel,
        slot: int,
        lane_id: int,
        global_x_m: float,
        spawn_jitter_m: float,
        spawn_headway_m: float | None,
    ) -> None:
        lane_index, longitudinal = self._mainline_lane_at(
            global_x_m,
            lane_id,
        )
        speed = float(
            self.np_random.uniform(
                level.speed_range_mps[0],
                level.speed_range_mps[1],
            )
        )
        vehicle = MergeFlowVehicle.make_on_lane(
            self.road,
            lane_index,
            longitudinal=longitudinal,
            speed=speed,
        )
        vehicle.target_speed = speed
        vehicle.plan_route_to("road_end")
        vehicle.randomize_behavior()
        vehicle.riskdrive_merge_flow = True
        vehicle.riskdrive_merge_slot = slot
        vehicle.maximum_highway_lane_id = (
            self.road_spec.rightmost_highway_lane_id
        )
        vehicle.riskdrive_merge_spawn_jitter_m = spawn_jitter_m
        vehicle.riskdrive_merge_spawn_headway_m = spawn_headway_m
        self.road.vehicles.append(vehicle)

    def _mainline_lane_at(
        self,
        global_x_m: float,
        lane_id: int,
    ) -> tuple[tuple[str, str, int], float]:
        sections = (
            (
                self.road_spec.highway_start_x_m,
                self.road_spec.shared_road_start_m,
                "main_start",
                "shared_start",
            ),
            (
                self.road_spec.shared_road_start_m,
                self.road_spec.merge_window_start_m,
                "shared_start",
                "merge_start",
            ),
            (
                self.road_spec.merge_window_start_m,
                self.road_spec.merge_window_end_m,
                "merge_start",
                "merge_end",
            ),
            (
                self.road_spec.merge_window_end_m,
                self.road_spec.taper_end_m,
                "merge_end",
                "taper_end",
            ),
            (
                self.road_spec.taper_end_m,
                self.road_spec.road_end_m,
                "taper_end",
                "road_end",
            ),
        )
        for start_m, end_m, start_node, end_node in sections:
            if start_m <= global_x_m < end_m:
                return (
                    (start_node, end_node, lane_id),
                    global_x_m - start_m,
                )
        raise ValueError(f"Mainline spawn position {global_x_m} is off-road.")

    def _ego_on_ramp(self) -> bool:
        lane_index = self.vehicle.lane_index
        return bool(
            lane_index[0] == "ramp_start"
            or int(lane_index[2]) == self.road_spec.ramp_lane_id
        )

    def _reward(self, action: int) -> float:
        del action
        return 0.0

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        observation_type = self.observation_type
        if not isinstance(observation_type, MergeObservationType):
            raise RuntimeError("MergeTrafficEnv requires MergeObservationType.")
        current_snapshot = observation_type.encoder.snapshot(self)
        previous_x_m = float(self.vehicle.position[0])
        requested_action = self.action_type.actions[int(action)]
        resolution = self.merge_controller.resolve(
            requested_action,
            elapsed_s=float(self.time),
            x_m=float(self.vehicle.position[0]),
            on_ramp=current_snapshot.on_ramp,
            merge_allowed=current_snapshot.merge_allowed,
            gap_acceptable=current_snapshot.gap_acceptable,
            in_ramp_approach=(
                current_snapshot.zone.value == "ramp_approach"
            ),
        )
        applied_action = self.action_type.actions_indexes[
            resolution.applied_action
        ]
        observation, reward, terminated, truncated, info = super().step(
            applied_action
        )
        self.merge_controller.after_step(
            elapsed_s=float(self.time),
            x_m=float(self.vehicle.position[0]),
            on_ramp=self._ego_on_ramp(),
            crashed=bool(self.vehicle.crashed),
            taper_end_m=self.road_spec.taper_end_m,
        )
        observation = observation_type.observe()
        if self.merge_controller.phase is MergePhase.FAILED:
            terminated = True
        terminal_reason = self._merge_terminal_reason(
            truncated=truncated,
        )
        reward_enabled = bool(self.config["training_reward_enabled"])
        if reward_enabled:
            latest_snapshot = observation_type.last_snapshot
            if latest_snapshot is None:
                raise RuntimeError("Merge reward requires a current snapshot.")
            reward_breakdown = self.merge_reward.calculate(
                previous=current_snapshot,
                current=latest_snapshot,
                longitudinal_progress_m=(
                    float(self.vehicle.position[0]) - previous_x_m
                ),
                decision=resolution.decision,
                terminal_reason=terminal_reason,
            )
            reward = reward_breakdown.total
            info["merge_reward"] = reward_breakdown.to_dict()
            if terminal_reason is MergeTerminalReason.SUCCESS:
                terminated = True
        else:
            reward = 0.0
            info["merge_reward"] = {
                "enabled": False,
                "terminal_reason": terminal_reason.value,
                "total": 0.0,
            }
        if observation_type.last_snapshot is not None:
            info["merge_observation"] = (
                observation_type.last_snapshot.to_dict()
            )
        info["merge_control"] = self.merge_controller.telemetry(
            elapsed_s=float(self.time),
            x_m=float(self.vehicle.position[0]),
        )
        info["action"] = int(action)
        return observation, reward, terminated, truncated, info

    def _merge_terminal_reason(
        self,
        *,
        truncated: bool,
    ) -> MergeTerminalReason:
        if bool(self.vehicle.crashed):
            return MergeTerminalReason.COLLISION
        if not bool(self.vehicle.on_road):
            return MergeTerminalReason.OFF_ROAD
        if self.merge_controller.phase is MergePhase.COMPLETE:
            return MergeTerminalReason.SUCCESS
        if self.merge_controller.phase is MergePhase.FAILED:
            return MergeTerminalReason.MISSED_TAPER
        if truncated:
            return MergeTerminalReason.TIME_LIMIT
        return MergeTerminalReason.RUNNING

    def _is_terminated(self) -> bool:
        return bool(
            self.vehicle.crashed
            or self.merge_controller.phase is MergePhase.FAILED
            or (
                bool(self.config["offroad_terminal"])
                and not self.vehicle.on_road
            )
        )

    def _is_truncated(self) -> bool:
        return self.time >= float(self.config["duration"])

    def _info(self, obs: np.ndarray, action: int | None = None) -> dict:
        info = super()._info(obs, action)
        on_ramp = self._ego_on_ramp()
        x_m = float(self.vehicle.position[0])
        info.update(
            {
                "traffic_level": (
                    self.active_traffic_level.name
                    if self.active_traffic_level is not None
                    else None
                ),
                "merge_zone": self.road_spec.zone_at(
                    x_m,
                    on_ramp=on_ramp,
                ).value,
                "on_ramp": on_ramp,
                "merge_allowed": on_ramp
                and self.road_spec.merge_allowed(x_m),
                "distance_to_taper_end_m": (
                    self.road_spec.distance_to_taper_end(x_m)
                    if on_ramp
                    else None
                ),
                "flow_vehicle_count": sum(
                    bool(getattr(vehicle, "riskdrive_merge_flow", False))
                    for vehicle in self.road.vehicles
                ),
                "training_reward_enabled": bool(
                    self.config["training_reward_enabled"]
                ),
                "merge_control": self.merge_controller.telemetry(
                    elapsed_s=float(self.time),
                    x_m=x_m,
                ),
            }
        )
        if (
            isinstance(self.observation_type, MergeObservationType)
            and self.observation_type.last_snapshot is not None
        ):
            info["merge_observation"] = (
                self.observation_type.last_snapshot.to_dict()
            )
        return info
