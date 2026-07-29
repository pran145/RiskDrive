"""Seeded background-traffic behaviors for dashboard stress testing."""

from __future__ import annotations

from typing import Any

import numpy as np
from highway_env.vehicle.behavior import IDMVehicle


class RandomTrafficVehicle(IDMVehicle):
    """IDM vehicle with occasional safe lane changes and short hard brakes."""

    SIMULATION_STEP_SECONDS = 1.0 / 15.0
    LANE_CHANGE_RATE_HZ_RANGE = (0.003, 0.022)
    HARD_BRAKE_RATE_HZ_RANGE = (0.006, 0.028)
    HARD_BRAKE_DURATION_S_RANGE = (0.35, 1.05)
    HARD_BRAKE_DECELERATION_MPS2_RANGE = (4.2, 6.3)
    RANDOM_LANE_FRONT_GAP_M = 18.0
    RANDOM_LANE_REAR_GAP_M = 15.0
    RANDOM_BRAKE_REAR_GAP_M = 30.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._base_lane_change_rate_hz = float(
            np.mean(self.LANE_CHANGE_RATE_HZ_RANGE)
        )
        self._base_hard_brake_rate_hz = float(
            np.mean(self.HARD_BRAKE_RATE_HZ_RANGE)
        )
        self.traffic_intensity = 1.0
        self.random_lane_change_rate_hz = self._base_lane_change_rate_hz
        self.random_hard_brake_rate_hz = self._base_hard_brake_rate_hz
        self.random_lane_front_gap_m = self.RANDOM_LANE_FRONT_GAP_M
        self.random_lane_rear_gap_m = self.RANDOM_LANE_REAR_GAP_M
        self.random_brake_rear_gap_m = self.RANDOM_BRAKE_REAR_GAP_M
        self._brake_duration_scale = 1.0
        self._brake_force_scale = 1.0
        self._random_brake_remaining_s = 0.0
        self._random_brake_deceleration_mps2 = 0.0
        self.random_lane_change_events = 0
        self.random_hard_brake_events = 0

    def randomize_behavior(self) -> None:
        """Give every surrounding car a reproducible individual profile."""

        super().randomize_behavior()
        rng = self.road.np_random
        self._base_lane_change_rate_hz = float(
            rng.uniform(*self.LANE_CHANGE_RATE_HZ_RANGE)
        )
        self._base_hard_brake_rate_hz = float(
            rng.uniform(*self.HARD_BRAKE_RATE_HZ_RANGE)
        )
        self.POLITENESS = float(rng.uniform(0.0, 0.35))
        self.LANE_CHANGE_MIN_ACC_GAIN = float(rng.uniform(0.05, 0.35))
        self.TIME_WANTED = float(rng.uniform(1.1, 1.8))
        self.configure_intensity(self.traffic_intensity)

    def configure_intensity(self, intensity: float) -> None:
        """Scale event frequency and severity for a controlled stress test."""

        if not 0.5 <= intensity <= 5.0:
            raise ValueError("traffic intensity must be between 0.5 and 5.0")
        self.traffic_intensity = float(intensity)
        self.random_lane_change_rate_hz = (
            self._base_lane_change_rate_hz * self.traffic_intensity
        )
        self.random_hard_brake_rate_hz = (
            self._base_hard_brake_rate_hz * self.traffic_intensity
        )
        # Stress increases how often events occur, not permission to create
        # physically unsafe cut-ins around another vehicle.
        self.random_lane_front_gap_m = max(
            18.0,
            self.RANDOM_LANE_FRONT_GAP_M,
        )
        self.random_lane_rear_gap_m = max(
            15.0,
            self.RANDOM_LANE_REAR_GAP_M,
        )
        # Keep hard-brake events challenging without deliberately creating
        # unavoidable rear-end collisions at the highest traffic intensity.
        self.random_brake_rear_gap_m = max(
            30.0,
            self.RANDOM_BRAKE_REAR_GAP_M,
        )
        self._brake_duration_scale = 1.0 + 0.18 * (
            self.traffic_intensity - 1.0
        )
        self._brake_force_scale = 1.0 + 0.12 * (
            self.traffic_intensity - 1.0
        )

    def _lane_has_safe_gap(self, lane_index: tuple[str, str, int]) -> bool:
        lane = self.road.network.get_lane(lane_index)
        preceding, following = self.road.neighbour_vehicles(self, lane_index)
        front_gap = (
            self.lane_distance_to(preceding, lane=lane)
            if preceding is not None
            else float("inf")
        )
        rear_gap = (
            -self.lane_distance_to(following, lane=lane)
            if following is not None
            else float("inf")
        )
        return (
            front_gap >= self.random_lane_front_gap_m
            and rear_gap >= self.random_lane_rear_gap_m
        )

    def _start_random_lane_change(self) -> bool:
        if self.lane_index != self.target_lane_index or abs(self.speed) < 5.0:
            return False

        candidates = list(self.road.network.side_lanes(self.lane_index))
        if not candidates:
            return False
        order = self.road.np_random.permutation(len(candidates))
        for index in order:
            candidate = candidates[int(index)]
            lane = self.road.network.get_lane(candidate)
            if (
                lane.is_reachable_from(self.position)
                and self._lane_has_safe_gap(candidate)
            ):
                self.target_lane_index = candidate
                self.random_lane_change_events += 1
                return True
        return False

    def mobil(self, lane_index: tuple[str, str, int]) -> bool:
        """Require explicit distance buffers for native IDM lane changes too."""

        return self._lane_has_safe_gap(lane_index) and super().mobil(lane_index)

    def _rear_gap_is_safe_for_braking(self) -> bool:
        _preceding, following = self.road.neighbour_vehicles(
            self,
            self.lane_index,
        )
        if following is None:
            return True
        rear_gap = -self.lane_distance_to(following)
        return rear_gap >= self.random_brake_rear_gap_m

    def _start_random_hard_brake(self) -> bool:
        if self.speed < 10.0 or not self._rear_gap_is_safe_for_braking():
            return False
        rng = self.road.np_random
        self._random_brake_remaining_s = min(
            1.25,
            self._brake_duration_scale
            * float(rng.uniform(*self.HARD_BRAKE_DURATION_S_RANGE)),
        )
        self._random_brake_deceleration_mps2 = -min(
            8.0,
            self._brake_force_scale
            * float(rng.uniform(*self.HARD_BRAKE_DECELERATION_MPS2_RANGE)),
        )
        self.random_hard_brake_events += 1
        return True

    def act(self, action: dict[str, float] | str | None = None) -> None:
        del action
        if self.crashed:
            super().act()
            return

        dt = self.SIMULATION_STEP_SECONDS
        rng = self.road.np_random
        if (
            self.lane_index == self.target_lane_index
            and rng.random() < self.random_lane_change_rate_hz * dt
        ):
            self._start_random_lane_change()
        if (
            self._random_brake_remaining_s <= 0.0
            and rng.random() < self.random_hard_brake_rate_hz * dt
        ):
            self._start_random_hard_brake()

        super().act()
        if self._random_brake_remaining_s > 0.0:
            self.action["acceleration"] = min(
                float(self.action["acceleration"]),
                self._random_brake_deceleration_mps2,
            )
            self._random_brake_remaining_s = max(
                0.0,
                self._random_brake_remaining_s - dt,
            )
