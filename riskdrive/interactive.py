"""Persistent manual dashboard driving without resetting the environment."""

from __future__ import annotations

from typing import Any

from riskdrive.agents import DrivingPolicy


class ManualDriveSession:
    """Keep one seeded environment alive across Streamlit button reruns."""

    def __init__(
        self,
        *,
        env: Any,
        policy: DrivingPolicy,
        observation: Any,
        reset_info: dict[str, Any],
        model_decision_interval: int = 1,
    ) -> None:
        if model_decision_interval < 1:
            raise ValueError("model_decision_interval must be at least 1")
        self.env = env
        self.policy = policy
        self.observation = observation
        self.last_info = reset_info
        self.model_decision_interval = model_decision_interval
        self._ticks_until_model_decision = 0
        self._status_ticks_remaining = 0
        self.terminated = False
        self.truncated = False
        self.status = "Manual drive ready"
        self.frame = env.render()

    @property
    def finished(self) -> bool:
        return self.terminated or self.truncated

    @property
    def riskdrive(self) -> Any:
        return getattr(self.env, "riskdrive", self.env)

    @property
    def highway(self) -> Any:
        return self.env.unwrapped

    def _action_map(self) -> dict[str, int]:
        mapping = getattr(self.highway.action_type, "actions_indexes", None)
        if mapping is None:
            mapping = {
                "LANE_LEFT": 0,
                "IDLE": 1,
                "LANE_RIGHT": 2,
                "FASTER": 3,
                "SLOWER": 4,
            }
        return {str(name): int(value) for name, value in mapping.items()}

    def _safe_target_lane(self, lane: int) -> bool:
        ahead, behind, front_ttc, rear_ttc = self.riskdrive._lane_safety(lane)
        return (
            ahead >= self.riskdrive.lane_change_front_clearance_m
            and behind >= self.riskdrive.lane_change_rear_clearance_m
            and front_ttc >= self.riskdrive.lane_change_target_ttc_s
            and rear_ttc >= self.riskdrive.lane_change_target_ttc_s
        )

    def _advance(self, action: int) -> None:
        (
            self.observation,
            _reward,
            self.terminated,
            self.truncated,
            self.last_info,
        ) = self.env.step(action)
        self.frame = self.env.render()

    def _base_longitudinal_action(self) -> int:
        actions = self._action_map()
        action = int(self.policy.action(self.observation, self.env))
        if action in (actions["LANE_LEFT"], actions["LANE_RIGHT"]):
            return actions["IDLE"]
        return action

    def _paced_longitudinal_action(self) -> int:
        """Run the trained policy at its original rate between render frames."""

        if self._ticks_until_model_decision <= 0:
            self._ticks_until_model_decision = self.model_decision_interval - 1
            return self._base_longitudinal_action()
        self._ticks_until_model_decision -= 1
        return self._action_map()["IDLE"]

    def _set_status(self, message: str, *, hold_ticks: int = 15) -> str:
        self.status = message
        self._status_ticks_remaining = hold_ticks
        return self.status

    def _control_lane(self) -> int:
        """Use an active target lane so repeated clicks cannot overshoot the road."""

        vehicle = self.highway.vehicle
        lane_index = vehicle.lane_index
        target_lane_index = getattr(vehicle, "target_lane_index", lane_index)
        return int(target_lane_index[2])

    def command(self, direction: str) -> str:
        if direction not in {"left", "keep", "right"}:
            raise ValueError("direction must be left, keep, or right")
        if self.finished:
            return self._set_status("Drive complete", hold_ticks=0)

        actions = self._action_map()
        lane = self._control_lane()
        lane_count = int(self.highway.config["lanes_count"])
        requested_lane: int | None = None
        requested_action = actions["IDLE"]
        if direction == "left":
            requested_lane = lane - 1
            requested_action = actions["LANE_LEFT"]
        elif direction == "right":
            requested_lane = lane + 1
            requested_action = actions["LANE_RIGHT"]
        else:
            requested_action = self._paced_longitudinal_action()

        if requested_lane is not None and not 0 <= requested_lane < lane_count:
            return self._set_status("cannot go further")
        lane_change_on_cooldown = (
            requested_lane is not None
            and self.riskdrive._lane_change_cooldown_remaining > 0
        )
        if lane_change_on_cooldown or (
            requested_lane is not None
            and not self._safe_target_lane(requested_lane)
        ):
            return self._set_status("Not safe lane change")

        self._advance(requested_action)
        if self.finished:
            return self._set_status("Drive complete", hold_ticks=0)
        if direction == "keep":
            return self._set_status("Keeping lane")
        return self._set_status("Lane change accepted")

    def tick(self) -> str:
        """Advance and render exactly one frame of the persistent drive."""

        if self.finished:
            return self._set_status("Drive complete", hold_ticks=0)
        self._advance(self._paced_longitudinal_action())
        if self.finished:
            return self._set_status("Drive complete", hold_ticks=0)
        if self._status_ticks_remaining > 0:
            self._status_ticks_remaining -= 1
        else:
            self.status = "Live drive"
        return self.status

    def metrics(self) -> dict[str, Any]:
        episode_metrics = self.last_info.get("episode_metrics")
        if episode_metrics is not None:
            return dict(episode_metrics)
        metrics = self.riskdrive.episode_metrics.to_dict(
            self.riskdrive.policy_frequency,
            horizon_completed=False,
            minimum_success_speed_mps=self.riskdrive.minimum_success_speed_mps,
            minimum_speed_opportunity_compliance=(
                self.riskdrive.minimum_speed_opportunity_compliance
            ),
        )
        metrics["terminated_early"] = False
        return metrics

    def close(self) -> None:
        self.env.close()
