from __future__ import annotations

from math import cos

from riskdrive.environment import make_env


def test_same_direction_flow_starts_centered_and_aligned() -> None:
    env = make_env("same_direction_flow", "balanced")
    try:
        _observation, _info = env.reset(seed=10_000)
        ego = env.unwrapped.vehicle
        traffic = [
            vehicle
            for vehicle in env.unwrapped.road.vehicles
            if vehicle is not ego
        ]

        assert ego.lane_index[2] == 1
        assert ego.speed == 25.0
        assert traffic
        assert all(21.0 <= vehicle.speed <= 27.0 for vehicle in traffic)
        assert all(cos(vehicle.heading - ego.heading) > 0.99 for vehicle in traffic)
    finally:
        env.close()


def test_balanced_reward_exposes_flow_learning_signals() -> None:
    env = make_env("same_direction_flow", "balanced")
    try:
        _observation, _info = env.reset(seed=10_000)
        idle = env.unwrapped.action_type.actions_indexes["IDLE"]
        _observation, _reward, _terminated, _truncated, info = env.step(idle)

        assert "speed_deficit" in info["reward_components"]
        assert "safe_overtake" in info["reward_components"]
    finally:
        env.close()
