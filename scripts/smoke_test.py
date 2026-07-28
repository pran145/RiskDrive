"""Run a short non-training check of environment actions and metrics."""

from __future__ import annotations

from riskdrive.agents import RuleBasedPolicy
from riskdrive.environment import make_env


def main() -> None:
    env = make_env("light", "balanced")
    policy = RuleBasedPolicy()
    try:
        observation, info = env.reset(seed=123)
        print("Observation shape:", observation.shape)
        print("Initial telemetry:", info["riskdrive"])
        for _step in range(25):
            action = policy.action(observation, env)
            observation, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                print("Episode finished:", info["episode_metrics"])
                break
        else:
            print("Smoke test passed for 25 steps.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
