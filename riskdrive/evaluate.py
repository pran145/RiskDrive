"""Command-line entry point for fair, seeded RiskDrive evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from riskdrive.agents import RuleBasedPolicy, SB3Policy
from riskdrive.config import REWARD_PROFILES, TRAFFIC_SCENARIOS
from riskdrive.evaluation import evaluate_policy, save_results, summarize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("rule", "model"), default="rule")
    parser.add_argument("--model", type=Path, help="Path to a Stable-Baselines3 DQN .zip")
    parser.add_argument(
        "--scenario",
        choices=tuple(TRAFFIC_SCENARIOS),
        default="dense",
    )
    parser.add_argument(
        "--profile",
        choices=tuple(REWARD_PROFILES),
        default="balanced",
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=10_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/evaluations/evaluation"),
        help="Output prefix; .csv and .json will be added.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes < 1:
        raise SystemExit("--episodes must be at least 1")
    if args.agent == "model":
        if args.model is None:
            raise SystemExit("--model is required when --agent=model")
        policy = SB3Policy.load(args.model)
    else:
        target_speed = TRAFFIC_SCENARIOS[args.scenario].target_speed_mps
        policy = RuleBasedPolicy(target_speed_mps=target_speed)

    seeds = range(args.seed_start, args.seed_start + args.episodes)
    results = evaluate_policy(
        policy,
        scenario=args.scenario,
        reward_profile=args.profile,
        seeds=seeds,
    )
    metadata = {
        "agent": args.agent,
        "model": str(args.model) if args.model else None,
        "reward_profile": args.profile,
        "seed_start": args.seed_start,
    }
    csv_path, json_path = save_results(results, args.output, metadata=metadata)
    print(json.dumps(summarize(results), indent=2))
    print(f"Episode data: {csv_path}")
    print(f"Summary: {json_path}")


if __name__ == "__main__":
    main()

