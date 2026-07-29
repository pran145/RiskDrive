"""Command-line entry point for fair, seeded RiskDrive evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from riskdrive.agents import RuleBasedPolicy, SB3Policy
from riskdrive.config import OBSERVATION_MODES, REWARD_PROFILES, TRAFFIC_SCENARIOS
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
        "--observation-mode",
        choices=("auto", *OBSERVATION_MODES),
        default="auto",
        help="Auto detects lane-safety models from their saved observation space.",
    )
    parser.add_argument(
        "--safety-shield",
        action="store_true",
        help="Evaluate with runtime emergency-braking and lane-change guards.",
    )
    parser.add_argument(
        "--maximum-safety-supervisor",
        action="store_true",
        help=(
            "Evaluate with the strongest following, emergency-braking, and "
            "request-only lane-change protections."
        ),
    )
    parser.add_argument(
        "--randomize-background-traffic",
        action="store_true",
        help="Enable seeded lane-change and hard-brake events in surrounding traffic.",
    )
    parser.add_argument(
        "--background-traffic-intensity",
        type=float,
        default=1.0,
        help="Randomized traffic stress multiplier from 0.5 to 5.0.",
    )
    parser.add_argument("--target-success-rate", type=float, default=0.95)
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
    if not 0 <= args.target_success_rate <= 1:
        raise SystemExit("--target-success-rate must be between 0 and 1")
    if not 0.5 <= args.background_traffic_intensity <= 5.0:
        raise SystemExit("--background-traffic-intensity must be between 0.5 and 5.0")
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
        observation_mode=args.observation_mode,
        safety_shield=args.safety_shield,
        randomize_background_traffic=args.randomize_background_traffic,
        background_traffic_intensity=args.background_traffic_intensity,
        maximum_safety_supervisor=args.maximum_safety_supervisor,
    )
    summary = summarize(results)
    qualification = {
        "target_success_rate": args.target_success_rate,
        "observed_target_achieved": summary["success_rate"]
        >= args.target_success_rate,
        "confidence_target_achieved": summary["success_rate_wilson_95_lower"]
        >= args.target_success_rate,
    }
    metadata = {
        "agent": args.agent,
        "model": str(args.model) if args.model else None,
        "reward_profile": args.profile,
        "seed_start": args.seed_start,
        "observation_mode": args.observation_mode,
        "safety_shield": args.safety_shield,
        "maximum_safety_supervisor": args.maximum_safety_supervisor,
        "randomize_background_traffic": args.randomize_background_traffic,
        "background_traffic_intensity": args.background_traffic_intensity,
        "qualification": qualification,
    }
    csv_path, json_path = save_results(results, args.output, metadata=metadata)
    print(json.dumps({**summary, "qualification": qualification}, indent=2))
    print(f"Episode data: {csv_path}")
    print(f"Summary: {json_path}")


if __name__ == "__main__":
    main()
