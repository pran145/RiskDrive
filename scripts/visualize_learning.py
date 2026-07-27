"""Train a DQN agent and render a GIF of its behavior improving over training.

Example:

    python scripts/visualize_learning.py \\
      --profile balanced --scenario dense \\
      --total-steps 20000 --checkpoint-interval 2000 \\
      --output artifacts/replays/learning_balanced_dense.gif
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from riskdrive.config import REWARD_PROFILES, TRAFFIC_SCENARIOS  # noqa: E402
from riskdrive.visualize import render_learning_gif, train_with_snapshots  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(REWARD_PROFILES), default="balanced")
    parser.add_argument("--scenario", choices=tuple(TRAFFIC_SCENARIOS), default="dense")
    parser.add_argument("--total-steps", type=int, default=20_000)
    parser.add_argument("--checkpoint-interval", type=int, default=2_000)
    parser.add_argument("--replay-seed", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--eval-seed-start", type=int, default=10_100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/replays/learning_progress.gif"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint_interval > args.total_steps:
        raise SystemExit("--checkpoint-interval must be <= --total-steps.")

    snapshots = train_with_snapshots(
        scenario=args.scenario,
        reward_profile=args.profile,
        total_steps=args.total_steps,
        checkpoint_interval=args.checkpoint_interval,
        replay_seed=args.replay_seed,
        eval_seeds=range(
            args.eval_seed_start, args.eval_seed_start + args.eval_episodes
        ),
        seed=args.seed,
    )
    for snap in snapshots:
        summary = snap.summary
        print(
            f"step {snap.step:>8,} | success {summary['success_rate']:.0%} "
            f"| collision {summary['collision_rate']:.0%} "
            f"| avg speed {summary['average_speed_mps']:.1f} m/s"
        )

    output_path = render_learning_gif(snapshots, args.output, fps=args.fps)
    print(f"Saved learning animation: {output_path}")


if __name__ == "__main__":
    main()
