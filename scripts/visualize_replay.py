"""Render an annotated replay GIF of a trained model on one seeded episode.

Example:

    python scripts/visualize_replay.py \\
      --model artifacts/models/selfdrivev1.zip \\
      --scenario dense --seed 10000 \\
      --output artifacts/replays/selfdrivev1_dense_10000.gif
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from riskdrive.config import REWARD_PROFILES, TRAFFIC_SCENARIOS  # noqa: E402
from riskdrive.visualize import render_model_replay_gif  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scenario", choices=tuple(TRAFFIC_SCENARIOS), default="dense")
    parser.add_argument("--profile", choices=tuple(REWARD_PROFILES), default="balanced")
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/replays/model_replay.gif"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path, metrics = render_model_replay_gif(
        args.model,
        args.output,
        scenario=args.scenario,
        reward_profile=args.profile,
        seed=args.seed,
        fps=args.fps,
    )
    print(json.dumps(metrics, indent=2))
    print(f"Saved replay animation: {output_path}")


if __name__ == "__main__":
    main()
