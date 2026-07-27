"""Train direct or curriculum DQN agents."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from riskdrive.agents import SB3Policy
from riskdrive.config import CURRICULUM_LEVELS, REWARD_PROFILES, TRAFFIC_SCENARIOS
from riskdrive.environment import make_env
from riskdrive.evaluation import evaluate_policy, summarize
from riskdrive.visualization import TrainingVisualizer


def vector_env(
    scenario: str,
    reward_profile: str,
    seed: int,
    *,
    render_mode: str | None = None,
) -> VecMonitor:
    def factory() -> Any:
        return make_env(scenario, reward_profile, render_mode=render_mode)

    env = VecMonitor(DummyVecEnv([factory]))
    env.seed(seed)
    return env


def build_model(env: VecMonitor, seed: int, verbose: int = 1) -> DQN:
    return DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=1_000,
        exploration_fraction=0.25,
        exploration_final_eps=0.05,
        policy_kwargs={"net_arch": [256, 256]},
        seed=seed,
        verbose=verbose,
        device="auto",
    )


def train_direct(
    *,
    reward_profile: str,
    scenario: str,
    total_steps: int,
    seed: int,
    output_dir: Path,
    visualizer: TrainingVisualizer | None = None,
) -> tuple[DQN, dict[str, Any]]:
    env = vector_env(
        scenario,
        reward_profile,
        seed,
        render_mode="rgb_array" if visualizer else None,
    )
    try:
        if visualizer is not None:
            visualizer.set_scenario(scenario)
        model = build_model(env, seed)
        model.learn(
            total_timesteps=total_steps,
            progress_bar=False,
            callback=visualizer,
        )
        model_stem = (
            f"direct_{reward_profile}"
            if scenario == "dense"
            else f"direct_{scenario}_{reward_profile}"
        )
        model_path = output_dir / model_stem
        model.save(model_path)
        return model, {
            "mode": "direct",
            "scenario": scenario,
            "steps": total_steps,
            "model": f"{model_path}.zip",
        }
    finally:
        if visualizer is not None:
            visualizer.finish()
        env.close()


def train_curriculum(
    *,
    reward_profile: str,
    steps_per_level: int,
    seed: int,
    output_dir: Path,
    promotion_episodes: int,
    promotion_success_rate: float,
    max_level_blocks: int,
    visualizer: TrainingVisualizer | None = None,
) -> tuple[DQN, dict[str, Any]]:
    model: DQN | None = None
    active_env: VecMonitor | None = None
    history: list[dict[str, Any]] = []

    try:
        for level_index, scenario in enumerate(CURRICULUM_LEVELS):
            if visualizer is not None:
                visualizer.set_scenario(scenario)
            next_env = vector_env(
                scenario,
                reward_profile,
                seed + level_index,
                render_mode="rgb_array" if visualizer else None,
            )
            if model is None:
                model = build_model(next_env, seed)
            else:
                previous_env = active_env
                model.set_env(next_env)
                if previous_env is not None:
                    previous_env.close()
            active_env = next_env

            attempts: list[dict[str, Any]] = []
            promoted = False
            checkpoint = output_dir / f"curriculum_{reward_profile}_{level_index}_{scenario}"
            for block in range(1, max_level_blocks + 1):
                model.learn(
                    total_timesteps=steps_per_level,
                    reset_num_timesteps=False,
                    progress_bar=False,
                    callback=visualizer,
                )
                block_checkpoint = checkpoint.with_name(f"{checkpoint.name}_block{block}")
                model.save(block_checkpoint)

                evaluation = evaluate_policy(
                    SB3Policy(model),
                    scenario=scenario,
                    reward_profile=reward_profile,
                    seeds=range(
                        20_000 + level_index * promotion_episodes,
                        20_000 + (level_index + 1) * promotion_episodes,
                    ),
                )
                level_summary = summarize(evaluation)
                promoted = level_summary["success_rate"] >= promotion_success_rate
                attempts.append(
                    {
                        "block": block,
                        "checkpoint": f"{block_checkpoint}.zip",
                        "evaluation": level_summary,
                    }
                )
                if promoted:
                    break

            model.save(checkpoint)
            history.append(
                {
                    "level": level_index,
                    "scenario": scenario,
                    "checkpoint": f"{checkpoint}.zip",
                    "promoted": promoted,
                    "training_steps": steps_per_level * len(attempts),
                    "attempts": attempts,
                }
            )
            if not promoted:
                break

        assert model is not None
        final_path = output_dir / f"curriculum_{reward_profile}"
        model.save(final_path)
        return model, {
            "mode": "curriculum",
            "steps_per_level": steps_per_level,
            "total_steps": sum(level["training_steps"] for level in history),
            "model": f"{final_path}.zip",
            "promotion_success_rate": promotion_success_rate,
            "completed_all_levels": len(history) == len(CURRICULUM_LEVELS)
            and all(level["promoted"] for level in history),
            "levels": history,
        }
    finally:
        if visualizer is not None:
            visualizer.finish()
        if active_env is not None:
            active_env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("direct", "curriculum"), required=True)
    parser.add_argument(
        "--scenario",
        choices=tuple(TRAFFIC_SCENARIOS),
        default="dense",
        help="Traffic scenario for direct training; curriculum mode uses its levels.",
    )
    parser.add_argument(
        "--profile",
        choices=tuple(REWARD_PROFILES),
        default="balanced",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=250_000,
        help="Direct-training steps.",
    )
    parser.add_argument(
        "--steps-per-level",
        type=int,
        default=50_000,
        help="Curriculum steps allocated to each traffic level.",
    )
    parser.add_argument("--promotion-episodes", type=int, default=20)
    parser.add_argument("--promotion-success-rate", type=float, default=0.80)
    parser.add_argument(
        "--max-level-blocks",
        type=int,
        default=3,
        help="Stop the curriculum if a level still fails after this many blocks.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/models"),
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Show live car and metric plots; also save CSV/PNG training history.",
    )
    parser.add_argument(
        "--visualization-update-steps",
        type=int,
        default=1_000,
        help="Redraw the training monitor after this many environment steps.",
    )
    parser.add_argument(
        "--visualization-window",
        type=int,
        default=50,
        help="Episode window used for rolling training metrics.",
    )
    parser.add_argument(
        "--training-output-dir",
        type=Path,
        default=Path("artifacts/training"),
        help="Destination for visualization CSV and PNG files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(
        args.steps,
        args.steps_per_level,
        args.promotion_episodes,
        args.max_level_blocks,
        args.visualization_update_steps,
        args.visualization_window,
    ) < 1:
        raise SystemExit("Training steps and promotion episodes must be positive.")
    if not 0 <= args.promotion_success_rate <= 1:
        raise SystemExit("--promotion-success-rate must be between 0 and 1.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    visualizer = None
    if args.visualize:
        first_scenario = args.scenario if args.mode == "direct" else CURRICULUM_LEVELS[0]
        visualizer = TrainingVisualizer(
            output_dir=args.training_output_dir,
            run_name=f"{args.mode}_{args.profile}_seed{args.seed}",
            scenario=first_scenario,
            update_every_steps=args.visualization_update_steps,
            rolling_window=args.visualization_window,
        )

    if args.mode == "direct":
        _model, report = train_direct(
            reward_profile=args.profile,
            scenario=args.scenario,
            total_steps=args.steps,
            seed=args.seed,
            output_dir=args.output_dir,
            visualizer=visualizer,
        )
    else:
        _model, report = train_curriculum(
            reward_profile=args.profile,
            steps_per_level=args.steps_per_level,
            seed=args.seed,
            output_dir=args.output_dir,
            promotion_episodes=args.promotion_episodes,
            promotion_success_rate=args.promotion_success_rate,
            max_level_blocks=args.max_level_blocks,
            visualizer=visualizer,
        )

    report["reward_profile"] = args.profile
    report["seed"] = args.seed
    report["created_at"] = datetime.now(timezone.utc).isoformat()
    if visualizer is not None:
        report["training_visualization"] = {
            "history_csv": str(visualizer.csv_path),
            "progress_png": str(visualizer.figure_path),
            "rolling_window": args.visualization_window,
            "update_every_steps": args.visualization_update_steps,
        }
    manifest_stem = (
        f"direct_{args.scenario}_{args.profile}"
        if args.mode == "direct" and args.scenario != "dense"
        else f"{args.mode}_{args.profile}"
    )
    manifest = args.output_dir / f"{manifest_stem}_manifest.json"
    manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Training manifest: {manifest}")


if __name__ == "__main__":
    main()
