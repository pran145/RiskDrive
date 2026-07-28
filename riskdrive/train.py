"""Train direct or curriculum DQN agents."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from riskdrive.agents import SB3Policy
from riskdrive.checkpointing import SafetyEvalCallback
from riskdrive.config import (
    FLOW_CURRICULUM_LEVELS,
    FLOW_PROMOTION_THRESHOLDS,
    HAZARD_CURRICULUM_LEVELS,
    HAZARD_FLOW_CURRICULUM_LEVELS,
    HAZARD_FLOW_PROMOTION_THRESHOLDS,
    HAZARD_PROMOTION_THRESHOLDS,
    LEGACY_CURRICULUM_LEVELS,
    OBSERVATION_MODES,
    REWARD_PROFILES,
    TRAFFIC_SCENARIOS,
)
from riskdrive.environment import make_env
from riskdrive.evaluation import evaluate_policy, summarize
from riskdrive.visualization import TrainingVisualizer


@dataclass(frozen=True)
class DQNSettings:
    """Reproducible DQN hyperparameters for safety-focused training."""

    learning_rate: float = 5e-5
    buffer_size: int = 200_000
    learning_starts: int = 10_000
    batch_size: int = 128
    gamma: float = 0.995
    train_freq: int = 4
    gradient_steps: int = 1
    target_update_interval: int = 2_000
    exploration_fraction: float = 0.50
    exploration_final_eps: float = 0.02

    def load_overrides(self) -> dict[str, Any]:
        return asdict(self)


def vector_env(
    scenario: str,
    reward_profile: str,
    seed: int,
    *,
    render_mode: str | None = None,
    render_camera: str = "ego",
    observation_mode: str = "kinematics",
) -> VecMonitor:
    def factory() -> Any:
        return make_env(
            scenario,
            reward_profile,
            render_mode=render_mode,
            render_camera=render_camera,
            observation_mode=observation_mode,
        )

    env = VecMonitor(DummyVecEnv([factory]))
    env.seed(seed)
    return env


def build_model(
    env: VecMonitor,
    seed: int,
    settings: DQNSettings | None = None,
    verbose: int = 1,
) -> DQN:
    settings = settings or DQNSettings()
    return DQN(
        "MlpPolicy",
        env,
        learning_rate=settings.learning_rate,
        buffer_size=settings.buffer_size,
        learning_starts=settings.learning_starts,
        batch_size=settings.batch_size,
        gamma=settings.gamma,
        train_freq=settings.train_freq,
        gradient_steps=settings.gradient_steps,
        target_update_interval=settings.target_update_interval,
        exploration_fraction=settings.exploration_fraction,
        exploration_final_eps=settings.exploration_final_eps,
        policy_kwargs={"net_arch": [256, 256]},
        seed=seed,
        verbose=verbose,
        device="auto",
    )


def load_or_build_model(
    env: VecMonitor,
    *,
    seed: int,
    settings: DQNSettings,
    resume_model: Path | None = None,
    replay_buffer: Path | None = None,
) -> DQN:
    if resume_model is None:
        return build_model(env, seed, settings)

    model = DQN.load(
        str(resume_model),
        env=env,
        custom_objects=settings.load_overrides(),
        device="auto",
    )
    if replay_buffer is not None:
        model.load_replay_buffer(replay_buffer)
    return model


def combine_callbacks(
    visualizer: TrainingVisualizer | None,
    validation_callback: SafetyEvalCallback | None,
) -> BaseCallback | None:
    callbacks = [
        callback
        for callback in (visualizer, validation_callback)
        if callback is not None
    ]
    if not callbacks:
        return None
    if len(callbacks) == 1:
        return callbacks[0]
    return CallbackList(callbacks)


def curriculum_promotion_checks(
    scenario: str,
    summary: dict[str, Any],
    target_success_rate: float,
) -> dict[str, bool]:
    """Return explicit promotion checks, including hazard-specific behavior."""

    checks = {
        "success_rate": float(summary["success_rate"]) >= target_success_rate,
    }
    if scenario.startswith("hazard_"):
        checks["zero_collisions"] = float(summary["collision_rate"]) == 0.0
    if scenario == "hazard_broken_avoidance":
        checks.update(
            {
                "disciplined_lane_requests": float(
                    summary["rejected_lane_change_requests_per_episode"]
                )
                <= 1.0,
                "ordinary_avoidance": float(
                    summary["emergency_hazard_escapes_per_episode"]
                )
                == 0.0,
            }
        )
    elif scenario == "hazard_solid_stop":
        checks.update(
            {
                "safe_stop_rate": float(
                    summary["safe_hazard_stops_per_episode"]
                )
                >= target_success_rate,
                "no_emergency_escape": float(
                    summary["emergency_hazard_escapes_per_episode"]
                )
                == 0.0,
            }
        )
    elif scenario == "hazard_solid_emergency":
        checks["verified_escape_rate"] = float(
            summary["emergency_hazard_escapes_per_episode"]
        ) >= target_success_rate
    return checks


def train_direct(
    *,
    reward_profile: str,
    scenario: str,
    total_steps: int,
    seed: int,
    output_dir: Path,
    run_name: str,
    observation_mode: str,
    settings: DQNSettings,
    resume_model: Path | None = None,
    replay_buffer: Path | None = None,
    save_replay_buffer: bool = False,
    visualizer: TrainingVisualizer | None = None,
    validation_callback: SafetyEvalCallback | None = None,
) -> tuple[DQN, dict[str, Any]]:
    env = vector_env(
        scenario,
        reward_profile,
        seed,
        render_mode="rgb_array" if visualizer else None,
        render_camera="roadside" if visualizer else "ego",
        observation_mode=observation_mode,
    )
    try:
        if visualizer is not None:
            visualizer.set_scenario(scenario)
        model = load_or_build_model(
            env,
            seed=seed,
            settings=settings,
            resume_model=resume_model,
            replay_buffer=replay_buffer,
        )
        starting_timesteps = int(model.num_timesteps)
        model.learn(
            total_timesteps=total_steps,
            reset_num_timesteps=resume_model is None,
            progress_bar=False,
            callback=combine_callbacks(visualizer, validation_callback),
        )
        model_path = output_dir / run_name
        model.save(model_path)
        report: dict[str, Any] = {
            "mode": "direct",
            "scenario": scenario,
            "requested_steps": total_steps,
            "steps": int(model.num_timesteps) - starting_timesteps,
            "model": f"{model_path}.zip",
            "resumed_from": str(resume_model) if resume_model else None,
        }
        if save_replay_buffer:
            replay_path = output_dir / f"{run_name}_replay_buffer.pkl"
            model.save_replay_buffer(replay_path)
            report["replay_buffer"] = str(replay_path)
        if validation_callback is not None:
            report["validation"] = validation_callback.report()
        return model, report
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
    run_name: str,
    curriculum_levels: tuple[str, ...],
    promotion_thresholds: dict[str, float],
    observation_mode: str,
    settings: DQNSettings,
    promotion_episodes: int,
    max_level_blocks: int,
    max_total_steps: int,
    resume_model: Path | None = None,
    replay_buffer: Path | None = None,
    save_replay_buffer: bool = False,
    visualizer: TrainingVisualizer | None = None,
) -> tuple[DQN, dict[str, Any]]:
    model: DQN | None = None
    active_env: VecMonitor | None = None
    history: list[dict[str, Any]] = []
    total_training_steps = 0
    budget_exhausted = False

    try:
        for level_index, scenario in enumerate(curriculum_levels):
            if visualizer is not None:
                visualizer.set_scenario(scenario)
            next_env = vector_env(
                scenario,
                reward_profile,
                seed + level_index,
                render_mode="rgb_array" if visualizer else None,
                render_camera="roadside" if visualizer else "ego",
                observation_mode=observation_mode,
            )
            if model is None:
                model = load_or_build_model(
                    next_env,
                    seed=seed,
                    settings=settings,
                    resume_model=resume_model,
                    replay_buffer=replay_buffer,
                )
            else:
                previous_env = active_env
                model.set_env(next_env)
                if previous_env is not None:
                    previous_env.close()
            active_env = next_env

            attempts: list[dict[str, Any]] = []
            promoted = False
            promotion_success_rate = promotion_thresholds[scenario]
            checkpoint = output_dir / f"{run_name}_{level_index}_{scenario}"
            for block in range(1, max_level_blocks + 1):
                if total_training_steps + steps_per_level > max_total_steps:
                    budget_exhausted = True
                    break
                model.learn(
                    total_timesteps=steps_per_level,
                    reset_num_timesteps=False,
                    progress_bar=False,
                    callback=visualizer,
                )
                total_training_steps += steps_per_level
                block_checkpoint = checkpoint.with_name(f"{checkpoint.name}_block{block}")
                model.save(block_checkpoint)

                evaluation = evaluate_policy(
                    SB3Policy(model),
                    scenario=scenario,
                    reward_profile=reward_profile,
                    seeds=range(
                        20_000 + level_index * 1_000,
                        20_000 + level_index * 1_000 + promotion_episodes,
                    ),
                    observation_mode=observation_mode,
                )
                level_summary = summarize(evaluation)
                promotion_checks = curriculum_promotion_checks(
                    scenario,
                    level_summary,
                    promotion_success_rate,
                )
                promoted = all(promotion_checks.values())
                attempts.append(
                    {
                        "block": block,
                        "checkpoint": f"{block_checkpoint}.zip",
                        "evaluation": level_summary,
                        "target_success_rate": promotion_success_rate,
                        "promotion_checks": promotion_checks,
                    }
                )
                if promoted:
                    break

            if not attempts:
                if active_env is not None:
                    active_env.close()
                    active_env = None
                break

            model.save(checkpoint)
            best_attempt = max(
                attempts,
                key=lambda attempt: (
                    -float(attempt["evaluation"]["collision_rate"]),
                    float(attempt["evaluation"]["success_rate"]),
                    float(attempt["evaluation"]["average_return"]),
                ),
            )
            history.append(
                {
                    "level": level_index,
                    "scenario": scenario,
                    "checkpoint": f"{checkpoint}.zip",
                    "promoted": promoted,
                    "target_success_rate": promotion_success_rate,
                    "training_steps": steps_per_level * len(attempts),
                    "best_checkpoint": best_attempt["checkpoint"],
                    "best_evaluation": best_attempt["evaluation"],
                    "attempts": attempts,
                }
            )
            if not promoted:
                break

        assert model is not None
        budget_exhausted = budget_exhausted or total_training_steps >= max_total_steps
        final_path = output_dir / run_name
        model.save(final_path)
        best_model_path = output_dir / f"{run_name}_best.zip"
        shutil.copy2(history[-1]["best_checkpoint"], best_model_path)
        completed_all_levels = len(history) == len(curriculum_levels) and all(
            level["promoted"] for level in history
        )
        final_evaluation = history[-1]["best_evaluation"]
        report: dict[str, Any] = {
            "mode": "curriculum",
            "steps_per_level": steps_per_level,
            "total_steps": total_training_steps,
            "max_total_steps": max_total_steps,
            "budget_exhausted": budget_exhausted,
            "model": f"{final_path}.zip",
            "best_model": str(best_model_path),
            "resumed_from": str(resume_model) if resume_model else None,
            "completed_all_levels": completed_all_levels,
            "target_success_rate": promotion_thresholds[curriculum_levels[-1]],
            "observed_target_achieved": completed_all_levels
            and float(final_evaluation["success_rate"])
            >= promotion_thresholds[curriculum_levels[-1]],
            "confidence_target_achieved": completed_all_levels
            and float(final_evaluation["success_rate_wilson_95_lower"])
            >= promotion_thresholds[curriculum_levels[-1]],
            "levels": history,
        }
        if save_replay_buffer:
            replay_path = output_dir / f"{run_name}_replay_buffer.pkl"
            model.save_replay_buffer(replay_path)
            report["replay_buffer"] = str(replay_path)
        return model, report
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
        default="same_direction_flow",
        help="Traffic scenario for direct training; curriculum mode uses its levels.",
    )
    parser.add_argument(
        "--profile",
        choices=tuple(REWARD_PROFILES),
        default="safety_v2",
    )
    parser.add_argument(
        "--observation-mode",
        choices=OBSERVATION_MODES,
        default="lane_safety",
        help="Lane-safety mode exposes explicit front/rear gaps for every lane.",
    )
    parser.add_argument(
        "--curriculum-kind",
        choices=("flow", "hazard", "hazard_flow", "legacy"),
        default="flow",
        help=(
            "Flow uses same-direction traffic; hazard progresses through "
            "isolated road hazards; hazard_flow adds dynamic hazards to "
            "increasing flow difficulty."
        ),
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
        default=200_000,
        help="Curriculum steps allocated to each traffic level.",
    )
    parser.add_argument("--promotion-episodes", type=int, default=100)
    parser.add_argument("--promotion-success-rate", type=float, default=0.80)
    parser.add_argument(
        "--max-level-blocks",
        type=int,
        default=5,
        help="Stop the curriculum if a level still fails after this many blocks.",
    )
    parser.add_argument(
        "--max-total-steps",
        type=int,
        default=5_000_000,
        help="Hard cap across all curriculum levels and blocks.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--run-name",
        help="Unique output stem. Defaults to a scenario/profile/observation/seed name.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/models"),
    )
    parser.add_argument(
        "--resume-model",
        type=Path,
        help="Continue training an observation-compatible DQN checkpoint.",
    )
    parser.add_argument(
        "--resume-replay-buffer",
        type=Path,
        help="Optional replay buffer to restore when the reward is unchanged.",
    )
    parser.add_argument(
        "--save-replay-buffer",
        action="store_true",
        help="Save a replay buffer beside the final model for future continuation.",
    )
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--buffer-size", type=int, default=200_000)
    parser.add_argument("--learning-starts", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--train-freq", type=int, default=4)
    parser.add_argument("--gradient-steps", type=int, default=1)
    parser.add_argument("--target-update-interval", type=int, default=2_000)
    parser.add_argument("--exploration-fraction", type=float, default=0.50)
    parser.add_argument("--exploration-final-eps", type=float, default=0.02)
    parser.add_argument(
        "--validation-freq",
        type=int,
        default=25_000,
        help="Direct mode evaluates fixed unseen seeds at this step interval.",
    )
    parser.add_argument("--validation-episodes", type=int, default=100)
    parser.add_argument("--validation-seed-start", type=int, default=30_000)
    parser.add_argument("--target-success-rate", type=float, default=0.95)
    parser.add_argument(
        "--stop-on-target",
        action="store_true",
        help="Stop direct training after validation reaches the observed target.",
    )
    parser.add_argument(
        "--no-validation",
        action="store_true",
        help="Disable periodic validation and best-model checkpointing.",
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
        "--loss-window",
        type=int,
        default=100,
        help="Optimizer-update window used to smooth the displayed DQN loss.",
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
        args.max_total_steps,
        args.buffer_size,
        args.learning_starts,
        args.batch_size,
        args.train_freq,
        args.gradient_steps,
        args.target_update_interval,
        args.validation_freq,
        args.validation_episodes,
        args.visualization_update_steps,
        args.visualization_window,
        args.loss_window,
    ) < 1:
        raise SystemExit("Training steps and promotion episodes must be positive.")
    for name, value in (
        ("--promotion-success-rate", args.promotion_success_rate),
        ("--target-success-rate", args.target_success_rate),
        ("--exploration-fraction", args.exploration_fraction),
        ("--exploration-final-eps", args.exploration_final_eps),
    ):
        if not 0 <= value <= 1:
            raise SystemExit(f"{name} must be between 0 and 1.")
    if not 0 < args.gamma <= 1:
        raise SystemExit("--gamma must be greater than 0 and at most 1.")
    if args.learning_rate <= 0:
        raise SystemExit("--learning-rate must be positive.")
    if args.mode == "curriculum" and args.max_total_steps < args.steps_per_level:
        raise SystemExit("--max-total-steps must allow at least one curriculum block.")
    if args.resume_replay_buffer is not None and args.resume_model is None:
        raise SystemExit("--resume-replay-buffer requires --resume-model.")

    if args.curriculum_kind == "flow":
        curriculum_levels = FLOW_CURRICULUM_LEVELS
        promotion_thresholds = dict(FLOW_PROMOTION_THRESHOLDS)
    elif args.curriculum_kind == "hazard":
        curriculum_levels = HAZARD_CURRICULUM_LEVELS
        promotion_thresholds = dict(HAZARD_PROMOTION_THRESHOLDS)
    elif args.curriculum_kind == "hazard_flow":
        curriculum_levels = HAZARD_FLOW_CURRICULUM_LEVELS
        promotion_thresholds = dict(HAZARD_FLOW_PROMOTION_THRESHOLDS)
    else:
        curriculum_levels = LEGACY_CURRICULUM_LEVELS
        promotion_thresholds = {
            scenario: args.promotion_success_rate
            for scenario in curriculum_levels
        }
    default_run_name = (
        f"direct_{args.scenario}_{args.profile}_{args.observation_mode}_seed{args.seed}"
        if args.mode == "direct"
        else (
            f"selfdrivev2_{args.curriculum_kind}_{args.profile}_"
            f"{args.observation_mode}_seed{args.seed}"
        )
    )
    run_name = args.run_name or default_run_name
    settings = DQNSettings(
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        learning_starts=args.learning_starts,
        batch_size=args.batch_size,
        gamma=args.gamma,
        train_freq=args.train_freq,
        gradient_steps=args.gradient_steps,
        target_update_interval=args.target_update_interval,
        exploration_fraction=args.exploration_fraction,
        exploration_final_eps=args.exploration_final_eps,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    visualizer = None
    if args.visualize:
        first_scenario = (
            args.scenario if args.mode == "direct" else curriculum_levels[0]
        )
        visualizer = TrainingVisualizer(
            output_dir=args.training_output_dir,
            run_name=run_name,
            scenario=first_scenario,
            update_every_steps=args.visualization_update_steps,
            rolling_window=args.visualization_window,
            loss_window=args.loss_window,
            learning_starts=args.learning_starts,
        )

    validation_callback = None
    if args.mode == "direct" and not args.no_validation:
        validation_callback = SafetyEvalCallback(
            scenario=args.scenario,
            reward_profile=args.profile,
            observation_mode=args.observation_mode,
            output_dir=args.output_dir,
            run_name=run_name,
            eval_freq=args.validation_freq,
            episodes=args.validation_episodes,
            seed_start=args.validation_seed_start,
            target_success_rate=args.target_success_rate,
            stop_on_target=args.stop_on_target,
            qualification_scenario=args.scenario,
            verbose=1,
        )

    if args.mode == "direct":
        _model, report = train_direct(
            reward_profile=args.profile,
            scenario=args.scenario,
            total_steps=args.steps,
            seed=args.seed,
            output_dir=args.output_dir,
            run_name=run_name,
            observation_mode=args.observation_mode,
            settings=settings,
            resume_model=args.resume_model,
            replay_buffer=args.resume_replay_buffer,
            save_replay_buffer=args.save_replay_buffer,
            visualizer=visualizer,
            validation_callback=validation_callback,
        )
    else:
        _model, report = train_curriculum(
            reward_profile=args.profile,
            steps_per_level=args.steps_per_level,
            seed=args.seed,
            output_dir=args.output_dir,
            run_name=run_name,
            curriculum_levels=curriculum_levels,
            promotion_thresholds=promotion_thresholds,
            observation_mode=args.observation_mode,
            settings=settings,
            promotion_episodes=args.promotion_episodes,
            max_level_blocks=args.max_level_blocks,
            max_total_steps=args.max_total_steps,
            resume_model=args.resume_model,
            replay_buffer=args.resume_replay_buffer,
            save_replay_buffer=args.save_replay_buffer,
            visualizer=visualizer,
        )

    report["run_name"] = run_name
    report["reward_profile"] = args.profile
    report["observation_mode"] = args.observation_mode
    report["dqn_settings"] = asdict(settings)
    report["seed"] = args.seed
    report["created_at"] = datetime.now(timezone.utc).isoformat()
    if visualizer is not None:
        report["training_visualization"] = {
            "history_csv": str(visualizer.csv_path),
            "loss_csv": str(visualizer.loss_csv_path),
            "progress_png": str(visualizer.figure_path),
            "loss_png": str(visualizer.loss_figure_path),
            "rolling_window": args.visualization_window,
            "loss_window": args.loss_window,
            "update_every_steps": args.visualization_update_steps,
        }
    manifest = args.output_dir / f"{run_name}_manifest.json"
    manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Training manifest: {manifest}")


if __name__ == "__main__":
    main()
