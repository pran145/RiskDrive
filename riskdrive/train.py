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
    LEGACY_CURRICULUM_LEVELS,
    OBSERVATION_MODES,
    QUALIFICATION_CURRICULUM_LEVELS,
    QUALIFICATION_CURRICULUM_STRESS,
    QUALIFICATION_PROMOTION_THRESHOLDS,
    REWARD_PROFILES,
    SAFETY_CURRICULUM_LEVELS,
    SAFETY_CURRICULUM_STRESS,
    SAFETY_PROMOTION_THRESHOLDS,
    TRAFFIC_SCENARIOS,
)
from riskdrive.environment import make_env
from riskdrive.evaluation import evaluate_policy, summarize
from riskdrive.progress import TerminalProgressCallback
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
    randomize_background_traffic: bool = False,
    background_traffic_intensity: float = 1.0,
    maximum_safety_supervisor: bool = False,
) -> VecMonitor:
    def factory() -> Any:
        return make_env(
            scenario,
            reward_profile,
            render_mode=render_mode,
            render_camera=render_camera,
            observation_mode=observation_mode,
            randomize_background_traffic=randomize_background_traffic,
            background_traffic_intensity=background_traffic_intensity,
            maximum_safety_supervisor=maximum_safety_supervisor,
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


def combine_callbacks(*callbacks: BaseCallback | None) -> BaseCallback | None:
    active_callbacks = [callback for callback in callbacks if callback is not None]
    if not active_callbacks:
        return None
    if len(active_callbacks) == 1:
        return active_callbacks[0]
    return CallbackList(active_callbacks)


def meets_promotion_criteria(
    summary: dict[str, Any],
    target_success_rate: float,
    *,
    require_zero_collisions: bool = False,
    require_zero_gap_violations: bool = False,
    require_zero_unsafe_lane_changes: bool = False,
    require_zero_supervisor_interventions: bool = False,
    require_zero_dangerous_interventions: bool = False,
    max_supervisor_interventions_per_episode: float | None = None,
    require_ahead_and_rear_traffic: bool = False,
) -> bool:
    """Apply explicit held-out success and safety gates."""

    return (
        float(summary["success_rate"]) >= target_success_rate
        and (
            not require_zero_collisions
            or float(summary["collision_rate"]) == 0.0
        )
        and (
            not require_zero_gap_violations
            or float(summary["following_gap_violations_per_episode"]) == 0.0
        )
        and (
            not require_zero_unsafe_lane_changes
            or float(summary["unsafe_lane_changes_per_episode"]) == 0.0
        )
        and (
            not require_zero_supervisor_interventions
            or float(summary["shield_interventions_per_episode"]) == 0.0
        )
        and (
            not require_zero_dangerous_interventions
            or float(
                summary["dangerous_supervisor_interventions_per_episode"]
            )
            == 0.0
        )
        and (
            max_supervisor_interventions_per_episode is None
            or float(summary["shield_interventions_per_episode"])
            <= max_supervisor_interventions_per_episode
        )
        and (
            not require_ahead_and_rear_traffic
            or (
                float(summary["episodes_with_ahead_traffic_rate"]) == 1.0
                and float(summary["episodes_with_rear_traffic_rate"]) == 1.0
            )
        )
    )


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
    progress_callback: TerminalProgressCallback | None = None,
) -> tuple[DQN, dict[str, Any]]:
    env = vector_env(
        scenario,
        reward_profile,
        seed,
        render_mode="rgb_array" if visualizer else None,
        render_camera="roadside" if visualizer else "ego",
        observation_mode=observation_mode,
    )
    training_completed = False
    try:
        if visualizer is not None:
            visualizer.set_scenario(scenario)
        if progress_callback is not None:
            progress_callback.set_stage(
                level_index=1,
                level_count=1,
                scenario=scenario,
                block_index=1,
                block_count=1,
            )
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
            callback=combine_callbacks(
                visualizer,
                validation_callback,
                progress_callback,
            ),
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
        training_completed = True
        return model, report
    finally:
        if progress_callback is not None:
            progress_callback.finish(
                "training complete" if training_completed else "training interrupted"
            )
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
    curriculum_intensities: dict[str, float] | None,
    curriculum_level_offset: int,
    observation_mode: str,
    settings: DQNSettings,
    promotion_episodes: int,
    max_level_blocks: int,
    max_total_steps: int,
    resume_model: Path | None = None,
    replay_buffer: Path | None = None,
    save_replay_buffer: bool = False,
    visualizer: TrainingVisualizer | None = None,
    progress_callback: TerminalProgressCallback | None = None,
    randomize_background_traffic: bool = False,
    maximum_safety_supervisor: bool = False,
    require_zero_collisions: bool = False,
    require_zero_gap_violations: bool = False,
    require_zero_unsafe_lane_changes: bool = False,
    require_zero_supervisor_interventions: bool = False,
    require_zero_dangerous_interventions: bool = False,
    max_supervisor_interventions_per_episode: float | None = None,
    require_ahead_and_rear_traffic: bool = False,
    continue_on_promotion_failure: bool = False,
    train_full_level_budget: bool = False,
) -> tuple[DQN, dict[str, Any]]:
    model: DQN | None = None
    active_env: VecMonitor | None = None
    history: list[dict[str, Any]] = []
    total_training_steps = 0
    budget_exhausted = False
    progress_status = "training interrupted"

    try:
        for level_index, scenario in enumerate(curriculum_levels):
            absolute_level_index = curriculum_level_offset + level_index
            traffic_intensity = (
                curriculum_intensities.get(scenario, 1.0)
                if curriculum_intensities
                else 1.0
            )
            if visualizer is not None:
                visualizer.set_scenario(scenario)
            next_env = vector_env(
                scenario,
                reward_profile,
                seed + absolute_level_index,
                render_mode="rgb_array" if visualizer else None,
                render_camera="roadside" if visualizer else "ego",
                observation_mode=observation_mode,
                randomize_background_traffic=randomize_background_traffic,
                background_traffic_intensity=traffic_intensity,
                maximum_safety_supervisor=maximum_safety_supervisor,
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
            checkpoint = (
                output_dir / f"{run_name}_{absolute_level_index}_{scenario}"
            )
            for block in range(1, max_level_blocks + 1):
                if total_training_steps + steps_per_level > max_total_steps:
                    budget_exhausted = True
                    break
                if progress_callback is not None:
                    progress_callback.set_stage(
                        level_index=absolute_level_index + 1,
                        level_count=curriculum_level_offset
                        + len(curriculum_levels),
                        scenario=scenario,
                        block_index=block,
                        block_count=max_level_blocks,
                    )
                model.learn(
                    total_timesteps=steps_per_level,
                    reset_num_timesteps=False,
                    progress_bar=False,
                    callback=combine_callbacks(
                        visualizer,
                        progress_callback,
                    ),
                )
                total_training_steps += steps_per_level
                block_checkpoint = checkpoint.with_name(f"{checkpoint.name}_block{block}")
                model.save(block_checkpoint)

                evaluation = evaluate_policy(
                    SB3Policy(model),
                    scenario=scenario,
                    reward_profile=reward_profile,
                    seeds=range(
                        20_000 + absolute_level_index * 1_000,
                        20_000
                        + absolute_level_index * 1_000
                        + promotion_episodes,
                    ),
                    observation_mode=observation_mode,
                    randomize_background_traffic=randomize_background_traffic,
                    background_traffic_intensity=traffic_intensity,
                    maximum_safety_supervisor=maximum_safety_supervisor,
                )
                level_summary = summarize(evaluation)
                attempt_promoted = meets_promotion_criteria(
                    level_summary,
                    promotion_success_rate,
                    require_zero_collisions=require_zero_collisions,
                    require_zero_gap_violations=require_zero_gap_violations,
                    require_zero_unsafe_lane_changes=require_zero_unsafe_lane_changes,
                    require_zero_supervisor_interventions=(
                        require_zero_supervisor_interventions
                    ),
                    require_zero_dangerous_interventions=(
                        require_zero_dangerous_interventions
                    ),
                    max_supervisor_interventions_per_episode=(
                        max_supervisor_interventions_per_episode
                    ),
                    require_ahead_and_rear_traffic=(
                        require_ahead_and_rear_traffic
                    ),
                )
                promoted = promoted or attempt_promoted
                attempts.append(
                    {
                        "block": block,
                        "checkpoint": f"{block_checkpoint}.zip",
                        "evaluation": level_summary,
                        "target_success_rate": promotion_success_rate,
                        "traffic_stress_multiplier": traffic_intensity,
                        "promotion_passed": attempt_promoted,
                    }
                )
                if attempt_promoted and not train_full_level_budget:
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
                    -float(
                        attempt["evaluation"][
                            "following_gap_violations_per_episode"
                        ]
                    ),
                    -float(
                        attempt["evaluation"][
                            "unsafe_lane_changes_per_episode"
                        ]
                    ),
                    -float(
                        attempt["evaluation"][
                            "dangerous_supervisor_interventions_per_episode"
                        ]
                    ),
                    -float(
                        attempt["evaluation"]["shield_interventions_per_episode"]
                    ),
                    float(attempt["evaluation"]["success_rate"]),
                    float(attempt["evaluation"]["average_return"]),
                ),
            )
            history.append(
                {
                    "level": absolute_level_index,
                    "scenario": scenario,
                    "vehicles_count": TRAFFIC_SCENARIOS[scenario].vehicles_count,
                    "traffic_stress_multiplier": traffic_intensity,
                    "checkpoint": f"{checkpoint}.zip",
                    "promoted": promoted,
                    "continued_despite_failed_gate": (
                        not promoted and continue_on_promotion_failure
                    ),
                    "trained_full_level_budget": train_full_level_budget,
                    "target_success_rate": promotion_success_rate,
                    "training_steps": steps_per_level * len(attempts),
                    "best_checkpoint": best_attempt["checkpoint"],
                    "best_evaluation": best_attempt["evaluation"],
                    "attempts": attempts,
                }
            )
            if train_full_level_budget or (
                not promoted and continue_on_promotion_failure
            ):
                # Carry the safest checkpoint forward while retaining the
                # accumulated replay buffer from this level.
                model.set_parameters(best_attempt["checkpoint"])
            if not promoted and not continue_on_promotion_failure:
                break

        assert model is not None
        budget_exhausted = budget_exhausted or total_training_steps >= max_total_steps
        final_path = output_dir / run_name
        model.save(final_path)
        best_model_path = output_dir / f"{run_name}_best.zip"
        shutil.copy2(history[-1]["best_checkpoint"], best_model_path)
        reached_final_level = len(history) == len(curriculum_levels)
        completed_all_levels = reached_final_level and all(
            level["promoted"] for level in history
        )
        final_evaluation = history[-1]["best_evaluation"]
        safety_gates = {
            "zero_collisions": require_zero_collisions,
            "zero_following_gap_violations": require_zero_gap_violations,
            "zero_unsafe_lane_changes": require_zero_unsafe_lane_changes,
            "zero_supervisor_interventions": (
                require_zero_supervisor_interventions
            ),
            "zero_dangerous_supervisor_interventions": (
                require_zero_dangerous_interventions
            ),
            "maximum_supervisor_interventions_per_episode": (
                max_supervisor_interventions_per_episode
            ),
            "requires_ahead_and_rear_traffic": (
                require_ahead_and_rear_traffic
            ),
        }
        final_gate_passed = meets_promotion_criteria(
            final_evaluation,
            promotion_thresholds[curriculum_levels[-1]],
            require_zero_collisions=require_zero_collisions,
            require_zero_gap_violations=require_zero_gap_violations,
            require_zero_unsafe_lane_changes=require_zero_unsafe_lane_changes,
            require_zero_supervisor_interventions=(
                require_zero_supervisor_interventions
            ),
            require_zero_dangerous_interventions=(
                require_zero_dangerous_interventions
            ),
            max_supervisor_interventions_per_episode=(
                max_supervisor_interventions_per_episode
            ),
            require_ahead_and_rear_traffic=(
                require_ahead_and_rear_traffic
            ),
        )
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
            "reached_final_level": reached_final_level,
            "continued_on_promotion_failure": continue_on_promotion_failure,
            "trained_full_level_budget": train_full_level_budget,
            "randomized_background_traffic": randomize_background_traffic,
            "maximum_safety_supervisor": maximum_safety_supervisor,
            "safety_promotion_gates": safety_gates,
            "curriculum_intensities": curriculum_intensities or {},
            "target_success_rate": promotion_thresholds[curriculum_levels[-1]],
            "observed_target_achieved": completed_all_levels
            and final_gate_passed,
            "confidence_target_achieved": completed_all_levels
            and final_gate_passed
            and float(final_evaluation["success_rate_wilson_95_lower"])
            >= promotion_thresholds[curriculum_levels[-1]],
            "levels": history,
        }
        if save_replay_buffer:
            replay_path = output_dir / f"{run_name}_replay_buffer.pkl"
            model.save_replay_buffer(replay_path)
            report["replay_buffer"] = str(replay_path)
        if completed_all_levels:
            progress_status = "all curriculum levels passed"
        elif reached_final_level:
            progress_status = "final level reached; safety gates not all passed"
        elif budget_exhausted:
            progress_status = "step budget reached"
        else:
            progress_status = "stopped at safety promotion gate"
        return model, report
    finally:
        if progress_callback is not None:
            progress_callback.finish(progress_status)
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
        choices=("qualification", "safety", "flow", "legacy"),
        default="safety",
        help=(
            "Qualification uses exact 1x–5x stages; safety includes additional "
            "1.5x and 2.5x transitions."
        ),
    )
    parser.add_argument(
        "--start-level",
        type=int,
        default=1,
        help=(
            "One-based curriculum level to start from. Values above 1 require "
            "--resume-model."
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
    parser.add_argument(
        "--continue-on-promotion-failure",
        action="store_true",
        help=(
            "Continue through later curriculum levels after a failed gate. "
            "Failures remain recorded and the run is not marked qualified."
        ),
    )
    parser.add_argument(
        "--train-full-level-budget",
        action="store_true",
        help=(
            "Train every configured block at each level even after an early "
            "promotion pass."
        ),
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
    parser.add_argument(
        "--progress-update-seconds",
        type=float,
        default=1.0,
        help="Minimum time between terminal progress-bar updates.",
    )
    parser.add_argument(
        "--no-progress-bar",
        action="store_true",
        help="Disable the terminal step, stage, elapsed-time, and ETA display.",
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
    if args.progress_update_seconds <= 0:
        raise SystemExit("--progress-update-seconds must be positive.")
    if args.mode == "curriculum" and args.max_total_steps < args.steps_per_level:
        raise SystemExit("--max-total-steps must allow at least one curriculum block.")
    if args.resume_replay_buffer is not None and args.resume_model is None:
        raise SystemExit("--resume-replay-buffer requires --resume-model.")

    if args.curriculum_kind == "qualification":
        curriculum_levels = QUALIFICATION_CURRICULUM_LEVELS
        promotion_thresholds = dict(QUALIFICATION_PROMOTION_THRESHOLDS)
        curriculum_intensities = dict(QUALIFICATION_CURRICULUM_STRESS)
        maximum_safety_options = {
            "randomize_background_traffic": True,
            "maximum_safety_supervisor": True,
            "require_zero_collisions": True,
            "require_zero_gap_violations": True,
            "require_zero_unsafe_lane_changes": True,
            "require_zero_dangerous_interventions": True,
            "max_supervisor_interventions_per_episode": 0.05,
            "require_ahead_and_rear_traffic": True,
        }
    elif args.curriculum_kind == "safety":
        curriculum_levels = SAFETY_CURRICULUM_LEVELS
        promotion_thresholds = dict(SAFETY_PROMOTION_THRESHOLDS)
        curriculum_intensities: dict[str, float] | None = dict(
            SAFETY_CURRICULUM_STRESS
        )
        maximum_safety_options = {
            "randomize_background_traffic": True,
            "maximum_safety_supervisor": True,
            "require_zero_collisions": True,
            "require_zero_gap_violations": True,
            "require_zero_unsafe_lane_changes": True,
            "require_zero_dangerous_interventions": True,
            "max_supervisor_interventions_per_episode": 0.05,
            "require_ahead_and_rear_traffic": True,
        }
    elif args.curriculum_kind == "flow":
        curriculum_levels = FLOW_CURRICULUM_LEVELS
        promotion_thresholds = dict(FLOW_PROMOTION_THRESHOLDS)
        curriculum_intensities = None
        maximum_safety_options = {}
    else:
        curriculum_levels = LEGACY_CURRICULUM_LEVELS
        promotion_thresholds = {
            scenario: args.promotion_success_rate
            for scenario in curriculum_levels
        }
        curriculum_intensities = None
        maximum_safety_options = {}
    curriculum_level_count = len(curriculum_levels)
    if args.mode == "direct" and args.start_level != 1:
        raise SystemExit("--start-level is available only in curriculum mode.")
    if args.mode == "curriculum":
        if not 1 <= args.start_level <= curriculum_level_count:
            raise SystemExit(
                f"--start-level must be between 1 and {curriculum_level_count} "
                f"for the {args.curriculum_kind} curriculum."
            )
        if args.start_level > 1 and args.resume_model is None:
            raise SystemExit("--start-level above 1 requires --resume-model.")
        curriculum_level_offset = args.start_level - 1
        curriculum_levels = curriculum_levels[curriculum_level_offset:]
    else:
        curriculum_level_offset = 0
    default_run_name = (
        f"direct_{args.scenario}_{args.profile}_{args.observation_mode}_seed{args.seed}"
        if args.mode == "direct"
        else (
            f"selfdrivev3_{args.curriculum_kind}_{args.profile}_"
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
    progress_callback = TerminalProgressCallback(
        total_steps=(
            args.steps if args.mode == "direct" else args.max_total_steps
        ),
        update_seconds=args.progress_update_seconds,
        enabled=not args.no_progress_bar,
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
            progress_callback=progress_callback,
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
            curriculum_intensities=curriculum_intensities,
            curriculum_level_offset=curriculum_level_offset,
            observation_mode=args.observation_mode,
            settings=settings,
            promotion_episodes=args.promotion_episodes,
            max_level_blocks=args.max_level_blocks,
            max_total_steps=args.max_total_steps,
            resume_model=args.resume_model,
            replay_buffer=args.resume_replay_buffer,
            save_replay_buffer=args.save_replay_buffer,
            visualizer=visualizer,
            progress_callback=progress_callback,
            continue_on_promotion_failure=args.continue_on_promotion_failure,
            train_full_level_budget=args.train_full_level_budget,
            **maximum_safety_options,
        )

    report["run_name"] = run_name
    report["reward_profile"] = args.profile
    report["observation_mode"] = args.observation_mode
    report["curriculum_kind"] = (
        args.curriculum_kind if args.mode == "curriculum" else None
    )
    report["curriculum_start_level"] = (
        args.start_level if args.mode == "curriculum" else None
    )
    report["dqn_settings"] = asdict(settings)
    report["seed"] = args.seed
    report["terminal_progress_bar"] = not args.no_progress_bar
    report["continue_on_promotion_failure"] = (
        args.continue_on_promotion_failure
    )
    report["train_full_level_budget"] = args.train_full_level_budget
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
