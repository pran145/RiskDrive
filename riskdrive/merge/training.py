"""Independent DQN training and evaluation for the merge scenario."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from riskdrive.merge.baseline import MergeRuleBasedPolicy
from riskdrive.merge.control import MergePhase
from riskdrive.merge.environment import MergeTrafficEnv
from riskdrive.merge.observation import MergeObservationType
from riskdrive.merge.traffic import (
    MERGE_CURRICULUM_LEVELS,
    MERGE_TRAFFIC_LEVELS,
)


@dataclass(frozen=True)
class MergeDQNSettings:
    """Small, reproducible DQN configuration for the new 34-value state."""

    learning_rate: float = 1e-4
    buffer_size: int = 50_000
    learning_starts: int = 1_000
    batch_size: int = 64
    gamma: float = 0.99
    train_freq: int = 4
    gradient_steps: int = 1
    target_update_interval: int = 1_000
    exploration_fraction: float = 0.5
    exploration_final_eps: float = 0.05
    network_width: int = 128


@dataclass(frozen=True)
class MergeTrainingResult:
    """Files and core metadata produced by one isolated training run."""

    traffic_level: str
    seed: int
    requested_steps: int
    completed_steps: int
    demonstration_episodes: int
    demonstration_transitions: int
    demonstration_successes: int
    model_path: Path
    report_path: Path


@dataclass(frozen=True)
class MergeLearnedEpisodeResult:
    """Outcome of one deterministic learned-policy replay."""

    traffic_level: str
    seed: int
    success: bool
    crashed: bool
    final_phase: str
    steps: int
    episode_return: float


@dataclass(frozen=True)
class MergeLearnedSummary:
    """Aggregate learned-policy metrics for one traffic level."""

    traffic_level: str
    episodes: int
    successes: int
    crashes: int
    success_rate: float
    collision_rate: float
    mean_return: float


@dataclass(frozen=True)
class MergeDemonstrationSummary:
    """Rule-generated current-state transitions inserted before learning."""

    episodes: int
    transitions: int
    successes: int
    crashes: int


def make_merge_vector_env(
    traffic_level: str,
    seed: int,
) -> VecMonitor:
    """Create one reward-enabled vector environment for the new learner."""

    if traffic_level not in MERGE_TRAFFIC_LEVELS:
        options = ", ".join(MERGE_TRAFFIC_LEVELS)
        raise ValueError(
            f"Unknown merge traffic level {traffic_level!r}; choose {options}."
        )

    def factory() -> MergeTrafficEnv:
        return MergeTrafficEnv(
            {
                "traffic_level": traffic_level,
                "training_reward_enabled": True,
                "duration": 45,
            }
        )

    env = VecMonitor(DummyVecEnv([factory]))
    env.seed(seed)
    return env


def build_merge_dqn(
    env: VecMonitor,
    *,
    seed: int,
    settings: MergeDQNSettings | None = None,
    verbose: int = 0,
) -> DQN:
    """Build a fresh model without importing any legacy RiskDrive agent."""

    config = settings or MergeDQNSettings()
    return DQN(
        "MlpPolicy",
        env,
        learning_rate=config.learning_rate,
        buffer_size=config.buffer_size,
        learning_starts=config.learning_starts,
        batch_size=config.batch_size,
        gamma=config.gamma,
        train_freq=config.train_freq,
        gradient_steps=config.gradient_steps,
        target_update_interval=config.target_update_interval,
        exploration_fraction=config.exploration_fraction,
        exploration_final_eps=config.exploration_final_eps,
        policy_kwargs={
            "net_arch": [
                config.network_width,
                config.network_width,
            ]
        },
        seed=seed,
        verbose=verbose,
        device="auto",
    )


def prefill_merge_replay(
    model: DQN,
    *,
    traffic_level: str,
    seeds: Iterable[int],
) -> MergeDemonstrationSummary:
    """Add legal baseline trajectories without updating DQN parameters."""

    replay_buffer = model.replay_buffer
    if replay_buffer is None:
        raise RuntimeError("DQN replay buffer is unavailable.")

    driver = MergeRuleBasedPolicy()
    episodes = transitions = successes = crashes = 0
    for seed in seeds:
        env = MergeTrafficEnv(
            {
                "traffic_level": traffic_level,
                "training_reward_enabled": True,
                "duration": 45,
            }
        )
        try:
            observation, _info = env.reset(seed=seed)
            episodes += 1
            while True:
                observation_type = env.observation_type
                if not isinstance(
                    observation_type,
                    MergeObservationType,
                ):
                    raise RuntimeError(
                        "Merge demonstration requires merge observation."
                    )
                snapshot = observation_type.last_snapshot
                if snapshot is None:
                    raise RuntimeError("Merge observation is unavailable.")
                action_name = driver.decide(snapshot)
                action = env.action_type.actions_indexes[action_name]
                (
                    next_observation,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = env.step(action)
                done = terminated or truncated
                replay_buffer.add(
                    observation[np.newaxis, :],
                    next_observation[np.newaxis, :],
                    np.asarray([action]),
                    np.asarray([reward], dtype=np.float32),
                    np.asarray([done]),
                    [info],
                )
                transitions += 1
                observation = next_observation
                if done:
                    break
            success = (
                env.merge_controller.phase is MergePhase.COMPLETE
                and not bool(env.vehicle.crashed)
            )
            successes += int(success)
            crashes += int(bool(env.vehicle.crashed))
        finally:
            env.close()
    return MergeDemonstrationSummary(
        episodes=episodes,
        transitions=transitions,
        successes=successes,
        crashes=crashes,
    )


def train_merge_dqn(
    *,
    traffic_level: str,
    total_steps: int,
    seed: int,
    output_dir: Path,
    run_name: str,
    settings: MergeDQNSettings | None = None,
    demonstration_episodes: int = 20,
    verbose: int = 0,
) -> tuple[DQN, MergeTrainingResult]:
    """Train and save a brand-new merge model plus a JSON manifest."""

    if total_steps <= 0:
        raise ValueError("total_steps must be positive.")
    if not run_name:
        raise ValueError("run_name must not be empty.")
    if demonstration_episodes < 0:
        raise ValueError("demonstration_episodes must not be negative.")

    config = settings or MergeDQNSettings()
    output_dir.mkdir(parents=True, exist_ok=True)
    env = make_merge_vector_env(traffic_level, seed)
    try:
        model = build_merge_dqn(
            env,
            seed=seed,
            settings=config,
            verbose=verbose,
        )
        demonstrations = prefill_merge_replay(
            model,
            traffic_level=traffic_level,
            seeds=range(
                seed + 1_000,
                seed + 1_000 + demonstration_episodes,
            ),
        )
        model.learn(
            total_timesteps=total_steps,
            reset_num_timesteps=True,
            progress_bar=False,
        )
        model_prefix = output_dir / run_name
        model.save(model_prefix)
        model_path = model_prefix.with_suffix(".zip")
        report_path = output_dir / f"{run_name}.json"
        report: dict[str, Any] = {
            "pipeline": "isolated_merge_dqn",
            "traffic_level": traffic_level,
            "seed": seed,
            "requested_steps": total_steps,
            "completed_steps": int(model.num_timesteps),
            "observation_shape": list(model.observation_space.shape),
            "action_count": int(model.action_space.n),
            "training_reward_enabled": True,
            "demonstrations": asdict(demonstrations),
            "settings": asdict(config),
            "model_path": str(model_path),
        }
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        result = MergeTrainingResult(
            traffic_level=traffic_level,
            seed=seed,
            requested_steps=total_steps,
            completed_steps=int(model.num_timesteps),
            demonstration_episodes=demonstrations.episodes,
            demonstration_transitions=demonstrations.transitions,
            demonstration_successes=demonstrations.successes,
            model_path=model_path,
            report_path=report_path,
        )
        return model, result
    finally:
        env.close()


def run_learned_merge_episode(
    model: DQN,
    *,
    traffic_level: str,
    seed: int,
) -> MergeLearnedEpisodeResult:
    """Evaluate one deterministic episode without updating the model."""

    env = MergeTrafficEnv(
        {
            "traffic_level": traffic_level,
            "training_reward_enabled": True,
            "duration": 45,
        }
    )
    try:
        observation, _info = env.reset(seed=seed)
        episode_return = 0.0
        steps = 0
        while True:
            action, _state = model.predict(
                observation,
                deterministic=True,
            )
            observation, reward, terminated, truncated, _info = env.step(
                int(action)
            )
            episode_return += float(reward)
            steps += 1
            if terminated or truncated:
                break
        phase = env.merge_controller.phase
        return MergeLearnedEpisodeResult(
            traffic_level=traffic_level,
            seed=seed,
            success=phase is MergePhase.COMPLETE
            and not bool(env.vehicle.crashed),
            crashed=bool(env.vehicle.crashed),
            final_phase=phase.value,
            steps=steps,
            episode_return=episode_return,
        )
    finally:
        env.close()


def evaluate_merge_dqn(
    model: DQN,
    *,
    seeds: Iterable[int],
    traffic_levels: Iterable[str] = MERGE_CURRICULUM_LEVELS,
) -> tuple[
    tuple[MergeLearnedEpisodeResult, ...],
    tuple[MergeLearnedSummary, ...],
]:
    """Evaluate deterministic behavior across levels and fixed seeds."""

    seed_values = tuple(seeds)
    level_values = tuple(traffic_levels)
    results = tuple(
        run_learned_merge_episode(
            model,
            traffic_level=level,
            seed=seed,
        )
        for level in level_values
        for seed in seed_values
    )
    summaries = []
    for level in level_values:
        level_results = tuple(
            result for result in results if result.traffic_level == level
        )
        episodes = len(level_results)
        successes = sum(result.success for result in level_results)
        crashes = sum(result.crashed for result in level_results)
        total_return = sum(
            result.episode_return for result in level_results
        )
        summaries.append(
            MergeLearnedSummary(
                traffic_level=level,
                episodes=episodes,
                successes=successes,
                crashes=crashes,
                success_rate=successes / episodes if episodes else 0.0,
                collision_rate=crashes / episodes if episodes else 0.0,
                mean_return=total_return / episodes if episodes else 0.0,
            )
        )
    return results, tuple(summaries)


def save_merge_evaluation(
    *,
    results: Iterable[MergeLearnedEpisodeResult],
    summaries: Iterable[MergeLearnedSummary],
    output_path: Path,
    model_path: Path,
) -> Path:
    """Persist deterministic replay outcomes separately from the model."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "pipeline": "isolated_merge_dqn_evaluation",
        "model_path": str(model_path),
        "summaries": [asdict(summary) for summary in summaries],
        "episodes": [asdict(result) for result in results],
    }
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return output_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the isolated RiskDrive on-ramp merge DQN."
    )
    parser.add_argument(
        "--traffic-level",
        choices=tuple(MERGE_TRAFFIC_LEVELS),
        default="merge_easy",
    )
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/merge"),
    )
    parser.add_argument("--run-name", default="merge_dqn")
    parser.add_argument("--demonstration-episodes", type=int, default=20)
    parser.add_argument("--eval-seeds", type=int, default=5)
    return parser


def main() -> None:
    args = _parser().parse_args()
    model, training = train_merge_dqn(
        traffic_level=args.traffic_level,
        total_steps=args.steps,
        seed=args.seed,
        output_dir=args.output_dir,
        run_name=args.run_name,
        demonstration_episodes=args.demonstration_episodes,
        verbose=1,
    )
    results, summaries = evaluate_merge_dqn(
        model,
        seeds=range(args.eval_seeds),
        traffic_levels=(args.traffic_level,),
    )
    evaluation_path = save_merge_evaluation(
        results=results,
        summaries=summaries,
        output_path=(
            args.output_dir / f"{args.run_name}_evaluation.json"
        ),
        model_path=training.model_path,
    )
    output = {
        "training": {
            **asdict(training),
            "model_path": str(training.model_path),
            "report_path": str(training.report_path),
        },
        "evaluation": [asdict(summary) for summary in summaries],
        "evaluation_path": str(evaluation_path),
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
