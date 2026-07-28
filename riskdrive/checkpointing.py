"""Safety-focused validation and best-checkpoint selection during training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stable_baselines3.common.callbacks import BaseCallback

from riskdrive.agents import SB3Policy
from riskdrive.evaluation import evaluate_policy, summarize


class SafetyEvalCallback(BaseCallback):
    """Evaluate on fixed unseen seeds and retain the safest learned policy."""

    def __init__(
        self,
        *,
        scenario: str,
        reward_profile: str,
        observation_mode: str,
        output_dir: str | Path,
        run_name: str,
        eval_freq: int = 25_000,
        episodes: int = 100,
        seed_start: int = 30_000,
        target_success_rate: float = 0.95,
        safety_shield: bool = False,
        stop_on_target: bool = False,
        qualification_scenario: str | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        if eval_freq < 1:
            raise ValueError("eval_freq must be positive")
        if episodes < 1:
            raise ValueError("episodes must be positive")
        if not 0 <= target_success_rate <= 1:
            raise ValueError("target_success_rate must be between 0 and 1")

        self.scenario = scenario
        self.reward_profile = reward_profile
        self.observation_mode = observation_mode
        self.output_dir = Path(output_dir)
        self.run_name = run_name
        self.eval_freq = eval_freq
        self.episodes = episodes
        self.seed_start = seed_start
        self.target_success_rate = target_success_rate
        self.safety_shield = safety_shield
        self.stop_on_target = stop_on_target
        self.qualification_scenario = qualification_scenario or scenario
        self.best_model_path = self.output_dir / f"{run_name}_best"
        self.report_path = self.output_dir / f"{run_name}_validation.json"
        self.history: list[dict[str, Any]] = []
        self.best_summary: dict[str, Any] | None = None
        self.target_achieved = False
        self.confidence_target_achieved = False
        self._best_rank: tuple[float, ...] | None = None
        self._last_eval_step = -1

    def set_scenario(self, scenario: str) -> None:
        self.scenario = scenario

    def _on_training_start(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _rank(summary: dict[str, Any]) -> tuple[float, ...]:
        return (
            -float(summary["collision_rate"]),
            float(summary["success_rate"]),
            -float(summary["near_collisions_per_episode"]),
            float(summary["average_return"]),
        )

    def _evaluate(self) -> bool:
        results = evaluate_policy(
            SB3Policy(self.model),
            scenario=self.scenario,
            reward_profile=self.reward_profile,
            seeds=range(self.seed_start, self.seed_start + self.episodes),
            observation_mode=self.observation_mode,
            safety_shield=self.safety_shield,
        )
        summary = summarize(results)
        qualifying_scenario = self.scenario == self.qualification_scenario
        observed_target = (
            qualifying_scenario
            and float(summary["success_rate"]) >= self.target_success_rate
        )
        confidence_target = (
            qualifying_scenario
            and float(summary["success_rate_wilson_95_lower"])
            >= self.target_success_rate
        )
        record = {
            "timesteps": int(self.num_timesteps),
            "scenario": self.scenario,
            "summary": summary,
            "target_success_rate": self.target_success_rate,
            "observed_target_achieved": observed_target,
            "confidence_target_achieved": confidence_target,
        }
        self.history.append(record)
        self._last_eval_step = int(self.num_timesteps)

        rank = self._rank(summary)
        if self._best_rank is None or rank > self._best_rank:
            self._best_rank = rank
            self.best_summary = summary
            self.model.save(self.best_model_path)

        self.target_achieved = self.target_achieved or observed_target
        self.confidence_target_achieved = (
            self.confidence_target_achieved or confidence_target
        )
        report = {
            "run_name": self.run_name,
            "best_model": f"{self.best_model_path}.zip",
            "best_summary": self.best_summary,
            "target_success_rate": self.target_success_rate,
            "observed_target_achieved": self.target_achieved,
            "confidence_target_achieved": self.confidence_target_achieved,
            "validation_seed_start": self.seed_start,
            "validation_episodes": self.episodes,
            "safety_shield": self.safety_shield,
            "history": self.history,
        }
        self.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if self.verbose:
            print(
                "Validation at "
                f"{self.num_timesteps:,} steps: "
                f"{summary['success_rate']:.1%} success, "
                f"{summary['collision_rate']:.1%} collision"
            )
        return not (self.stop_on_target and observed_target)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq != 0:
            return True
        return self._evaluate()

    def _on_training_end(self) -> None:
        if self._last_eval_step != self.num_timesteps:
            self._evaluate()

    def report(self) -> dict[str, Any]:
        return {
            "best_model": f"{self.best_model_path}.zip",
            "validation_report": str(self.report_path),
            "best_summary": self.best_summary,
            "target_success_rate": self.target_success_rate,
            "observed_target_achieved": self.target_achieved,
            "confidence_target_achieved": self.confidence_target_achieved,
        }
