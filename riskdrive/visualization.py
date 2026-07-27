"""Live and saved visualization of DQN training progress."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


def rolling_mean(values: Sequence[float], window: int) -> list[float]:
    """Return an inclusive rolling mean with a partial window at the start."""

    if window < 1:
        raise ValueError("window must be positive")
    return [
        float(fmean(values[max(0, index - window + 1) : index + 1]))
        for index in range(len(values))
    ]


class TrainingVisualizer(BaseCallback):
    """Collect episode metrics and periodically redraw a live training window.

    The callback reads ``episode_metrics`` emitted by :class:`RiskDriveWrapper`.
    It intentionally renders only at the configured update interval so visual
    feedback does not dominate training time.
    """

    FIELDNAMES = (
        "episode",
        "timesteps",
        "scenario",
        "return",
        "success",
        "collision",
        "average_speed_mps",
        "near_collisions",
        "unsafe_lane_changes",
        "hard_brakes",
    )

    def __init__(
        self,
        *,
        output_dir: str | Path,
        run_name: str,
        scenario: str,
        update_every_steps: int = 1_000,
        rolling_window: int = 50,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        if update_every_steps < 1:
            raise ValueError("update_every_steps must be positive")
        if rolling_window < 1:
            raise ValueError("rolling_window must be positive")

        self.output_dir = Path(output_dir)
        self.run_name = run_name
        self.scenario = scenario
        self.update_every_steps = update_every_steps
        self.rolling_window = rolling_window
        self.records: list[dict[str, Any]] = []
        self.csv_path = self.output_dir / f"{run_name}_history.csv"
        self.figure_path = self.output_dir / f"{run_name}_progress.png"
        self._figure: Any | None = None
        self._axes: Any | None = None
        self._last_draw_step = -update_every_steps

    def set_scenario(self, scenario: str) -> None:
        """Label future episodes with the current curriculum level."""

        self.scenario = scenario

    def _on_training_start(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            metrics = info.get("episode_metrics")
            if metrics is None:
                continue
            self.records.append(
                {
                    "episode": len(self.records) + 1,
                    "timesteps": int(self.num_timesteps),
                    "scenario": self.scenario,
                    "return": float(metrics["return"]),
                    "success": int(bool(metrics["success"])),
                    "collision": int(bool(metrics["collision"])),
                    "average_speed_mps": float(metrics["average_speed_mps"]),
                    "near_collisions": int(metrics["near_collisions"]),
                    "unsafe_lane_changes": int(metrics["unsafe_lane_changes"]),
                    "hard_brakes": int(metrics["hard_brakes"]),
                }
            )

        if self.num_timesteps - self._last_draw_step >= self.update_every_steps:
            self._save_and_draw()
            self._last_draw_step = self.num_timesteps
        return True

    def _on_training_end(self) -> None:
        self._save_and_draw()

    def _write_history(self) -> None:
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.FIELDNAMES)
            writer.writeheader()
            writer.writerows(self.records)

    def _current_frame(self) -> np.ndarray | None:
        try:
            frames = self.training_env.get_images()
        except (AttributeError, NotImplementedError):
            return None
        if not frames or frames[0] is None:
            return None
        return np.asarray(frames[0])

    def _setup_figure(self) -> None:
        if self._figure is not None:
            return
        plt.ion()
        self._figure, self._axes = plt.subplots(
            2,
            2,
            figsize=(13, 8),
            constrained_layout=True,
        )
        self._figure.canvas.manager.set_window_title(
            f"RiskDrive training: {self.run_name}"
        )

    def _save_and_draw(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._write_history()
        self._setup_figure()
        assert self._figure is not None
        assert self._axes is not None

        car_axis, reward_axis, outcome_axis, safety_axis = self._axes.flat
        for axis in self._axes.flat:
            axis.clear()

        frame = self._current_frame()
        if frame is None:
            car_axis.text(
                0.5,
                0.5,
                "Waiting for a simulator frame…",
                ha="center",
                va="center",
            )
        else:
            car_axis.imshow(frame)
        car_axis.set_title(f"Current training traffic — {self.scenario}")
        car_axis.axis("off")

        if not self.records:
            for axis, title in (
                (reward_axis, "Episode return"),
                (outcome_axis, "Rolling success and collision rate"),
                (safety_axis, "Rolling safety events"),
            ):
                axis.text(
                    0.5,
                    0.5,
                    "Waiting for the first completed episode…",
                    ha="center",
                    va="center",
                )
                axis.set_title(title)
        else:
            episodes = [int(record["episode"]) for record in self.records]
            returns = [float(record["return"]) for record in self.records]
            successes = [float(record["success"]) for record in self.records]
            collisions = [float(record["collision"]) for record in self.records]
            near_collisions = [
                float(record["near_collisions"]) for record in self.records
            ]
            hard_brakes = [float(record["hard_brakes"]) for record in self.records]

            reward_axis.plot(
                episodes,
                returns,
                marker="o",
                markersize=3,
                alpha=0.3,
                label="Episode",
            )
            reward_axis.plot(
                episodes,
                rolling_mean(returns, self.rolling_window),
                marker="o",
                markersize=3,
                linewidth=2,
                label=f"{self.rolling_window}-episode mean",
            )
            reward_axis.set_title("Episode return")
            reward_axis.set_xlabel("Episode")
            reward_axis.set_ylabel("Reward")
            reward_axis.legend()
            reward_axis.grid(alpha=0.25)

            outcome_axis.plot(
                episodes,
                rolling_mean(successes, self.rolling_window),
                marker="o",
                markersize=3,
                label="Success rate",
            )
            outcome_axis.plot(
                episodes,
                rolling_mean(collisions, self.rolling_window),
                marker="o",
                markersize=3,
                label="Collision rate",
            )
            outcome_axis.set_ylim(-0.02, 1.02)
            outcome_axis.set_title("Rolling outcomes")
            outcome_axis.set_xlabel("Episode")
            outcome_axis.set_ylabel("Rate")
            outcome_axis.legend()
            outcome_axis.grid(alpha=0.25)

            safety_axis.plot(
                episodes,
                rolling_mean(near_collisions, self.rolling_window),
                marker="o",
                markersize=3,
                label="Near-collisions",
            )
            safety_axis.plot(
                episodes,
                rolling_mean(hard_brakes, self.rolling_window),
                marker="o",
                markersize=3,
                label="Hard brakes",
            )
            safety_axis.set_title("Rolling safety events per episode")
            safety_axis.set_xlabel("Episode")
            safety_axis.set_ylabel("Count")
            safety_axis.legend()
            safety_axis.grid(alpha=0.25)

        self._figure.suptitle(
            f"RiskDrive training — {self.num_timesteps:,} steps, "
            f"{len(self.records):,} episodes"
        )
        self._figure.savefig(self.figure_path, dpi=150)
        self._figure.canvas.draw_idle()
        interactive_framework = getattr(
            self._figure.canvas,
            "required_interactive_framework",
            None,
        )
        if interactive_framework is not None:
            plt.pause(0.001)

    def finish(self) -> None:
        """Persist the final view and release the Matplotlib window."""

        self._save_and_draw()
        if self._figure is not None:
            plt.close(self._figure)
            self._figure = None
            self._axes = None
