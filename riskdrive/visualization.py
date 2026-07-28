"""Live and saved visualization of DQN training progress."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


def rolling_mean(values: Sequence[float], window: int) -> list[float]:
    """Return an inclusive rolling mean with a partial window at the start."""

    if window < 1:
        raise ValueError("window must be positive")
    means: list[float] = []
    running_total = 0.0
    for index, value in enumerate(values):
        running_total += float(value)
        if index >= window:
            running_total -= float(values[index - window])
        means.append(running_total / min(index + 1, window))
    return means


class TrainingVisualizer(BaseCallback):
    """Collect episode metrics and DQN loss, then redraw a live training window.

    The callback reads ``episode_metrics`` emitted by :class:`RiskDriveWrapper`.
    It also reads Stable-Baselines3's ``train/loss`` logger value after each
    DQN optimizer update.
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
        "hazard_collision",
        "safe_hazard_stops",
        "emergency_hazard_escapes",
    )
    LOSS_FIELDNAMES = (
        "timesteps",
        "optimizer_updates",
        "scenario",
        "loss",
    )

    def __init__(
        self,
        *,
        output_dir: str | Path,
        run_name: str,
        scenario: str,
        update_every_steps: int = 1_000,
        rolling_window: int = 50,
        loss_window: int = 100,
        learning_starts: int = 1_000,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        if update_every_steps < 1:
            raise ValueError("update_every_steps must be positive")
        if rolling_window < 1:
            raise ValueError("rolling_window must be positive")
        if loss_window < 1:
            raise ValueError("loss_window must be positive")
        if learning_starts < 0:
            raise ValueError("learning_starts cannot be negative")

        self.output_dir = Path(output_dir)
        self.run_name = run_name
        self.scenario = scenario
        self.update_every_steps = update_every_steps
        self.rolling_window = rolling_window
        self.loss_window = loss_window
        self.learning_starts = learning_starts
        self.records: list[dict[str, Any]] = []
        self.loss_records: list[dict[str, Any]] = []
        self.csv_path = self.output_dir / f"{run_name}_history.csv"
        self.loss_csv_path = self.output_dir / f"{run_name}_loss.csv"
        self.figure_path = self.output_dir / f"{run_name}_progress.png"
        self.loss_figure_path = self.output_dir / f"{run_name}_loss.png"
        self._figure: Any | None = None
        self._axes: Any | None = None
        self._last_draw_step = -update_every_steps
        self._last_loss_update = -1

    def set_scenario(self, scenario: str) -> None:
        """Label future episodes with the current curriculum level."""

        self.scenario = scenario

    def _on_training_start(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        self._record_loss()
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
                    "hazard_collision": int(
                        bool(metrics["hazard_collision"])
                    ),
                    "safe_hazard_stops": int(metrics["safe_hazard_stops"]),
                    "emergency_hazard_escapes": int(
                        metrics["emergency_hazard_escapes"]
                    ),
                }
            )

        if self.num_timesteps - self._last_draw_step >= self.update_every_steps:
            self._save_and_draw()
            self._last_draw_step = self.num_timesteps
        return True

    def _on_training_end(self) -> None:
        self._record_loss()
        self._save_and_draw()

    def _record_loss(self) -> None:
        """Record a new SB3 DQN optimizer loss without duplicating updates."""

        model = getattr(self, "model", None)
        logger = getattr(model, "logger", None)
        logged_values = getattr(logger, "name_to_value", {})
        loss = logged_values.get("train/loss")
        optimizer_updates = int(getattr(model, "_n_updates", 0))
        if loss is None or optimizer_updates == self._last_loss_update:
            return

        numeric_loss = float(loss)
        if not np.isfinite(numeric_loss):
            return
        self.loss_records.append(
            {
                "timesteps": int(self.num_timesteps),
                "optimizer_updates": optimizer_updates,
                "scenario": self.scenario,
                "loss": numeric_loss,
            }
        )
        self._last_loss_update = optimizer_updates

    def _write_history(self) -> None:
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.FIELDNAMES)
            writer.writeheader()
            writer.writerows(self.records)
        with self.loss_csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.LOSS_FIELDNAMES)
            writer.writeheader()
            writer.writerows(self.loss_records)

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
        self._figure = plt.figure(figsize=(15, 8), constrained_layout=True)
        self._axes = self._figure.subplot_mosaic(
            [
                ["car", "loss", "reward"],
                ["car", "outcome", "safety"],
            ],
            width_ratios=[1.25, 1, 1],
        )
        self._figure.canvas.manager.set_window_title(
            f"RiskDrive training: {self.run_name}"
        )

    def _draw_loss(self, axis: Any) -> None:
        axis.set_title("DQN training loss")
        axis.set_xlabel("Environment steps")
        axis.set_ylabel("Huber TD loss")
        if not self.loss_records:
            axis.text(
                0.5,
                0.5,
                "Waiting for optimization…\n"
                "DQN fills its replay buffer for the first "
                f"{self.learning_starts:,} steps.",
                ha="center",
                va="center",
            )
            return

        timesteps = [int(record["timesteps"]) for record in self.loss_records]
        losses = [float(record["loss"]) for record in self.loss_records]
        axis.plot(
            timesteps,
            losses,
            linewidth=1,
            alpha=0.2,
            label="Optimizer loss",
        )
        axis.plot(
            timesteps,
            rolling_mean(losses, self.loss_window),
            linewidth=2,
            label=f"{self.loss_window}-update mean",
        )
        axis.legend()
        axis.grid(alpha=0.25)

    def _write_loss_figure(self) -> None:
        figure, axis = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
        self._draw_loss(axis)
        figure.suptitle(
            f"RiskDrive DQN loss — {self.run_name} — {self.num_timesteps:,} steps"
        )
        figure.savefig(self.loss_figure_path, dpi=150)
        plt.close(figure)

    def _save_and_draw(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._write_history()
        self._setup_figure()
        assert self._figure is not None
        assert self._axes is not None

        car_axis = self._axes["car"]
        loss_axis = self._axes["loss"]
        reward_axis = self._axes["reward"]
        outcome_axis = self._axes["outcome"]
        safety_axis = self._axes["safety"]
        for axis in self._axes.values():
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
        car_axis.set_title(
            f"Roadside training camera — {self.scenario}\n"
            "World motion is left-to-right; the view cuts between road sections"
        )
        car_axis.axis("off")

        self._draw_loss(loss_axis)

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
        self._write_loss_figure()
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
