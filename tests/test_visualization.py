from __future__ import annotations

from types import SimpleNamespace

import pytest

from riskdrive.visualization import TrainingVisualizer, rolling_mean


def test_rolling_mean_uses_partial_start_window() -> None:
    assert rolling_mean([1.0, 2.0, 6.0, 10.0], 2) == [1.0, 1.5, 4.0, 8.0]


def test_rolling_mean_rejects_non_positive_window() -> None:
    with pytest.raises(ValueError, match="window must be positive"):
        rolling_mean([1.0], 0)


def test_visualizer_rejects_non_positive_update_rate() -> None:
    with pytest.raises(ValueError, match="update_every_steps must be positive"):
        TrainingVisualizer(
            output_dir="unused",
            run_name="test",
            scenario="dense",
            update_every_steps=0,
        )


def test_visualizer_rejects_non_positive_loss_window() -> None:
    with pytest.raises(ValueError, match="loss_window must be positive"):
        TrainingVisualizer(
            output_dir="unused",
            run_name="test",
            scenario="dense",
            loss_window=0,
        )


def test_visualizer_records_each_optimizer_loss_once() -> None:
    visualizer = TrainingVisualizer(
        output_dir="unused",
        run_name="test",
        scenario="same_direction_flow",
    )
    visualizer.model = SimpleNamespace(
        logger=SimpleNamespace(name_to_value={"train/loss": 0.42}),
        _n_updates=12,
    )
    visualizer.num_timesteps = 1_050

    visualizer._record_loss()
    visualizer._record_loss()

    assert visualizer.loss_records == [
        {
            "timesteps": 1_050,
            "optimizer_updates": 12,
            "scenario": "same_direction_flow",
            "loss": 0.42,
        }
    ]

    visualizer.model._n_updates = 13
    visualizer.model.logger.name_to_value["train/loss"] = 0.35
    visualizer._record_loss()

    assert [record["loss"] for record in visualizer.loss_records] == [0.42, 0.35]
