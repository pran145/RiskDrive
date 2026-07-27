from __future__ import annotations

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
