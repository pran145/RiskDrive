from __future__ import annotations

import numpy as np
import pytest
from gymnasium import spaces

from riskdrive.merge.replay import run_merge_model_replay


class IdleMergeModel:
    observation_space = spaces.Box(
        low=-1.0,
        high=1.0,
        shape=(34,),
        dtype=np.float32,
    )

    def predict(
        self,
        observation: np.ndarray,
        *,
        deterministic: bool,
    ) -> tuple[np.ndarray, None]:
        assert observation.shape == (34,)
        assert deterministic is True
        return np.asarray(1), None


def test_replay_collects_metrics_without_future_state_or_frames() -> None:
    result, frames = run_merge_model_replay(
        IdleMergeModel(),
        traffic_level="merge_easy",
        seed=0,
        capture_frames=False,
    )

    assert frames == []
    assert result.traffic_level == "merge_easy"
    assert result.seed == 0
    assert result.steps > 0
    assert result.crashed is False
    assert result.success is False
    assert result.final_phase == "match_speed"
    assert result.terminal_reason == "time_limit"
    assert dict(result.requested_actions)["IDLE"] == result.steps


def test_replay_rejects_a_legacy_observation_shape() -> None:
    model = IdleMergeModel()
    model.observation_space = spaces.Box(
        low=-1.0,
        high=1.0,
        shape=(10, 5),
        dtype=np.float32,
    )

    with pytest.raises(ValueError, match="observation shape"):
        run_merge_model_replay(
            model,
            traffic_level="merge_easy",
            seed=0,
            capture_frames=False,
        )
