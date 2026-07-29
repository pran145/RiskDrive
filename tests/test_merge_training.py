from __future__ import annotations

import json

import torch

from riskdrive.merge.training import (
    MergeDQNSettings,
    MergeLearnedEpisodeResult,
    MergeLearnedSummary,
    behavior_clone_merge_dqn,
    build_merge_dqn,
    make_merge_vector_env,
    prefill_merge_replay,
    save_merge_evaluation,
    train_merge_dqn,
)


def test_vector_environment_enables_only_new_merge_reward() -> None:
    env = make_merge_vector_env("merge_easy", seed=7)
    try:
        observation = env.reset()

        assert observation.shape == (1, 34)
        assert env.action_space.n == 5
        assert env.get_attr("config")[0]["training_reward_enabled"] is True
    finally:
        env.close()


def test_fresh_merge_model_matches_new_spaces() -> None:
    env = make_merge_vector_env("merge_easy", seed=7)
    try:
        model = build_merge_dqn(env, seed=7)

        assert model.observation_space.shape == (34,)
        assert model.action_space.n == 5
        assert model.num_timesteps == 0
    finally:
        env.close()


def test_rule_demonstrations_prefill_replay_without_training() -> None:
    env = make_merge_vector_env("merge_easy", seed=7)
    try:
        model = build_merge_dqn(env, seed=7)

        summary = prefill_merge_replay(
            model,
            traffic_level="merge_easy",
            seeds=(101,),
        )

        assert summary.episodes == 1
        assert summary.transitions > 0
        assert summary.successes == 1
        assert summary.crashes == 0
        assert model.replay_buffer.size() == summary.transitions
        assert model.num_timesteps == 0
    finally:
        env.close()


def test_failed_demonstrations_can_be_excluded_from_replay() -> None:
    env = make_merge_vector_env(
        "merge_extreme",
        seed=7,
        observation_version="v2",
    )
    try:
        model = build_merge_dqn(env, seed=7)

        summary = prefill_merge_replay(
            model,
            traffic_level="merge_extreme",
            seeds=(0,),
            observation_version="v2",
            successful_only=True,
        )

        assert summary.episodes == 1
        assert summary.successes in {0, 1}
        if summary.successes:
            assert summary.transitions > 0
        else:
            assert summary.transitions == 0
        assert model.replay_buffer.size() == summary.transitions
    finally:
        env.close()


def test_behavior_cloning_updates_fresh_q_network() -> None:
    env = make_merge_vector_env(
        "merge_easy",
        seed=7,
        observation_version="v2",
    )
    try:
        model = build_merge_dqn(env, seed=7)
        prefill_merge_replay(
            model,
            traffic_level="merge_easy",
            seeds=(101,),
            observation_version="v2",
            successful_only=True,
        )
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.q_net.named_parameters()
        }

        loss = behavior_clone_merge_dqn(
            model,
            epochs=2,
            batch_size=64,
        )

        assert loss is not None
        assert loss > 0.0
        assert any(
            not torch.equal(before[name], parameter)
            for name, parameter in model.q_net.named_parameters()
        )
    finally:
        env.close()
def test_short_training_saves_isolated_model_and_manifest(tmp_path) -> None:
    settings = MergeDQNSettings(
        buffer_size=100,
        learning_starts=100,
        batch_size=16,
        network_width=32,
    )

    model, result = train_merge_dqn(
        traffic_level="merge_easy",
        total_steps=8,
        seed=11,
        output_dir=tmp_path / "merge",
        run_name="smoke",
        settings=settings,
        demonstration_episodes=0,
    )

    assert model.num_timesteps == 8
    assert result.completed_steps == 8
    assert result.observation_version == "v1"
    assert result.model_path.is_file()
    assert result.report_path.is_file()
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["pipeline"] == "isolated_merge_dqn"
    assert report["observation_shape"] == [34]
    assert report["action_count"] == 5
    assert report["training_reward_enabled"] is True
    assert report["demonstrations"]["episodes"] == 0


def test_evaluation_report_is_saved_separately(tmp_path) -> None:
    result = MergeLearnedEpisodeResult(
        traffic_level="merge_easy",
        seed=0,
        success=True,
        crashed=False,
        final_phase="complete",
        steps=80,
        episode_return=100.0,
    )
    summary = MergeLearnedSummary(
        traffic_level="merge_easy",
        episodes=1,
        successes=1,
        crashes=0,
        success_rate=1.0,
        collision_rate=0.0,
        mean_return=100.0,
    )
    output_path = tmp_path / "evaluation.json"

    saved_path = save_merge_evaluation(
        results=(result,),
        summaries=(summary,),
        output_path=output_path,
        model_path=tmp_path / "model.zip",
    )

    report = json.loads(saved_path.read_text(encoding="utf-8"))
    assert report["pipeline"] == "isolated_merge_dqn_evaluation"
    assert report["summaries"][0]["success_rate"] == 1.0
    assert report["episodes"][0]["success"] is True
