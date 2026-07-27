"""Train a DQN agent while snapshotting behavior, then animate its progress."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from riskdrive.agents import SB3Policy
from riskdrive.evaluation import evaluate_policy, run_episode, summarize
from riskdrive.train import build_model, vector_env


@dataclass
class TrainingSnapshot:
    step: int
    frames: list[np.ndarray]
    telemetry: list[dict[str, Any]]
    summary: dict[str, Any]


def train_with_snapshots(
    *,
    scenario: str = "dense",
    reward_profile: str = "balanced",
    total_steps: int = 20_000,
    checkpoint_interval: int = 2_000,
    replay_seed: int = 10_000,
    eval_seeds: range = range(10_100, 10_105),
    seed: int = 42,
) -> list[TrainingSnapshot]:
    """Train in chunks, recording a fixed-seed replay and eval metrics after each.

    ``replay_seed`` stays fixed across every snapshot so the same traffic
    scenario is replayed at each training stage, isolating behavior change
    from scenario change. ``eval_seeds`` is a small held-out set used to
    track the learning curve (success/collision rate) cheaply.
    """
    if total_steps < checkpoint_interval:
        raise ValueError("total_steps must be >= checkpoint_interval.")

    env = vector_env(scenario, reward_profile, seed)
    snapshots: list[TrainingSnapshot] = []
    try:
        model = build_model(env, seed, verbose=0)
        steps_done = 0

        def record(step: int) -> None:
            policy = SB3Policy(model)
            replay_result, frames = run_episode(
                policy,
                scenario=scenario,
                reward_profile=reward_profile,
                seed=replay_seed,
                capture_frames=True,
            )
            evaluation = evaluate_policy(
                policy,
                scenario=scenario,
                reward_profile=reward_profile,
                seeds=eval_seeds,
            )
            snapshots.append(
                TrainingSnapshot(
                    step=step,
                    frames=frames,
                    telemetry=replay_result.telemetry,
                    summary=summarize(evaluation),
                )
            )

        record(0)
        while steps_done < total_steps:
            chunk = min(checkpoint_interval, total_steps - steps_done)
            model.learn(
                total_timesteps=chunk,
                reset_num_timesteps=False,
                progress_bar=False,
            )
            steps_done += chunk
            record(steps_done)

        return snapshots
    finally:
        env.close()


def render_learning_gif(
    snapshots: list[TrainingSnapshot],
    output_path: str | Path,
    *,
    fps: int = 15,
) -> Path:
    """Render side-by-side (replay frame | learning curve) animation as a GIF."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    if not snapshots:
        raise ValueError("At least one snapshot is required.")

    steps = [snap.step for snap in snapshots]
    success_rate = [snap.summary["success_rate"] for snap in snapshots]
    collision_rate = [snap.summary["collision_rate"] for snap in snapshots]

    # (checkpoint index, frame index within that checkpoint's replay)
    frame_index: list[tuple[int, int]] = [
        (snap_idx, frame_idx)
        for snap_idx, snap in enumerate(snapshots)
        for frame_idx in range(len(snap.frames))
    ]

    fig, (sim_ax, curve_ax) = plt.subplots(1, 2, figsize=(11, 5.5))
    fig.subplots_adjust(top=0.82)
    sim_ax.axis("off")
    frame_height, frame_width = snapshots[0].frames[0].shape[:2]
    image = sim_ax.imshow(snapshots[0].frames[0])
    title = sim_ax.set_title("", pad=22)

    # HighwayEnv's camera follows the ego vehicle, so the road and traffic
    # scroll leftward past a forward-moving car -- an easy visual to mistake
    # for the car reversing. The HUD below reports the ego's own odometer
    # (monotonically increasing world x) and a progress bar keyed to elapsed
    # episode time, neither of which can move backward, to disambiguate.
    hud = sim_ax.text(
        0.02,
        0.06,
        "",
        transform=sim_ax.transAxes,
        color="white",
        fontsize=9,
        family="monospace",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "black", "alpha": 0.55, "linewidth": 0},
    )
    bar_bg = plt.Rectangle(
        (0, frame_height - 6), frame_width, 6, color="black", alpha=0.35, clip_on=False
    )
    bar_fg = plt.Rectangle((0, frame_height - 6), 0, 6, color="tab:cyan", clip_on=False)
    sim_ax.add_patch(bar_bg)
    sim_ax.add_patch(bar_fg)
    sim_ax.text(
        0.5,
        1.13,
        "camera follows the car -- road scrolls opposite to travel",
        transform=sim_ax.transAxes,
        ha="center",
        fontsize=8,
        color="gray",
    )

    curve_ax.plot(steps, success_rate, marker="o", label="Success rate", color="tab:green")
    curve_ax.plot(steps, collision_rate, marker="o", label="Collision rate", color="tab:red")
    curve_ax.set_xlabel("Training steps")
    curve_ax.set_ylabel("Rate")
    curve_ax.set_ylim(-0.05, 1.05)
    curve_ax.legend(loc="upper right")
    marker = curve_ax.axvline(steps[0], color="tab:blue", linestyle="--", alpha=0.7)

    def update(i: int):
        snap_idx, frame_idx = frame_index[i]
        snap = snapshots[snap_idx]
        image.set_data(snap.frames[frame_idx])
        title.set_text(
            f"step {snap.step:,} | success {snap.summary['success_rate']:.0%} "
            f"| collision {snap.summary['collision_rate']:.0%}"
        )
        marker.set_xdata([snap.step, snap.step])

        start_x = snap.telemetry[0]["x"]
        current = snap.telemetry[frame_idx]
        distance = current["x"] - start_x
        hud.set_text(f"distance +{distance:6.1f} m\nspeed    {current['speed']:5.1f} m/s")
        progress = frame_idx / max(len(snap.frames) - 1, 1)
        bar_fg.set_width(frame_width * progress)

        return image, title, marker, hud, bar_fg

    animation = FuncAnimation(fig, update, frames=len(frame_index), blit=False)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return output_path


def render_model_replay_gif(
    model_path: str | Path,
    output_path: str | Path,
    *,
    scenario: str = "dense",
    reward_profile: str = "balanced",
    seed: int = 10_000,
    fps: int = 15,
) -> tuple[Path, dict[str, Any]]:
    """Replay one seeded episode of an already-trained model as an annotated GIF."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    policy = SB3Policy.load(model_path)
    result, frames = run_episode(
        policy,
        scenario=scenario,
        reward_profile=reward_profile,
        seed=seed,
        capture_frames=True,
    )
    telemetry = result.telemetry
    metrics = result.metrics
    outcome = "Success" if metrics["success"] else "Collision"

    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    fig.subplots_adjust(top=0.85)
    ax.axis("off")
    frame_height, frame_width = frames[0].shape[:2]
    image = ax.imshow(frames[0])
    ax.set_title(
        f"{Path(model_path).stem} | {scenario} traffic | seed {seed} | outcome: {outcome}",
        pad=22,
        fontsize=10,
    )
    ax.text(
        0.5,
        1.1,
        "camera follows the car -- road scrolls opposite to travel",
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
        color="gray",
    )
    hud = ax.text(
        0.02,
        0.06,
        "",
        transform=ax.transAxes,
        color="white",
        fontsize=9,
        family="monospace",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "black", "alpha": 0.55, "linewidth": 0},
    )
    bar_bg = plt.Rectangle(
        (0, frame_height - 6), frame_width, 6, color="black", alpha=0.35, clip_on=False
    )
    bar_fg = plt.Rectangle((0, frame_height - 6), 0, 6, color="tab:cyan", clip_on=False)
    ax.add_patch(bar_bg)
    ax.add_patch(bar_fg)

    start_x = telemetry[0]["x"]

    def update(frame_idx: int):
        image.set_data(frames[frame_idx])
        current = telemetry[frame_idx]
        distance = current["x"] - start_x
        hud.set_text(f"distance +{distance:6.1f} m\nspeed    {current['speed']:5.1f} m/s")
        progress = frame_idx / max(len(frames) - 1, 1)
        bar_fg.set_width(frame_width * progress)
        return image, hud, bar_fg

    animation = FuncAnimation(fig, update, frames=len(frames), blit=False)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return output_path, metrics
