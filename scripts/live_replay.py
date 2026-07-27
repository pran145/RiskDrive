"""Watch an agent drive live and see its reward function fire step by step.

This opens an interactive matplotlib window, so run it directly in your own
terminal (it needs a real display):

    python scripts/live_replay.py \\
      --model artifacts/models/selfdrivev1.zip --scenario dense --seed 10000

Or watch the rule-based baseline instead of a trained model:

    python scripts/live_replay.py --agent rule --scenario dense --seed 10000

Close the window to stop early; `--speed` scales playback (2.0 = twice as fast).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt  # noqa: E402

from riskdrive.agents import RuleBasedPolicy, SB3Policy  # noqa: E402
from riskdrive.config import REWARD_PROFILES, TRAFFIC_SCENARIOS  # noqa: E402
from riskdrive.environment import make_env  # noqa: E402

COMPONENT_SIGNS = {
    "progress": "+",
    "safe_speed": "+",
    "collision": "-",
    "near_collision": "-",
    "unsafe_lane_change": "-",
    "hard_braking": "-",
    "overspeed": "-",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("model", "rule"), default="model")
    parser.add_argument("--model", type=Path, help="Path to a Stable-Baselines3 DQN .zip")
    parser.add_argument("--scenario", choices=tuple(TRAFFIC_SCENARIOS), default="dense")
    parser.add_argument("--profile", choices=tuple(REWARD_PROFILES), default="balanced")
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.agent == "model" and args.model is None:
        raise SystemExit("--model is required when --agent=model")

    scenario_config = TRAFFIC_SCENARIOS[args.scenario]
    weights = REWARD_PROFILES[args.profile]
    policy = (
        SB3Policy.load(args.model)
        if args.agent == "model"
        else RuleBasedPolicy(target_speed_mps=scenario_config.target_speed_mps)
    )

    env = make_env(args.scenario, args.profile, render_mode="rgb_array")
    obs, _info = env.reset(seed=args.seed)
    action_dt = (1.0 / env.policy_frequency) / max(args.speed, 0.01)

    # HighwayEnv only returns the frame after the full action (5/s by
    # default), but internally simulates several physics sub-steps per
    # action (15/s by default). Capturing every sub-step's render -- not
    # just the final one -- gives real intermediate motion instead of a
    # slideshow, with no interpolation or dynamics change involved.
    base_env = env.unwrapped
    substep_frames: list = []
    _original_render = base_env.render

    def _capturing_render(*a, **kw):
        img = _original_render(*a, **kw)
        if img is not None:
            substep_frames.append(img)
        return img

    base_env.render = _capturing_render

    plt.ion()
    fig, (sim_ax, reward_ax) = plt.subplots(
        1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    fig.subplots_adjust(bottom=0.34, wspace=0.3, top=0.88)
    sim_ax.axis("off")
    substep_frames.clear()
    first_frame = env.render()  # also arms the viewer so sub-step frames get captured
    image = sim_ax.imshow(first_frame)
    title = sim_ax.set_title("", pad=14, fontsize=10)

    reward_ax.set_xlim(0, 50)
    reward_ax.set_ylim(-2, 2)
    reward_ax.set_xlabel("step")
    reward_ax.set_ylabel("instantaneous reward")
    reward_ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    (reward_line,) = reward_ax.plot([], [], color="tab:blue")
    formula_text = reward_ax.text(
        0.0,
        -0.32,
        "",
        transform=reward_ax.transAxes,
        family="monospace",
        fontsize=8.5,
        va="top",
    )

    steps: list[int] = []
    rewards: list[float] = []
    total_return = 0.0
    step = 0
    terminated = truncated = False
    info: dict = {}

    while not (terminated or truncated) and plt.fignum_exists(fig.number):
        action = policy.action(obs, env)
        substep_frames.clear()
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()  # captures the final sub-step frame (not auto-rendered by step())
        step += 1
        total_return += reward

        components = info["reward_components"]
        lines = [f"reward = {reward:+.3f}    return so far: {total_return:+.2f}", ""]
        for name, value in components.items():
            weight = getattr(weights, name)
            sign = COMPONENT_SIGNS[name]
            lines.append(f"  {sign}{weight:5.2f} x {name:<18} {value:5.2f}")
        formula_text.set_text("\n".join(lines))

        telemetry = info["riskdrive"]
        title.set_text(
            f"step {step} | speed {telemetry['speed']:.1f} m/s | lane {telemetry['lane']}"
        )

        steps.append(step)
        rewards.append(reward)
        reward_line.set_data(steps, rewards)
        if step > reward_ax.get_xlim()[1] - 5:
            reward_ax.set_xlim(0, step + 20)
        reward_ax.set_ylim(min(rewards) - 0.5, max(rewards) + 0.5)

        # Play back every captured physics sub-step as its own frame, so
        # motion within one decision looks continuous instead of jumping.
        frames_this_action = substep_frames or [image.get_array()]
        per_frame_dt = action_dt / len(frames_this_action)
        for frame in frames_this_action:
            if not plt.fignum_exists(fig.number):
                break
            image.set_data(frame)
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            time.sleep(per_frame_dt)

    episode_metrics = info.get("episode_metrics", {})
    if episode_metrics:
        outcome = "collision" if episode_metrics["collision"] else "success"
        title.set_text(title.get_text() + f"  -- episode ended: {outcome}")
        fig.canvas.draw_idle()

    env.close()
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
