"""Interactive RiskDrive replay and metric explorer."""

from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if sys.platform == "darwin":
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")

from riskdrive.agents import RuleBasedPolicy, SB3Policy  # noqa: E402
from riskdrive.config import (  # noqa: E402
    REWARD_PROFILES,
    TRAFFIC_SCENARIOS,
    RewardWeights,
)
from riskdrive.environment import make_env  # noqa: E402

st.set_page_config(
    page_title="RiskDrive Autonomy",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    :root {
        --rd-bg: #07090d;
        --rd-panel: #11151c;
        --rd-panel-2: #171c24;
        --rd-line: #2a313d;
        --rd-text: #f5f7fa;
        --rd-muted: #8f9aaa;
        --rd-blue: #3d8dff;
        --rd-green: #35d07f;
        --rd-red: #ff5c5c;
    }
    .stApp {
        background:
            radial-gradient(circle at 72% -10%, rgba(61, 141, 255, 0.14), transparent 35%),
            var(--rd-bg);
        color: var(--rd-text);
    }
    [data-testid="stHeader"], footer { visibility: hidden; }
    [data-testid="stSidebar"] {
        background: #0c0f14;
        border-right: 1px solid var(--rd-line);
    }
    [data-testid="stSidebar"] * { color: var(--rd-text); }
    .block-container {
        max-width: 1540px;
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
    }
    h1, h2, h3 { color: var(--rd-text) !important; letter-spacing: -0.025em; }
    p, label, .stCaption { color: var(--rd-muted) !important; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #171c24, #11151c);
        border: 1px solid var(--rd-line);
        border-radius: 16px;
        padding: 14px 18px;
    }
    [data-testid="stMetricLabel"] { color: var(--rd-muted); }
    [data-testid="stMetricValue"] { color: var(--rd-text); }
    .stButton > button {
        width: 100%;
        min-height: 48px;
        border: 0;
        border-radius: 12px;
        background: var(--rd-blue);
        color: white;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .stButton > button:hover {
        background: #65a5ff;
        color: white;
    }
    [data-testid="stImage"] img {
        border-radius: 18px;
        border: 1px solid #303846;
        background: #0b0e13;
        box-shadow: 0 18px 55px rgba(0, 0, 0, 0.38);
    }
    .autonomy-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        gap: 24px;
        margin-bottom: 18px;
    }
    .autonomy-kicker {
        color: var(--rd-blue);
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 0.18em;
    }
    .autonomy-title {
        color: var(--rd-text);
        font-size: clamp(2rem, 4vw, 3.5rem);
        font-weight: 650;
        letter-spacing: -0.055em;
        line-height: 1;
        margin-top: 8px;
    }
    .autonomy-subtitle {
        color: var(--rd-muted);
        font-size: 1rem;
        margin-top: 12px;
    }
    .system-pill {
        display: inline-flex;
        align-items: center;
        gap: 9px;
        color: #c9ffe1;
        background: rgba(53, 208, 127, 0.11);
        border: 1px solid rgba(53, 208, 127, 0.35);
        border-radius: 999px;
        padding: 9px 14px;
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        white-space: nowrap;
    }
    .system-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: var(--rd-green);
        box-shadow: 0 0 14px var(--rd-green);
    }
    .cockpit-card {
        min-height: 500px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
        border-radius: 18px;
        border: 1px solid var(--rd-line);
        background:
            linear-gradient(
                90deg,
                transparent 49.85%,
                rgba(255,255,255,.05) 50%,
                transparent 50.15%
            ),
            linear-gradient(#151a21, #0d1015);
    }
    .cockpit-road {
        color: #455064;
        font-size: 6rem;
        line-height: .8;
        transform: perspective(140px) rotateX(12deg);
    }
    .cockpit-state {
        color: var(--rd-text);
        font-size: 1.1rem;
        font-weight: 700;
        margin-top: 30px;
    }
    .guard-card {
        border-radius: 16px;
        border: 1px solid rgba(61, 141, 255, 0.35);
        background: rgba(61, 141, 255, 0.08);
        padding: 16px;
        margin-bottom: 14px;
    }
    .guard-label {
        color: #8dbcff;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: .12em;
    }
    .guard-value {
        color: var(--rd-text);
        font-size: 1.12rem;
        font-weight: 750;
        margin-top: 7px;
    }
    .sidebar-brand {
        color: white;
        font-size: 1.4rem;
        font-weight: 800;
        letter-spacing: -.03em;
        margin: 4px 0 4px;
    }
    .sidebar-caption {
        color: var(--rd-muted);
        font-size: .82rem;
        margin-bottom: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="autonomy-header">
      <div>
        <div class="autonomy-kicker">RISKDRIVE AI</div>
        <div class="autonomy-title">Autonomy Visualizer</div>
        <div class="autonomy-subtitle">
          Live same-direction highway replay with conservative action filtering.
        </div>
      </div>
      <div class="system-pill"><span class="system-dot"></span>AUTONOMY READY</div>
    </div>
    """,
    unsafe_allow_html=True,
)

models_dir = PROJECT_ROOT / "artifacts" / "models"
model_files = sorted(models_dir.glob("*.zip"))
agent_options = ["Rule-based baseline", *[path.name for path in model_files]]
preferred_agents = (
    "selfdrivev2_seed45_best.zip",
    "selfdrivev2_seed45.zip",
    "direct_same_direction_flow_balanced.zip",
    "selfdrivev1.zip",
)
default_agent_index = next(
    (
        agent_options.index(agent)
        for agent in preferred_agents
        if agent in agent_options
    ),
    0,
)

with st.sidebar:
    st.markdown('<div class="sidebar-brand">RiskDrive</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-caption">Autonomy demonstration console</div>',
        unsafe_allow_html=True,
    )
    st.subheader("Drive setup")
    agent_name = st.selectbox("Agent", agent_options, index=default_agent_index)
    demo_scenarios = [
        name
        for name in TRAFFIC_SCENARIOS
        if name.startswith("flow_") or name == "same_direction_flow"
    ]
    scenario_name = st.selectbox(
        "Traffic scenario",
        demo_scenarios,
        index=demo_scenarios.index("flow_challenge"),
    )
    if "seed" not in st.session_state:
        st.session_state.seed = 50_002

    def _randomize_seed() -> None:
        st.session_state.seed = random.randint(0, 1_000_000)

    seed_column, randomize_column = st.columns([3, 1])
    seed = seed_column.number_input(
        "Traffic seed", min_value=0, step=1, key="seed"
    )
    randomize_column.button(
        "🎲",
        help="Randomize seed",
        use_container_width=True,
        on_click=_randomize_seed,
    )
    episode_duration = st.slider(
        "Episode duration (s)",
        min_value=20,
        max_value=180,
        value=TRAFFIC_SCENARIOS["flow_challenge"].duration_seconds,
        step=10,
        help="Overrides the scenario's default episode length.",
    )
    frame_delay = st.slider("Replay delay", 0.0, 0.15, 0.03, 0.01)
    safety_shield = st.checkbox(
        "Emergency braking guard",
        value=True,
        help="May replace a dangerous non-lane action with braking.",
    )
    st.markdown(
        """
        <div class="guard-card">
          <div class="guard-label">DISCIPLINED LANE CONTROL</div>
          <div class="guard-value">Pass only when blocked</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Research scoring controls"):
        st.caption("These controls rescore the replay; they do not retrain the AI.")
        profile_names = list(REWARD_PROFILES)
        profile_name = st.selectbox(
            "Reward profile",
            profile_names,
            index=profile_names.index("safety_v2"),
        )
        defaults = REWARD_PROFILES[profile_name]
        reward_weights = RewardWeights(
            progress=st.slider("Progress", 0.0, 1.0, defaults.progress, 0.01),
            safe_speed=st.slider("Safe speed", 0.0, 1.0, defaults.safe_speed, 0.01),
            speed_deficit=st.slider(
                "Falling-behind penalty", 0.0, 1.0, defaults.speed_deficit, 0.01
            ),
            safe_overtake=st.slider(
                "Safe-overtake reward", 0.0, 1.0, defaults.safe_overtake, 0.01
            ),
            collision=st.slider(
                "Collision penalty", 0.0, 60.0, defaults.collision, 0.5
            ),
            near_collision=st.slider(
                "Near-collision penalty", 0.0, 3.0, defaults.near_collision, 0.05
            ),
            unsafe_lane_change=st.slider(
                "Unsafe lane-change penalty",
                0.0,
                3.0,
                defaults.unsafe_lane_change,
                0.05,
            ),
            hard_braking=st.slider(
                "Hard-braking penalty", 0.0, 1.0, defaults.hard_braking, 0.01
            ),
            overspeed=st.slider(
                "Overspeed penalty", 0.0, 1.0, defaults.overspeed, 0.01
            ),
            completion_bonus=st.slider(
                "Safe-completion bonus",
                0.0,
                40.0,
                defaults.completion_bonus,
                0.5,
            ),
        )
    run = st.button("Start autonomy replay", type="primary", use_container_width=True)

telemetry_columns = st.columns(4)
telemetry_columns[0].metric("AI model", agent_name.removesuffix(".zip"))
telemetry_columns[1].metric("Scenario", scenario_name.replace("_", " ").title())
telemetry_columns[2].metric("Lane policy", "Pass + safe return")
telemetry_columns[3].metric("Traffic direction", "Forward only")

st.write("")
simulation_column, metrics_column = st.columns([2.45, 1], gap="large")
frame_slot = simulation_column.empty()
progress_slot = simulation_column.empty()
with metrics_column:
    st.markdown("**Live reward**")
    reward_chart_slot = st.empty()

if run:
    scenario = TRAFFIC_SCENARIOS[scenario_name].with_overrides(
        duration_seconds=episode_duration
    )
    if agent_name == "Rule-based baseline":
        policy = RuleBasedPolicy(target_speed_mps=scenario.target_speed_mps)
        resolved_observation_mode = "kinematics"
    else:
        policy = SB3Policy.load(models_dir / agent_name)
        resolved_observation_mode = policy.observation_mode

    env = make_env(
        scenario,
        reward_weights,
        render_mode="rgb_array",
        render_camera="roadside",
        observation_mode=resolved_observation_mode,
        safety_shield=safety_shield,
        necessary_lane_changes_only=True,
    )

    # HighwayEnv only auto-renders once per decision (policy_frequency, 5/s
    # by default) but internally simulates several physics sub-steps per
    # decision (simulation_frequency, 15/s by default). Capturing every
    # sub-step render -- not just the final one -- gives real intermediate
    # motion instead of a 5fps slideshow, with no interpolation involved.
    base_env = env.unwrapped
    substep_frames: list = []
    _original_render = base_env.render

    def _capturing_render(*args, **kwargs):
        image = _original_render(*args, **kwargs)
        if image is not None:
            substep_frames.append(image)
        return image

    base_env.render = _capturing_render

    # Simulate the whole episode up front (fast, no display waits) and
    # collect every sub-step frame plus per-decision reward -- then play
    # the captured frames back at a steady pace. Rendering during live
    # simulation was choppier because Streamlit's redraw fought with
    # env.step()/policy.action() timing between frames.
    playback_frames: list = []
    step_records: list[dict[str, float]] = []
    try:
        with st.spinner("Simulating episode…"):
            observation, reset_info = env.reset(seed=int(seed))
            substep_frames.clear()
            env.render()
            playback_frames.extend(substep_frames)

            terminated = truncated = False
            final_info: dict = {}
            step_index = 0
            while not (terminated or truncated):
                action = policy.action(observation, env)
                substep_frames.clear()
                observation, _reward, terminated, truncated, final_info = env.step(
                    action
                )
                env.render()  # captures the final sub-step frame (not auto-rendered by step())
                step_index += 1
                playback_frames.extend(substep_frames)
                step_records.append(
                    {"step": step_index, "reward": final_info["riskdrive_reward"]}
                )
    finally:
        base_env.render = _original_render
        env.close()

    decisions_per_frame = max(len(step_records) / max(len(playback_frames), 1), 1e-9)
    reward_history: list[dict[str, float]] = []
    next_decision = 0
    for frame_index, frame in enumerate(playback_frames):
        frame_slot.image(frame, channels="RGB", width="stretch")
        progress_slot.progress(
            (frame_index + 1) / max(len(playback_frames), 1),
            text=f"Autonomy replay • frame {frame_index + 1} of {len(playback_frames)}",
        )
        covered_decision = int((frame_index + 1) * decisions_per_frame)
        if covered_decision > next_decision and next_decision < len(step_records):
            reward_history.append(step_records[next_decision])
            reward_chart_slot.line_chart(
                pd.DataFrame(reward_history).set_index("step"),
                height=200,
            )
            next_decision += 1
        if frame_delay:
            time.sleep(frame_delay)
    progress_slot.empty()

    metrics = final_info["episode_metrics"]
    with metrics_column:
        outcome = "DRIVE COMPLETE" if metrics["success"] else "COLLISION"
        outcome_color = "#35d07f" if metrics["success"] else "#ff5c5c"
        st.markdown(
            f"""
            <div class="guard-card" style="border-color:{outcome_color};">
              <div class="guard-label">DRIVE STATE</div>
              <div class="guard-value" style="color:{outcome_color};">{outcome}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.metric("Average speed", f'{metrics["average_speed_mps"]:.1f} m/s')
        st.metric("Near-collisions", metrics["near_collisions"])
        st.metric("Lane changes", metrics["lane_changes"])
        st.metric("Hard brakes", metrics["hard_brakes"])
        st.metric("Guard interventions", metrics["shield_interventions"])
        st.caption(
            "A guard intervention means the runtime rejected or replaced a requested action."
        )
    with st.expander("Episode telemetry"):
        st.dataframe(pd.DataFrame(step_records), width="stretch")
else:
    frame_slot.markdown(
        """
        <div class="cockpit-card">
          <div class="cockpit-road">╱│╲</div>
          <div class="cockpit-state">Select a seed and start the autonomy replay</div>
          <div style="color:#8f9aaa;margin-top:8px;">
            Blue path guidance • same-direction traffic • disciplined passing
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with metrics_column:
        st.markdown(
            """
            <div class="guard-card">
              <div class="guard-label">DRIVE STATE</div>
              <div class="guard-value">PARKED / READY</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.metric("Minimum front clearance", "25 m")
        st.metric("Minimum rear clearance", "18 m")
        st.metric("Target-lane TTC", "≥ 4 s")
        st.metric("Lane-change cooldown", "2.4 s")
    if not model_files:
        metrics_column.warning(
            "No trained .zip models found yet. The rule-based baseline is ready to run."
        )

evaluation_files = sorted((PROJECT_ROOT / "artifacts" / "evaluations").glob("*.csv"))
if evaluation_files:
    with st.expander("Saved research results"):
        selected_file = st.selectbox(
            "Evaluation file",
            evaluation_files,
            format_func=lambda path: path.name,
        )
        evaluation_data = pd.read_csv(selected_file)
        st.dataframe(evaluation_data, width="stretch")
        if {"seed", "average_speed_mps"}.issubset(evaluation_data.columns):
            st.line_chart(evaluation_data, x="seed", y="average_speed_mps")
