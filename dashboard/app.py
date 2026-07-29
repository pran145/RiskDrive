"""Interactive RiskDrive replay and metric explorer."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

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
from riskdrive.evaluation import run_episode  # noqa: E402
from riskdrive.telemetry import StepTelemetry, risk_level  # noqa: E402


def display_measurement(value: Any, unit: str, precision: int = 1) -> str:
    """Format optional distance and time values for the cockpit."""

    if value is None:
        return "Clear"
    return f"{float(value):.{precision}f} {unit}"


def road_telemetry_html(
    sample: StepTelemetry,
    *,
    target_speed_mps: float,
) -> str:
    """Render synchronized road context for one replay frame."""

    state = sample.state
    level = risk_level(state)
    risk_color = {
        "Safe": "#35d07f",
        "Caution": "#f5bd4f",
        "Danger": "#ff5c5c",
    }[level]
    guard_status = (
        str(sample.guard_reason).replace("_", " ").title()
        if sample.guard_intervened
        else "Monitoring"
    )
    front_gap = display_measurement(state.get("nearest_ahead_gap"), "m")
    rear_gap = display_measurement(state.get("nearest_behind_gap"), "m")
    time_to_collision = display_measurement(state.get("time_to_collision"), "s")
    turn_signal = str(getattr(sample, "turn_signal", "off"))
    left_signal_class = "signal-active" if turn_signal == "left" else ""
    right_signal_class = "signal-active" if turn_signal == "right" else ""
    return f"""
    <div class="road-status-card">
      <div class="road-status-heading">
        <div>
          <div class="guard-label">LIVE ROAD SITUATION</div>
          <div class="road-action">
            <span class="turn-signal {left_signal_class}">◀</span>
            {sample.action_name}
            <span class="turn-signal {right_signal_class}">▶</span>
          </div>
        </div>
        <div class="risk-pill" style="color:{risk_color};border-color:{risk_color};">
          {level.upper()}
        </div>
      </div>
      <div class="road-telemetry-grid">
        <div><span>Lane</span><strong>{int(state["lane"]) + 1} / 3</strong></div>
        <div><span>Speed</span><strong>{float(state["speed"]):.1f} m/s</strong></div>
        <div><span>Target</span><strong>{target_speed_mps:.1f} m/s</strong></div>
        <div><span>Front gap</span><strong>{front_gap}</strong></div>
        <div><span>Rear gap</span><strong>{rear_gap}</strong></div>
        <div><span>Time to collision</span><strong>{time_to_collision}</strong></div>
      </div>
      <div class="guard-monitor">
        Guard: <strong>{guard_status}</strong> · Step reward: {sample.reward:+.3f}
      </div>
    </div>
    """


def load_v2_manifest() -> dict[str, Any] | None:
    """Load the checked-in V2 training record when available."""

    path = PROJECT_ROOT / "artifacts" / "models" / "selfdrivev2_seed45_manifest.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))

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
    .road-status-card {
        border-radius: 16px;
        border: 1px solid var(--rd-line);
        background: linear-gradient(145deg, #171c24, #10141b);
        padding: 18px;
        min-height: 340px;
    }
    .road-status-heading {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 12px;
        padding-bottom: 14px;
        border-bottom: 1px solid var(--rd-line);
    }
    .road-action {
        color: var(--rd-text);
        font-size: 1.45rem;
        font-weight: 750;
        margin-top: 6px;
    }
    .turn-signal {
        color: #495363;
        display: inline-block;
        font-size: 1rem;
        margin: 0 6px;
        text-shadow: none;
    }
    .turn-signal.signal-active {
        color: #ffbd2e;
        text-shadow: 0 0 13px rgba(255, 189, 46, .8);
    }
    .risk-pill {
        border: 1px solid;
        border-radius: 999px;
        padding: 7px 10px;
        font-size: .7rem;
        font-weight: 850;
        letter-spacing: .1em;
    }
    .road-telemetry-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
        margin-top: 14px;
    }
    .road-telemetry-grid > div {
        background: #0d1117;
        border: 1px solid #242b36;
        border-radius: 11px;
        padding: 10px 12px;
    }
    .road-telemetry-grid span {
        display: block;
        color: var(--rd-muted);
        font-size: .7rem;
        text-transform: uppercase;
        letter-spacing: .08em;
    }
    .road-telemetry-grid strong {
        display: block;
        color: var(--rd-text);
        font-size: .95rem;
        margin-top: 4px;
    }
    .guard-monitor {
        color: var(--rd-muted);
        font-size: .78rem;
        margin-top: 14px;
    }
    .guard-monitor strong { color: #8dbcff; }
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
v2_manifest = load_v2_manifest()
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
    seed = st.number_input("Traffic seed", min_value=0, value=50_002, step=1)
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

if agent_name == "selfdrivev2_seed45_best.zip" and v2_manifest:
    final_level = v2_manifest["levels"][-1]
    validation = final_level["best_evaluation"]
    st.caption(
        "Selected checkpoint: V2 best · "
        f"{validation['success_rate']:.0%} observed held-out success "
        f"({validation['episodes']} {final_level['scenario'].replace('_', ' ')} episodes) · "
        f"95% Wilson interval {validation['success_rate_wilson_95_lower']:.1%}–"
        f"{validation['success_rate_wilson_95_upper']:.1%}. "
        "This is simulated success rate, not real-world driving accuracy."
    )

st.write("")
simulation_column, metrics_column = st.columns([2.45, 1], gap="large")
frame_slot = simulation_column.empty()
progress_slot = simulation_column.empty()
live_metrics_slot = metrics_column.empty()

if run:
    scenario = TRAFFIC_SCENARIOS[scenario_name]
    if agent_name == "Rule-based baseline":
        policy = RuleBasedPolicy(target_speed_mps=scenario.target_speed_mps)
    else:
        policy = SB3Policy.load(models_dir / agent_name)

    with st.spinner("Simulating episode…"):
        result, frames = run_episode(
            policy,
            scenario=scenario,
            reward_profile=reward_weights,
            seed=int(seed),
            capture_frames=True,
            render_camera="roadside",
            observation_mode="auto",
            safety_shield=safety_shield,
            necessary_lane_changes_only=True,
            capture_trace=True,
        )

    for index, frame in enumerate(frames):
        frame_slot.image(frame, channels="RGB", width="stretch")
        progress_slot.progress(
            (index + 1) / max(len(frames), 1),
            text=f"Autonomy replay • frame {index + 1} of {len(frames)}",
        )
        if index > 0 and index <= len(result.trace):
            live_metrics_slot.markdown(
                road_telemetry_html(
                    result.trace[index - 1],
                    target_speed_mps=scenario.target_speed_mps,
                ),
                unsafe_allow_html=True,
            )
        if frame_delay:
            time.sleep(frame_delay)
    progress_slot.empty()

    metrics = result.metrics
    live_metrics_slot.empty()
    with live_metrics_slot.container():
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
        st.dataframe(pd.DataFrame([result.flat()]), width="stretch")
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
    with live_metrics_slot.container():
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

if v2_manifest:
    with st.expander("V2 best-model training record"):
        stage_rows = [
            {
                "Stage": level["scenario"].replace("_", " ").title(),
                "Training steps": level["training_steps"],
                "Target success": level["target_success_rate"],
                "Best observed success": level["best_evaluation"]["success_rate"],
                "95% lower bound": level["best_evaluation"][
                    "success_rate_wilson_95_lower"
                ],
                "Promoted": level["promoted"],
            }
            for level in v2_manifest["levels"]
        ]
        st.caption(
            f"{v2_manifest['total_steps']:,} total training steps · "
            f"seed {v2_manifest['seed']} · "
            f"{v2_manifest['observation_mode'].replace('_', ' ')} observations · "
            f"{v2_manifest['reward_profile'].replace('_', ' ')} reward profile"
        )
        st.dataframe(
            pd.DataFrame(stage_rows).style.format(
                {
                    "Target success": "{:.0%}",
                    "Best observed success": "{:.0%}",
                    "95% lower bound": "{:.1%}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        if not v2_manifest["confidence_target_achieved"]:
            st.info(
                "The observed 95% success target was reached, but the confidence-"
                "qualified target was not: the final 95% lower bound remains below 95%."
            )
