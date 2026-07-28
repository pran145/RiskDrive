"""Interactive RiskDrive replay and metric explorer."""

from __future__ import annotations

import os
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

from riskdrive.agents import (  # noqa: E402
    HazardAwareRuleBasedPolicy,
    RuleBasedPolicy,
    SB3Policy,
)
from riskdrive.config import (  # noqa: E402
    DASHBOARD_SCENARIOS,
    REWARD_PROFILES,
    TRAFFIC_SCENARIOS,
    RewardWeights,
)
from riskdrive.evaluation import run_episode  # noqa: E402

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
    demo_scenarios = list(DASHBOARD_SCENARIOS)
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
            illegal_lane_change_request=st.slider(
                "Illegal lane-request penalty",
                0.0,
                3.0,
                defaults.illegal_lane_change_request,
                0.05,
            ),
            safety_intervention=st.slider(
                "Safety-intervention penalty",
                0.0,
                2.0,
                defaults.safety_intervention,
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

if run:
    scenario = TRAFFIC_SCENARIOS[scenario_name]
    if agent_name == "Rule-based baseline":
        policy_type = (
            HazardAwareRuleBasedPolicy
            if scenario.dynamic_hazard or scenario.rear_end_risk
            else RuleBasedPolicy
        )
        policy = policy_type(target_speed_mps=scenario.target_speed_mps)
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
        )

    for index, frame in enumerate(frames):
        frame_slot.image(frame, channels="RGB", width="stretch")
        progress_slot.progress(
            (index + 1) / max(len(frames), 1),
            text=f"Autonomy replay • frame {index + 1} of {len(frames)}",
        )
        if frame_delay:
            time.sleep(frame_delay)
    progress_slot.empty()

    metrics = result.metrics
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
        if "scenario_variant" in metrics:
            st.metric(
                "Selected situation",
                metrics["scenario_variant"].replace("_", " ").title(),
            )
        if "flow_variant" in metrics:
            st.metric(
                "Flow level",
                metrics["flow_variant"].replace("_", " ").title(),
            )
        if "hazard_phase" in metrics:
            st.metric(
                "Hazard phase",
                metrics["hazard_phase"].replace("_", " ").title(),
            )
        initial_distance = metrics.get("hazard_initial_distance_m")
        if initial_distance is not None:
            st.metric("Random hazard placement", f"{initial_distance:.0f} m")
        blocked_lanes = metrics.get("hazard_blocked_lanes")
        if blocked_lanes:
            st.metric(
                "Blocked lanes",
                ", ".join(str(lane) for lane in blocked_lanes),
            )
        detection_distance = metrics.get("hazard_first_detected_distance_m")
        if detection_distance is not None:
            st.metric("First detection", f"{detection_distance:.0f} m")
        traffic_cue_distance = metrics.get(
            "hazard_first_traffic_cue_distance_m"
        )
        if traffic_cue_distance is not None:
            st.metric("Traffic trajectory cue", f"{traffic_cue_distance:.0f} m")
        st.metric(
            "Traffic hazard diversions",
            metrics.get("traffic_hazard_diversions", 0),
        )
        response_distance = metrics.get("hazard_first_response_distance_m")
        if response_distance is not None:
            st.metric("First planned response", f"{response_distance:.0f} m")
        st.metric("Near-collisions", metrics["near_collisions"])
        st.metric("Lane changes", metrics["lane_changes"])
        st.metric("Hard brakes", metrics["hard_brakes"])
        st.metric("Guard interventions", metrics["shield_interventions"])
        st.metric("Hazard collisions", int(metrics["hazard_collision"]))
        st.metric("Safe hazard stops", metrics["safe_hazard_stops"])
        st.metric(
            "Emergency hazard escapes",
            metrics["emergency_hazard_escapes"],
        )
        if "rear_end_event_mode" in metrics:
            st.metric(
                "Rear-end event",
                metrics["rear_end_event_mode"].replace("_", " ").title(),
            )
            st.metric(
                "Event lane",
                metrics["rear_end_event_lane"],
            )
            st.metric(
                "NPC rear-end collision",
                "Yes" if metrics["rear_end_npc_collision"] else "No",
            )
            st.metric(
                "Ego involved",
                "Yes" if metrics["rear_end_ego_involved"] else "No",
            )
            response_distance = metrics.get(
                "rear_end_first_response_distance_m"
            )
            if response_distance is not None:
                st.metric(
                    "First risk response",
                    f"{response_distance:.0f} m",
                )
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
