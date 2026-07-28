"""Interactive RiskDrive replay and metric explorer."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from riskdrive.agents import RuleBasedPolicy, SB3Policy  # noqa: E402
from riskdrive.config import (  # noqa: E402
    REWARD_PROFILES,
    TRAFFIC_SCENARIOS,
    RewardWeights,
)
from riskdrive.evaluation import run_episode  # noqa: E402

st.set_page_config(page_title="RiskDrive", page_icon="🚘", layout="wide")
st.title("RiskDrive")
st.caption("Compare safe-driving behavior under identical seeded highway scenarios.")

models_dir = PROJECT_ROOT / "artifacts" / "models"
model_files = sorted(models_dir.glob("*.zip"))
agent_options = ["Rule-based baseline", *[path.name for path in model_files]]

with st.sidebar:
    st.header("Experiment")
    agent_name = st.selectbox("Agent", agent_options)
    scenario_name = st.selectbox(
        "Traffic scenario",
        list(TRAFFIC_SCENARIOS),
        index=list(TRAFFIC_SCENARIOS).index("dense"),
    )
    seed = st.number_input("Traffic seed", min_value=0, value=10_000, step=1)
    frame_delay = st.slider("Replay delay (seconds)", 0.0, 0.25, 0.04, 0.01)

    st.subheader("Reward weights")
    st.caption("These controls rescore the replay; they do not retrain a model.")
    profile_name = st.selectbox("Starting profile", list(REWARD_PROFILES), index=1)
    defaults = REWARD_PROFILES[profile_name]
    reward_weights = RewardWeights(
        progress=st.slider("Progress", 0.0, 1.0, defaults.progress, 0.01),
        safe_speed=st.slider("Safe speed", 0.0, 1.0, defaults.safe_speed, 0.01),
        collision=st.slider("Collision penalty", 0.0, 15.0, defaults.collision, 0.25),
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
            "Illegal lane-change request penalty",
            0.0,
            3.0,
            defaults.illegal_lane_change_request,
            0.05,
        ),
        safety_intervention=st.slider(
            "Safety intervention penalty",
            0.0,
            3.0,
            defaults.safety_intervention,
            0.05,
        ),
        hard_braking=st.slider(
            "Hard-braking penalty", 0.0, 1.0, defaults.hard_braking, 0.01
        ),
        overspeed=st.slider(
            "Overspeed penalty", 0.0, 1.0, defaults.overspeed, 0.01
        ),
    )
    run = st.button("Run identical-seed replay", type="primary")

simulation_column, metrics_column = st.columns([2, 1])
frame_slot = simulation_column.empty()
metrics_slot = metrics_column.empty()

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
        )

    for frame in frames:
        frame_slot.image(frame, channels="RGB", use_container_width=True)
        if frame_delay:
            time.sleep(frame_delay)

    metrics = result.metrics
    metrics_slot.metric("Outcome", "Success" if metrics["success"] else "Collision")
    metrics_slot.metric("Average speed", f'{metrics["average_speed_mps"]:.1f} m/s')
    metrics_slot.metric("Near-collisions", metrics["near_collisions"])
    metrics_slot.metric("Lane changes", metrics["lane_changes"])
    metrics_slot.metric(
        "Rejected lane requests",
        metrics["rejected_lane_change_requests"],
    )
    metrics_slot.metric(
        "Safety interventions",
        metrics["safety_intervention_steps"],
    )
    metrics_slot.metric("Hard brakes", metrics["hard_brakes"])
    st.subheader("Episode metrics")
    st.dataframe(pd.DataFrame([result.flat()]), use_container_width=True)
else:
    frame_slot.info("Choose an agent and seed, then run a replay.")
    if not model_files:
        metrics_slot.warning(
            "No trained .zip models found yet. The rule-based baseline is ready to run."
        )

evaluation_files = sorted((PROJECT_ROOT / "artifacts" / "evaluations").glob("*.csv"))
if evaluation_files:
    st.subheader("Saved evaluation results")
    selected_file = st.selectbox("Evaluation file", evaluation_files, format_func=lambda p: p.name)
    evaluation_data = pd.read_csv(selected_file)
    st.dataframe(evaluation_data, use_container_width=True)
    if {"seed", "average_speed_mps"}.issubset(evaluation_data.columns):
        st.line_chart(evaluation_data, x="seed", y="average_speed_mps")
