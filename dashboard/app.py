"""Interactive RiskDrive replay and metric explorer."""

from __future__ import annotations

import json
import os
import random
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

from riskdrive.agents import (  # noqa: E402
    LaneStrategyPolicy,
    RuleBasedPolicy,
    SB3Policy,
)
from riskdrive.config import (  # noqa: E402
    REWARD_PROFILES,
    TRAFFIC_SCENARIOS,
    RewardWeights,
)
from riskdrive.environment import make_env  # noqa: E402
from riskdrive.evaluation import EpisodeResult, run_episode  # noqa: E402
from riskdrive.interactive import ManualDriveSession  # noqa: E402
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

MAX_SIMULATION_SEED = 2**32 - 1
DEFAULT_TRAFFIC_STRESS_MULTIPLIER = 5.0
LIVE_RENDER_FPS = 15
TRAINED_POLICY_FPS = 5
LIVE_FRAME_INTERVAL_SECONDS = 1.0 / LIVE_RENDER_FPS
DASHBOARD_TEST_DURATION_SECONDS = 120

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
    "selfdrivev5.zip",
    "selfdrivev4.zip",
    "selfdrivev3.zip",
    "selfdrivev2.zip",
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
if "riskdrive_scenario" not in st.session_state:
    st.session_state["riskdrive_scenario"] = "flow_challenge"
if "riskdrive_seed" not in st.session_state:
    st.session_state["riskdrive_seed"] = 50_002
manual_controls_slot = None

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
    random_test = st.button("🎲 Random test", use_container_width=True)
    if random_test:
        st.session_state["riskdrive_scenario"] = random.choice(demo_scenarios)
        st.session_state["riskdrive_seed"] = random.randint(0, MAX_SIMULATION_SEED)
    scenario_name = st.selectbox(
        "Traffic scenario",
        demo_scenarios,
        index=None,
        key="riskdrive_scenario",
    )
    seed = st.number_input(
        "Traffic seed",
        min_value=0,
        max_value=MAX_SIMULATION_SEED,
        value=None,
        step=1,
        key="riskdrive_seed",
    )
    frame_delay = st.slider("Replay delay", 0.0, 0.15, 0.03, 0.01)
    traffic_vehicle_count = st.slider(
        "Surrounding cars",
        min_value=20,
        max_value=50,
        value=50,
        step=1,
        help="Choose the exact number of randomized surrounding vehicles.",
    )
    traffic_intensity = st.slider(
        "Traffic stress",
        min_value=1.0,
        max_value=5.0,
        value=DEFAULT_TRAFFIC_STRESS_MULTIPLIER,
        step=0.5,
        help=(
            "Higher values increase lane-change pressure and braking "
            "frequency, force, and duration."
        ),
    )
    st.warning(
        f"TRAFFIC TEST: {traffic_vehicle_count} surrounding cars at "
        f"{traffic_intensity:.1f}× randomized stress."
    )
    safety_shield = st.checkbox(
        "Maximum-safety supervisor",
        value=True,
        disabled=True,
        help=(
            "Always enabled: early following control, emergency braking, and "
            "request-only lane-change checks."
        ),
    )
    lane_strategy_labels = {
        "Last resort": "last_resort",
        "Fastest safe route": "fastest_safe_route",
        "Manual lane request": "manual",
    }
    lane_strategy_label = st.selectbox(
        "Lane-change strategy",
        list(lane_strategy_labels),
        help=(
            "Last resort minimizes lane changes. Fastest safe route actively "
            "passes blocked traffic. Manual gives you live lane buttons."
        ),
    )
    lane_change_strategy = lane_strategy_labels[lane_strategy_label]
    if lane_change_strategy == "manual":
        st.caption("Start the drive, then control the live session below.")
        manual_controls_slot = st.empty()
    lane_guard_description = {
        "last_resort": "Pass only when blocked",
        "fastest_safe_route": "Choose the fastest safe lane",
        "manual": "Live Left / Keep / Right control",
    }[lane_change_strategy]
    st.markdown(
        f"""
        <div class="guard-card">
          <div class="guard-label">LANE CONTROL</div>
          <div class="guard-value">{lane_guard_description}</div>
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
            index=profile_names.index("flow_safe_max"),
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
                "Collision penalty", 0.0, 200.0, defaults.collision, 0.5
            ),
            near_collision=st.slider(
                "Near-collision penalty", 0.0, 5.0, defaults.near_collision, 0.05
            ),
            unsafe_lane_change=st.slider(
                "Unsafe lane-change penalty",
                0.0,
                10.0,
                defaults.unsafe_lane_change,
                0.05,
            ),
            hard_braking=st.slider(
                "Hard-braking penalty", 0.0, 1.0, defaults.hard_braking, 0.01
            ),
            overspeed=st.slider(
                "Overspeed penalty", 0.0, 1.0, defaults.overspeed, 0.01
            ),
            supervisor_intervention=st.slider(
                "Safety-supervisor intervention penalty",
                0.0,
                6.0,
                defaults.supervisor_intervention,
                0.05,
            ),
            completion_bonus=st.slider(
                "Safe-completion bonus",
                0.0,
                60.0,
                defaults.completion_bonus,
                0.5,
            ),
        )
    start_button_label = (
        "Start interactive drive"
        if lane_change_strategy == "manual"
        else "Start autonomy replay"
    )
    manual_run = st.button(
        start_button_label,
        type="primary",
        use_container_width=True,
    )
    run = manual_run or random_test

if random_test:
    st.toast(
        f"Random test selected: {scenario_name.replace('_', ' ')} • seed {int(seed)}",
        icon="🎲",
    )

telemetry_columns = st.columns(4)
telemetry_columns[0].metric("AI model", agent_name.removesuffix(".zip"))
telemetry_columns[1].metric("Scenario", scenario_name.replace("_", " ").title())
telemetry_columns[2].metric("Lane policy", lane_strategy_label)
telemetry_columns[3].metric(
    "Traffic stress",
    f"{traffic_intensity:.1f}× / {traffic_vehicle_count} cars",
)

if agent_name == "selfdrivev2.zip" and v2_manifest:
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

scenario = TRAFFIC_SCENARIOS[scenario_name].with_overrides(
    duration_seconds=DASHBOARD_TEST_DURATION_SECONDS
)
result: EpisodeResult | None = None
manual_session: ManualDriveSession | None = None
if lane_change_strategy == "manual":
    if run:
        previous_session = st.session_state.get("riskdrive_manual_session")
        if isinstance(previous_session, ManualDriveSession):
            previous_session.close()
        if agent_name == "Rule-based baseline":
            base_policy = RuleBasedPolicy(
                target_speed_mps=scenario.target_speed_mps
            )
        else:
            base_policy = SB3Policy.load(models_dir / agent_name)
        observation_mode = str(
            getattr(base_policy, "observation_mode", "kinematics")
        )
        manual_env = make_env(
            scenario,
            reward_weights,
            render_mode="rgb_array",
            render_camera="roadside",
            observation_mode=observation_mode,
            safety_shield=safety_shield,
            randomize_background_traffic=True,
            background_traffic_intensity=float(traffic_intensity),
            background_vehicle_overload=True,
            background_vehicle_count=int(traffic_vehicle_count),
            maximum_safety_supervisor=True,
            necessary_lane_changes_only=True,
            smooth_following=True,
            lane_change_strategy="manual",
            policy_frequency_hz=LIVE_RENDER_FPS,
        )
        observation, reset_info = manual_env.reset(seed=int(seed))
        st.session_state["riskdrive_manual_session"] = ManualDriveSession(
            env=manual_env,
            policy=base_policy,
            observation=observation,
            reset_info=reset_info,
            model_decision_interval=LIVE_RENDER_FPS // TRAINED_POLICY_FPS,
        )
        st.session_state.pop("riskdrive_pending_manual_command", None)

    saved_session = st.session_state.get("riskdrive_manual_session")
    if isinstance(saved_session, ManualDriveSession):
        manual_session = saved_session

    @st.fragment
    def render_manual_controls() -> None:
        if manual_controls_slot is None:
            return
        with manual_controls_slot.container():
            left_button, keep_button, right_button = st.columns(3)
            if left_button.button("← Left", key="manual_lane_left"):
                st.session_state["riskdrive_pending_manual_command"] = "left"
            if keep_button.button("Keep", key="manual_lane_keep"):
                st.session_state["riskdrive_pending_manual_command"] = "keep"
            if right_button.button("Right →", key="manual_lane_right"):
                st.session_state["riskdrive_pending_manual_command"] = "right"

    render_manual_controls()

    live_refresh_interval = (
        LIVE_FRAME_INTERVAL_SECONDS
        if manual_session is not None and not manual_session.finished
        else None
    )

    @st.fragment(run_every=live_refresh_interval)
    def render_live_manual_drive() -> None:
        live_session = st.session_state.get("riskdrive_manual_session")
        pending_command = st.session_state.pop(
            "riskdrive_pending_manual_command",
            None,
        )
        if not isinstance(live_session, ManualDriveSession):
            if pending_command is not None:
                progress_slot.warning("Start the manual drive first")
            return

        was_finished = live_session.finished
        if pending_command is not None:
            live_session.command(str(pending_command))
        elif not live_session.finished:
            live_session.tick()
        frame_slot.image(
            live_session.frame,
            channels="RGB",
            width="stretch",
        )
        if live_session.status in {
            "cannot go further",
            "Not safe lane change",
        }:
            progress_slot.warning(live_session.status)
        else:
            progress_slot.info(
                f"{live_session.status} • {LIVE_RENDER_FPS} FPS live view"
            )
        if not was_finished and live_session.finished:
            st.rerun()

    render_live_manual_drive()

    if manual_session is not None:
        result = EpisodeResult(
            seed=int(seed),
            scenario=scenario.name,
            metrics=manual_session.metrics(),
        )
elif run:
    previous_session = st.session_state.pop(
        "riskdrive_manual_session",
        None,
    )
    if isinstance(previous_session, ManualDriveSession):
        previous_session.close()
    if agent_name == "Rule-based baseline":
        base_policy = RuleBasedPolicy(target_speed_mps=scenario.target_speed_mps)
    else:
        base_policy = SB3Policy.load(models_dir / agent_name)
    policy = LaneStrategyPolicy(
        base_policy,
        strategy=lane_change_strategy,
        manual_direction="keep",
    )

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
            randomize_background_traffic=True,
            background_traffic_intensity=float(traffic_intensity),
            background_vehicle_overload=True,
            background_vehicle_count=int(traffic_vehicle_count),
            maximum_safety_supervisor=True,
            necessary_lane_changes_only=True,
            smooth_following=True,
            lane_change_strategy=lane_change_strategy,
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

if result is not None:
    metrics = result.metrics
    live_metrics_slot.empty()
    with live_metrics_slot.container():
        if manual_session is not None and not manual_session.finished:
            outcome = manual_session.status.upper()
            outcome_color = "#3d8dff"
        elif metrics["collision"]:
            outcome = "COLLISION"
            outcome_color = "#ff5c5c"
        else:
            outcome = "SUCCESS — NO COLLISION"
            outcome_color = "#35d07f"
        st.markdown(
            f"""
            <div class="guard-card" style="border-color:{outcome_color};">
              <div class="guard-label">DRIVE STATE</div>
              <div class="guard-value" style="color:{outcome_color};">{outcome}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        collision_free_status = (
            "In progress"
            if manual_session is not None and not manual_session.finished
            else ("Yes" if metrics["success"] else "No")
        )
        st.metric("Collision-free success", collision_free_status)
        st.metric(
            "Flow-adjusted result",
            "Pass" if metrics["flow_adjusted_success"] else "Needs improvement",
        )
        st.metric("Average speed", f'{metrics["average_speed_mps"]:.1f} m/s')
        st.metric(
            "Traffic-limited time",
            f'{metrics["traffic_limited_fraction"]:.0%}',
        )
        st.metric(
            "Open-road speed compliance",
            f'{metrics["speed_opportunity_compliance"]:.0%}',
        )
        st.metric("Avoidable slow steps", metrics["avoidable_slow_steps"])
        st.metric(
            "Initial traffic ahead",
            metrics["initial_background_vehicles_ahead"],
        )
        st.metric(
            "Initial traffic behind",
            metrics["initial_background_vehicles_behind"],
        )
        st.metric(
            "Rear catch-up cars",
            metrics["initial_rear_catchup_vehicles"],
        )
        st.metric("Near-collisions", metrics["near_collisions"])
        st.metric("Lane changes", metrics["lane_changes"])
        st.metric("Hard brakes", metrics["hard_brakes"])
        st.metric("Traffic lane changes", metrics["background_lane_changes"])
        st.metric("Traffic hard brakes", metrics["background_hard_brakes"])
        st.metric(
            "Closest bumper gap",
            f'{metrics["minimum_following_gap_m"]:.1f} m',
        )
        st.metric(
            "Sub-1-car gap events",
            metrics["following_gap_violations"],
        )
        st.metric(
            "Dangerous guard rescues",
            metrics["dangerous_supervisor_interventions"],
        )
        st.metric(
            "Routine guard corrections",
            metrics["routine_supervisor_interventions"],
        )
        st.caption(
            "Success means completing without a collision. Flow-adjusted result "
            "separately checks speed opportunity. Dangerous rescues prevent an "
            "imminent unsafe action; routine corrections enforce flow, following "
            "distance, and the selected lane strategy."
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
            Blue path guidance • same-direction traffic • request-only lane changes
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
        st.metric("Following target", "7.5 m / 1.5 cars")
        st.metric("Emergency buffer", "5 m / 1 car")
        st.metric("Braking response", "≤ 20 m or TTC ≤ 6 s")
        st.metric("Low-speed policy", "Allowed when all safe options are blocked")
        st.metric("Lane changes", lane_guard_description)
        st.metric(
            "Traffic behavior",
            f"{traffic_intensity:.1f}× stress • {traffic_vehicle_count} cars",
        )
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
