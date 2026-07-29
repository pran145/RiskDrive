# RiskDrive

RiskDrive is a research starter for comparing direct DQN training, curriculum
learning, and a rule-based driver in a simplified three-lane highway simulator.
It is deliberately structured around measurable safety outcomes instead of
training reward alone.

> This is a simulation and research project. It is not suitable for controlling
> a real vehicle.

## Current verified model

The repository includes [`selfdrivev1.zip`](artifacts/models/selfdrivev1.zip), a
balanced DQN agent trained directly in dense traffic for 250,000 steps with
training seed 42.

This checkpoint is a **legacy kinematics-only baseline**. It receives the
original `10 x 5` vehicle observation and does not know about road markings,
signals, tunnels, or the safety supervisor. Evaluation detects this shape and
automatically supplies the legacy observation while retaining the new action
rules. Train a new checkpoint to use the road-and-hazard-aware `115`-value
observation.

The merged repository also includes
[`selfdrivev2_seed45_best.zip`](artifacts/models/selfdrivev2_seed45_best.zip).
It expects the branch's 19-value lane-safety observation and is selected
automatically by both the evaluator and dashboard. Its manifest records the
pre-merge flow-curriculum results; because the merged environment now applies
the stricter signaling and road-marking controller, those historical numbers
must not be presented as post-merge evaluation results.

Its held-out dense-traffic evaluation used 100 scenarios beginning at seed
10,000:

| Metric | Result |
|---|---:|
| Success rate | **53% (53/100 episodes)** |
| Collision rate | 47% |
| Average speed | 20.17 m/s |
| Average completion time | 32.37 seconds |
| Near-collisions | 0.48 per episode |
| Unsafe lane changes | 0.05 per episode |
| Hard brakes | 2.84 per episode |

The episode-level evidence is in
[`direct_balanced_dense.csv`](artifacts/evaluations/direct_balanced_dense.csv),
with the aggregate report in
[`direct_balanced_dense.json`](artifacts/evaluations/direct_balanced_dense.json).
These are experimental simulation results, not real-world driving performance.

## What is included

- HighwayEnv with five discrete actions: lane left, idle/maintain, lane right,
  accelerate, and brake.
- Position-dependent broken and solid lane markings, including a conservative
  no-lane-change tunnel zone.
- A distance-based turn-signal state machine: 100 ft at or below 35 mph and
  300 ft above 35 mph, with one adjacent lane per completed maneuver.
- A minimum-risk safety supervisor that brakes first and only considers one
  verified same-direction escape lane when braking is insufficient.
- Collidable rockfall and landslide hazards with lane occupancy, TTC, stopping
  feasibility, safe-stop, and emergency-escape telemetry.
- A named 115-value observation containing the original 50 kinematics values,
  48 road-rule/controller values, and 17 natural-hazard values.
- A compatible 19-value lane-centric safety observation for imported v2 models.
- Aggressive, balanced, cautious, and collision-dominant `safety_v2` rewards.
- Five same-direction traffic scenarios and an 80%→95% curriculum.
- Direct dense-traffic DQN training.
- Flow, legacy, and natural-hazard curriculum training with saved checkpoints.
- Live roadside training visualization, loss/history CSV files, and PNG plots.
- Held-out validation with best-checkpoint selection and Wilson intervals.
- A transparent gap-based rule driver.
- Seeded episode evaluation with collision, success, speed, completion time,
  near-collision, lane-change, unsafe-lane-change, and hard-braking metrics.
- Generalization scenarios for aggressive traffic, denser traffic, and a
  different target speed.
- A Streamlit replay and results dashboard.

In HighwayEnv there is no fixed geographic destination. RiskDrive defines
**success** as completing the configured horizon without a collision. The
`safety_v2` profile additionally requires average speed to reach 70% of the
scenario target. Hazard episodes may instead finish successfully by clearing
the debris zone or stopping safely before an impassable full-road blockage.

## Project structure

```text
riskdrive/
  config.py       Traffic scenarios, curriculum, and reward profiles
  environment.py  HighwayEnv factory and RiskDrive reward wrapper
  hazards.py      Natural-hazard definitions, sensing, and scenario profiles
  road_environment.py  Segmented road construction and marking context
  road_rules.py    Boundary crossing semantics
  control.py       Signaling, one-lane maneuver lock, and safety supervisor
  observation.py   Fixed-size road-aware DQN observation encoder
  metrics.py      Safety and comfort measurement
  agents.py       DQN adapter and rule-based baseline
  train.py        Direct and curriculum DQN training
  checkpointing.py  Held-out validation and best-checkpoint selection
  visualization.py  Live/saved training plots and DQN loss history
  evaluation.py   Reusable seeded evaluation functions
  evaluate.py     Evaluation command-line interface
dashboard/app.py  Interactive same-seed replay
scripts/          Small utilities
tests/            Fast unit tests
artifacts/        Generated models, manifests, evaluations, and replays
```

## Setup

Python 3.10–3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run the fast checks:

```bash
pytest
python scripts/smoke_test.py
```

## Establish the baseline first

Evaluate the rule-based driver on 100 fixed dense-traffic seeds:

```bash
python -m riskdrive.evaluate \
  --agent rule \
  --scenario dense \
  --episodes 100 \
  --seed-start 10000 \
  --output artifacts/evaluations/rule_dense
```

The evaluator writes episode-level CSV data and a JSON summary. Reusing
`--seed-start 10000 --episodes 100` for every agent makes the comparisons paired
and reproducible.

## Train DQN agents

Start with a small pipeline check before spending the full compute budget:

```bash
python -m riskdrive.train \
  --mode direct \
  --scenario flow_easy \
  --profile safety_v2 \
  --observation-mode road_rules \
  --steps 12000 \
  --no-validation
```

Train a road-aware model and watch the roadside view, return, success,
collision, safety-event, and DQN-loss plots:

```bash
python -m riskdrive.train \
  --mode direct \
  --scenario same_direction_flow \
  --profile safety_v2 \
  --observation-mode road_rules \
  --steps 250000 \
  --seed 42 \
  --visualize
```

The monitor updates every 1,000 environment steps by default and writes
history/loss CSV files plus progress/loss PNG files under
`artifacts/training/`. Use `--visualization-update-steps`,
`--visualization-window`, and `--loss-window` to tune it.

Run the five-stage same-direction curriculum:

```bash
python -m riskdrive.train \
  --mode curriculum \
  --curriculum-kind flow \
  --profile safety_v2 \
  --observation-mode road_rules \
  --steps-per-level 200000 \
  --promotion-episodes 100 \
  --max-level-blocks 5 \
  --max-total-steps 5000000 \
  --seed 45 \
  --run-name road_rules_seed45 \
  --save-replay-buffer \
  --visualize
```

The flow stages are `flow_easy → flow_light → flow_moderate →
same_direction_flow → flow_challenge`, with promotion gates of 80%, 85%, 90%,
93%, and 95%. Every block saves a checkpoint and held-out evaluation. A 95%
observed rate is not a guarantee; inspect the Wilson lower confidence bound in
the manifest before making a safety claim.

Use `--observation-mode lane_safety` only for compatibility with the imported
v2 architecture, or `kinematics` for legacy models. New work intended to learn
markings, tunnel restrictions, signaling state, and emergency actions should
use `road_rules`.

### Train the isolated on-ramp merge model

The merge learner is independent from the existing highway agents. Its V2
observation contains 42 current-state values, including the front and rear
vehicles in the adjacent highway lane and their physical lateral motion. It
does not receive future routes or hidden NPC intent.

```bash
python -m riskdrive.merge.training \
  --traffic-level merge_extreme \
  --observation-version v2 \
  --successful-demonstrations-only \
  --demonstration-episodes 40 \
  --behavior-clone-epochs 50 \
  --steps 5000 \
  --seed 512 \
  --run-name merge_dqn_extreme_v2
```

Training saves both the behavior-cloned checkpoint and the subsequent DQN
checkpoint so they can be evaluated separately. The dashboard intentionally
loads only `artifacts/merge/merge_dqn_best.zip`; copy the selected checkpoint
to that path after held-out evaluation. The selected model remains unchanged
while `merge_extreme` now creates 51 NPCs with independent seeded headways and
lane start offsets. In a preliminary 20-seed check on this harder layout, the
existing model completed 16 merges with zero ego collisions.

### Train natural-hazard avoidance

The hazard curriculum progresses through legal dashed-line avoidance, stopping
before a solid-line full-road landslide, and a verified one-lane emergency
escape across a solid line:

```bash
python -m riskdrive.train \
  --mode curriculum \
  --curriculum-kind hazard \
  --profile safety_v2 \
  --observation-mode road_rules \
  --steps-per-level 200000 \
  --promotion-episodes 100 \
  --max-level-blocks 5 \
  --seed 46 \
  --run-name hazard_avoidance_seed46 \
  --visualize
```

The promotion gates are 85%, 90%, and 95%. The dashboard exposes all three
`hazard_*` scenarios for deterministic replay. Promotion also requires zero
hazard collisions and the stage-specific behavior: disciplined ordinary
requests, a safe stop, or a verified emergency escape.

The additive `hazard_flow_easy`, `hazard_flow_light`,
`hazard_flow_moderate`, and `hazard_flow_challenge` scenarios preserve their
matching flow level. Distant rockfall and landslide hazards exist from reset,
use seeded random longitudinal positions and blocked lanes, enter a 300 m ego
sensor envelope with distance-dependent confidence, and leave room for a
signaled early merge or comfortable stop. Hazard-aware surrounding IDM traffic
can perceive a partial blockage from farther away and merge into an available
lane rather than disappearing. Its lateral `y`/`vy` trajectory remains in the
standard kinematics observation, allowing the learned ego policy to treat
upstream diversions as an indirect hazard cue before direct detection. A smaller
share of episodes retain a genuinely sudden rockfall for emergency-response
testing; spawning waits for a clear footprint instead of removing traffic.
`hazard_mixed` samples both the flow difficulty and hazard type. A five-second
recovery phase follows successful avoidance, so the replay does not end
immediately. Telemetry reports the selected `flow_variant`, `scenario_variant`,
event phase, first detection distance, and first planned-response distance.

Train the four flow-with-hazard levels in order with:

```bash
python -m riskdrive.train \
  --mode curriculum \
  --curriculum-kind hazard_flow \
  --profile safety_v2 \
  --observation-mode road_rules \
  --steps-per-level 200000 \
  --seed 47 \
  --run-name hazard_flow_seed47
```

### Evaluate random front-vehicle rear-end risk

`rear_end_risk` adds one seeded pair of actors 100–180 m ahead of the ego.
Between 5 and 12 seconds, the leader may brake while the follower has either a
long collision-producing delay, a short near-miss response, or no event at all.
The event lane, timing, gap, distance, and outcome vary by seed. The learned ego
receives no privileged outcome flag: it must use the normal kinematics
observation to recognize shrinking gaps, hard braking, and a developing
lane blockage. Episode telemetry records the NPC collision, ego involvement,
and the ego's first braking or accepted lane-change response distance.

## Evaluate a learned model

```bash
python -m riskdrive.evaluate \
  --agent model \
  --model artifacts/models/curriculum_balanced.zip \
  --profile balanced \
  --scenario dense \
  --episodes 100 \
  --seed-start 10000 \
  --output artifacts/evaluations/curriculum_balanced_dense
```

Repeat the exact command for `direct_balanced.zip`, then test held-out scenarios:

```bash
python -m riskdrive.evaluate --agent model \
  --model artifacts/models/curriculum_balanced.zip \
  --scenario aggressive --episodes 100 \
  --output artifacts/evaluations/curriculum_balanced_aggressive

python -m riskdrive.evaluate --agent model \
  --model artifacts/models/curriculum_balanced.zip \
  --scenario unseen_dense --episodes 100 \
  --output artifacts/evaluations/curriculum_balanced_unseen_dense

python -m riskdrive.evaluate --agent model \
  --model artifacts/models/curriculum_balanced.zip \
  --scenario different_speed_limit --episodes 100 \
  --output artifacts/evaluations/curriculum_balanced_speed_limit
```

## Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard finds saved `.zip` models automatically. Select an agent,
scenario, and traffic seed to replay comparable episodes. Reward sliders change
how an episode is **scored**; they do not retrain a loaded model.

To load the included model directly:

```python
from stable_baselines3 import DQN

model = DQN.load("artifacts/models/selfdrivev1.zip")
```

## Where to fine-tune

- Reward tradeoffs: `REWARD_PROFILES` in `riskdrive/config.py`.
- Traffic density and difficulty: `TRAFFIC_SCENARIOS` in
  `riskdrive/config.py`.
- DQN architecture and hyperparameters: `build_model()` in
  `riskdrive/train.py`.
- Near-miss threshold: `near_gap_m` and `near_ttc_s` in
  `RiskDriveWrapper`.
- Road segments and markings: `ROAD_PROFILES` in
  `riskdrive/road_environment.py`.
- Engineering safety thresholds: `SafetyConfig` in `riskdrive/control.py`.
- Hard-braking threshold: `hard_brake_mps2` in `RiskDriveWrapper`.
- Rule-driver gaps and target speed: `RuleBasedPolicy` in
  `riskdrive/agents.py`.

Change one experimental factor at a time, retain the same evaluation seeds, and
record the code revision, model seed, training steps, reward profile, and
scenario. Compare collision and success confidence intervals before making
claims about efficiency.

## Recommended first experiment

1. Run the rule baseline on seeds 10000–10099.
2. Train balanced direct and balanced curriculum agents with the same compute
   budget and three or more training seeds each.
3. Evaluate every saved model on the same 100 seeds.
4. Repeat on `aggressive` and `unseen_dense`.
5. Compare mean collision rate first, then speed and completion time among
   agents with acceptable safety.
6. Only after the pipeline is stable, train aggressive and cautious reward
   variants.

Do not report an improvement until the evaluation files actually support it.
