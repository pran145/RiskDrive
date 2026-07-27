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
- Aggressive, balanced, and cautious reward profiles.
- Direct dense-traffic DQN training.
- Five-stage curriculum DQN training with saved checkpoints.
- A transparent gap-based rule driver.
- Seeded episode evaluation with collision, success, speed, completion time,
  near-collision, lane-change, unsafe-lane-change, and hard-braking metrics.
- Generalization scenarios for aggressive traffic, denser traffic, and a
  different target speed.
- A Streamlit replay and results dashboard.

In HighwayEnv there is no fixed geographic destination. RiskDrive therefore
defines **success** as surviving the configured episode horizon without a
collision. This definition is used consistently by all agents.

## Project structure

```text
riskdrive/
  config.py       Traffic scenarios, curriculum, and reward profiles
  environment.py  HighwayEnv factory and RiskDrive reward wrapper
  metrics.py      Safety and comfort measurement
  agents.py       DQN adapter and rule-based baseline
  train.py        Direct and curriculum DQN training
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
  --profile balanced \
  --steps 5000
```

Direct dense-traffic training:

```bash
python -m riskdrive.train \
  --mode direct \
  --profile balanced \
  --steps 250000 \
  --seed 42
```

For a center-lane start with explicitly aligned, one-way traffic and room to
practice passing, train on `same_direction_flow`:

```bash
python -m riskdrive.train \
  --mode direct \
  --scenario same_direction_flow \
  --profile balanced \
  --steps 250000 \
  --seed 43 \
  --visualize
```

This produces:

```text
artifacts/models/direct_same_direction_flow_balanced.zip
```

The scenario starts the ego vehicle in the center lane at 25 m/s. Background
vehicles all face the same road direction and are paced between 21 and 27 m/s,
creating realistic safe-overtaking opportunities. The balanced reward includes
a falling-behind penalty and a safe-overtake bonus. These changes affect newly
trained models only; the included `selfdrivev1` remains the preserved 53%
benchmark.

### Watch training live

Add `--visualize` to show the current highway frame and rolling learning
metrics while DQN trains:

```bash
python -m riskdrive.train \
  --mode direct \
  --profile balanced \
  --steps 250000 \
  --seed 42 \
  --visualize
```

The live window contains:

- the car's current simulated traffic situation;
- episode return and its rolling mean;
- rolling success and collision rates; and
- rolling near-collision and hard-braking counts.

The display updates every 1,000 environment steps by default, avoiding the large
slowdown caused by rendering every action. Adjust it with
`--visualization-update-steps`; for example, `500` updates more often and
`5000` minimizes overhead. The rolling graphs use 50 episodes by default and
can be changed with `--visualization-window`.

The visualization is also saved for later review:

```text
artifacts/training/direct_balanced_seed42_history.csv
artifacts/training/direct_balanced_seed42_progress.png
```

The same flag works with curriculum training. The highway panel and CSV
`scenario` column identify the active curriculum level.

Curriculum training:

```bash
python -m riskdrive.train \
  --mode curriculum \
  --profile balanced \
  --steps-per-level 50000 \
  --promotion-episodes 20 \
  --promotion-success-rate 0.80 \
  --max-level-blocks 3 \
  --seed 42
```

Curriculum stages are `empty → light → moderate → dense → aggressive`.
Checkpoints and a training manifest are saved under `artifacts/models/`.
Each stage trains for one block and is evaluated on held-out seeds. It advances
only after meeting the success threshold; otherwise it tries another block, up
to `--max-level-blocks`, then stops and records the incomplete curriculum.
Repeat training with `--profile aggressive` and `--profile cautious` to compare
reward designs. Use multiple training seeds for final results; one seed is only
a demonstration, not reliable evidence.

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
The default dashboard scenario is `same_direction_flow`. All vehicles travel in
the same world direction. Because the camera follows the green ego vehicle,
slower vehicles can appear to move backward relative to the camera even though
their forward heading and speed remain positive.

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
- Live training monitor: `TrainingVisualizer` in
  `riskdrive/visualization.py`.
- Near-miss threshold: `near_gap_m` and `near_ttc_s` in
  `RiskDriveWrapper`.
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
