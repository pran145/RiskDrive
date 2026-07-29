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

## Retained model archive

The model directory intentionally contains one loadable model for each project
generation:

| Version | Retained file | Selection |
|---|---|---|
| V1 | `artifacts/models/selfdrivev1.zip` | Original 53% direct-training baseline |
| V2 | `artifacts/models/selfdrivev2.zip` | Best checkpoint declared by the V2 curriculum manifest |
| V3 | `artifacts/models/selfdrivev3.zip` | Best checkpoint declared by the maximum-safety manifest |
| V4 | `artifacts/models/selfdrivev4.zip` | Best checkpoint declared by the flow-aware manifest |
| V5 | `artifacts/models/selfdrivev5.zip` | Best checkpoint declared by the final 5M-step manifest |

Intermediate and inferior model ZIPs were pruned. Their manifest history,
training CSVs, plots, evaluation reports, and replay buffers remain available
for audit and continued research. Historical checkpoint paths inside manifest
level records are provenance only and no longer identify retained files.

## What is included

- HighwayEnv with five discrete actions: lane left, idle/maintain, lane right,
  accelerate, and brake.
- Aggressive, balanced, cautious, collision-dominant `safety_v2`,
  maximum-penalty `safety_max`, and opportunity-aware `flow_safe_max` rewards.
- Direct dense-traffic DQN training.
- A five-stage same-direction curriculum with 80%→95% promotion gates.
- Lane-centric safety observations with front/rear gaps and closing speeds.
- Held-out validation, best-checkpoint saving, and explicit 95% qualification.
- Optional runtime safety shield with separately reported intervention counts.
- A transparent gap-based rule driver.
- Seeded episode evaluation with collision, success, speed, completion time,
  near-collision, lane-change, unsafe-lane-change, and hard-braking metrics.
- Generalization scenarios for aggressive traffic, denser traffic, and a
  different target speed.
- A Streamlit replay and results dashboard.

In HighwayEnv there is no fixed geographic destination. RiskDrive defines
**success** as an episode with no recorded collision. The separate
**flow-adjusted success** metric additionally requires completing the horizon
and maintaining adequate speed whenever a safe traffic opportunity exists. Low
speed is accepted by the flow metric when the current lane is blocked within
30 m and neither adjacent lane has both the required safety margins and a
meaningful advantage. This keeps the primary safety result easy to interpret
without hiding whether a collision-free model stopped unnecessarily on an open
road.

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
python -m scripts.smoke_test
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
  --observation-mode lane_safety \
  --steps 12000 \
  --no-validation
```

Direct dense-traffic training:

```bash
python -m riskdrive.train \
  --mode direct \
  --scenario dense \
  --profile balanced \
  --observation-mode kinematics \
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
artifacts/models/direct_same_direction_flow_balanced_lane_safety_seed43.zip
```

The scenario starts the ego vehicle in the center lane at 25 m/s. Background
vehicles all face the same road direction and are paced between 21 and 27 m/s,
creating realistic safe-overtaking opportunities. The balanced reward includes
a falling-behind penalty and a safe-overtake bonus. These changes affect newly
trained models only; the included `selfdrivev1` remains the preserved 53%
benchmark.

### Watch training live

Every training command now shows a low-overhead terminal progress bar with
overall steps, current curriculum level and block, elapsed time, throughput,
and estimated time remaining. The percentage is the fraction of the configured
step budget; curriculum training can complete early when every safety gate
passes. Use `--progress-update-seconds` to adjust its update interval or
`--no-progress-bar` to disable it.

Add `--visualize` to also show the current highway frame and rolling learning
metrics while DQN trains. New safety-v2 runs use a 10,000-step replay-buffer
warm-up:

```bash
python -m riskdrive.train \
  --mode direct \
  --scenario same_direction_flow \
  --profile safety_v2 \
  --observation-mode lane_safety \
  --steps 250000 \
  --seed 42 \
  --visualize
```

The live window contains:

- the car's current simulated traffic situation;
- the raw DQN Huber loss and its smoothed loss curve;
- episode return and its rolling mean;
- rolling collision-free success and collision rates; and
- rolling near-collision and hard-braking counts.

The display updates every 1,000 environment steps by default, avoiding the large
slowdown caused by rendering every action. Adjust it with
`--visualization-update-steps`; for example, `500` updates more often and
`5000` minimizes overhead. The rolling graphs use 50 episodes by default and
can be changed with `--visualization-window`.
The loss curve uses a 100-optimizer-update rolling mean by default; change that
with `--loss-window`. Loss appears after the configured `--learning-starts`
replay-buffer warm-up.

The visualization is also saved for later review:

```text
artifacts/training/direct_same_direction_flow_safety_v2_lane_safety_seed42_history.csv
artifacts/training/direct_same_direction_flow_safety_v2_lane_safety_seed42_loss.csv
artifacts/training/direct_same_direction_flow_safety_v2_lane_safety_seed42_progress.png
artifacts/training/direct_same_direction_flow_safety_v2_lane_safety_seed42_loss.png
```

The loss CSV contains the raw loss from every optimizer update. A decreasing
loss can show that the Q-network is fitting its temporal-difference targets,
but it is not an accuracy score: use it together with rising success rate and
falling collision rate when deciding whether the driving policy improved.

The same flag works with curriculum training. The highway panel and CSV
`scenario` column identify the active curriculum level.

### 95%-target safety curriculum

No training command can guarantee a result before evaluation. This pipeline
only reports the target as achieved after the final `flow_challenge` level
scores at least 95% success on its held-out promotion episodes:

```bash
python -m riskdrive.train \
  --mode curriculum \
  --curriculum-kind flow \
  --profile safety_v2 \
  --observation-mode lane_safety \
  --steps-per-level 200000 \
  --promotion-episodes 100 \
  --max-level-blocks 5 \
  --max-total-steps 5000000 \
  --seed 45 \
  --run-name selfdrivev2_seed45 \
  --save-replay-buffer \
  --visualize
```

The stages and required held-out success rates are:

| Stage | Traffic | Promotion gate |
|---|---|---:|
| 1 | `flow_easy` | 80% |
| 2 | `flow_light` | 85% |
| 3 | `flow_moderate` | 90% |
| 4 | `same_direction_flow` | 93% |
| 5 | `flow_challenge` | 95% |

Every block receives a checkpoint and evaluation. If a level fails after the
maximum number of blocks, training stops and the manifest records
`"observed_target_achieved": false`. Existing models are not overwritten
because `--run-name` creates distinct output names.
The default hard curriculum budget is 5,000,000 steps. With five levels,
200,000 steps per block, and five blocks per level, the run cannot exceed that
budget and may finish earlier when every promotion gate passes.

For direct training, validation runs every 25,000 steps on fixed unseen seeds
and saves `<run-name>_best.zip`. Use `--stop-on-target` to stop after observed
validation success reaches the configured target.

### Maximum-safety 1×→5× curriculum

This is the strongest simulated-safety training mode. It starts with almost no
traffic, then increases both the number of surrounding cars and randomized
traffic stress:

| Stage | Cars | Stress | Success gate |
|---|---:|---:|---:|
| `safety_sparse_1x` | 2 | 1× | 90% |
| `safety_light_1_5x` | 6 | 1.5× | 92% |
| `safety_moderate_2x` | 12 | 2× | 93% |
| `safety_busy_2_5x` | 20 | 2.5× | 94% |
| `safety_dense_3x` | 30 | 3× | 95% |
| `safety_heavy_4x` | 40 | 4× | 95% |
| `safety_overload_5x` | 50 | 5× | 95% |

Every stage trains with the maximum-safety supervisor and evaluates on unseen,
deterministic seed ranges. Promotion requires the success percentage shown
above, zero collisions, zero sub-5-m following-buffer events, zero unsafe lane
changes, and zero **dangerous** supervisor rescues. Routine flow corrections
are allowed only up to `0.05` per episode (at most 10 across a 200-episode
promotion test). This prevents a weak policy from qualifying because the
runtime rescued unsafe behavior while still allowing rare, non-dangerous
corrections such as rejecting an unnecessary brake.
Qualification traffic now explicitly surrounds the ego vehicle at reset:
approximately 20% of background cars begin behind it and 80% begin ahead.
Rear traffic is placed in the ego lane first and then distributed across
adjacent lanes, with 30 m initial center-to-center clearance and 25 m spacing
between rear rows. A seeded half of the rear group starts 2–4 m/s faster,
within each scenario's speed range, so those cars approach naturally during
the episode instead of spawning dangerously close. All vehicles still travel
in the same direction. Qualification episodes retain their 60-second horizon
for comparable results, while dashboard driving tests run for 120 seconds so
rear catch-up behavior and longer-term decisions are easier to observe. Every
promotion test must report both ahead and rear traffic in 100% of its episodes
or the test is rejected as invalid.

Run up to five million steps:

```bash
python -m riskdrive.train \
  --mode curriculum \
  --curriculum-kind safety \
  --profile safety_max \
  --observation-mode lane_safety \
  --steps-per-level 200000 \
  --promotion-episodes 200 \
  --max-level-blocks 5 \
  --max-total-steps 5000000 \
  --seed 42 \
  --run-name selfdrivev3_maxsafety \
  --save-replay-buffer \
  --visualize
```

The retained V3 output is `artifacts/models/selfdrivev3.zip`. Its training
provenance remains in
`artifacts/models/selfdrivev3_maxsafety_manifest.json` and the loss/progress
plots under `artifacts/training/`. Training stops at a stage that cannot pass
after five blocks instead of presenting an unsafe checkpoint as qualified.

No finite simulator test can guarantee zero crashes in every possible future
condition. Here, “maximum safety” means strong preventive controls and a zero
observed-event gate over the configured held-out seeds; it does not make the
project suitable for a real vehicle.

### Fine-tune for maximum safe traffic flow

`flow_safe_max` retains a `-150` collision penalty and strict lane/gap safety,
but increases the incentive to maintain 25 m/s whenever a safe route exists
and rewards a necessary safe pass. When all safe options are blocked, its
speed-deficit penalty is disabled and the safe-speed target becomes the lead
vehicle's speed.

Resume the best safety checkpoint at level 3 (the 2× stage) with a fresh replay
buffer because the reward definition changed:

```bash
python -m riskdrive.train \
  --mode curriculum \
  --curriculum-kind safety \
  --start-level 3 \
  --profile flow_safe_max \
  --observation-mode lane_safety \
  --resume-model artifacts/models/selfdrivev3.zip \
  --steps-per-level 200000 \
  --promotion-episodes 200 \
  --max-level-blocks 5 \
  --max-total-steps 5000000 \
  --seed 43 \
  --run-name selfdrivev4_flowaware \
  --save-replay-buffer \
  --visualize
```

Do not pass the older replay buffer: it contains rewards calculated under the
previous fixed-speed definition.

If the strict zero-event gate stops a run before overload traffic, a separate
research run can continue through every remaining stage with
`--continue-on-promotion-failure`. This guarantees exposure to the 5× training
scenario, not successful qualification. Failed gates remain in the manifest,
`completed_all_levels` stays false, and only `reached_final_level` becomes true.

After `selfdrivev4_flowaware` finishes, continue from its safest checkpoint:

```bash
python -m riskdrive.train \
  --mode curriculum \
  --curriculum-kind safety \
  --start-level 4 \
  --continue-on-promotion-failure \
  --profile flow_safe_max \
  --observation-mode lane_safety \
  --resume-model artifacts/models/selfdrivev4.zip \
  --steps-per-level 200000 \
  --promotion-episodes 200 \
  --max-level-blocks 5 \
  --max-total-steps 5000000 \
  --seed 44 \
  --run-name selfdrivev4_overload_forced \
  --save-replay-buffer \
  --visualize
```

For the final V5 run, use the dedicated five-stage curriculum. It trains five
200,000-step blocks—exactly 1,000,000 steps—at each of 1×, 2×, 3×, 4×, and 5×,
continuing through intermediate gate failures while recording them:

```bash
python -m riskdrive.train \
  --mode curriculum \
  --curriculum-kind qualification \
  --continue-on-promotion-failure \
  --train-full-level-budget \
  --profile flow_safe_max \
  --observation-mode lane_safety \
  --resume-model artifacts/models/selfdrivev4.zip \
  --resume-replay-buffer artifacts/models/selfdrivev4_flowaware_replay_buffer.pkl \
  --steps-per-level 200000 \
  --promotion-episodes 200 \
  --max-level-blocks 5 \
  --max-total-steps 5000000 \
  --seed 45 \
  --run-name selfdrivev5_final_accel \
  --save-replay-buffer \
  --visualize
```

This schedules exactly five million new steps if the process is not
interrupted. The retained model is `artifacts/models/selfdrivev5.zip`, with
training provenance in
`artifacts/models/selfdrivev5_final_accel_manifest.json`. Qualification still
depends on the recorded 95% success and safety gates and the separate final
1,000-seed evaluation; the V5 name is not itself a safety guarantee.

### Train with left/right signal intent

`lane_safety_signals` extends the lane-safety observation with left- and
right-signal state. A lane-change request first activates the matching signal;
the environment executes the maneuver only after a signaled lead-in step. This
gives the DQN observable short-term intent without changing its five driving
actions.

Train this as a new model:

```bash
python -m riskdrive.train \
  --mode curriculum \
  --curriculum-kind flow \
  --profile safety_v2 \
  --observation-mode lane_safety_signals \
  --seed 46 \
  --run-name selfdrivev3_signals_seed46 \
  --save-replay-buffer \
  --visualize
```

The V2 checkpoint expects 19 observation features, while signal-aware models
expect 21. Do not pass `selfdrivev2.zip` to `--resume-model` with
this observation mode. Keep V2 as the comparison baseline and qualify the new
model on the same held-out seeds before claiming an improvement.

### Continue a model

The older balanced model expects the original kinematics observation. It can be
fine-tuned under the new reward using a fresh replay buffer:

```bash
python -m riskdrive.train \
  --mode direct \
  --scenario same_direction_flow \
  --profile safety_v2 \
  --observation-mode kinematics \
  --resume-model artifacts/models/selfdrivev1.zip \
  --steps 500000 \
  --run-name selfdrivev2_finetuned_kinematics \
  --visualize
```

Do not load an old replay buffer after changing the reward. For a later
continuation where reward and observation are unchanged, restore both:

```bash
python -m riskdrive.train \
  --mode direct \
  --scenario same_direction_flow \
  --profile safety_v2 \
  --observation-mode lane_safety \
  --resume-model artifacts/models/selfdrivev2.zip \
  --resume-replay-buffer artifacts/models/selfdrivev2_seed45_replay_buffer.pkl \
  --steps 500000 \
  --run-name selfdrivev2_seed45_continued
```

## Evaluate a learned model

For a defensible 95% claim, test at least 1,000 unseen episodes. The evaluator
prints both the observed rate and a Wilson 95% confidence interval:

```bash
python -m riskdrive.evaluate \
  --agent model \
  --model artifacts/models/selfdrivev2.zip \
  --profile safety_v2 \
  --scenario flow_challenge \
  --observation-mode auto \
  --episodes 1000 \
  --seed-start 50000 \
  --target-success-rate 0.95 \
  --output artifacts/evaluations/selfdrivev2_seed45_raw
```

The runtime shield must be reported separately from the raw RL policy:

```bash
python -m riskdrive.evaluate \
  --agent model \
  --model artifacts/models/selfdrivev2.zip \
  --profile safety_v2 \
  --scenario flow_challenge \
  --safety-shield \
  --episodes 1000 \
  --seed-start 50000 \
  --output artifacts/evaluations/selfdrivev2_seed45_shielded
```

After maximum-safety training, test the final 5× stage on 1,000 new seeds:

```bash
python -m riskdrive.evaluate \
  --agent model \
  --model artifacts/models/selfdrivev3.zip \
  --profile safety_max \
  --scenario safety_overload_5x \
  --observation-mode auto \
  --maximum-safety-supervisor \
  --randomize-background-traffic \
  --background-traffic-intensity 5 \
  --episodes 1000 \
  --seed-start 50000 \
  --target-success-rate 0.95 \
  --output artifacts/evaluations/selfdrivev3_maxsafety_5x_final
```

Legacy example:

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

The dark Autonomy Visualizer finds saved `.zip` models automatically. Select an
agent, scenario, and traffic seed to replay comparable episodes. Reward sliders
change how an episode is **scored**; they do not retrain a loaded model.
Lane-safety observations are detected from the saved model automatically.
Use **Random test** to select one of the same-direction scenarios plus a random
seed from the complete 32-bit simulation range (`0`–`4,294,967,295`) and start
the replay immediately.

The **Lane-change strategy** dropdown provides three driving styles:

- **Last resort** keeps the existing conservative behavior and passes only
  when the current lane is genuinely blocked.
- **Fastest safe route** checks both adjacent lanes when traffic is within
  30 m and requests the lane with the largest safe forward gap instead of
  immediately slowing behind the lead car.
- **Manual lane request** shows **Left**, **Keep**, and **Right** buttons.
  Start the interactive drive once, then use the buttons to advance that same
  continuously running simulation. The live view renders at 15 FPS while the
  trained policy still makes decisions at its original 5 Hz. **Left** and
  **Right** request one safe lane change; **Keep** continues without accepting
  an AI lane-change request.

All three modes retain the 30 m target-front gap, 25 m target-rear gap,
six-second front/rear TTC limits, road-edge protection, and lane-change
cooldown. Manual control can override the “current lane must be blocked” rule,
but it cannot override a failed safety check.
At the edge of the road, the dashboard reports `cannot go further` without
advancing or resetting the test. If the adjacent lane fails the clearance or
TTC check, it reports `Not safe lane change` and keeps the car in its lane.

Dashboard replays always enable the maximum-safety supervisor. In
**Last resort** mode, a pass requires an AI lane request, a blocked current
lane, safe destination gaps, and a clear advantage; one safe return to the
original lane is then permitted. **Fastest safe route** may issue that request
at a 30 m blockage and can continue choosing better adjacent lanes after the
cooldown. **Manual lane request** uses the user's selected direction without
requiring a blockage. A 2.4-second cooldown prevents weaving in every mode,
and none can bypass destination gap or TTC checks. Dangerous rescues and
routine corrections are displayed separately so the filtered demo is not
confused with raw-policy performance; the reported 92.8% final test remains
an unshielded result.
Dashboard replays also use smooth car-following control. The ego vehicle reacts
by 20 m (four car lengths) or when time-to-collision falls below 6 seconds,
targets 7.5 m (1.5 assumed car lengths) of bumper-to-bumper clearance, and
treats 5 m (one car length) as the emergency buffer. Normal target-speed
increments are 0.8 m/s with a gentler positive-acceleration gain, keeping
ordinary acceleration and braking smooth without making acceleration
unnecessarily sluggish. The stronger brake path activates only below the 5 m
buffer or under a dangerous time-to-collision condition.
When the lead vehicle is slower, smooth following remains the fallback when no
safe pass exists. Passing behavior follows the selected strategy, but the lane
guard must always confirm that the destination lane is safe.
On an open road, the supervisor rejects an unnecessary `SLOWER` action and
gradually recovers speed if the ego falls below the minimum flow speed. It
The last-resort AI, fastest-route adapter, or dashboard user may request a lane
change according to the selected mode, and every request must still pass the
lane-safety checks.
If a fast-closing vehicle creates a critical rear gap or rear
time-to-collision threat, the supervisor temporarily removes the gentle
acceleration gain and requests forward escape acceleration—but only when at
least 20 m is clear ahead and front time-to-collision is at least 6 seconds.
It will not accelerate into blocked traffic.
Surrounding dashboard traffic uses seeded individual driver profiles. Background
cars make occasional gap-checked lane changes and short hard-braking events,
while continuing to travel in the same highway direction. The selected seed
reproduces the same traffic events, and each replay reports background lane
changes and hard brakes separately from the ego vehicle's metrics.
Individual cars draw from wider event-rate, braking-duration, and braking-force
ranges so the timing and severity vary noticeably between surrounding drivers.
Dashboard replays provide an exact **20–50 surrounding-car** slider and an
independent **1×–5× traffic-stress** slider, defaulting to 50 cars at 5×.
Traffic remains high-density in overload mode, while the stress setting scales
each randomized driver's event pressure and braking severity. Explicit safety
gaps still apply to surrounding-car lane changes and hard brakes. The highest
settings are intended to probe failure limits, not represent ordinary highway
driving.
Any completed result without a collision displays a green **SUCCESS — NO
COLLISION** state. Entering the 5 m bumper buffer, driving slowly, or missing a
flow opportunity no longer changes the primary result to orange. The dashboard
still reports closest gap, sub-1-car gap events, traffic-limited time, open-road
speed compliance, avoidable slow steps, and flow-adjusted success as diagnostic
measurements. Driving slowly because all safe options are blocked is treated as
correct congestion-following behavior.
It also reports the number of vehicles that began ahead of and behind the ego,
plus the number assigned a safe rear catch-up profile, making the
surrounding-traffic test directly visible.
The default dashboard scenario is `flow_challenge`. All vehicles travel in
the same world direction. Dashboard replays use a roadside camera that remains
fixed while traffic moves left-to-right, then cuts to the next highway section
before the green ego vehicle leaves the frame. DQN observations remain
ego-relative because relative closing speed is necessary for collision
avoidance; the camera change does not alter model inputs or invalidate saved
models.

For an out-of-distribution congestion stress test, select `flow_overload` in
the dashboard. It uses 45 surrounding vehicles, 1.55 density, background speeds
from 16–30 m/s, and a 60-second horizon. It is intentionally harder than the
training curriculum and should not be mixed into training-time promotion data.
The overload configuration adds 15 and 20 m/s emergency speed targets plus an
adaptive assist that brakes at a sub-30 m front gap or sub-6-second TTC, then
recovers toward 25 m/s after clearance returns. Assist interventions are
recorded in telemetry. Congestion completion requires a collision-free horizon
and at least 65% of target speed (16.25 m/s average).

Evaluate a saved model on reproducible overload seeds with:

```bash
python -m riskdrive.evaluate \
  --agent model \
  --model artifacts/models/selfdrivev3_signals_400k_seed46_best.zip \
  --profile safety_v2 \
  --scenario flow_overload \
  --episodes 100 \
  --seed-start 80000 \
  --observation-mode auto \
  --output artifacts/evaluations/selfdrivev3_flow_overload
```

To load the included model directly:

```python
from stable_baselines3 import DQN

model = DQN.load("artifacts/models/selfdrivev1.zip")
```

## Where to fine-tune

- Reward tradeoffs: `REWARD_PROFILES` in `riskdrive/config.py`.
- Traffic density and difficulty: `TRAFFIC_SCENARIOS` in
  `riskdrive/config.py`.
- Lane-centric observation and runtime shield: `riskdrive/environment.py`.
- DQN architecture and hyperparameters: `build_model()` in
  `riskdrive/train.py`.
- Held-out best-model selection: `SafetyEvalCallback` in
  `riskdrive/checkpointing.py`.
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
