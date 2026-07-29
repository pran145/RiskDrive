# RiskDrive: Google Slides Presentation Writeup

## How to use this document

This is a professor-ready, slide-by-slide presentation script. Copy each
**On-slide text** section into Google Slides. Use the **Speaker notes** as the
presenter's explanation rather than placing all of that text on the slide.

The core deck is 19 slides. The appendix contains technical details and answers
to likely questions.

## One-paragraph project summary

RiskDrive is a simulated autonomous-highway research project that compares
direct Deep Q-Network training with curriculum learning. The agent observes
lane-centered speed, gap, and closing-speed information and chooses between
five discrete actions. The project combines safety-focused reward design,
replay-buffer learning, held-out curriculum promotion tests, fixed-seed final
evaluation, overload stress testing, and an interactive dashboard. The strongest
verified unshielded model completed 928 of 1,000 unseen challenge episodes
successfully. A later five-million-step stress run maintained a 95% non-collision
rate at 5× traffic, which is now reported as 95% primary success, but achieved
only 2% flow-adjusted success. This demonstrates why autonomous-driving
performance must be evaluated with safety, flow, comfort, and statistical
confidence—not a single “accuracy” number.

## Accuracy note before presenting

Use these claims exactly:

- The saved direct-training baseline achieved **53% success over 100 dense
  traffic episodes**.
- The best curriculum model achieved **92.8% success over 1,000 unseen
  flow-challenge episodes**, without the runtime safety shield.
- The 92.8% result did **not** meet the 95% target. Its 95% Wilson confidence
  interval was approximately **91.0%–94.2%**.
- The V5 model received **5,000,000 additional training steps**, with
  1,000,000 steps at each traffic level from 1× through 5×.
- At 5× traffic, V5 had **95% collision-free success**, but only **2%
  flow-adjusted success**. Primary success means no collision; traffic-flow
  qualification is reported separately.
- The previously quoted **28%** result is not supported by a saved evaluation
  report in the current repository. The defensible saved baseline is 53%.
  Only mention 28% as an informal early-development observation if the original
  report can be recovered.
- The implemented model is a **DQN with a two-layer MLP**, not a Vision
  Transformer and not a U-Net.

---

# Core presentation

## Slide 1 — Title

### On-slide text

**RiskDrive**

**Evaluating Curriculum Learning and Reward Design for Safe Autonomous Highway Driving**

Pranav Cherukuru • Luke Lee • Lisa Liu • Helen Yang • Bella Zhao

HighwayEnv • Deep Q-Network • Seeded simulation testing

### Suggested visual

A full-width screenshot of the RiskDrive highway dashboard with the AI vehicle
highlighted.

### Speaker notes

RiskDrive is a reinforcement-learning research project about autonomous highway
driving in simulation. Our goal was not simply to make a car move. We wanted to
study how training order, reward design, observations, and safety constraints
change the behavior of a learned driving policy. We built a reproducible
three-lane highway environment, trained Deep Q-Network agents, evaluated them on
fixed unseen seeds, and created an interactive dashboard for examining their
behavior.

### Evidence

- `pasted-text.txt` project proposal
- `README.md`
- `dashboard/app.py`

---

## Slide 2 — The research question

### On-slide text

**Can staged learning produce a safer, more generalizable driver?**

- Direct training begins immediately in difficult traffic.
- Curriculum training increases difficulty gradually.
- Reward design determines what the agent considers “good” driving.
- Seeded tests measure safety, efficiency, and generalization.

**Hypothesis:** A safety-focused curriculum will outperform a directly trained
agent on unseen highway scenarios.

### Suggested visual

A simple left-to-right progression:

`Direct: dense traffic immediately`

versus

`Curriculum: easy → light → moderate → challenge`

### Speaker notes

The main question was whether curriculum learning helps an RL driver learn more
reliably than training only in difficult traffic. Direct training exposes an
untrained agent to many simultaneous hazards, which can produce sparse or noisy
learning signals. Curriculum training first teaches basic speed and lane
control, then introduces denser and more varied traffic. We also asked how
reward design changes the balance between speed, safety, and passenger comfort.

---

## Slide 3 — What we built

### On-slide text

**RiskDrive is a complete simulation, training, evaluation, and demonstration
pipeline.**

- Three-lane, same-direction highway simulation
- Random surrounding cars ahead and behind the AI
- Five discrete driving actions
- Direct and curriculum DQN training
- Safety, comfort, and traffic-flow metrics
- Saved checkpoints, loss curves, and seeded evaluations
- Interactive Streamlit dashboard

**Scope:** numerical highway simulation only—not a real vehicle controller.

### Suggested visual

Use one highway screenshot with six short callouts placed around it.

### Speaker notes

We used HighwayEnv so we could focus on reinforcement learning rather than
building vehicle physics from scratch. The surrounding cars can vary their
speed, change lanes, and brake. Later stress environments place traffic both
ahead of and behind the AI and scale unpredictability from 1× to 5×. The
project includes training code, evaluation reports, saved models, plots, and a
dashboard. It does not include cameras, pedestrians, city streets, or physical
vehicle deployment.

---

## Slide 4 — The system closes the reinforcement-learning loop

### On-slide text

**The agent repeatedly observes, acts, receives a reward, and updates its
policy.**

1. HighwayEnv generates a seeded traffic state.
2. The agent receives lane-centered safety features.
3. DQN selects one of five discrete actions.
4. The environment advances and computes safety metrics.
5. The transition enters the replay buffer.
6. The Q-network learns from sampled transitions.

### Suggested visual

One circular flow:

`Traffic state → Observation → DQN action → Environment step → Reward + next state → Replay buffer → DQN update`

### Speaker notes

At each step, the environment provides the current state. The neural network
estimates the long-term value of each possible action and selects an action.
The simulator returns a reward and a new state. These experiences are stored in
a replay buffer, and DQN learns by sampling batches from that buffer. This is
online reinforcement learning: there is no fixed image dataset and no
traditional epoch-based training loop.

---

## Slide 5 — The agent sees risk around every lane

### On-slide text

**A 19-feature lane-safety observation replaced a less explicit traffic
representation.**

- Ego speed
- One-hot current lane
- For each of three lanes:
  - Does the lane exist?
  - Nearest front gap and closing speed
  - Nearest rear gap and closing speed

**Actions:** left • maintain • right • accelerate • brake

### Suggested visual

A top-down three-lane road. Label front gap, rear gap, front closing speed, and
rear closing speed around the ego car.

### Speaker notes

The final observation vector has 19 normalized values. One value represents
speed, three identify the current lane, and five values describe each of the
three lanes. This makes lane-change risk explicit. The agent does not process
camera images, so this is not a vision transformer or U-Net. The discrete
five-action design makes DQN a natural algorithm for the project.

### Evidence

- `riskdrive/environment.py`, `LaneSafetyObservationWrapper`
- `riskdrive/config.py`, `LANE_SAFETY_OBSERVATION_SIZE = 19`

---

## Slide 6 — Reward design defines the driving personality

### On-slide text

**The reward balances progress, traffic flow, safety, and comfort.**

Positive terms:

- Forward progress
- Safe target speed
- Necessary safe overtaking
- Collision-free completion

Penalties:

- Collision
- Near-collision
- Unsafe lane change
- Hard braking
- Overspeed
- Avoidable low speed
- Safety-supervisor intervention

**Final collision penalty: −150**

### Suggested visual

A scale with “efficient progress” on one side and “safety + comfort” on the
other. Place collision as the dominant red penalty underneath.

### Speaker notes

Reward is not accuracy. It is the training signal that shapes behavior. Early
balanced rewards did not make collisions dominant enough. We added
collision-focused profiles and eventually the flow-safe-max profile. It keeps a
large collision penalty, rewards safe completion, and encourages target speed
only when traffic provides a safe opportunity. If every lane is blocked, the
agent is allowed to match traffic instead of being punished for slowing down.

---

## Slide 7 — The implemented model is a compact DQN

### On-slide text

**Model architecture**

`19 inputs → 256 ReLU → 256 ReLU → 5 Q-values`

**Training configuration**

- Optimizer: Adam
- Learning rate: 0.00005
- Replay buffer: 200,000 transitions
- Warm-up: 10,000 steps
- Batch size: 128
- Discount factor: 0.995
- Train every 4 environment steps
- Target-network update every 2,000 steps
- Exploration: 50% of training, ending at ε = 0.02

### Suggested visual

A clean three-layer neural-network diagram, with the five output actions
written under the last layer.

### Speaker notes

The actual saved model is a Stable-Baselines3 DQN using a multilayer
perceptron. It has two hidden layers of 256 units and ReLU activations. The
optimizer is Adam, not AdamW, and the learning rate is constant rather than
cyclical. The output contains one Q-value for each action. The model chooses the
action with the highest estimated long-term value, except during exploratory
training steps.

### Evidence

- `riskdrive/train.py`, `DQNSettings` and `build_model`
- Saved `selfdrivev2.zip` architecture inspection

---

## Slide 8 — Curriculum training builds complexity in stages

### On-slide text

**The successful curriculum used five increasingly difficult stages.**

| Stage | Scenario | Promotion target |
|---|---|---:|
| 1 | Easy one-way flow | 80% |
| 2 | Light flow | 85% |
| 3 | Moderate flow | 90% |
| 4 | Same-direction flow | 93% |
| 5 | Held-out-style challenge | 95% |

**Total training: 1.6 million environment steps**

### Suggested visual

A rising five-step staircase. Put one traffic-density icon on the first step
and progressively more cars on later steps.

### Speaker notes

The agent was promoted only after passing a held-out evaluation gate. Stages
that failed could receive another 200,000-step training block. This mattered:
the same-direction stage needed three blocks, and the final challenge stage
needed two. Curriculum learning therefore acted as both a training schedule and
a validation framework. It prevented the experiment from assuming that more
steps automatically meant better behavior.

### Evidence

- `artifacts/models/selfdrivev2_seed45_manifest.json`

---

## Slide 9 — Evaluation uses unseen seeds, not training reward

### On-slide text

**A model succeeds only if it completes the episode safely and uses available
speed opportunities.**

Primary measurements:

- Success and collision rate
- Average speed and completion time
- Near-collisions
- Unsafe lane changes
- Hard braking
- Following-gap violations
- Runtime safety interventions

**Final test:** 1,000 unseen seeds, 50,000–50,999

### Suggested visual

A single checklist next to a seed icon labeled “repeatable test conditions.”

### Speaker notes

Training reward can increase while real behavior remains unsafe, so we report
direct behavioral metrics. HighwayEnv does not have a geographic destination.
RiskDrive defines completion as surviving the episode horizon. A full success
also requires adequate speed when the road offers a safe opportunity. Slow
driving is allowed when traffic blocks every safe path. We use fixed seed ranges
so the tests are reproducible.

---

## Slide 10 — Direct training produced a 53% saved baseline

### On-slide text

**Direct DQN training in dense traffic**

- 250,000 training steps
- Balanced reward
- 100 held-out dense-traffic episodes

| Metric | Result |
|---|---:|
| Success | **53%** |
| Collision | 47% |
| Average speed | 20.17 m/s |
| Near-collisions | 0.48 per episode |
| Hard brakes | 2.84 per episode |

### Suggested visual

A large 53% bar paired with a red 47% collision bar.

### Speaker notes

This is the defensible saved baseline in the repository. The model completed 53
of 100 dense-traffic episodes and collided in 47. Direct difficult training did
produce useful behavior, but the collision rate was too high. The baseline also
used the older balanced reward and a less safety-specific observation setup.

Do not present the previously quoted 28% as a verified test result unless the
original evaluation file is recovered.

### Evidence

- `artifacts/evaluations/direct_balanced_dense.json`
- `artifacts/evaluations/direct_balanced_dense.csv`

---

## Slide 11 — The curriculum model completed 928 of 1,000 unseen tests

### On-slide text

**Verified raw-policy result**

**92.8% success**

- 928 successful episodes
- 72 collisions: 7.2%
- 23.50 m/s average speed
- 0.059 near-collisions per episode
- No runtime safety shield during this test

**95% confidence interval: 91.0%–94.2%**

### Suggested visual

A 1,000-square grid with 928 green squares and 72 red squares, or a large
92.8% horizontal bar with a thin confidence-interval marker.

### Speaker notes

The final unshielded test ran the best curriculum checkpoint on 1,000 unseen
flow-challenge seeds. It completed 928 episodes successfully. Because the
runtime safety shield was disabled, this measures the learned policy rather
than a policy rescued by post-processing. The result is strong, but it is not
95%. The lower confidence bound is about 91%, so we cannot claim statistical
qualification at 95%.

### Evidence

- `artifacts/evaluations/selfdrivev2_seed45_final_1000.json`
- `artifacts/evaluations/selfdrivev2_seed45_final_1000.csv`

---

## Slide 12 — Four changes explain the improvement

### On-slide text

**The gain came from better learning conditions—not simply more steps.**

1. **Clearer observations** exposed front and rear risk in every lane.
2. **Stronger rewards** made collisions dominate short-term progress.
3. **Curriculum stages** taught basic control before difficult traffic.
4. **Held-out promotion tests** preserved the safest checkpoint.

Additional improvements:

- Same-direction traffic
- Reproducible seeds
- Replay-buffer warm-up
- Loss and behavioral monitoring

### Suggested visual

Four large numbered statements arranged vertically, with a small upward result
arrow at the right.

### Speaker notes

We should not explain the result as “the model trained longer.” The observation
changed what the model could understand. The reward changed what behavior it
valued. The curriculum changed the order in which skills were learned. The
promotion system changed which checkpoint we kept. Together, those changes made
learning more stable and made evaluation more honest.

---

## Slide 13 — The 92.8% result is a milestone, not a guarantee

### On-slide text

**What the result supports**

- Curriculum training can produce strong simulated highway behavior.
- The learned policy generalized to 1,000 unseen seeds.
- Collision rate fell substantially compared with the saved direct baseline.

**What it does not prove**

- Guaranteed collision avoidance
- Real-world autonomous-driving readiness
- A statistically verified 95% success rate
- A controlled causal comparison across identical test scenarios

### Suggested visual

Use one vertical dividing line: “Supported” on the left, “Not established” on
the right.

### Speaker notes

The 53% direct baseline and 92.8% curriculum result were evaluated on different
scenario families and different sample sizes. They are valid development
milestones, but they are not a perfect same-seed A/B experiment. A stronger
scientific comparison would evaluate both saved agents on the identical
scenario, seed range, reward definition, and success criteria. We therefore
describe the evidence as supporting the curriculum approach rather than proving
that curriculum alone caused the entire improvement.

---

## Slide 14 — V5 deliberately pushed the model beyond the original test

### On-slide text

**Five million additional training steps**

| Stress | Cars | Steps | Flow-adjusted | Success |
|---:|---:|---:|---:|---:|
| 1× | 2 | 1,000,000 | 100% | 100% |
| 2× | 12 | 1,000,000 | 100% | 100% |
| 3× | 30 | 1,000,000 | 69.0% | 99% |
| 4× | 40 | 1,000,000 | 22.5% | 97% |
| 5× | 50 | 1,000,000 | 2.0% | 95% |

**Exposure to 5× traffic was completed; qualification was not.**

### Suggested visual

A dual-line chart across 1×–5×:

- Green line: collision-free success rate
- Blue line: flow-adjusted success

### Speaker notes

V5 was a stress experiment rather than a success claim. It forced the model
through one million steps at each traffic level, even when an intermediate
promotion gate failed. The model remained collision-free in 95% of the 5×
evaluation episodes, which is the revised primary success definition. Its
flow-adjusted result collapsed as the environment became overloaded. The
manifest correctly records that the model did not complete all qualification
gates.

### Evidence

- `artifacts/models/selfdrivev5_final_accel_manifest.json`

---

## Slide 15 — Primary success measures collision avoidance

### On-slide text

**At 5× stress:**

**95% success**

but

**2% flow-adjusted success**

Why?

- Average speed fell to 15.33 m/s.
- Speed-opportunity compliance fell to 41.4%.
- Following-gap violations averaged 0.72 per episode.
- Some collision-free episodes still failed the driving requirements.

### Suggested visual

Two very different bars: a tall green 95% “collision-free success” bar and a
short blue 2% “flow-adjusted success” bar.

### Speaker notes

The primary success definition is intentionally simple: an episode succeeds if
it records no collision. RiskDrive separately reports flow-adjusted success so
a car that stops or behaves inefficiently is not mistaken for a complete
driving solution. That secondary metric evaluates whether the agent maintains
reasonable traffic flow when a safe opportunity exists. At extreme density,
safe movement becomes much harder. This is why a single “accuracy” value is not
enough.

---

## Slide 16 — A runtime supervisor adds conservative driving rules

### On-slide text

**The demonstration layer filters unsafe or unnecessary actions.**

- Begin responding within 20 m or at TTC ≤ 6 s
- Target following clearance: 7.5 m
- Emergency buffer: 5 m
- Lane-change target: ≥30 m front and ≥25 m rear clearance
- Require ≥6 s front and rear TTC
- Use gradual 0.8 m/s target-speed increments
- Reject road-edge and unsafe manual requests

**This supervisor improves the demo but is reported separately from raw-policy
performance.**

### Suggested visual

A highway screenshot with labeled front gap, rear gap, and rejected lane-change
zones.

### Speaker notes

The trained DQN is not the only safety mechanism in the dashboard. A runtime
supervisor can reject dangerous actions, smooth following behavior, and enforce
lane-change clearance. We track interventions so the supervisor cannot silently
make a weak model appear strong. The 92.8% final result did not use this shield,
while the dashboard does use the maximum-safety supervisor.

---

## Slide 17 — The dashboard turns the experiment into an interactive demo

### On-slide text

**Autonomy Visualizer**

- Select a saved model, scenario, stress level, and seed
- Run reproducible random tests
- View speed, gaps, braking, lane changes, and interventions
- Compare lane strategies:
  - Last-resort passing
  - Fastest safe route
  - Manual lane request
- Live manual simulation at 15 FPS
- Unsafe requests display `Not safe lane change`
- Road-edge requests display `cannot go further`

### Suggested visual

A screenshot of the current dashboard. Highlight the strategy dropdown, manual
controls, live road, and metrics column.

### Speaker notes

The dashboard lets us inspect behavior rather than relying only on aggregate
statistics. Manual controls request a lane change, but the safety logic still
checks the target lane. The simulation remains continuous while the buttons
operate independently. The visualizer runs 15 physics frames per second while
the trained policy keeps its original five decisions per second.

---

## Slide 18 — Limitations define the next experiment

### On-slide text

**Current limitations**

- Simulation results do not transfer directly to real roads.
- Numerical observations assume accurate surrounding-vehicle state.
- No camera perception, pedestrians, weather, intersections, or sensor noise
- The direct and curriculum headline results use different test scenarios.
- Extreme 4×–5× traffic exposed gap and flow failures.
- Manual lane-change control is still unstable in the Streamlit dashboard.
- Runtime safety rules cannot guarantee zero future collisions.

**Next steps:** stabilize the manual-control event loop and run a paired,
same-seed benchmark for every model and stress level.

### Suggested visual

One road fading from the simulator into a blurred real-world road, with a clear
boundary labeled “simulation evidence.”

### Speaker notes

Our strongest next experiment is not simply more training. It is a controlled
evaluation matrix: direct model, curriculum model, V5 model, and rule-based
driver tested on the same seeds at every traffic level. We would report raw
policy and shielded performance separately. We would also add noisy
observations, adversarial traffic behaviors, and ablation tests that remove one
design improvement at a time.

The current manual lane-change mode is a prototype and remains a known problem
area. Streamlit's button events and continuous fragment refreshes can become
desynchronized, causing a lane request to feel delayed, skipped, or visually
choppy. This is primarily a dashboard interaction problem, not evidence that
the trained DQN reset or forgot its policy. A stronger implementation would
separate the simulation into a dedicated real-time loop, pass manual requests
through a command queue, and use the web interface only for input and rendering.

---

## Slide 19 — The project’s main lesson

### On-slide text

**Safer RL required an entire experimental system—not one hyperparameter.**

- Curriculum training produced a strong **92.8% raw-policy result** over 1,000
  unseen seeds.
- Explicit lane-risk observations and collision-focused rewards improved the
  learning signal.
- Seeded evaluation and confidence intervals prevented inflated claims.
- The 5× stress test achieved **95% collision-free success**, while the
  separate flow-adjusted result was only 2%.

**Conclusion:** Curriculum learning is promising, but safety must be measured
with multiple metrics and increasingly difficult tests.

### Suggested visual

Place “92.8% V2 collision-free success” and “95% V5 collision-free success at
5×” as two separate large numbers. Under V5, add “2% flow-adjusted” to show why
the secondary performance metric still matters.

### Speaker notes

RiskDrive demonstrates both the potential and the limits of reinforcement
learning. The curriculum model generalized well in the standard challenge
environment, but overload testing exposed new failures. The most important
outcome is not one percentage. It is a repeatable method for training,
stress-testing, and honestly reporting an autonomous-driving policy.

---

# Optional team slide

## Slide 20 — Team responsibilities

### On-slide text

**Five roles supported one integrated experiment**

- **Bella Zhao — Environment Engineer:** HighwayEnv, observations, actions,
  traffic scenarios
- **Luke Lee — RL Engineer:** DQN training, hyperparameters, model checkpoints
- **Pranav Cherukuru — Safety and Reward Engineer:** reward functions, safety
  behavior, comfort metrics
- **Lisa Liu — Curriculum and Evaluation Engineer:** curriculum stages,
  seeded testing, analysis
- **Helen Yang — Application and Integration Engineer:** Streamlit dashboard,
  visualization, system integration

### Speaker notes

The project was divided by responsibility, but every output depended on the
others. Environment design determined what the agent could experience.
Observation and reward design determined what it could learn. Evaluation
determined which claims were justified. The dashboard made the final behavior
inspectable.

---

# Demo instructions

## Recommended live demonstration

Run:

```bash
source .venv/bin/activate
streamlit run dashboard/app.py
```

Then:

1. Select `selfdrivev2.zip` to demonstrate the model associated
   with the verified 92.8% raw-policy test.
2. Select `flow_challenge`.
3. Start with **Last resort** to show conservative autonomous behavior.
4. Explain that **Manual lane request** is a known prototype problem area
   before attempting it live.
5. If you demonstrate it, switch to **Manual lane request** and click
   **Start interactive drive**.
6. Press Left or Right:
   - If safe, show the smooth lane-change animation.
   - If blocked, explain the `Not safe lane change` warning.
   - At a road edge, show `cannot go further`.
7. Point out that the dashboard safety supervisor is enabled, while the 92.8%
   research result was measured without it.

## Demo fallback

If the live app is slow:

- Skip the manual lane-change controls and use the autonomous **Last resort**
  or **Fastest safe route** mode.
- Show the saved training progress image.
- Show the 1,000-seed evaluation summary.
- Explain the dashboard using a screenshot.
- Do not spend presentation time debugging the terminal.

---

# Technical appendix

## Appendix A — Exact reward profiles

| Term | Balanced | Safety V2 | Safety Max | Flow Safe Max |
|---|---:|---:|---:|---:|
| Progress | +0.35 | +0.08 | +0.05 | +0.12 |
| Safe speed | +0.20 | +0.04 | +0.03 | +0.10 |
| Speed deficit penalty | −0.25 | −0.06 | −0.05 | −0.25 |
| Safe overtake | +0.20 | +0.10 | +0.02 | +0.30 |
| Collision | −7 | −45 | −100 | −150 |
| Near-collision | −0.40 | −1 | −3 | −4 |
| Unsafe lane change | −0.75 | −2 | −5 | −8 |
| Hard brake | −0.08 | −0.08 | −0.40 | −0.35 |
| Overspeed | −0.12 | −0.20 | −0.50 | −0.75 |
| Supervisor intervention | −0.20 | −1 | −3 | −1 |
| Safe completion | 0 | +25 | +40 | +50 |

Use this table only in the appendix; it is too dense for a core slide.

---

## Appendix B — There is no conventional dataset split

### On-slide text

**RiskDrive generates experience online.**

- Training data: transitions produced during seeded curriculum episodes
- Replay memory: 200,000 recent transitions
- Validation: fixed unseen seed ranges during promotion tests
- Final test: seeds 50,000–50,999
- No image dataset, train/validation percentage, epoch count, or conventional
  batch pass through a static dataset

### Speaker notes

In supervised learning, we usually split a fixed dataset into training,
validation, and test sets. In reinforcement learning, the agent creates its own
data through interaction. A “step” is one state-action transition, and an
“episode” is a complete simulated drive. The replay buffer stores transitions,
and batch size 128 means each optimizer update samples 128 experiences.

---

## Appendix C — Why DQN loss can jump

### On-slide text

**Loss measures Q-target error—not driving accuracy.**

- Replay batches contain situations with very different difficulty.
- Rare crashes create large temporal-difference targets.
- The target network changes every 2,000 steps.
- Exploration continuously changes the collected experience.
- A small loss can occur even when behavior is poor.

**Judge learning with validation success and collision rate, not loss alone.**

### Speaker notes

The DQN uses Huber temporal-difference loss. Values such as 0.000004 and 0.3 can
both occur during normal training because the sampled replay batches are
different. A spike is not automatically a failure. We smooth the loss over 100
optimizer updates and interpret it alongside success, collision, and
near-collision curves.

---

## Appendix D — Definition of success

An episode is a full success when:

1. The episode reaches its configured horizon.
2. The ego vehicle does not collide.
3. When a safe speed opportunity exists, the agent meets the configured speed
   requirement often enough.

Low speed is allowed when the current lane is blocked and neither adjacent lane
provides a safe, meaningful advantage. This prevents the model from receiving
credit for stopping on an open road while still allowing realistic
traffic-following behavior.

---

## Appendix E — Why V5 did not qualify

V5 completed the planned exposure to every traffic level, but
`completed_all_levels` remained false because later safety gates failed.

At 5× stress:

- Collision rate: 5%
- Collision-free success: 95%
- Flow-adjusted success: 2%
- Average speed: 15.33 m/s
- Near-collisions: 0.29 per episode
- Following-gap violations: 0.72 per episode
- Minimum observed gap: 0 m
- Speed-opportunity compliance: 41.4%
- Dangerous supervisor interventions: 14.295 per episode

Therefore, V5 achieved the revised 95% collision-free success definition but
should still be described as a **stress-trained research checkpoint**, not a
flow-qualified autonomous-driving solution.

---

## Appendix F — Architecture clarification

### Implemented

- Stable-Baselines3 DQN
- Numerical 19-feature observation
- Two hidden layers: 256 and 256 units
- ReLU activation
- Adam optimizer
- Constant learning rate of 0.00005
- Five discrete output actions

### Not implemented

- Vision Transformer
- U-Net head
- Camera-image training
- AdamW
- Cyclical learning-rate schedule
- Supervised epochs or image dataset split

This distinction should be stated directly if asked by the professor.

---

# Likely professor questions and concise answers

## 1. Why did you choose DQN?

The action space contains only five discrete choices. DQN directly estimates
the long-term value of each action and is supported by Stable-Baselines3.

## 2. What exactly is the model training on?

It trains on state-action-reward-next-state transitions generated by its own
interaction with HighwayEnv. The replay buffer stores up to 200,000
transitions.

## 3. What is one training step?

One environment step is one observation, one selected action, and one returned
reward and next observation. An episode contains many steps and ends at a
collision or the time horizon.

## 4. Is 92.8% “accuracy”?

More precisely, it is the collision-free episode success rate: 928 of 1,000
simulated episodes recorded no collision. Classification accuracy is not the
correct term.

## 5. Did the model reach 95%?

The V2 raw policy did not: its verified 1,000-seed success rate was 92.8%, with
a 95% confidence interval of approximately 91.0%–94.2%. V5 recorded 95%
collision-free success in its 200-episode 5× stress evaluation, but only 2%
flow-adjusted success and therefore did not pass the broader qualification
gates.

## 6. Why did the 5× model have 95% success but 2% flow-adjusted success?

Primary success now means no collision. Many of those successful episodes still
failed speed-opportunity requirements, so the separate flow-adjusted result was
only 2%.

## 7. Does the dashboard prove the raw model is safe?

No. The dashboard enables a runtime safety supervisor. Intervention counts must
be reported separately from raw-policy performance.

## 8. Can the model drive a real car?

No. It is a simplified numerical simulation without perception uncertainty,
real vehicle dynamics, pedestrians, weather, or regulatory validation.

## 9. What would make the curriculum-versus-direct conclusion stronger?

Evaluate every agent on the exact same scenario definitions and seed ranges,
then compare paired outcomes and confidence intervals.

## 10. What is the most important result?

Curriculum training produced a strong 92.8% unshielded result on 1,000 unseen
episodes, while overload testing showed why safety must be measured with more
than a single success number.

---

# Repository evidence used for this writeup

- `artifacts/evaluations/direct_balanced_dense.json`
- `artifacts/evaluations/direct_balanced_dense.csv`
- `artifacts/evaluations/selfdrivev2_seed45_final_1000.json`
- `artifacts/evaluations/selfdrivev2_seed45_final_1000.csv`
- `artifacts/models/selfdrivev2_seed45_manifest.json`
- `artifacts/models/selfdrivev3_maxsafety_manifest.json`
- `artifacts/models/selfdrivev4_flowaware_manifest.json`
- `artifacts/models/selfdrivev5_final_accel_manifest.json`
- `artifacts/training/selfdrivev2_seed45_history.csv`
- `artifacts/training/selfdrivev5_final_accel_history.csv`
- `riskdrive/config.py`
- `riskdrive/environment.py`
- `riskdrive/train.py`
- `riskdrive/evaluation.py`
- `riskdrive/checkpointing.py`
- `riskdrive/agents.py`
- `riskdrive/interactive.py`
- `dashboard/app.py`
- `README.md`
