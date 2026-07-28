# RiskDrive — Progress Notes

Status as of 2026-07-27. Working branch: `feature/live-visualization`
(pushed to `origin`, based on `origin/main`).

## Done

**Visualization tooling** (new, not yet in `main`):
- `riskdrive/visualize.py` — `train_with_snapshots()` trains a DQN agent in
  chunks, replaying a fixed seed and evaluating held-out seeds after each
  chunk; `render_learning_gif()` animates it (replay panel + live
  success/collision curve). `render_model_replay_gif()` replays an
  already-trained `.zip` on one seeded episode.
- `scripts/visualize_learning.py` — CLI for the training-progress GIF.
- `scripts/visualize_replay.py` — CLI for replaying a saved model.
- `scripts/live_replay.py` — live matplotlib window: sim on one side, a
  live reward chart + the actual weighted reward-function breakdown on the
  other. Captures HighwayEnv's physics sub-step frames (not just the
  once-per-action frame) for real 15fps motion instead of 5fps. Must be run
  directly in a terminal with a display — not through an agent tool call.
- `scripts/plot_loss_curve.py` — trains briefly with SB3's CSV logger
  attached and plots DQN loss (raw + rolling mean). **Not yet committed**
  (currently untracked in the working tree).
- `riskdrive/evaluation.py` — `run_episode` now also returns per-step
  telemetry (position, speed, etc.) alongside captured frames. Backward
  compatible; existing callers (dashboard, evaluate CLI) unaffected.

**Bug/confusion resolved:** HighwayEnv's camera follows the ego vehicle, so
the road and traffic scroll backward past a forward-driving car — easy to
misread as the car reversing. Verified the ego's world-position is
strictly increasing every step (not an actual bug). Both GIF renderers and
the live view now overlay a distance-traveled/speed HUD and a forward-only
progress bar to make this unambiguous, plus an on-frame caption explaining
the camera behavior.

**Git setup:**
- Repo initialized locally, connected to
  `https://github.com/pran145/RiskDrive`.
- Branch `feature/live-visualization` created off `origin/main`, committed
  (`f679926`), and pushed. PR not yet opened:
  https://github.com/pran145/RiskDrive/pull/new/feature/live-visualization

**Loss curve investigation:**
- `selfdrivev1.zip`'s actual training loss does not exist anywhere — SB3's
  `.zip` only saves weights/hyperparameters, and no log was kept during its
  original training.
- Ran a fresh 20,000-step trial (same hyperparameters: balanced profile,
  dense traffic, seed 42) purely to see the loss shape. No clear downward
  trend at this scale — expected, since `exploration_fraction=0.25` means
  exploration doesn't finish annealing until step 62,500 of the real
  250,000-step run, so the agent is still mostly acting randomly at 20k
  steps. DQN loss is also a weak signal in general (TD-error against a
  moving target, not a supervised-learning loss).
- Confirmed the model *does* learn via behavior, not loss: an untrained
  (step-0) checkpoint scored 0% success / 100% collision on dense traffic;
  the fully-trained `selfdrivev1.zip` scores 53% success / 47% collision
  over 100 held-out episodes (per README).

## Open / not done

1. **Overlapping work on `origin/codex/training-visualization`.** A
   teammate has their own `riskdrive/visualization.py`, `train.py` changes,
   `dashboard/app.py` changes, and a same-direction traffic flow feature on
   that branch. Not yet reconciled with this branch — real risk of
   conflicting designs if both get merged independently. **Recommended
   next step: talk to that teammate before merging either branch.**

2. **Training-step-budget experiment (not started).** Question: how many
   training steps before returns diminish / the model starts overfitting
   to the `dense` traffic distribution specifically (worse generalization
   to `aggressive` / `unseen_dense` / `different_speed_limit`)? Plan agreed
   in conversation but not executed:
   - Train once with periodic checkpoints.
   - At each checkpoint, evaluate on held-out `dense` seeds (in-distribution)
     AND on `aggressive` / `unseen_dense` / `different_speed_limit` seeds
     (out-of-distribution).
   - Plot both curves against steps. Overfitting signal = in-distribution
     keeps climbing while out-of-distribution flattens/drops.
   - Still need to decide the step budget/checkpoint interval with the
     user (rough runtime on this machine: ~3 min per 20k steps, so 150k
     steps ≈ 22 min, 300k ≈ 45+ min, CPU-only).

3. `scripts/plot_loss_curve.py` is untracked — decide whether to commit it
   to `feature/live-visualization`.

4. No automated tests added for any of the new `visualize.py` /
   `live_replay.py` / `plot_loss_curve.py` code.

5. No PR opened yet for `feature/live-visualization`.

## Reference

- Trained model in repo: `artifacts/models/selfdrivev1.zip` — 250,000
  direct-training steps, balanced profile, dense traffic, seed 42. Held-out
  benchmark (100 episodes, seeds 10000+): 53% success / 47% collision /
  20.17 m/s avg speed (see `README.md`).
- Generated GIFs/PNGs from this session were not committed
  (`artifacts/replays/` is gitignored) — reproduce with the scripts above
  if needed again.
