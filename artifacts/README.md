# Generated artifacts

Training creates `models/` and writes Stable-Baselines3 checkpoints plus JSON
manifests. Evaluation creates `evaluations/` and writes paired CSV/JSON results.
Training with `--visualize` creates `training/` and writes live-progress history
as CSV plus a final PNG chart.
Generated large files are intentionally ignored by Git.
