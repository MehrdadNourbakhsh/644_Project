# Longitudinal Retraining Code

This directory is intentionally smaller than the development tree. It keeps only
the scripts needed to inspect or rerun the sampled period-retraining workflow
used by the public release.

## Workflow Map

| Script | Purpose |
| --- | --- |
| `build_period_retrain_datasets.py` | Builds period-specific retraining datasets from released period cohorts. |
| `patch_period_retrain_config.py` | Adds period-train datasets and eval definitions to the system config. |
| `run_period_baseline_retrain_feval.sh` | Runs baseline and retrained full-evaluation jobs for selected periods. |
| `run_current_p12_to_p3_when_idle.sh` | Launch helper for current period retraining runs. |
| `run_period_retrain_overnight_watchdog.sh` | Watchdog wrapper for long retraining jobs. |
| `monitor_period_retrain_two_day_eval.py` | Monitors two-day longitudinal evaluation progress. |
| `check_period_retrain_baseline_gate.py` | Checks whether baseline/retrained runs pass expected gates. |
| `audit_period_retrain_labels.py` | Audits labels used in the period retraining datasets. |
| `build_missing_readme_prediction_overlays.py` | Rebuilds overlays for predictions affected by missing README contents. |
| `plot_period_retrain_baseline_vs_retrain.py` | Plots baseline versus retrained longitudinal results. |

## Released Data

Data needed for this workflow is packaged in the data release under
`data/longitudinal/`, not inside `src/longitudinal/`. The code release excludes
large generated files, notebooks, plots, scratch parquet files, logs, backups, full
repository ZIPs, and one-off repair scripts.
