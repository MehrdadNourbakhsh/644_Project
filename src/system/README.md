# OctoWatch System Code

This directory contains the public system code for the OctoWatch release. It is
the main place to inspect model training, evaluation, feature extraction, and
analysis code described in the paper.

## Files

| File | Purpose |
| --- | --- |
| `README.md` | This directory guide. |
| `__init__.py` | Marks `src/system` as a Python package. |
| `main.py` | CLI entry point for public evals, full-day evals, crawl/fetch modes, pretraining, VirusTotal, and Wayback workflows. |
| `config.yml` | Public dataset and evaluation configuration for phishing and stargazer experiments; Shai-Hulud evals are intentionally absent. |
| `setup.py` | Editable package metadata for local development. |
| `requirements.txt` | Minimal dependency list for the system package. |
| `ground_truth_datasets.py` | Dataset helper functions used by ground-truth workflows. |
| `github_utils.py` | GitHub event/API and feature-query utilities. |
| `npm_utils.py` | npm event-query helpers retained for compatibility with ecosystem-analysis paths. |
| `clickhouse_utils.py` | Shared ClickHouse client helper. |
| `virustotal_integration.py` | VirusTotal API helper for external validation/triage workflows. |
| `wayback_integration.py` | Wayback Machine helper retained for repository-availability analysis paths. |
| `build_retraining_datasets.py` | Builds retraining datasets from released or locally generated labels. |
| `plot_retrain_label_fraction_precision.py` | Plots label-fraction/precision summaries for retraining analysis. |
| `report_retrain_label_online_precision.py` | Reports online precision metrics for retraining-label analysis. |
| `retrain_label_online_metrics.py` | Shared metric helpers for retraining-label reports. |
| `retraining_star_cdf.py` | Builds CDF summaries/plots for star distributions in retraining data. |
| `ranking_utils.py` | Ranking/orchestration utilities for heavy-tail, top-k, VT, and Wayback analysis paths. |

## Subdirectories

| Directory | Purpose |
| --- | --- |
| `ground_truth/` | Dataset ingestion and feature construction for NLP, graph, statistical, and content modalities. |
| `model/` | Model architectures, batching, preprocessing, training, metrics, and tests. |
| `analysis/` | Focused scripts for mask-rate, MCC, test-time masking, and top-k SHA analysis. |
| `external_analysis/` | VirusTotal, Wayback, and not-found analysis helpers. |
| `crawl/` | Repository and heavy-tail crawl helpers used by operational workflows. |

Each subdirectory has its own README with a file-by-file map.

## Public Evaluation Commands

Run public evaluations from this directory:

```bash
python main.py --evals --tags phishing
python main.py --evals --tags stargazer
```

Run a full evaluation over a date range:

```bash
python main.py --full-eval --start-date YYYY-MM-DD --end-date YYYY-MM-DD
```

Full-scale runs require ClickHouse feature tables. The public release does not
include Shai-Hulud labels, so Shai-Hulud evals are intentionally absent from the
public config.
