# Model Code

This directory contains model implementations and training utilities used by the
public release.

## Files

| File | Purpose |
| --- | --- |
| `README.md` | This directory guide. |
| `__init__.py` | Exposes model package helpers for preprocessing, training, metrics, ClickHouse access, and batching. |
| `training.py` | Main train/evaluate loop and metric reporting. |
| `preprocessing.py` | Feature preprocessing and split preparation for heavy-tail/model workflows. |
| `batch_processing.py` | Batched JSON processing for commit/repository crawl outputs. |
| `utils.py` | Memory logging, worker selection, and shared metric helpers. |
| `clickhouse_utils.py` | Model-side ClickHouse feature-fetch helpers. |
| `heavy_tail_model.py` | Heavy-tail model workflow helper retained for operational-analysis paths. |

## Subdirectories

| Directory | Purpose |
| --- | --- |
| `models/` | Neural network architectures used by NLP, graph, content, multimodal, and contrastive workflows. |
| `tests/` | Focused tests for batching and model utilities. |

Run the included tests from the repository root after installing dependencies:

```bash
pytest src/system/model/tests
```
