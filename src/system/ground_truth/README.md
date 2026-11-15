# Ground Truth and Feature Code

This package loads labeled repositories and constructs the feature modalities
described in the paper.

## Files

| File | Purpose |
| --- | --- |
| `README.md` | This directory guide. |
| `__init__.py` | Marks `ground_truth` as a Python package. |
| `data_collection.py` | Helpers for random, long-tail, and SourceFinder-era benign samples plus parquet loading. |
| `ground_truth_datasets.py` | Located one directory up; see `src/system/README.md` for dataset helper usage. |
| `model.py` | Ground-truth model helper code retained for compatibility with older workflows. |
| `model_integration.py` | Integrates ground-truth datasets with feature extraction and model training. |
| `transformer_dataset.py` | PyTorch dataset wrappers for repository-name and contrastive text training. |
| `transformer_utils.py` | Transformer model save/load/cache helpers used by NLP and multimodal features. |

## Subdirectories

| Directory | Purpose |
| --- | --- |
| `features/` | NLP, content, graph, statistical, multimodal, npm, and SourceFinder feature helpers. |
| `model/` | Compatibility package for ground-truth model imports. |

The released public datasets are expected under `../../data/` relative to
`src/system/`, as configured in `config.yml`.
