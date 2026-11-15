# Analysis Scripts

These scripts are focused analysis helpers rather than notebooks or generated
reports. Large outputs are excluded from the code release and released
separately when they are part of the public data bundle.

| File | Purpose |
| --- | --- |
| `README.md` | This directory guide. |
| `__init__.py` | Marks `analysis` as a Python package. |
| `run_mask_rate_sweep.py` | Sweeps content-mask rates for robustness/ablation checks. |
| `mask_token_offline_mcc_eval.py` | Computes offline MCC for masked-token and empty-content experiments. |
| `eval_patched_mask_test_time.py` | Evaluates patched test-time masking behavior. |
| `topk_sha_analysis.py` | Analyzes top-k SHA/file-hash results for external validation. |
