# Running OctoWatch: README-only model on the Phishing dataset

This guide runs the OctoWatch content model (README text only) on the released Phishing dataset. It does not use ClickHouse, the graph modality, or the statistical features.

## What was changed in the release

| File | Change |
|---|---|
| `src/requirements-text.txt` | New. Minimal dependency list with versions matching the authors' `requirements.txt`. |
| `src/system/prep.py` | New. Builds the label files and the cached datasets the code expects, from the released data. |
| `src/system/main.py` | The ClickHouse connection in `--evals` mode is wrapped in `try/except`, so the code continues with `cclient = None` when no server is available. |
| `src/system/config.yml` | `benign` and `phishing` report paths point to `./output/labels/`. Added the `benign_small` dataset. `Phishing-Content` has the extra tag `content`. Added the `Smoke-Phishing-Content` eval (tag `smoke`). |


## Data used

| Dataset | Source | Repos | With README |
|---|---|---|---|
| phishing | `data/phishing/ground_truth.txt`, `data/phishing/contents.phishing.tar.gz` | 1,850 | 1,850 |
| benign | `data/benign/ground_truth.txt`, `data/benign/readme_contents.tar.zst` | 100,000 | 70,891 |
| benign_small | random sample of 5,000 benign repos (seed 42), used only for the smoke test | 5,000 | 3,533 |

Repos that appear in both the phishing and benign lists (23 in the full set, 1 in the sample) are removed from benign automatically by `main.py`. Repos without a README get an empty string as input.

## Step 1: Clone the repository on the server

```bash
git clone https://github.com/MehrdadNourbakhsh/644_Project.git
```

The released data is in `data/`, next to `src/`. `prep.py` reads it as `../../data` relative to `src/system`.

## Step 2: Create the environment

```bash
cd 644_Project/src
python3.11 -m venv ~/octo
source ~/octo/bin/activate
pip install --upgrade pip
pip install -r requirements-text.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last command must print `2.5.1+cu121 True`.

## Step 3: Download the model

```bash
python -c "from transformers import AutoModel, AutoTokenizer; AutoModel.from_pretrained('answerdotai/ModernBERT-base'); AutoTokenizer.from_pretrained('answerdotai/ModernBERT-base')"
```

If the compute nodes have no internet access, run this on a login node and set the following before running the code:

```bash
export HF_HUB_OFFLINE=1
```

## Step 4: Build the cached datasets

All remaining commands run from `src/system`. Every path in the code is relative to this folder.

```bash
cd system
python prep.py
```

Expected output:

```
phishing: 1850 repos, 1850 READMEs
benign: 100000 repos, 70891 READMEs
benign_small: 5000 repos, 3533 READMEs
```

Files created:

- `output/labels/{phishing,benign,benign_small}.txt`: one `repo_name:owner/repo` per line.
- `output/datasets/repo/{phishing,benign,benign_small}/2020_apr2025/features.parquet`: repo names with placeholder IDs.
- `output/datasets/{phishing,benign,benign_small}/features_contents.parquet`: README text per repo (`repo_name`, `readme`, `status_code`).

Running `prep.py` again overwrites these files.

## Step 5: Run the smoke test

A short run (a few minutes) on 1,850 phishing repos against the 5,000-repo benign sample. It checks that the environment, paths and GPU work before the full run. Its results are not comparable with the paper, because the class ratio is about 1:3 instead of 1:54.

```bash
export WANDB_MODE=disabled
python main.py --evals --tags smoke
```

The log should show `Found 1 evals matching tags`, then five cross-validation folds and a final training pass. Check that this file exists afterwards:

```
output/training_metrics/Smoke-Phishing-Content/repo/epoch_metrics.jsonl
```

## Step 6: Run the README-only evaluation

Expect about one hour on an A100 and several hours on smaller GPUs. Run it in a batch job or inside `tmux`/`screen`.

```bash
export WANDB_MODE=disabled
python main.py --evals --tags content 2>&1 | tee content_run.log
```

Do not use `--tags phishing`. That tag also selects `Phishing-Repo`, `Phishing-Graph`, `Phishing-Stat` and `Phishing-All`, which need ClickHouse or the repository-name encoder.

## Known differences from the paper

These come from the released code and data, not from this setup. Report them with the results.

- The release has 1,850 phishing repositories; the paper reports about 2,100.
- The `[MASK]` replacement of README content described in the paper is not in the released training code. Missing READMEs are empty strings.
- All phishing repositories have a README, but only about 71% of benign repositories do, so an empty README is a strong benign signal.
- The final model uses the test set as its validation set for early stopping and threshold selection.
- The fusion and classifier layers are created lazily on the first forward pass, after the optimizer is built, so they may not be updated during training.
- The number of epochs comes from `transformer.training.num_epochs` in `config.yml`; the per-eval `num_epochs` is ignored.
