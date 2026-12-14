# Robustness of Multimodal Malicious GitHub Repository Detection

CMPUT 644 - Final Course Project  
University of Alberta

## Project Overview

This project extends the OctoWatch framework introduced in
*Beyond the Stars: Multimodal Detection of Scams on GitHub*
to evaluate its robustness against single-modal and
cross-modal adversarial evasion.

The experiments consider content, temporal and graph
modalities, including comparisons between owner-included
and owner-removed datasets.

## Running the Code

See [RUNNING.md](RUNNING.md) for environment setup,
sample dataset preparation, model training, evaluation
and GPU robustness experiment instructions.

## Code and Sample Data

| Path | Description |
| --- | --- |
| `build_clean_dataset.py` | Dataset construction utilities |
| `build_two_datasets.py` | Matched owner-included and owner-removed dataset construction |
| `matched_baseline_scripts/` | Baseline preparation and evaluation |
| `multimodal_scripts/` | Multimodal baseline and dataset preparation experiments |
| `preliminary_content_robustness/scripts/` | Robustness evaluation scripts |
| `src/system/` | Extended OctoWatch implementation and experiment configurations |
| `sample_data/` | Synthetic sample datasets and generation script |
| `trillium/` | GPU robustness evaluation and clean baseline verification |

Two synthetic sample datasets are provided to demonstrate
code execution without distributing the original research
datasets or malicious repository contents.

Content-only and full multimodal sample training, inference
and held-out evaluation have been tested successfully.

Original research results, trained checkpoints and generated
experiment outputs are not included in this submission.

## Full Research Datasets

The final datasets used in the reported experiments,
including the baseline and modified datasets, are
available through restricted Google Drive access:

https://drive.google.com/drive/folders/1gnFxeUAZcAIC347vhqGXRb9c-eDLolls?usp=share_link

Access must be requested and is subject to the
original data-use restrictions.

The synthetic sample datasets included in this
repository can be used to test the implementation
without accessing the full research datasets.

## Original Framework

This project builds upon OctoWatch. The original framework
documentation is retained below for attribution and reference.
Its data paths and execution instructions refer to the original
release, rather than the course project sample workflow.

---

# Beyond the Stars: Multimodal Detection of Scams on GitHub

<p align="center">
  <img src="assets/octowatch.png" width="250" />
</p>

This directory is the expanded source-code portion of the public release for
the OctoWatch paper. It is organized to match the paper's Open Science
statement:

- public GitHub scam datasets are released for reproducible research;
- code used for model training, evaluation, and analysis is released here;
- Shai-Hulud data is omitted from the public release because it contains victim
  information and is available only to verified researchers.

## Source Tree Map

Start with these paths when navigating the source tree:

| Path | Purpose |
| --- | --- |
| `src/system/main.py` | Main CLI for model training, evaluation, full-day evaluation, crawl, and analysis modes. |
| `src/system/config.yml` | Public evaluation definitions for phishing and stargazer experiments. |
| `src/system/ground_truth/features/` | Feature extraction for the paper's NLP, graph, statistical, and content modalities. |
| `src/system/model/` | Training loop, preprocessing, batching, metrics, and model architectures. |
| `src/system/analysis/` | Focused analysis scripts used for mask-rate, MCC, and top-k checks. |
| `src/clickhouse/clickhouse/` | ClickHouse schemas/queries for event, repository, and actor features. |
| `src/longitudinal/` | Streamlined period-retraining code for longitudinal evaluation. |

The source-code release intentionally excludes notebooks, logs, generated outputs,
parquet/jsonl/csv result files, full repository ZIP payloads, and development
scratch data. Those exclusions keep the public repository focused on reusable
source code and avoid mixing code with generated state.

## Data Release

In the full release repository, public datasets live under `../../data/`. Each
dataset directory contains a
`ground_truth.txt` label file and, where applicable, content or findings files.

- `../../data/benign/`: benign repositories. Contains `ground_truth.txt` and
  `readme_contents.tar.zst` with README files for 70,891 repositories.
- `../../data/phishing/`: phishing scam repositories. Contains `ground_truth.txt`,
  `contents.phishing.tar.gz`, and `new_findings.txt`.
- `../../data/stargazer/`: stargazer scam repositories. Contains `ground_truth.txt`
  and `new_findings.txt`.
- `../../data/retraining/`, `../../data/virustotal/`, `../../data/longitudinal/`,
  and `../../data/system_retraining_output/`: released analysis and retraining
  files used to support longitudinal and retraining claims.
- `../../data/DATA_RELEASE_MANIFEST.json`: machine-readable summary of included
  counts and release policies.

Shai-Hulud is not included in the public data release. The paper states that
this dataset is available only to verified researchers because it includes
victim information.

## Code Organization

The public code release contains only the code needed to inspect or rerun the
paper's public workflows.

- `src/system/`: main OctoWatch pipeline. See `src/system/README.md`.
- `src/system/ground_truth/`: dataset loading and feature construction.
- `src/system/model/`: multimodal classifiers, training, batching, and metrics.
- `src/system/analysis/`: focused analysis scripts.
- `src/longitudinal/`: period-retraining scripts and a retraining-specific
  README.
- `src/clickhouse/clickhouse/`: SQL used to derive event-log features.
- `src/requirements.txt` and `src/system/requirements.txt`: dependency lists.

The public `config.yml` includes phishing and stargazer evaluations. It does not
include Shai-Hulud evaluations, because the corresponding labels are not part of
the public release.

## Running Basic Checks

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r src/system/requirements.txt
pip install -e src/system
pytest src/system/model/tests
```

The tests exercise model batching and utility behavior. Full paper evaluations
also require the released data plus the external services described
below.

## Running Public Evaluations

The main CLI lives in `src/system/main.py`.

```bash
cd src/system
python main.py --evals --tags phishing
python main.py --evals --tags stargazer
```

The evaluation definitions are in `src/system/config.yml`. They specify the
malicious/benign datasets, class object, modality switches, number of epochs,
and tags. Public tags are:

- `phishing`
- `stargazer`

A full daily evaluation can be launched with:

```bash
python main.py --full-eval --start-date YYYY-MM-DD --end-date YYYY-MM-DD
```

Full-scale runs require ClickHouse event tables and may require a GPU depending
on the selected model.

## Operational Requirements

Some workflows are not single-command reproductions on a laptop because the
paper evaluates an operational system over historical GitHub activity:

- ClickHouse is expected for GitHub event, actor, and repository features.
- README/content workflows use the released public contents where available.
- VirusTotal and Wayback workflows require external credentials or network
  access and are documented as analysis code, not as public credentials.
- GPU acceleration is recommended for multimodal training and full evaluation.

The release is therefore intended to support inspection, focused reruns, and
reproducible use of the released public datasets, while avoiding large generated
outputs and private/verified-only data in the code package.
