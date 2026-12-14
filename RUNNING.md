# Running the Experiments

## 1. Environment Setup

The local sample experiments were tested using Python 3.10.0
on macOS.

Create a virtual environment from the repository root:

    python3.10 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    pip install -r requirements_multimodal.txt

PyTorch and PyTorch Geometric installation may require
platform-specific adjustments.

The experiments use answerdotai/ModernBERT-base.
Internet access is required for the initial model download
unless the model is already cached.

## 2. Sample Dataset

Two synthetic datasets are provided under sample_data/:

- OctoWatch_Sample_Owner_Included
- OctoWatch_Sample_Owner_Removed

Each contains 70 fictional repositories, including 50 benign
and 20 malicious-class examples, with content, temporal
features, graph relationships and five-fold split assignments.

The sample datasets contain no actual malicious payloads.
They are intended to demonstrate code execution rather than
reproduce the experimental results reported in the paper.

The sample datasets can also be generated using:

    python sample_data/generate_sample.py

## 3. Prepare Sample Caches

From the repository root:

    python matched_baseline_scripts/prepare_sample_caches.py

This prepares the content, temporal, graph and fixed-split
caches required for training and inference.

A running ClickHouse database is not required for the
prepared sample experiments.

## 4. Train and Evaluate Sample Models

Navigate to the system directory:

    cd src/system

Disable external experiment logging:

    export WANDB_MODE=disabled

For Apple Silicon devices:

    export PYTORCH_ENABLE_MPS_FALLBACK=1

Select the owner-removed configuration:

    export OCTOWATCH_CONFIG=config_sample_owner_removed.yml

Run the content-only model:

    python main_matched.py --evals --tags matched-owner_removed-c-fold1

Run the full multimodal model:

    python main_matched.py --evals --tags matched-owner_removed-ctg-fold1

The sample configurations use one training epoch.

Supported modality combinations are C, T, G, CT, CG, TG
and CTG, where:

- C: Content
- T: Temporal
- G: Graph

The modality and fold can be selected through the experiment
tag. Fold numbers range from 1 to 5.

For owner-included experiments, use:

    export OCTOWATCH_CONFIG=config_sample_owner_included.yml

For example:

    python main_matched.py --evals --tags matched-owner_included-ctg-fold1

## 5. Calculate Held-Out Metrics

Return to the repository root:

    cd ../..

Run:

    python matched_baseline_scripts/evaluate_sample.py

The script evaluates completed sample experiments using
only held-out test repositories.

Reported metrics include accuracy, precision, recall,
F1-score, MCC and ROC-AUC.

The script also verifies prediction alignment and consistency
with the predefined cross-validation splits.

## 6. Full Research Experiments

The full dataset construction and baseline experiment
scripts are included in the repository.

The original experiments used GitHub repository data and
GH Archive event data from 2025.

The full research datasets, generated caches, trained
checkpoints and experimental results are not included.

The original experimental configurations are provided under
src/system/config_stratified_owner_included.yml and
src/system/config_stratified_owner_removed.yml.

Full reproduction requires the original research inputs,
dataset preparation, cache preparation and model training.

## 7. GPU Robustness Evaluation

The final GPU evaluation scripts are provided under
trillium/scripts/.

The original GPU experiments used:

- Python 3.10.13
- StdEnv/2023
- Arrow 16.1.0
- CUDA-enabled PyTorch
- Slurm

The original dependency and module inventories are provided
under trillium/.

The scripts expect the following directory structure:

    $PROJECT/OctoWatch/
        .venv310/
        huggingface/
        scripts/
        project_copy/
            src/system/
            experimental datasets and modified inputs

Copy the contents of trillium/scripts/ into the cluster's
$PROJECT/OctoWatch/scripts/ directory.

Place the project source under
$PROJECT/OctoWatch/project_copy/.

The original trained owner-removed baseline checkpoints,
graph caches, predictions and modified experimental inputs
must be available before running these experiments.

The Hugging Face model must also be cached before submitting
the offline GPU jobs.

Submit a clean baseline verification job from the cluster's
scripts directory:

    sbatch --account=ACCOUNT verify_clean_offline_v3.slurm CTG 1

Replace ACCOUNT with the appropriate compute allocation.

The clean verification script supports CT, TG and CTG
models and folds 1 through 5.

Submit an individual robustness experiment:

    sbatch --account=ACCOUNT --array=1 run_robustness.slurm

Submit the complete robustness experiment array:

    sbatch --account=ACCOUNT --array=1-75 run_robustness.slurm

Experiment assignments are defined in robustness_manifest.csv.

The robustness evaluation uses isolated workspaces under
$SCRATCH/OctoWatch/ and prevents overwriting existing results.

## 8. Validation and Limitations

The content-only and full multimodal owner-removed sample
experiments were tested successfully on macOS, including:

- Sample cache preparation
- Fixed cross-validation splits
- Model training
- Checkpoint saving and loading
- Prediction generation
- Held-out metric calculation

Both tests used fold 1 and one training epoch.

Other sample configurations and installation on a fresh
machine have not been independently tested.

The GPU robustness scripts were used for the original
research experiments but require the full experimental
inputs and an appropriate GPU environment.

Synthetic sample metrics should not be interpreted as
research findings.

## 9. Database Configuration

For workflows requiring ClickHouse, configure the following
environment variables using your own database settings:

- CLICKHOUSE_HOST (default: localhost)
- CLICKHOUSE_PORT (default: 28123)
- CLICKHOUSE_USER (default: default)
- CLICKHOUSE_PASSWORD (default: empty)

Do not commit actual credentials to the repository.

The prepared synthetic sample workflow does not require
a running ClickHouse database.
