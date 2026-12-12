#!/bin/bash

# Specify your allocation using sbatch --account=ACCOUNT
#SBATCH --partition=compute
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --job-name=octo_robustness

set -euo pipefail

module load StdEnv/2023
module load python/3.10.13
module load arrow/16.1.0

source "$PROJECT/OctoWatch/.venv310/bin/activate"

export HF_HOME="$PROJECT/OctoWatch/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

cd "$PROJECT/OctoWatch/project_copy/src/system"

echo "Job ID: $SLURM_JOB_ID"
echo "Array task: $SLURM_ARRAY_TASK_ID"
echo "Hostname: $(hostname)"
echo "Started: $(date)"

nvidia-smi

python -u \
    "$PROJECT/OctoWatch/scripts/evaluate_robustness.py" \
    "$SLURM_ARRAY_TASK_ID"

echo "Finished: $(date)"
