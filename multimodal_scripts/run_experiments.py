from pathlib import Path
import argparse
import subprocess
import sys
import os
import time
import json

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ROOT / "src/system"
OUTPUT = SYSTEM / "output_imbalanced"
SCRIPTS = ROOT / "multimodal_scripts"
RESULTS = OUTPUT / "baseline_results"
LOGS = OUTPUT / "experiment_logs"

LOGS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

MODALITIES = ["T", "G", "C", "TG", "CT", "CG", "CTG"]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--modalities",
    nargs="+",
    choices=MODALITIES,
    default=MODALITIES
)

parser.add_argument(
    "--folds",
    nargs="+",
    type=int,
    choices=range(1, 6),
    default=list(range(1, 6))
)

args = parser.parse_args()

experiments = [
    (modality, fold)
    for modality in args.modalities
    for fold in args.folds
]

env = os.environ.copy()
env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

completed = []
skipped = []
failed = []

start = time.time()

for number, (modality, fold) in enumerate(experiments, 1):

    name = f"Imbalanced-{modality}-Fold{fold}"

    cache = (
        OUTPUT / "transformer_model_cache"
        / "repo" / name
    )

    checkpoint = cache / "contrastive_model.pt"
    metadata = cache / "metadata.json"
    splits = cache / "train_test_split.parquet"
    predictions = OUTPUT / f"{name}_predictions.parquet"

    metrics = RESULTS / f"{name}_metrics.json"
    test_predictions = RESULTS / f"{name}_test_predictions.csv"

    print("\n" + "=" * 75, flush=True)
    print(
        f"[{number}/{len(experiments)}] {name}",
        flush=True
    )
    print("=" * 75, flush=True)

    artifacts = [
        checkpoint,
        metadata,
        splits,
        predictions
    ]

    ready = all(
        p.is_file() and p.stat().st_size > 0
        for p in artifacts
    )

    experiment_start = time.time()

    try:

        if ready:

            print(
                "Existing model found. Verifying evaluation.",
                flush=True
            )

        else:

            if checkpoint.exists() or predictions.exists():
                raise RuntimeError(
                    "Partial experiment detected. "
                    "Inspect existing files before restarting."
                )

            command = [
                sys.executable,
                "-u",
                "main.py",
                "--evals",
                "--tags",
                name.lower()
            ]

            log_path = LOGS / f"{name}.log"

            with log_path.open("w") as log:

                subprocess.run(
                    command,
                    cwd=SYSTEM,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True
                )

            assert all(
                p.is_file() and p.stat().st_size > 0
                for p in artifacts
            ), "Missing experiment artifacts"

        subprocess.run(
            [
                sys.executable,
                str(
                    SCRIPTS
                    / "evaluate_imbalanced_baseline.py"
                ),
                name
            ],
            cwd=SYSTEM,
            env=env,
            check=True
        )

        assert metrics.is_file()
        assert test_predictions.is_file()

        elapsed = time.time() - experiment_start

        if ready:
            skipped.append(name)
            status = "Existing checkpoint verified"
        else:
            completed.append(name)
            status = "Training and evaluation completed"

        print(f"{status}: {name}", flush=True)
        print(f"Elapsed: {elapsed:.2f} seconds", flush=True)

    except Exception as error:

        failed.append({
            "experiment": name,
            "error": str(error)
        })

        print(f"FAILED: {name}", flush=True)
        print(str(error), flush=True)
        print("Inspect logs before continuing.", flush=True)

        break

summary = {
    "requested_experiments": len(experiments),
    "newly_completed": completed,
    "existing_verified": skipped,
    "failed": failed,
    "total_elapsed_seconds": time.time() - start
}

with (RESULTS / "execution_summary.json").open("w") as f:
    json.dump(summary, f, indent=4)

print("\n===== EXECUTION SUMMARY =====")
print(json.dumps(summary, indent=4))

if failed:
    sys.exit(1)

