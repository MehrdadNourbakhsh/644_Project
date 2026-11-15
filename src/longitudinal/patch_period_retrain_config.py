#!/usr/bin/env python3
"""Inject period-retrain dataset + eval entries into system/config.yml."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

SYS_ROOT = Path(__file__).resolve().parent.parent / "system"
CONFIG = SYS_ROOT / "config.yml"

EVAL_TEMPLATE = """  - name: "{eval_name}"
    malicious: "periodtrain_{run_id}_{train_key}_malicious"
    benign: [random_1month, "periodtrain_{run_id}_{train_key}_benign_period"]
    class_obj: "repo"
    nlp: "multimodal"
    multimodal:
      nlp: true
      graph: false
      statistical: true
      content: true
    use_multimodal: true
    event_data: "2020_apr2025"
    num_epochs: 5
    fine_tune:
      pretrained_model: "CustomGitHubPhishingHA-ContentRepoStat1month"
    class_imbalance_sensitivity: "1:1"
    tags: ["period-retrain-run-{run_id}-{target_period}"]
    random_seed: 42
"""

DATASET_TEMPLATE = """  - id: "periodtrain_{run_id}_{train_key}_malicious"
    name: "periodtrain_{run_id}_{train_key}_malicious"
    notes: "custom_highactivity_phish + period VT malicious + model aug ({train_key})"
    report_path: "{mal_path}"

  - id: "periodtrain_{run_id}_{train_key}_benign_period"
    name: "periodtrain_{run_id}_{train_key}_benign_period"
    notes: "Period VT benign supplement for {train_key} (merged at train time with random_1month)"
    report_path: "{ben_path}"
"""


def build_inject(run_id: str, train_keys: list[str]) -> tuple[str, str]:
    dataset_dir = SYS_ROOT / "output" / "retraining" / "period_datasets"
    evals = []
    datasets = []
    specs = [
        ("p1", "p1_to_p2", "p2"),
        ("p12", "p12_to_p3", "p3"),
        ("p123", "p123_to_p4", "p4"),
    ]
    for train_key, label, target in specs:
        if train_key not in train_keys:
            continue
        mal_path = dataset_dir / f"periodtrain_{run_id}_{train_key}_malicious.txt"
        ben_path = dataset_dir / f"periodtrain_{run_id}_{train_key}_benign_period.txt"
        if not mal_path.exists() or not ben_path.exists():
            raise FileNotFoundError(f"missing dataset reports for {train_key}: {mal_path} {ben_path}")
        eval_name = f"CustomGitHubPhishingHA-ContentRepoStat-periodtrain-{run_id}-{label}"
        evals.append(
            EVAL_TEMPLATE.format(
                eval_name=eval_name,
                run_id=run_id,
                train_key=train_key,
                target_period=target,
            )
        )
        datasets.append(
            DATASET_TEMPLATE.format(
                run_id=run_id,
                train_key=train_key,
                mal_path=mal_path,
                ben_path=ben_path,
            )
        )
    return "\n".join(evals) + "\n", "\n".join(datasets) + "\n"


def patch_config(run_id: str, backup: bool, train_keys: list[str]) -> Path:
    text = CONFIG.read_text(encoding="utf-8")
    if backup:
        backup_path = CONFIG.with_name(f"config.yml.period_retrain_backup_{run_id}")
        backup_path.write_text(text, encoding="utf-8")
        print("CONFIG_BACKUP", backup_path)

    eval_block, dataset_block = build_inject(run_id, train_keys)
    for train_key in train_keys:
        eval_marker = f"# period-retrain-inject-{run_id}-{train_key}-eval"
        if eval_marker not in text:
            m = re.search(r"^evals:\s*$", text, re.M)
            if not m:
                raise RuntimeError("evals: section not found in config.yml")
            key_block = build_inject(run_id, [train_key])[0]
            insert_at = m.end()
            text = text[:insert_at] + f"\n{eval_marker}\n" + key_block + text[insert_at:]
        ds_marker = f"# period-retrain-inject-{run_id}-{train_key}-dataset"
        if ds_marker not in text:
            m = re.search(r"^datasets:\s*$", text, re.M)
            if not m:
                raise RuntimeError("datasets: section not found in config.yml")
            key_block = build_inject(run_id, [train_key])[1]
            insert_at = m.end()
            text = text[:insert_at] + f"\n{ds_marker}\n" + key_block + text[insert_at:]

    CONFIG.write_text(text, encoding="utf-8")
    print("CONFIG_PATCHED", CONFIG)
    return CONFIG


def restore_backup(run_id: str) -> None:
    backup_path = CONFIG.with_name(f"config.yml.period_retrain_backup_{run_id}")
    if not backup_path.exists():
        raise FileNotFoundError(f"no backup to restore: {backup_path}")
    CONFIG.write_text(backup_path.read_text(encoding="utf-8"), encoding="utf-8")
    print("CONFIG_RESTORED", CONFIG, "from", backup_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--no-backup", action="store_true")
    parser.add_argument(
        "--train-keys",
        default="p1,p12,p123",
        help="Comma-separated train keys to inject (p1,p12,p123)",
    )
    args = parser.parse_args()
    train_keys = [k.strip() for k in args.train_keys.split(",") if k.strip()]
    if args.restore:
        restore_backup(args.run_id)
    else:
        patch_config(args.run_id, backup=not args.no_backup, train_keys=train_keys)


if __name__ == "__main__":
    main()
