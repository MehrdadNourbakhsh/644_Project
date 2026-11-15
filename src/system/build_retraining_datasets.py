#!/usr/bin/env python3
"""Build FP-augmented retraining dataset files from manual-label JSONL."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SYSTEM_ROOT = Path(__file__).resolve().parent
SRC_ROOT = SYSTEM_ROOT.parent
RELEASE_ROOT = SRC_ROOT.parent


def read_repo_report(report_path: Path) -> set[str]:
    if not report_path.exists():
        raise FileNotFoundError(f"Report file not found: {report_path}")

    repos: set[str] = set()
    skipped_empty_repo_lines = 0
    with report_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if ":" not in line:
                raise ValueError(
                    f"Expected 'key:value' line in {report_path} at line {line_no}: {line!r}"
                )
            key, value = line.split(":", 1)
            if key != "repo_name":
                continue
            repo_name = value.strip()
            if not repo_name:
                skipped_empty_repo_lines += 1
                continue
            repos.add(repo_name)
    if skipped_empty_repo_lines:
        print(
            f"Warning: skipped {skipped_empty_repo_lines} empty repo_name lines in {report_path}"
        )
    return repos


def extract_unknown_manual_benign_fp_repos(
    scam_jsonl_path: Path, threshold: float
) -> set[str]:
    if not scam_jsonl_path.exists():
        raise FileNotFoundError(f"Scam JSONL not found: {scam_jsonl_path}")

    repos: set[str] = set()
    unknown_rows = 0
    matched_rows = 0

    with scam_jsonl_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)

            for key in ("repo_name", "set", "predicted_label", "prediction_prob_1"):
                if key not in row:
                    raise KeyError(
                        f"Missing required key '{key}' in {scam_jsonl_path} line {line_no}"
                    )

            set_name = row["set"]
            if not isinstance(set_name, str):
                raise ValueError(
                    f"Invalid set value in {scam_jsonl_path} line {line_no}: {set_name!r}"
                )
            if set_name.strip().lower() != "unknown":
                continue

            unknown_rows += 1
            predicted_label = row["predicted_label"]
            prob_1 = row["prediction_prob_1"]
            if predicted_label == 0 and prob_1 > threshold:
                repo_name = row["repo_name"]
                if not isinstance(repo_name, str) or not repo_name.strip():
                    raise ValueError(
                        f"Invalid repo_name in {scam_jsonl_path} line {line_no}: {repo_name!r}"
                    )
                repos.add(repo_name.strip())
                matched_rows += 1

    print(
        f"Unknown rows scanned: {unknown_rows}, matched rows (predicted_label=0 and prediction_prob_1>{threshold}): {matched_rows}, unique matched repos: {len(repos)}"
    )
    return repos


def write_repo_report(report_path: Path, repo_names: set[str]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        for repo_name in sorted(repo_names):
            handle.write(f"repo_name:{repo_name}\n")


def write_split_jsonl(split_path: Path, identifier_key: str, split_map: dict[str, str]) -> None:
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with split_path.open("w", encoding="utf-8") as handle:
        for name in sorted(split_map.keys()):
            row = {identifier_key: name, "set": split_map[name]}
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def split_unknown_fp_repos(
    repo_names: set[str], train_ratio: float, seed: int
) -> tuple[list[str], list[str]]:
    names = sorted(repo_names)
    rnd = random.Random(seed)
    rnd.shuffle(names)
    train_count = int(len(names) * train_ratio)
    train_names = names[:train_count]
    test_names = names[train_count:]
    return train_names, test_names


def build_train_subset(train_pool: list[str], target_count: int) -> list[str]:
    if target_count > len(train_pool):
        raise ValueError(
            f"target_count={target_count} exceeds train pool size={len(train_pool)}"
        )
    return train_pool[:target_count]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build FP-augmented retraining dataset reports."
    )
    parser.add_argument(
        "--scam-jsonl",
        type=Path,
        default=SYSTEM_ROOT / "output" / "retraining" / "scam.jsonl",
        help="Path to manual-label scam.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SYSTEM_ROOT / "output" / "retraining" / "datasets",
        help="Output directory for generated report files",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.85,
        help="Require prediction_prob_1 > threshold for unknown-set manual benign rows",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Seed for deterministic train/test split of unknown FP labels",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train ratio for unknown FP labels (remainder is test)",
    )
    args = parser.parse_args()

    unknown_fp_repos = extract_unknown_manual_benign_fp_repos(
        args.scam_jsonl, threshold=args.threshold
    )
    train_pool, test_pool = split_unknown_fp_repos(
        unknown_fp_repos, train_ratio=args.train_ratio, seed=args.split_seed
    )
    print(
        f"Unknown FP label split: train_pool={len(train_pool)}, test_pool={len(test_pool)}, "
        f"train_ratio={args.train_ratio}"
    )

    dataset_specs = [
        {
            "name": "custom_highactivity_phish_retrain_unknown_fp_085",
            "base_malicious": RELEASE_ROOT / "data" / "retraining" / "readme-highactivity-retrain.csv",
            "base_benign": RELEASE_ROOT / "data" / "retraining" / "readme-highactivity-retrain-benign.csv",
            "out_malicious": args.output_dir
            / "custom_highactivity_phish_retrain_unknown_fp_085_malicious.txt",
            "out_benign": args.output_dir
            / "custom_highactivity_phish_retrain_unknown_fp_085_benign.txt",
            "build_label_subset_variants": True,
        },
        {
            "name": "stargazer_unknown_fp_085",
            "base_malicious": RELEASE_ROOT
            / "data"
            / "retraining"
            / "reports"
            / "stargazer_unknown_fp_085_malicious.txt",
            "base_benign": RELEASE_ROOT / "data" / "retraining" / "reports" / "random_100K.txt",
            "out_malicious": args.output_dir / "stargazer_unknown_fp_085_malicious.txt",
            "out_benign": args.output_dir / "stargazer_unknown_fp_085_benign.txt",
            "build_label_subset_variants": False,
        },
        {
            "name": "sha1_hulud_unknown_fp_085",
            "base_malicious": RELEASE_ROOT / "data" / "retraining" / "reports" / "sha1_hulud.txt",
            "base_benign": RELEASE_ROOT / "data" / "retraining" / "reports" / "random_100K.txt",
            "out_malicious": args.output_dir / "sha1_hulud_unknown_fp_085_malicious.txt",
            "out_benign": args.output_dir / "sha1_hulud_unknown_fp_085_benign.txt",
            "build_label_subset_variants": False,
        },
    ]

    for spec in dataset_specs:
        malicious_base = read_repo_report(spec["base_malicious"])
        benign_base = read_repo_report(spec["base_benign"])
        benign_augmented = set(benign_base)
        benign_augmented.update(unknown_fp_repos)

        write_repo_report(spec["out_malicious"], malicious_base)
        write_repo_report(spec["out_benign"], benign_augmented)

        print(
            f"[{spec['name']}] malicious: base={len(malicious_base)} final={len(malicious_base)} -> {spec['out_malicious']}"
        )
        print(
            f"[{spec['name']}] benign: base={len(benign_base)} added_unknown_fp={len(benign_augmented) - len(benign_base)} final={len(benign_augmented)} -> {spec['out_benign']}"
        )

        if not spec["build_label_subset_variants"]:
            continue

        # Track the global 80/20 split across all unknown FP labels.
        base_split_map = {name: "train" for name in train_pool}
        base_split_map.update({name: "test" for name in test_pool})
        base_split_path = (
            args.output_dir
            / "splits"
            / "custom_highactivity_phish_retrain_unknown_fp_085_labels_train_test.jsonl"
        )
        write_split_jsonl(base_split_path, "repo_name", base_split_map)
        print(f"[{spec['name']}] wrote base label split -> {base_split_path}")

        # Build 20/40/60/80 variants:
        # - only a subset of train pool is used as train labels
        # - the test pool remains fixed and is always marked test
        # - 20/40/60/80 are nested subsets by construction (prefix of train_pool)
        for pct in (20, 40, 60, 80):
            train_target = int(len(unknown_fp_repos) * (pct / 100.0))
            train_target = max(1, train_target)
            selected_train = build_train_subset(train_pool, train_target)
            selected_train_set = set(selected_train)
            selected_test_set = set(test_pool)
            selected_all = selected_train_set | selected_test_set

            benign_subset = set(benign_base)
            benign_subset.update(selected_all)

            benign_subset_path = (
                args.output_dir
                / f"custom_highactivity_phish_retrain_unknown_fp_085_benign_{pct}.txt"
            )
            write_repo_report(benign_subset_path, benign_subset)

            split_map = {name: "train" for name in selected_train}
            split_map.update({name: "test" for name in sorted(selected_test_set)})
            split_path = (
                args.output_dir
                / "splits"
                / f"custom_highactivity_phish_retrain_unknown_fp_085_labels_split_{pct}.jsonl"
            )
            write_split_jsonl(split_path, "repo_name", split_map)

            print(
                f"[{spec['name']}:{pct}%] train_labels={len(selected_train_set)} "
                f"(subset of train_pool={len(train_pool)}), test_labels={len(selected_test_set)}, "
                f"benign_final={len(benign_subset)} -> benign={benign_subset_path}, split={split_path}"
            )


if __name__ == "__main__":
    main()
