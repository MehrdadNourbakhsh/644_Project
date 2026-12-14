from pathlib import Path
from copy import deepcopy
import yaml

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ROOT / "src/system"
OUTPUT = SYSTEM / "output_imbalanced"

SPLITS = ROOT / "imbalanced_data/cv_train_val_test_assignments.csv"

path = SYSTEM / "config.yml"

assert SPLITS.exists()
assert OUTPUT.exists()

with path.open() as f:
    config = yaml.safe_load(f)

template = next(
    e for e in config["evals"]
    if e["name"] == "Phishing-Content"
)

modalities = [
    ("C",   True,  False, False),
    ("T",   False, True,  False),
    ("G",   False, False, True),
    ("CT",  True,  True,  False),
    ("CG",  True,  False, True),
    ("TG",  False, True,  True),
    ("CTG", True,  True,  True)
]

experiments = []

for modality, content, temporal, graph in modalities:

    for fold in range(1, 6):

        name = f"Imbalanced-{modality}-Fold{fold}"

        experiment = deepcopy(template)

        experiment["name"] = name
        experiment["benign"] = "imbalanced_benign"
        experiment["malicious"] = "imbalanced_phishing"
        experiment["event_data"] = "calendar2025"
        experiment["random_seed"] = 42
        experiment["outer_fold"] = fold
        experiment["fixed_split_file"] = str(SPLITS)

        experiment["tags"] = [
            "imbalanced-baseline",
            f"imbalanced-{modality.lower()}",
            f"imbalanced-fold{fold}",
            name.lower()
        ]

        experiment["multimodal"].update({
            "nlp": False,
            "content": content,
            "statistical": temporal,
            "graph": graph
        })

        experiments.append(experiment)

assert len(experiments) == 35
assert len({e["name"] for e in experiments}) == 35

config["evals"] = [
    e for e in config["evals"]
    if not e["name"].startswith("Imbalanced-")
] + experiments

config["output_dir"] = str(OUTPUT)

with path.open("w") as f:
    yaml.safe_dump(config, f, sort_keys=False)

print("=" * 75)
print("IMBALANCED BASELINE CONFIGURATIONS")
print("=" * 75)

for e in experiments:
    print(
        f"{e['name']:28s} "
        f"Fold={e['outer_fold']} "
        f"C={e['multimodal']['content']} "
        f"T={e['multimodal']['statistical']} "
        f"G={e['multimodal']['graph']}"
    )

print("\nTotal experiments:", len(experiments))
print("Output directory:", OUTPUT)
print("Fixed split file:", SPLITS)
print("Configuration saved:", path)

