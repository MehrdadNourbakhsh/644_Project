from pathlib import Path
from copy import deepcopy
import yaml

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ROOT / "src/system"
OUTPUT = SYSTEM / "output_multimodal"

path = SYSTEM / "config.yml"

with path.open() as f:
    config = yaml.safe_load(f)

template = next(
    e for e in config["evals"]
    if e["name"] == "Phishing-Content"
)

experiments = [
    ("Baseline-Content", True, False, False),
    ("Baseline-Temporal", False, True, False),
    ("Baseline-Graph", False, False, True),
    ("Baseline-All", True, True, True)
]

baseline_evals = []

for name, content, temporal, graph in experiments:

    experiment = deepcopy(template)

    experiment["name"] = name
    experiment["benign"] = "baseline_benign"
    experiment["malicious"] = "baseline_phishing"
    experiment["event_data"] = "calendar2025"
    experiment["random_seed"] = 42
    experiment["tags"] = [
        "baseline",
        name.lower()
    ]

    experiment["multimodal"].update({
        "nlp": False,
        "content": content,
        "statistical": temporal,
        "graph": graph
    })

    baseline_evals.append(experiment)

config["evals"] = [
    e for e in config["evals"]
    if not e["name"].startswith("Baseline-")
] + baseline_evals

config["output_dir"] = str(OUTPUT)

with path.open("w") as f:
    yaml.safe_dump(
        config,
        f,
        sort_keys=False
    )

print("Baseline configurations created:")
print()

for e in baseline_evals:
    print(e["name"])
    print("  Benign:", e["benign"])
    print("  Malicious:", e["malicious"])
    print("  Event data:", e["event_data"])
    print("  Random seed:", e["random_seed"])
    print("  Modalities:", e["multimodal"])
    print()

print("Output directory:", config["output_dir"])
print("Configuration saved:", path)
