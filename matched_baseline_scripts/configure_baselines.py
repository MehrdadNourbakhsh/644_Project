from pathlib import Path
from copy import deepcopy
import yaml

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ROOT / "src/system"

with (SYSTEM / "config.yml").open() as f:
    original = yaml.safe_load(f)

template = next(
    e for e in original["evals"]
    if e["name"] == "Phishing-Content"
)

MODALITIES = [
    ("C",   True,  False, False),
    ("T",   False, True,  False),
    ("G",   False, False, True),
    ("CT",  True,  True,  False),
    ("CG",  True,  False, True),
    ("TG",  False, True,  True),
    ("CTG", True,  True,  True),
]

total = 0

for variant, folder in [
    ("owner_included", "OctoWatch_200_Owner_Included"),
    ("owner_removed", "OctoWatch_200_Owner_Removed"),
]:

    config = deepcopy(original)

    output = SYSTEM / f"output_matched_{variant}"

    splits = output / "splits/fixed_splits.csv"

    graph_source = (
        ROOT / folder
        / "graph/expanded_graph_relationships.parquet"
    )

    assert splits.is_file()
    assert graph_source.is_file()

    experiments = []

    for modality, content, temporal, graph in MODALITIES:

        for fold in range(1, 6):

            name = f"Matched-{variant}-{modality}-Fold{fold}"

            experiment = deepcopy(template)

            experiment["name"] = name
            experiment["benign"] = f"matched_{variant}_benign"
            experiment["malicious"] = f"matched_{variant}_phishing"
            experiment["event_data"] = "calendar2025"
            experiment["random_seed"] = 42
            experiment["outer_fold"] = fold
            experiment["fixed_split_file"] = str(splits)

            experiment["tags"] = [
                "matched-baseline",
                variant,
                f"matched-{modality.lower()}",
                name.lower(),
            ]

            experiment["multimodal"].update({
                "nlp": False,
                "content": content,
                "statistical": temporal,
                "graph": graph,
            })

            experiments.append(experiment)

            # Connect precomputed graph relationships.
            if graph:

                graph_dir = output / name
                graph_dir.mkdir(parents=True, exist_ok=True)

                destination = graph_dir / "relationships.parquet"

                if destination.is_symlink():
                    assert destination.resolve() == graph_source.resolve()

                elif destination.exists():
                    raise RuntimeError(
                        f"Unexpected existing graph: {destination}"
                    )

                else:
                    destination.symlink_to(graph_source.resolve())

                assert destination.is_file()

    assert len(experiments) == 35
    assert len({e["name"] for e in experiments}) == 35

    config["evals"] = experiments
    config["output_dir"] = str(output)

    config_path = SYSTEM / f"config_matched_{variant}.yml"

    with config_path.open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print("\n" + "=" * 70)
    print("DATASET:", variant)
    print("=" * 70)

    for modality, content, temporal, graph in MODALITIES:
        print(
            f"{modality:4s} | "
            f"Content={str(content):5s} | "
            f"Temporal={str(temporal):5s} | "
            f"Graph={str(graph):5s} | "
            "5 folds"
        )

    print("\nExperiments:", len(experiments))
    print("Graph connections:", sum(
        e["multimodal"]["graph"] for e in experiments
    ))
    print("Configuration:", config_path)
    print("Output directory:", output)

    total += len(experiments)

assert total == 70

print("\nTotal configured experiments:", total)
print("Original config.yml preserved.")
print("Both baseline configurations created successfully.")
