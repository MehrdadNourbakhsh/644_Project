import random
import tarfile
from pathlib import Path

import pandas as pd
import zstandard as zstd

DATA = Path("../../data")
OUT = Path("./output")
EVENT_DATA = "2020_apr2025"


def read_names(path):
    names = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "/" in line and ":" not in line:
                names.append(line)
    return list(dict.fromkeys(names))


def readme_filename(repo):
    owner, name = repo.split("/", 1)
    return f"{owner}_{name}_README.md"


def read_tar(tf):
    texts = {}
    for member in tf:
        if member.isfile():
            texts[Path(member.name).name] = tf.extractfile(member).read().decode("utf-8", "replace")
    return texts


def write_labels(dataset_id, repos):
    path = OUT / "labels" / f"{dataset_id}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"repo_name:{r}\n" for r in repos), encoding="utf-8")


def write_ids(dataset_id, repos):
    path = OUT / "datasets" / "repo" / dataset_id / EVENT_DATA / "features.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "repo_name": repos,
        "actor_login": [r.split("/", 1)[0] for r in repos],
        "actor_id": range(len(repos)),
        "repo_id": range(len(repos)),
    }).to_parquet(path, index=False)


def write_contents(dataset_id, repos, texts):
    path = OUT / "datasets" / dataset_id / "features_contents.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    files = [readme_filename(r) for r in repos]
    pd.DataFrame({
        "repo_name": repos,
        "readme": [texts.get(f) for f in files],
        "status_code": [200 if f in texts else 404 for f in files],
    }).to_parquet(path, index=False)


def main():
    phishing = read_names(DATA / "phishing" / "ground_truth.txt")
    with tarfile.open(DATA / "phishing" / "contents.phishing.tar.gz") as tf:
        phishing_texts = read_tar(tf)
    write_labels("phishing", phishing)
    write_ids("phishing", phishing)
    write_contents("phishing", phishing, phishing_texts)
    print(f"phishing: {len(phishing)} repos, {sum(readme_filename(r) in phishing_texts for r in phishing)} READMEs")

    benign = read_names(DATA / "benign" / "ground_truth.txt")
    with open(DATA / "benign" / "readme_contents.tar.zst", "rb") as f:
        reader = zstd.ZstdDecompressor().stream_reader(f)
        with tarfile.open(fileobj=reader, mode="r|") as tf:
            benign_texts = read_tar(tf)
    benign_small = random.Random(42).sample(benign, 5000)
    for dataset_id, repos in [("benign", benign), ("benign_small", benign_small)]:
        write_labels(dataset_id, repos)
        write_ids(dataset_id, repos)
        write_contents(dataset_id, repos, benign_texts)
        print(f"{dataset_id}: {len(repos)} repos, {sum(readme_filename(r) in benign_texts for r in repos)} READMEs")


if __name__ == "__main__":
    main()
