import json
import re
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zstandard as zstd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "output"
TOKENIZER = "answerdotai/ModernBERT-base"
LIMIT = 256
SEED = 42
NEAR_DUP_THRESHOLD = 0.9
TOP_WORDS = 15
COLORS = {"phishing": "#C8553D", "benign": "#3A6EA5"}
URL_RE = re.compile(r"https?://\S+|www\.\S+")
TAG_RE = re.compile(r"<[^>]+>")
NONWORD_RE = re.compile(r"[^a-z0-9]+")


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


def has_text(text):
    return text is not None and text.strip() != ""


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def load_data():
    phishing = read_names(DATA / "phishing" / "ground_truth.txt")
    benign_raw = read_names(DATA / "benign" / "ground_truth.txt")
    phishing_set = set(phishing)
    benign = [r for r in benign_raw if r not in phishing_set]
    with tarfile.open(DATA / "phishing" / "contents.phishing.tar.gz") as tf:
        phishing_files = read_tar(tf)
    with open(DATA / "benign" / "readme_contents.tar.zst", "rb") as f:
        reader = zstd.ZstdDecompressor().stream_reader(f)
        with tarfile.open(fileobj=reader, mode="r|") as tf:
            benign_files = read_tar(tf)
    readmes = {}
    for r in phishing:
        readmes[r] = phishing_files.get(readme_filename(r))
    for r in benign:
        readmes[r] = benign_files.get(readme_filename(r))
    return phishing, benign, benign_raw, readmes


def split(repos):
    return train_test_split(repos, test_size=0.2, random_state=SEED)


def coverage(phishing, benign, readmes):
    result = {}
    for label, repos in [("phishing", phishing), ("benign", benign)]:
        file_present = sum(readmes[r] is not None for r in repos)
        non_empty = sum(has_text(readmes[r]) for r in repos)
        result[label] = {
            "repos": len(repos),
            "readme_file_present": file_present,
            "readme_non_empty": non_empty,
            "share_non_empty": non_empty / len(repos),
        }
    fig, ax = plt.subplots(figsize=(5, 4))
    labels = ["phishing", "benign"]
    shares = [100 * result[l]["share_non_empty"] for l in labels]
    bars = ax.bar(labels, shares, color=[COLORS[l] for l in labels], width=0.55)
    for bar, l in zip(bars, labels):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{result[l]['readme_non_empty']:,} / {result[l]['repos']:,}", ha="center", fontsize=10)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Repositories with a non-empty README (%)")
    ax.set_title("README coverage per class")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "coverage.png", dpi=200)
    plt.close(fig)
    return result


def has_readme_baseline(phishing, benign, readmes):
    _, phishing_test = split(phishing)
    _, benign_test = split(benign)
    test = phishing_test + benign_test
    y_true = np.array([1] * len(phishing_test) + [0] * len(benign_test))
    y_pred = np.array([int(has_text(readmes[r])) for r in test])
    return {
        "rule": "predict phishing if the README is non-empty",
        "test_phishing": len(phishing_test),
        "test_benign": len(benign_test),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "benign_test_without_readme": int(sum(1 - y_pred[len(phishing_test):])),
    }


def token_lengths(texts):
    try:
        from transformers import AutoTokenizer
        from transformers.utils import logging
        logging.set_verbosity_error()
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    except Exception as e:
        print(f"Tokenizer unavailable ({e}); falling back to whitespace word counts")
        return np.array([len(t.split()) for t in texts]), "words"
    lengths = []
    for i in range(0, len(texts), 1000):
        enc = tokenizer(texts[i:i + 1000], add_special_tokens=True, truncation=False)["input_ids"]
        lengths.extend(len(ids) for ids in enc)
    return np.array(lengths), "ModernBERT tokens"


def length_analysis(phishing, benign, readmes):
    result = {}
    lengths = {}
    unit = None
    for label, repos in [("phishing", phishing), ("benign", benign)]:
        texts = [readmes[r] for r in repos if has_text(readmes[r])]
        lens, unit = token_lengths(texts)
        lengths[label] = lens
        unseen = np.maximum(lens - LIMIT, 0) / lens
        result[label] = {
            "readmes": int(len(lens)),
            "median": float(np.median(lens)),
            "p25": float(np.percentile(lens, 25)),
            "p75": float(np.percentile(lens, 75)),
            "p90": float(np.percentile(lens, 90)),
            "share_over_limit": float(np.mean(lens > LIMIT)),
            "mean_share_of_text_beyond_limit": float(np.mean(unseen)),
        }
    result["unit"] = unit
    result["limit"] = LIMIT
    fig, ax = plt.subplots(figsize=(7, 4))
    top = max(lengths["phishing"].max(), lengths["benign"].max())
    bins = np.logspace(0, np.log10(top + 1), 60)
    for label in ["benign", "phishing"]:
        lens = lengths[label]
        ax.hist(lens, bins=bins, weights=np.full(len(lens), 100 / len(lens)),
                alpha=0.6, color=COLORS[label], label=label)
    ax.set_xscale("log")
    ax.set_xlabel(f"README length ({unit}, log scale)")
    ax.set_ylabel("Share of READMEs (%)")
    ax.set_title("README length per class")
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "length.png", dpi=200)
    plt.close(fig)
    return result


def clean(text):
    return TAG_RE.sub(" ", URL_RE.sub(" ", text))


def log_odds(texts_a, texts_b, top):
    vec = CountVectorizer(lowercase=True, stop_words="english",
                          token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", binary=True, min_df=5)
    X = vec.fit_transform(list(texts_a) + list(texts_b))
    a = np.asarray(X[:len(texts_a)].sum(0)).ravel().astype(float)
    b = np.asarray(X[len(texts_a):].sum(0)).ravel().astype(float)
    prior = a + b
    a0, b0, p0 = a.sum(), b.sum(), prior.sum()
    delta = (np.log((a + prior) / (a0 + p0 - a - prior))
             - np.log((b + prior) / (b0 + p0 - b - prior)))
    z = delta / np.sqrt(1 / (a + prior) + 1 / (b + prior))
    words = np.array(vec.get_feature_names_out())
    order = np.argsort(z)
    top_a = [(str(words[i]), float(z[i]), float(a[i] / len(texts_a)), float(b[i] / len(texts_b))) for i in order[::-1][:top]]
    top_b = [(str(words[i]), float(z[i]), float(a[i] / len(texts_a)), float(b[i] / len(texts_b))) for i in order[:top]]
    return top_a, top_b


def top_words(phishing, benign, readmes):
    texts_p = [clean(readmes[r]) for r in phishing if has_text(readmes[r])]
    texts_b = [clean(readmes[r]) for r in benign if has_text(readmes[r])]
    top_p, top_b = log_odds(texts_p, texts_b, 30)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharex=True)
    height = 0.4
    for ax, label, items in [(axes[0], "phishing", top_p), (axes[1], "benign", top_b)]:
        items = items[:TOP_WORDS][::-1]
        y = np.arange(len(items))
        ax.barh(y + height / 2, [100 * p for _, _, p, _ in items], height, color=COLORS["phishing"], label="phishing")
        ax.barh(y - height / 2, [100 * b for _, _, _, b in items], height, color=COLORS["benign"], label="benign")
        ax.set_yticks(y)
        ax.set_yticklabels([w for w, *_ in items])
        ax.set_xlim(0, 100)
        ax.set_title(f"Most typical of {label}")
        ax.set_xlabel("READMEs containing the word (%)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "top_words.png", dpi=200)
    plt.close(fig)
    keys = ("word", "z", "doc_share_phishing", "doc_share_benign")
    return {
        "phishing": [dict(zip(keys, t)) for t in top_p],
        "benign": [dict(zip(keys, t)) for t in top_b],
    }


def normalize(text):
    return " ".join(NONWORD_RE.sub(" ", URL_RE.sub(" ", text.lower())).split())


def group_sizes(labels):
    _, counts = np.unique(labels, return_counts=True)
    return np.sort(counts)[::-1]


def leakage(repos, labels, train_set, test_set):
    train_labels = {labels[i] for i, r in enumerate(repos) if r in train_set}
    test_idx = [i for i, r in enumerate(repos) if r in test_set]
    return sum(labels[i] in train_labels for i in test_idx) / len(test_idx)


def duplicates(phishing, readmes):
    repos = [r for r in phishing if has_text(readmes[r])]
    norms = [normalize(readmes[r]) for r in repos]
    exact_ids = {}
    exact_labels = np.array([exact_ids.setdefault(n, len(exact_ids)) for n in norms])
    X = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(norms)
    sim = X @ X.T
    sim.data = (sim.data >= NEAR_DUP_THRESHOLD).astype(np.int8)
    sim.eliminate_zeros()
    _, near_labels = connected_components(sim, directed=False)
    train, test = split(phishing)
    train_set, test_set = set(train), set(test)
    exact_sizes = group_sizes(exact_labels)
    near_sizes = group_sizes(near_labels)
    result = {
        "phishing_readmes": len(repos),
        "exact_unique": int(len(exact_sizes)),
        "exact_largest_group": int(exact_sizes[0]),
        "exact_repos_in_shared_groups": int(exact_sizes[exact_sizes > 1].sum()),
        "near_threshold_cosine": NEAR_DUP_THRESHOLD,
        "near_clusters": int(len(near_sizes)),
        "near_largest_cluster": int(near_sizes[0]),
        "near_top10_share": float(near_sizes[:10].sum() / len(repos)),
        "near_repos_in_shared_clusters": int(near_sizes[near_sizes > 1].sum()),
        "test_with_exact_duplicate_in_train": float(leakage(repos, exact_labels, train_set, test_set)),
        "test_with_near_duplicate_in_train": float(leakage(repos, near_labels, train_set, test_set)),
    }
    fig, ax = plt.subplots(figsize=(7, 4))
    shown = near_sizes[:20]
    ax.bar(range(1, len(shown) + 1), shown, color=COLORS["phishing"])
    ax.set_xticks(range(1, len(shown) + 1))
    ax.set_xlabel(f"Near-duplicate cluster rank (cosine >= {NEAR_DUP_THRESHOLD})")
    ax.set_ylabel("Phishing repositories in cluster")
    ax.set_title(f"{len(repos):,} phishing READMEs form {result['near_clusters']:,} near-duplicate clusters")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "duplicates.png", dpi=200)
    plt.close(fig)
    return result


def name_overlap(phishing, benign_raw):
    full = set(phishing) & set(benign_raw)
    benign_names = {r.split("/", 1)[1].lower() for r in benign_raw}
    same_name = [r for r in phishing if r.split("/", 1)[1].lower() in benign_names]
    return {
        "full_name_in_both_lists": len(full),
        "phishing_repo_name_seen_in_benign_list": len(same_name),
        "share": len(same_name) / len(phishing),
        "note": "measured within the released lists only, not against all of GitHub",
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    phishing, benign, benign_raw, readmes = load_data()
    summary = {
        "phishing_repos": len(phishing),
        "benign_repos_after_overlap_removal": len(benign),
        "coverage": coverage(phishing, benign, readmes),
        "has_readme_baseline": has_readme_baseline(phishing, benign, readmes),
        "length": length_analysis(phishing, benign, readmes),
        "top_words": top_words(phishing, benign, readmes),
        "duplicates": duplicates(phishing, readmes),
        "name_overlap": name_overlap(phishing, benign_raw),
    }
    with open(OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    printable = {k: v for k, v in summary.items() if k != "top_words"}
    print(json.dumps(printable, indent=2))
    print("Top phishing words:", ", ".join(w["word"] for w in summary["top_words"]["phishing"][:TOP_WORDS]))
    print("Top benign words:", ", ".join(w["word"] for w in summary["top_words"]["benign"][:TOP_WORDS]))
    print(f"Charts and summary.json written to {OUT}")


if __name__ == "__main__":
    main()
