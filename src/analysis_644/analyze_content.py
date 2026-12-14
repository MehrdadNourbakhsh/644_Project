import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "OctoWatch_200_Owner_Removed"
OUT = Path(__file__).resolve().parent / "output" / "content"
TOKENIZER = "answerdotai/ModernBERT-base"
MAX_LENGTH = 256
TOP_WORDS = 15
COLORS = {"phishing": "#C8553D", "benign": "#3A6EA5"}
LABELS = {1: "phishing", 0: "benign"}
LINE_TYPES = ["heading", "badge/image", "link list", "list item", "paragraph", "code", "html"]
SECTIONS = {
    "Releases": r"release",
    "Download": r"download",
    "Topics": r"topic",
    "Table of contents": r"table of contents|^contents$",
    "Features": r"feature",
    "Installation": r"install|getting started|setup|set up",
    "Usage": r"usage|how to use",
    "Contributing": r"contribut",
    "License": r"licen",
    "Contact / support": r"contact|support",
    "Requirements": r"requirement|prerequisite",
    "FAQ": r"faq|frequently asked",
}
LINK_RE = re.compile(r"\[[^\]]*\]\([^)]*\)|<a\s[^>]*href", re.I)
IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)|<img\s", re.I)
BADGE_RE = re.compile(r"shields\.io|badge", re.I)
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$|^\s*<h[1-6][^>]*>(.*?)</h[1-6]>", re.I)
LINKLIST_RE = re.compile(r"^\s*([-*+]|\d+[.)])\s*\[[^\]]+\]\([^)]*\)\s*$")
LIST_RE = re.compile(r"^\s*([-*+]|\d+[.)])\s+")
TOC_LINK_RE = re.compile(r"^\s*([-*+]|\d+[.)])\s*\[([^\]]+)\]\(#")


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#E3E5E8", linewidth=0.8)
    ax.set_axisbelow(True)


def load(data_dir):
    df = pd.read_parquet(data_dir / "cohort" / "clean_cohort.parquet")
    df["readme"] = df.readme.fillna("").astype(str)
    return df.reset_index(drop=True)


class Window:
    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(TOKENIZER)

    def cut(self, texts):
        out = []
        for i in range(0, len(texts), 256):
            batch = list(texts[i:i + 256])
            enc = self.tok(batch, truncation=True, max_length=MAX_LENGTH, return_offsets_mapping=True)
            for text, offsets in zip(batch, enc["offset_mapping"]):
                ends = [e for s, e in offsets if e > 0]
                out.append(text[:max(ends)] if ends else "")
        return out

    def count(self, lines):
        if not lines:
            return []
        return [len(x) for x in self.tok(lines, add_special_tokens=False)["input_ids"]]


def classify_lines(text):
    rows, in_code = [], False
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("```") or s.startswith("~~~"):
            rows.append((line, "code"))
            in_code = not in_code
            continue
        if in_code:
            rows.append((line, "code"))
        elif not s:
            continue
        elif HEADING_RE.match(line):
            rows.append((line, "heading"))
        elif IMAGE_RE.search(s) and len(IMAGE_RE.sub("", LINK_RE.sub("", s)).strip(" []()")) < 15:
            rows.append((line, "badge/image"))
        elif LINKLIST_RE.match(line):
            rows.append((line, "link list"))
        elif LIST_RE.match(line):
            rows.append((line, "list item"))
        elif s.startswith("<"):
            rows.append((line, "html"))
        else:
            rows.append((line, "paragraph"))
    return rows


def heading_text(line):
    m = HEADING_RE.match(line)
    if not m:
        return None
    text = (m.group(1) or m.group(2) or "").strip()
    return re.sub(r"[^\w\s]", " ", text).strip().lower()


def section_names(text):
    names = []
    for line, kind in classify_lines(text):
        h = heading_text(line) if kind == "heading" else None
        if h is not None:
            names.append(h)
        m = TOC_LINK_RE.match(line)
        if m:
            names.append(re.sub(r"[^\w\s]", " ", m.group(2)).strip().lower())
    return names


def structure_features(visible):
    rows = []
    for text in visible:
        lines = classify_lines(text)
        kinds = pd.Series([k for _, k in lines], dtype="object")
        names = section_names(text)
        row = {
            "headings": int((kinds == "heading").sum()),
            "links": len(LINK_RE.findall(text)),
            "images": len(IMAGE_RE.findall(text)),
            "badges": len(BADGE_RE.findall(text)),
            "code_blocks": text.count("```") // 2,
            "list_items": int(kinds.isin(["list item", "link list"]).sum()),
            "emoji": len(EMOJI_RE.findall(text)),
        }
        for section, pattern in SECTIONS.items():
            row[f"names:{section}"] = int(any(re.search(pattern, n) for n in names))
        rows.append(row)
    return pd.DataFrame(rows)


def composition(window, visible):
    rows = []
    for text in visible:
        lines = classify_lines(text)
        counts = window.count([l for l, _ in lines])
        total = max(sum(counts), 1)
        share = {k: 0.0 for k in LINE_TYPES}
        for (_, kind), n in zip(lines, counts):
            share[kind] += n / total
        rows.append(share)
    return pd.DataFrame(rows)


def log_odds(texts_a, texts_b, top):
    vec = CountVectorizer(lowercase=True, stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", binary=True, min_df=5)
    X = vec.fit_transform(list(texts_a) + list(texts_b))
    a = np.asarray(X[:len(texts_a)].sum(0)).ravel().astype(float)
    b = np.asarray(X[len(texts_a):].sum(0)).ravel().astype(float)
    prior = a + b
    a0, b0, p0 = a.sum(), b.sum(), prior.sum()
    delta = np.log((a + prior) / (a0 + p0 - a - prior)) - np.log((b + prior) / (b0 + p0 - b - prior))
    z = delta / np.sqrt(1 / (a + prior) + 1 / (b + prior))
    words = np.array(vec.get_feature_names_out())
    order = np.argsort(z)
    pick = lambda idx: [(str(words[i]), float(z[i]), float(a[i] / len(texts_a)), float(b[i] / len(texts_b))) for i in idx]
    return pick(order[::-1][:top]), pick(order[:top])


def strip_urls(text):
    return re.sub(r"\(https?://[^)]*\)|https?://\S+|<[^>]+>", " ", text)


def plot_top_words(top_p, top_b):
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharex=True)
    h = 0.4
    for ax, label, items in [(axes[0], "phishing", top_p), (axes[1], "benign", top_b)]:
        items = items[:TOP_WORDS][::-1]
        y = np.arange(len(items))
        ax.barh(y + h / 2, [100 * p for _, _, p, _ in items], h, color=COLORS["phishing"], label="phishing")
        ax.barh(y - h / 2, [100 * b for _, _, _, b in items], h, color=COLORS["benign"], label="benign")
        ax.set_yticks(y)
        ax.set_yticklabels([w for w, *_ in items])
        ax.set_xlim(0, 100)
        ax.set_title(f"Most typical of {label}")
        ax.set_xlabel("READMEs containing the word (%)")
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "top_words.png", dpi=200)
    plt.close(fig)


def word_positions(visible, labels, words, bins=5):
    texts = [t.lower() for t, l in zip(visible, labels) if l == 1]
    grid = np.zeros((len(words), bins))
    for i, w in enumerate(words):
        pattern = re.compile(rf"\b{re.escape(w)}\b")
        for t in texts:
            m = pattern.search(t)
            if m and len(t):
                grid[i, min(int(bins * m.start() / len(t)), bins - 1)] += 1
    return 100 * grid / max(len(texts), 1)


def plot_positions(grid, words):
    cmap = LinearSegmentedColormap.from_list("phish", ["#FBEDEA", COLORS["phishing"], "#5E2216"])
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(words) + 1.6))
    im = ax.imshow(grid, cmap=cmap, aspect="auto", vmin=0)
    ax.set_yticks(range(len(words)))
    ax.set_yticklabels(words)
    ax.set_xticks(range(grid.shape[1]))
    ax.set_xticklabels(["first fifth", "second", "third", "fourth", "last fifth"])
    ax.set_xlabel("Where the word first appears in the README opening")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if grid[i, j] >= 5:
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if grid[i, j] > grid.max() * 0.55 else "#2B2F36")
    ax.set_title("Where distinguishing words appear in phishing READMEs (% of READMEs)")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(OUT / "word_position.png", dpi=200)
    plt.close(fig)


def plot_grouped(values, title, xlabel, path, fmt="{:.0f}", xmax=None):
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(values) + 1.8))
    y = np.arange(len(values))[::-1]
    h = 0.38
    ax.barh(y + h / 2 + 0.01, values["phishing"], h, color=COLORS["phishing"], label="phishing")
    ax.barh(y - h / 2 - 0.01, values["benign"], h, color=COLORS["benign"], label="benign")
    ax.set_yticks(y)
    ax.set_yticklabels(values.index)
    for yi, (p, b) in zip(y, zip(values["phishing"], values["benign"])):
        ax.text(p, yi + h / 2 + 0.01, " " + fmt.format(p), va="center", fontsize=8, color="#2B2F36")
        ax.text(b, yi - h / 2 - 0.01, " " + fmt.format(b), va="center", fontsize=8, color="#2B2F36")
    if xmax:
        ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(frameon=False, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load(a.data)
    window = Window()
    visible = window.cut(df.readme.tolist())
    labels = df.label.to_numpy()

    clean_vis = [strip_urls(t) for t in visible]
    top_p, top_b = log_odds([t for t, l in zip(clean_vis, labels) if l == 1], [t for t, l in zip(clean_vis, labels) if l == 0], 30)
    plot_top_words(top_p, top_b)
    pos_words = [w for w, *_ in top_p[:12]]
    grid = word_positions(clean_vis, labels, pos_words)
    plot_positions(grid, pos_words)

    comp = composition(window, visible)
    comp_by = comp.groupby(labels).mean().T.rename(columns=LABELS)[["phishing", "benign"]] * 100
    plot_grouped(comp_by.loc[LINE_TYPES], "What the README opening is made of", "Share of the text (%)", OUT / "composition.png")

    struct = structure_features(visible)
    named = struct[[c for c in struct.columns if c.startswith("names:")]].groupby(labels).mean().T * 100
    named.index = [c.replace("names:", "") for c in named.index]
    named = named.rename(columns=LABELS)[["phishing", "benign"]]
    plot_grouped(named, "Sections named in a heading or table of contents", "READMEs (%)", OUT / "sections.png", xmax=115)
    elements = ["headings", "links", "images", "badges", "code_blocks", "list_items", "emoji"]
    names = ["Headings", "Links", "Images", "Badges", "Code blocks", "List items", "Emoji"]
    counts = struct[elements].groupby(labels).mean().T.rename(columns=LABELS)[["phishing", "benign"]]
    counts.index = names
    plot_grouped(counts, "Average count per README opening", "Count", OUT / "structure_counts.png", fmt="{:.1f}")

    keys = ("word", "z", "doc_share_phishing", "doc_share_benign")
    summary = {
        "repos": {LABELS[k]: int((labels == k).sum()) for k in (1, 0)},
        "top_words": {"phishing": [dict(zip(keys, w)) for w in top_p], "benign": [dict(zip(keys, w)) for w in top_b]},
        "word_first_position_share": {w: [round(float(v), 1) for v in row] for w, row in zip(pos_words, grid)},
        "composition_share": comp_by.round(2).to_dict(),
        "sections_named_share": named.round(1).to_dict(),
        "structure_counts_mean": counts.round(2).to_dict(),
        "notes": "All analyses use only the part of each README the OctoWatch content encoder reads (ModernBERT tokenizer, same truncation).",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"repos": summary["repos"]}, indent=2))
    print("composition:\n", comp_by.round(1))
    print("sections:\n", named.round(0))
    print("counts:\n", counts.round(2))


if __name__ == "__main__":
    main()
