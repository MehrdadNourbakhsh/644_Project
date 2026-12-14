import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "OctoWatch_200_Owner_Removed"
OUT = Path(__file__).resolve().parent / "output" / "graph"
COLORS = {"phishing": "#C8553D", "benign": "#3A6EA5"}
STAR_TYPES = {"WatchEvent", "ForkEvent"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(length=0)


def load(data):
    g = pd.read_parquet(data / "graph" / "expanded_graph_relationships.parquet")
    coh = pd.read_parquet(data / "cohort" / "clean_cohort.parquet")[["repo_name", "label"]]
    e1 = g[g.distance == 1].merge(coh, on="repo_name", how="inner").copy()
    e1["kind"] = np.where(e1["type"].isin(STAR_TYPES), "star_fork", "development")
    return g, coh, e1


def repo_features(coh, e1):
    benign_actors = set(e1[e1.label == 0].actor_login)
    grp = e1.groupby("repo_name")
    f = pd.DataFrame({
        "actors": grp.actor_login.nunique(),
        "edges": grp.actor_login.size(),
        "star_edges": grp.apply(lambda d: int((d.kind == "star_fork").sum()), include_groups=False),
        "dev_edges": grp.apply(lambda d: int((d.kind == "development").sum()), include_groups=False),
        "actors_also_on_benign": grp.apply(lambda d: d.actor_login.isin(benign_actors).mean(), include_groups=False),
    }).reset_index()
    f = coh.merge(f, on="repo_name", how="left").fillna(0)
    f["dev_share"] = f.dev_edges / f.edges.replace(0, np.nan)
    return f


def auc(y, x):
    a = roc_auc_score(y, x)
    return max(a, 1 - a), ("phishing" if a > 0.5 else "benign")


def plot_box(f, path):
    feats = ["edges", "star_edges", "actors", "dev_edges"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, c in enumerate(feats):
        for off, lab, name in [(-0.2, 1, "phishing"), (0.2, 0, "benign")]:
            d = f[f.label == lab][c].astype(float).to_numpy()
            bp = ax.boxplot(d, positions=[i + off], widths=0.34, whis=[5, 95], showfliers=False, patch_artist=True)
            for b in bp["boxes"]:
                b.set(facecolor=COLORS[name], alpha=0.85, edgecolor=COLORS[name])
            for part in ("whiskers", "caps"):
                for ln in bp[part]:
                    ln.set(color=COLORS[name])
            for med in bp["medians"]:
                med.set(color="black", linewidth=1.2)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels(["total edges", "star and fork edges", "distinct actors", "development edges"], fontsize=9)
    ax.set_ylabel("count per repository (symlog scale)")
    ax.set_title("Graph interaction counts for phishing and benign repositories")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in ("phishing", "benign")]
    ax.legend(handles, ["phishing", "benign"], frameon=False, loc="upper right")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_kind_mix(e1, path):
    rows = {}
    for lab, name in [(1, "phishing"), (0, "benign")]:
        v = e1[e1.label == lab].kind.value_counts(normalize=True) * 100
        rows[name] = [v.get("star_fork", 0), v.get("development", 0)]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(2)
    w = 0.38
    ax.bar(x - w / 2, rows["phishing"], w, color=COLORS["phishing"], label="phishing")
    ax.bar(x + w / 2, rows["benign"], w, color=COLORS["benign"], label="benign")
    ax.set_xticks(x)
    ax.set_xticklabels(["stars and forks", "development\n(pushes, PRs, issues, comments)"])
    ax.set_ylabel("Share of direct interactions (%)")
    ax.set_title("What kind of interactions each class receives")
    ax.set_ylim(0, 105)
    for xi, name in zip(x, ["phishing", "benign"]):
        pass
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_actor_pools(e1, path):
    ph = set(e1[e1.label == 1].actor_login)
    bn = set(e1[e1.label == 0].actor_login)
    only_ph = len(ph - bn)
    both = len(ph & bn)
    only_bn = len(bn - ph)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    bars = ax.bar(["phishing only", "both", "benign only"], [only_ph, both, only_bn],
                  color=[COLORS["phishing"], "#8A8A8A", COLORS["benign"]])
    ax.set_ylabel("number of accounts")
    ax.set_title("Accounts by the kind of repository they interact with")
    for b, v in zip(bars, [only_ph, both, only_bn]):
        ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom", fontsize=9)
    style(ax)

    ax = axes[1]
    reuse = e1[e1.label == 1].groupby("actor_login").repo_name.nunique()
    counts = reuse.value_counts().sort_index()
    ax.bar(counts.index.astype(int).astype(str), counts.values, color=COLORS["phishing"])
    ax.set_xlabel("number of phishing repositories an account interacts with")
    ax.set_ylabel("number of accounts")
    ax.set_title("Reuse of accounts across phishing repositories")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_separability(f, path):
    feats = ["edges", "star_edges", "dev_edges", "actors", "dev_share", "actors_also_on_benign"]
    y = f.label.to_numpy()
    rows = []
    for c in feats:
        x = f[c].astype(float).fillna(0).to_numpy()
        a, d = auc(y, x)
        rows.append((c, a, d))
    rows.sort(key=lambda r: r[1], reverse=True)
    names = {"edges": "total edges", "star_edges": "star and fork edges", "dev_edges": "development edges",
             "actors": "distinct actors", "dev_share": "development share of edges",
             "actors_also_on_benign": "share of actors also on benign repos"}
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ypos = np.arange(len(rows))[::-1]
    ax.barh(ypos, [r[1] for r in rows], color=[COLORS[r[2]] for r in rows], height=0.6)
    ax.set_yticks(ypos)
    ax.set_yticklabels([names[r[0]] for r in rows], fontsize=9)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Rank-overlap separation (AUC)")
    ax.set_title("Separation between phishing and benign repositories, per graph feature")
    for yp, r in zip(ypos, rows):
        ax.text(r[1] + 0.004, yp, f"{r[1]:.2f}", va="center", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in ("phishing", "benign")]
    ax.legend(handles, ["higher in phishing", "higher in benign"], frameon=False, loc="lower right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    g, coh, e1 = load(a.data)
    f = repo_features(coh, e1)
    plot_box(f, OUT / "box_by_class.png")
    plot_kind_mix(e1, OUT / "edge_kind_mix.png")
    plot_actor_pools(e1, OUT / "actor_pools.png")
    rows = plot_separability(f, OUT / "separability.png")
    ph = set(e1[e1.label == 1].actor_login)
    bn = set(e1[e1.label == 0].actor_login)
    summary = {
        "edges_total": int(len(g)),
        "edges_distance1_to_cohort": int(len(e1)),
        "repos_covered": int(e1.repo_name.nunique()),
        "separability": [{"feature": c, "auc": round(float(av), 3), "direction": d} for c, av, d in rows],
        "actor_pools": {"phishing_only": len(ph - bn), "both": len(ph & bn), "benign_only": len(bn - ph)},
        "notes": "Direct (distance-1) interactions with cohort repositories. star_fork = WatchEvent or ForkEvent. AUC: 0.5 = distributions overlap fully, 1.0 = no overlap.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for c, av, d in rows:
        print(f"{c:28}{av:.3f}  {d}")


if __name__ == "__main__":
    main()
