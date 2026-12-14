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
OUT = Path(__file__).resolve().parent / "output" / "temporal"
COLORS = {"phishing": "#C8553D", "benign": "#3A6EA5"}

CATEGORY = {
    "total_events_repo": "volume",
    "days_active_repo": "volume",
    "unique_event_types_repo": "volume",
    "unique_contributors_repo": "volume",
    "pushes_received_repo": "development",
    "pull_requests_opened_repo": "development",
    "pull_requests_merged_repo": "development",
    "issues_opened_repo": "development",
    "issues_closed_repo": "development",
    "comments_received_repo": "development",
    "stars_received_total_repo": "popularity",
    "stars_received_1d_repo": "popularity",
    "stars_received_3d_repo": "popularity",
    "stars_received_14d_repo": "popularity",
    "forks_received_total_repo": "popularity",
    "max_stars_received_per_hour_repo": "popularity",
    "max_forks_received_per_hour_repo": "popularity",
    "avg_time_between_events_repo": "timing",
}

RETIMEABLE = {
    "avg_time_between_events_repo",
    "days_active_repo",
    "stars_received_1d_repo",
    "stars_received_3d_repo",
    "stars_received_14d_repo",
    "max_stars_received_per_hour_repo",
    "max_forks_received_per_hour_repo",
}

DEV = ["pushes_received_repo", "pull_requests_opened_repo", "pull_requests_merged_repo",
       "issues_opened_repo", "issues_closed_repo", "comments_received_repo"]
POP = ["stars_received_total_repo", "forks_received_total_repo"]



def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(length=0)


def label(f):
    return f.replace("_repo", "").replace("_", " ")


def separability(t):
    y = t.label.to_numpy()
    rows = []
    for f in CATEGORY:
        x = t[f].astype(float).fillna(0).to_numpy()
        auc = roc_auc_score(y, x)
        rows.append({
            "feature": f,
            "sep": max(auc, 1 - auc),
            "direction": "phishing" if auc > 0.5 else "benign",
            "category": CATEGORY[f],
            "retimeable": f in RETIMEABLE,
            "median_phishing": float(np.median(x[y == 1])),
            "median_benign": float(np.median(x[y == 0])),
            "mean_phishing": float(np.mean(x[y == 1])),
            "mean_benign": float(np.mean(x[y == 0])),
            "pct_nonzero_phishing": float((x[y == 1] > 0).mean() * 100),
            "pct_nonzero_benign": float((x[y == 0] > 0).mean() * 100),
        })
    return pd.DataFrame(rows).sort_values("sep", ascending=False).reset_index(drop=True)


def plot_separability(sep, path):
    fig, ax = plt.subplots(figsize=(9, 7))
    ypos = np.arange(len(sep))[::-1]
    colors = [COLORS[d] for d in sep.direction]
    ax.barh(ypos, sep.sep, color=colors, height=0.72)
    names = [("* " if r else "  ") + label(f) for f, r in zip(sep.feature, sep.retimeable)]
    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Rank-overlap separation (AUC: 0.5 = distributions fully overlap, 1.0 = no overlap)")
    ax.set_title("Separation between phishing and benign repositories, per temporal feature")
    for yp, v in zip(ypos, sep.sep):
        ax.text(v + 0.004, yp, f"{v:.2f}", va="center", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS["phishing"]),
               plt.Rectangle((0, 0), 1, 1, color=COLORS["benign"])]
    ax.legend(handles, ["higher in phishing", "higher in benign"], frameon=False, loc="lower right", fontsize=9)
    style(ax)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.text(0.5, 0.01, "*  can be changed by re-timing a repo's existing events, with no change to the graph",
             ha="center", fontsize=8, color="#555")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_mix(t, path):
    t = t.copy()
    t["dev"] = t[DEV].sum(1)
    t["popv"] = t[POP].sum(1)
    tot = (t.dev + t.popv).replace(0, np.nan)
    rows = {}
    for lab, name in [(1, "phishing"), (0, "benign")]:
        s = t[t.label == lab]
        rows[name] = [np.nanmedian(s.popv / tot[s.index]) * 100, np.nanmedian(s.dev / tot[s.index]) * 100]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(2)
    w = 0.38
    ax.bar(x - w / 2, rows["phishing"], w, color=COLORS["phishing"], label="phishing")
    ax.bar(x + w / 2, rows["benign"], w, color=COLORS["benign"], label="benign")
    ax.set_xticks(x)
    ax.set_xticklabels(["stars + forks", "development\n(pushes, PRs, issues, comments)"])
    ax.set_ylabel("Median share of outside activity (%)")
    ax.set_title("What kind of outside activity each repository gets")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False)
    style(ax)
    ax.grid(axis="x", alpha=0)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def ecdf(ax, values, color, name):
    v = np.sort(np.asarray(values, dtype=float))
    v = v[np.isfinite(v)]
    v = np.clip(v, 1, None)
    y = np.arange(1, len(v) + 1) / len(v)
    ax.step(v, y, color=color, label=name, where="post", linewidth=2)


def plot_volume_timing(t, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, feat in [(axes[0], "total_events_repo"), (axes[1], "avg_time_between_events_repo")]:
        for lab, name in [(1, "phishing"), (0, "benign")]:
            ecdf(ax, t[t.label == lab][feat], COLORS[name], name)
        ax.set_xscale("log")
        ax.set_title(label(feat), fontsize=11)
        ax.set_xlabel(label(feat))
        ax.set_ylabel("Cumulative share of repos")
        ax.legend(frameon=False, fontsize=9)
        style(ax)
        ax.grid(alpha=0.2)
    fig.suptitle("Distribution of total events and of average time between events", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_comparison(sep, path):
    s = sep.copy()
    s["diff"] = s.pct_nonzero_phishing - s.pct_nonzero_benign
    s = s.sort_values("diff").reset_index(drop=True)
    ypos = np.arange(len(s))
    h = 0.38
    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.barh(ypos + h / 2, s.pct_nonzero_phishing, h, color=COLORS["phishing"], label="phishing")
    ax.barh(ypos - h / 2, s.pct_nonzero_benign, h, color=COLORS["benign"], label="benign")
    ax.set_yticks(ypos)
    ax.set_yticklabels([label(f) for f in s.feature], fontsize=9)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Share of repositories that show this activity (value > 0), %")
    ax.set_title("Share of repositories showing each activity, phishing vs benign")
    for yp, v in zip(ypos + h / 2, s.pct_nonzero_phishing):
        ax.text(v + 1, yp, f"{v:.0f}%", va="center", fontsize=7, color=COLORS["phishing"])
    for yp, v in zip(ypos - h / 2, s.pct_nonzero_benign):
        ax.text(v + 1, yp, f"{v:.0f}%", va="center", fontsize=7, color=COLORS["benign"])
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_box(t, sep, path):
    feats = list(sep.feature)
    fig, ax = plt.subplots(figsize=(14, 7.5))
    for i, f in enumerate(feats):
        for off, lab, name in [(-0.2, 1, "phishing"), (0.2, 0, "benign")]:
            d = t[t.label == lab][f].astype(float).fillna(0).to_numpy()
            bp = ax.boxplot(d, positions=[i + off], widths=0.34, whis=[5, 95],
                            showfliers=False, patch_artist=True)
            for b in bp["boxes"]:
                b.set(facecolor=COLORS[name], alpha=0.85, edgecolor=COLORS[name])
            for part in ("whiskers", "caps"):
                for ln in bp[part]:
                    ln.set(color=COLORS[name])
            for med in bp["medians"]:
                med.set(color="black", linewidth=1.2)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels([label(f) for f in feats], rotation=40, ha="right", fontsize=9)
    ax.set_ylabel("value per repository (symlog scale)")
    ax.set_title("Temporal feature values for phishing and benign repositories")
    ax.set_xlim(-0.6, len(feats) - 0.4)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS["phishing"]),
               plt.Rectangle((0, 0), 1, 1, color=COLORS["benign"])]
    ax.legend(handles, ["phishing", "benign"], frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(a.data / "temporal" / "temporal_features.parquet")
    sep = separability(t)
    plot_separability(sep, OUT / "separability.png")
    plot_mix(t, OUT / "event_mix.png")
    plot_volume_timing(t, OUT / "volume_vs_timing.png")
    plot_comparison(sep, OUT / "comparison.png")
    plot_box(t, sep, OUT / "box_by_class.png")
    summary = {
        "repos": {"phishing": int((t.label == 1).sum()), "benign": int((t.label == 0).sum())},
        "separability": sep.round(3).to_dict(orient="records"),
        "retimeable_features": sorted(RETIMEABLE),
        "notes": "Separation is the rank-overlap AUC (Mann-Whitney) on the owner-free repo features: 0.5 means the phishing and benign distributions overlap completely, 1.0 means they do not overlap. Retimeable features can be changed by re-timing a repo's existing events without adding actors or edges (graph-preserving).",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(sep[["feature", "sep", "direction", "category", "retimeable"]].to_string(index=False))


if __name__ == "__main__":
    main()
