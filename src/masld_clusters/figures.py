"""Figure 1 (UMAP of the clustering inputs) and Figure 2 (liver stiffness thresholds) for run max_C."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from .cohort import SETS  # noqa: E402

COLORS = ["#286a87", "#c17c24", "#267f64", "#9b4f86"]
MARKERS = ["o", "s", "D", "^"]
FIGURE_NAMES = ["1. Mild metabolic", "2. Atherogenic dyslipidaemic", "3. Central obesity-inflammatory", "4. Hyperglycaemic"]
UMAP_PARAMS = {"n_neighbors": 15, "n_components": 2, "min_dist": 0.0, "metric": "euclidean", "random_state": 42, "n_jobs": 1}


def _style():
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "svg.fonttype": "none",
                         "pdf.fonttype": 42, "axes.linewidth": 0.8})


def umap_coordinates(a: pd.DataFrame, runs: dict, run: str = "max_C") -> np.ndarray:
    import warnings

    warnings.filterwarnings("ignore", message="IProgress not found")
    import umap

    ids = runs[run]["ids"]
    fs = SETS[run.split("_")[1]]
    x = a.loc[ids, fs].astype(float).copy()
    for c in ["HOMA_IR", "LBXTLG", "LBXHSCRP"]:
        if c in fs:
            x[c] = np.log1p(x[c])
    X = StandardScaler().fit_transform(x)
    with threadpool_limits(1):
        xy = umap.UMAP(**UMAP_PARAMS).fit_transform(X)
    assert xy.shape == (len(ids), 2) and np.isfinite(xy).all()
    return xy


def figure_umap(xy: np.ndarray, labels: np.ndarray, out_dir: Path) -> None:
    _style()
    lab = np.asarray(labels)
    counts = np.bincount(lab)
    fig, ax = plt.subplots(figsize=(6.5, 7.1), facecolor="white")
    fig.subplots_adjust(left=0.12, right=0.98, top=0.72, bottom=0.09)
    for i in range(4):
        mask = lab == i
        ax.scatter(xy[mask, 0], xy[mask, 1], s=15 if i != 3 else 24, c=COLORS[i], marker=MARKERS[i], alpha=0.76,
                   edgecolors="white", linewidths=0.2, rasterized=False)
    fig.text(0.12, 0.95, "Metabolic clusters in MASLD", fontsize=14, fontweight="bold", va="top")
    fig.text(0.12, 0.91, f"NHANES August 2021–August 2023 · n = {len(lab)}", fontsize=10, va="top")
    handles = [Line2D([0], [0], marker=MARKERS[i], color="none", markerfacecolor=COLORS[i], markeredgecolor="none",
                      markersize=6, label=f"{FIGURE_NAMES[i]} (n = {counts[i]})") for i in range(4)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.105, 0.88), ncol=1, frameon=False, fontsize=10,
               columnspacing=2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.spines[["top", "right"]].set_visible(False)
    for fmt in ["png", "svg", "pdf"]:
        fig.savefig(out_dir / f"Figure_1_UMAP_C.{fmt}", dpi=300, facecolor="white")
    plt.close(fig)


def figure_thresholds(thresholds: pd.DataFrame, out_dir: Path, run: str = "max_C") -> None:
    _style()
    t = thresholds.rename(columns={"outcome": "threshold"}).query("run == @run").copy()
    t["threshold"] = t["threshold"].str.replace("lsm_ge", "").astype(int)
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 9.3), facecolor="white")
    fig.subplots_adjust(left=0.16, right=0.98, top=0.9, bottom=0.07, hspace=0.66)
    fig.text(0.16, 0.97, "Liver stiffness across clusters", fontsize=14, fontweight="bold", va="top")
    for j, (ax, cut) in enumerate(zip(axes, [8, 12, 15])):
        for i, r in enumerate(t[t.threshold == cut].sort_values("group").itertuples()):
            ax.errorbar(i, r.percent, yerr=[[r.percent - r.low], [r.high - r.percent]], fmt=MARKERS[i], color=COLORS[i],
                        capsize=3, markersize=6, linewidth=1.2)
            ax.annotate(f"{r.events}/{r.n} ({r.percent:.1f}%)", (i, r.high), xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5)
        ax.text(-0.17, 1.15, "ABC"[j], transform=ax.transAxes, fontsize=14, fontweight="bold")
        ax.set_title(f"Liver stiffness ≥{cut} kPa", loc="left", fontsize=11, pad=9)
        ax.set_ylabel("Participants (%)")
        ax.set_xticks(range(4), [f"Cluster {i + 1}" for i in range(4)])
        ax.set_xlim(-0.55, 3.55)
        ax.set_ylim(0, 36)
        ax.set_yticks([0, 10, 20, 30])
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color="#e5e9e9", linewidth=0.6)
        ax.set_axisbelow(True)
    for fmt in ["png", "svg", "pdf"]:
        fig.savefig(out_dir / f"Figure_2_LSM_C.{fmt}", dpi=300, facecolor="white")
    plt.close(fig)


def make_figures(a: pd.DataFrame, runs: dict, thresholds: pd.DataFrame, out_dir: Path | str) -> np.ndarray:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xy = umap_coordinates(a, runs)
    figure_umap(xy, runs["max_C"]["labels"], out_dir)
    figure_thresholds(thresholds, out_dir)
    return xy
