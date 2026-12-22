"""
Figures for the revised paper. Run from the repo root: python submission2/make_figures.py
  convergence.pdf  results/rev_trace.csv (src/exp_trace.py)
  scaling.pdf      results/rev_scaling_{intra,throughput}.json (src/exp_scaling.py)
Every series has its own line style and marker, so the figures survive grayscale printing.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS, OUT = ROOT / "results", Path(__file__).resolve().parent / "figures"
INSTANCES = ["A-n32-k5", "route2_199", "route1_334"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def style(ax, title):
    ax.set_title(title, fontsize=8, color=INK)
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, axes, name, ncol):
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 1.04), fontsize=7.5,
               handlelength=2.6)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")


def convergence():
    df = pd.read_csv(RESULTS / "rev_trace.csv")
    S = [("Perm default|none", "Permutation, no restart", GREEN, "-", "s"),
         ("HQIEA default", "Angles, ARGC + restart", BLUE, "-", "o"),
         ("HQIEA default|none, no ARGC", "Angles, neither", YELLOW, "-.", "^"),
         ("HQIEA default|none", "Angles, ARGC", ORANGE, "--", "x")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.1), sharey=True)
    grid = np.linspace(2000, 62800, 60)
    for ax, n in zip(axes, INSTANCES):
        curves = {}
        for arm, *_ in S:
            d = df[(df.instance == n) & (df.arm == arm)]
            curves[arm] = np.mean([np.interp(grid, g.evals, g.hv) for _, g in d.groupby("seed")], axis=0)
        top = max(c[-1] for c in curves.values())
        for arm, label, c, ls, m in S:
            ax.plot(grid / 1000, curves[arm] / top, color=c, ls=ls, marker=m, markevery=8, ms=3.5, lw=1.3, label=label)
        style(ax, n)
        ax.set_xlabel("Evaluations (thousands)")
    axes[0].set_ylabel("Mean HV / best final HV")
    save(fig, axes, "convergence", 4)


def scaling():
    intra = json.load(open(RESULTS / "rev_scaling_intra.json"))
    thr = json.load(open(RESULTS / "rev_scaling_throughput.json"))
    med = {(r["instance"], r["mode"], r["workers"]): np.median(r["times"]) for r in intra}
    S = [("python-procs", "Interpreted, processes", ORANGE, "--", "s"), ("numba-procs", "Compiled, processes", YELLOW, "-.", "^"),
         ("numba-threads", "Compiled, threads", BLUE, "-", "o")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.2), sharey=True)
    for ax, n in zip(axes, INSTANCES):
        ax.axvspan(6, 14, color="#f1f0ec", lw=0)
        for mode, label, c, ls, m in S:
            w = sorted(k[2] for k in med if k[0] == n and k[1] == mode)
            base = med[(n, "python-procs", 1)] if mode == "python-procs" else med[(n, "numba-threads", 1)]
            ax.plot(w, [base / med[(n, mode, x)] for x in w], color=c, ls=ls, marker=m, ms=3.5, lw=1.3, label=label)
        t = [r for r in thr if r["instance"] == n]
        ax.plot([r["workers"] for r in t], [r["rate"] / t[0]["rate"] for r in t], color=GREEN, ls=":", marker="D", ms=3.5,
                lw=1.3, label="Independent runs")
        style(ax, n)
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.set_xticks([1, 2, 4, 6, 10, 14, 20])
        ax.set_xlabel("Workers")
    axes[0].set_ylabel("Speedup")
    save(fig, axes, "scaling", 4)


if __name__ == "__main__":
    convergence()
    scaling()
