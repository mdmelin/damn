"""Plots of Newton against L-BFGS: time by number of alphas and of columns, and accuracy by spike count.

python benchmarks/plot_newton_vs_lbfgs.py OUT.png [cuda|cpu]      (numbers go to OUT.json; synthetic data)
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import newton_vs_lbfgs as bench

OUT = Path(sys.argv[1])
bench.DEVICE = sys.argv[2] if len(sys.argv) > 2 else "cuda"
METHODS = {"Newton": bench.newton, "L-BFGS": bench.lbfgs(10)}
COLORS = {"Newton": "#257de0", "L-BFGS": "#f47230"}
INK, MUTED, LINES = "#191919", "#666666", "#e5e5e5"
ALPHAS, COLUMNS, SPIKES = (1, 2, 4, 8, 11), (50, 100, 200, 400, 1000), (30, 100, 300, 1000, 3000, 10000)


def timed(f, X, Y, alphas, runs=3):
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        fit = f(X, Y, alphas)
        times.append(time.perf_counter() - t)
    return float(np.median(times)), fit


def measure():
    N, out = 32, {"alphas": {}, "columns": {}, "spikes": {}}
    for f in METHODS.values():
        f(*bench.simulate(1000, 5, 2, 0.1), bench.GRID[7:8])  # warm-up
    X, Y = bench.simulate(300_000, 90, N, 0.005)
    for name, f in METHODS.items():
        out["alphas"][name] = [timed(f, X, Y, np.logspace(4, -6, n) / (2 * N))[0] for n in ALPHAS]
    for name in METHODS:
        out["columns"][name] = []
    for p in COLUMNS:
        Xp, Yp = bench.simulate(50_000, p, N, 0.005)
        for name, f in METHODS.items():
            out["columns"][name].append(timed(f, Xp, Yp, bench.GRID[7:8] / (2 * N))[0])
    # one alpha per fit, weak enough to matter; the optimum is a Newton fit with a stricter limit
    alphas = np.array([1e-6]) / (2 * N)
    for name in METHODS:
        out["spikes"][name] = []
    for spikes in SPIKES:
        Xs, Ys = bench.simulate(300_000, 90, N, spikes / 300_000)
        best = bench.fit_poisson_glm_newton(Xs, Ys, alphas[:, None], gradient_tol=1e-11, device=bench.DEVICE)[0]
        for name, f in METHODS.items():
            W = f(Xs, Ys, alphas)[0]
            error = np.linalg.norm(W - best, axis=1) / np.linalg.norm(best, axis=1)  # alphas x targets
            out["spikes"][name].append(float(error.max()))
    return out


def plot(r):
    plt.rcParams.update({"font.size": 10, "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": LINES})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), facecolor="white")
    panels = [("alphas", ALPHAS, "A grid of alphas", "Number of alphas", "Seconds"),
              ("columns", COLUMNS, "A wider design, one alpha", "Number of columns", "Seconds"),
              ("spikes", SPIKES, "Distance from the optimum", "Mean spikes per target", "Relative error of W, worst target")]
    for ax, (key, x, title, xlabel, ylabel) in zip(axes, panels):
        for name in METHODS:
            y = np.array(r[key][name])
            ax.plot(x, y, color=COLORS[name], lw=2, marker="o", ms=7, mec="white", mew=1.5, label=name)
        if key == "alphas":
            ax.set_ylim(0)
            ax.set_xticks(x)
        else:
            ax.set_xscale("log")
            ax.set_xticks(x, [f"{v:,}" for v in x], fontsize=9)
            ax.minorticks_off()
        if key == "columns":
            ax.set_ylim(0)
        if key == "spikes":
            ax.set_yscale("log")
            ax.minorticks_off()
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=LINES, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncols=2, frameon=False, bbox_to_anchor=(0.005, 1.0))
    fig.text(0.99, 0.965, f"32 targets, synthetic counts, {r['device']}", ha="right", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2.5)
    fig.savefig(OUT, dpi=160)


if __name__ == "__main__":
    data = OUT.with_suffix(".json")
    if not data.exists():  # delete it to measure again
        result = measure()
        result["device"] = bench.torch.cuda.get_device_name() if bench.DEVICE == "cuda" else "CPU"
        data.write_text(json.dumps(result))
    plot(json.loads(data.read_text()))
