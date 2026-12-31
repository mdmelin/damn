"""Newton against L-BFGS on synthetic spike counts: time, memory and distance from the optimum.

python benchmarks/newton_vs_lbfgs.py [cuda|cpu]     (about 5 minutes on an RTX A4000)

gap: largest objective above the lowest of the fits, in bits/spike, over all targets and alphas.
gradient: largest entry of the float64 gradient of each target's mean loss plus penalty.
"""
import contextlib
import io
import sys
import time

import numpy as np
import torch

from damn.fit import fit_poisson_glm_lbfgs, fit_poisson_glm_newton

DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cuda"
GRID = 10.0 ** np.arange(4, -7, -1)  # alpha for one target; divided by the number of targets below
CASES = [  # rows, columns, targets, alphas, spikes per bin
    (300_000, 90, 1, GRID, 0.005),
    (300_000, 90, 32, GRID[7:8], 0.005),
    (300_000, 90, 32, GRID, 0.005),
    (300_000, 90, 32, GRID[7:8], 0.05),
    (50_000, 500, 1, GRID, 0.005),
    (50_000, 1000, 32, GRID[7:8], 0.005),
    (400_000, 700, 50, GRID[7:8], 1.0),  # the size of examples/2_fit_poisson_glm_gpu.ipynb
]


def simulate(T, p, N, rate, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((T, p), dtype=np.float32)
    for j in range(1, p):  # neighboring columns correlate
        X[:, j] = 0.5 * X[:, j - 1] + np.sqrt(0.75) * X[:, j]
    eta = X @ rng.normal(size=(p, N))
    mu = np.exp(0.7 * eta / eta.std(0))
    return X, rng.poisson(mu * rate / mu.mean(0)).astype(np.float32)


def newton(X, Y, alphas):
    return fit_poisson_glm_newton(X, Y, alphas[:, None], device=DEVICE)


def lbfgs(patience):
    def fit(X, Y, alphas):
        torch.manual_seed(0)  # the random start
        with contextlib.redirect_stdout(io.StringIO()):
            r = [fit_poisson_glm_lbfgs(X, Y, alpha=a, early_stopping="train", patience=patience, device=DEVICE, seed=0) for a in alphas]
        return np.stack([q[0] for q in r]), np.stack([q[1] for q in r])
    return fit


def check(X, Y, alphas, W, b):
    """Objective (alphas x targets) and the largest gradient entry, in float64."""
    X, objective, gradient = X.astype(np.float64), [], 0
    for a, w, c in zip(alphas * 2 * Y.shape[1], W.astype(np.float64), b):
        eta = X @ w + c
        mu = np.exp(eta)
        objective.append((mu - Y * eta).mean(0) + a / 2 * (w**2).sum(0))
        gradient = max(gradient, np.abs(X.T @ (mu - Y) / len(Y) + a * w).max(), np.abs((mu - Y).mean(0)).max())
    return np.array(objective), gradient


def main():
    warm = simulate(1000, 5, 2, 0.1)
    methods = {"Newton": newton, "L-BFGS": lbfgs(10), "L-BFGS, patience=1": lbfgs(1)}
    for f in methods.values():
        f(*warm, GRID[7:8])
    print("| rows | columns | targets | alphas | spikes/bin | method | seconds | GPU GB | gradient | gap |\n|" + "---|" * 10)
    for T, p, N, grid, rate in CASES:
        X, Y = simulate(T, p, N, rate)
        alphas, rows = grid / (2 * N), []
        for name, f in methods.items():
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(3):
                t = time.perf_counter()
                W, b = f(X, Y, alphas)
                times.append(time.perf_counter() - t)
            gb = torch.cuda.max_memory_allocated() / 2**30 if DEVICE == "cuda" else float("nan")
            rows.append((name, np.median(times), gb, *check(X, Y, alphas, W, b)))
        best = np.min([r[3] for r in rows], 0)
        for name, s, gb, objective, gradient in rows:
            gap = ((objective - best) * T / Y.sum(0) / np.log(2)).max()
            print(f"| {T} | {p} | {N} | {len(alphas)} | {rate} | {name} | {s:.2f} | {gb:.1f} | {gradient:.0e} | {gap:.0e} |", flush=True)


if __name__ == "__main__":
    main()
