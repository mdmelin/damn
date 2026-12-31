import numpy as np
import torch

from .common import resolve_torch_device

GPU_ROWS, CPU_ROWS = 65536, 1024  # rows in float64 at one time; on a CPU, small blocks stay in the cache
MAX_BYTES = 2**30  # target for the largest array of one block of fits, without X and Y


def fit_poisson_glm_newton(X, Y, alpha=0.0, gradient_tol=1e-8, max_iter=50, device=None, raise_on_failure=True):
    """
    Fit ridge Poisson GLMs to their optimum with Newton steps, for every target at once.

    The objective, and so the meaning of alpha, is that of fit_poisson_glm_lbfgs: the loss is a
    mean over time bins AND targets, but the penalty is a sum over targets. For one target this is
    sklearn's PoissonRegressor with alpha_sklearn = 2 * n_targets * alpha.

    All fits share one copy of X on the device. The time grows with the square of the number of
    features: for one alpha, L-BFGS is about as fast at 400 columns and faster above that.

    Args:
        X: (T, p) design matrix without an intercept column
        Y: (T, N) or (T,) spike counts
        alpha: L2 penalty; a scalar or one value per target, as in fit_poisson_glm_lbfgs.
            A 2D array (n_alphas, 1) or (n_alphas, N) is a grid, and all of it is fit in one call.
        gradient_tol: largest allowed entry of the gradient of each target's own mean loss plus
            penalty. This is not the tol of the other optimizers, which is a change of the loss.
            It is absolute: use a smaller value for very small values in X, and a larger one for very large
            values (a column with a standard deviation in the thousands).
        raise_on_failure: if False, print a warning and return NaN for a fit that does not converge

    Returns:
        W (p, N) and b (N,) in float64; for a 2D alpha W (n_alphas, p, N) and b (n_alphas, N)

    Raises ValueError for unusable data and RuntimeError if any fit does not reach gradient_tol.
    With alpha 0 and a column that separates the spikes there is no optimum, and W is only large.
    """
    X = np.asarray(X)
    Y = np.asarray(Y, dtype=np.float64)
    Y = Y[:, None] if Y.ndim == 1 else Y
    if X.ndim != 2 or len(X) != len(Y):
        raise ValueError(f"X {X.shape} and Y {Y.shape} must have the same number of rows")
    (T, p), N = X.shape, Y.shape[1]
    grid = np.ndim(alpha) == 2
    alphas = np.atleast_2d(np.asarray(alpha, dtype=np.float64))
    if alphas.ndim != 2 or alphas.shape[1] not in (1, N):
        raise ValueError(f"alpha {np.shape(alpha)} must be a scalar, ({N},), (n_alphas, 1) or (n_alphas, {N})")
    alphas = np.broadcast_to(alphas, (len(alphas), N)).copy()
    if not (np.isfinite(alphas).all() and (alphas >= 0).all()):
        raise ValueError("alpha must be finite and not negative")
    mean = X.mean(0, dtype=np.float64)
    if not np.isfinite(mean).all():
        raise ValueError(f"X has non-finite values in columns {np.flatnonzero(~np.isfinite(mean))}")
    if not (np.isfinite(Y).all() and (Y >= 0).all()):
        raise ValueError("Y must be finite and not negative")
    if not (Y.sum(0) > 0).all():
        raise ValueError(f"Targets without spikes have no optimum: {np.flatnonzero(Y.sum(0) == 0)}")

    device = resolve_torch_device(device)
    if device.type == "mps":
        print("WARNING: MPS has no float64; the Newton fit runs on the CPU.")
        device = torch.device("cpu")
    f64 = dict(device=device, dtype=torch.float64)
    chunk = CPU_ROWS if device.type == "cpu" else GPU_ROWS

    x = torch.from_numpy(np.array(X, dtype=np.float32 if X.dtype == np.float32 else np.float64, order="C")).to(device)
    y = torch.from_numpy(Y).to(device)
    # The intercept has no penalty, so centered columns give the same W. Without this, a column far
    # from zero makes the float32 Hessian useless.
    center = torch.from_numpy(mean).to(device)
    constant = torch.from_numpy(X.max(0) == X.min(0)).to(device)
    target = torch.arange(N, device=device).repeat(len(alphas))  # the target of each fit
    penalty = torch.from_numpy(2 * N * alphas).to(device).reshape(1, -1).repeat(p + 1, 1)
    penalty[-1] = 0

    def evaluate(w, fits, hessian=False):
        """Loss and gradient of some fits; or, with hessian=True, their Hessians."""
        loss, gradient = torch.zeros(len(fits), **f64), torch.zeros(p + 1, len(fits), **f64)
        H = torch.zeros(len(fits), p + 1, p + 1, **f64) if hessian else None
        precise = exact[fits].tolist()
        for start in range(0, T, chunk):
            rows = slice(start, start + chunk)
            c = x[rows].double() - center
            c = torch.cat([c, torch.ones(len(c), 1, **f64)], 1)
            eta = c @ w
            mu = torch.exp(eta)
            if H is not None:
                c32, root = c.float(), mu.sqrt()
                for k in range(len(fits)):
                    r = c * root[:, k, None] if precise[k] else c32 * root[:, k, None].float()
                    H[k] += r.T @ r
                continue
            t = y[rows][:, target[fits]]
            loss += (mu - t * eta).sum(0)
            gradient += c.T @ (mu - t)
        if H is not None:
            return H / T
        pen = penalty[:, fits]
        return loss / T + 0.5 * (pen * w * w).sum(0), gradient / T + pen * w

    w = torch.zeros(p + 1, len(target), **f64)
    w[-1] = torch.log(y.mean(0))[target]
    size = 8 * max((p + 1) ** 2, min(T, chunk))
    # The gradient is always float64. A float32 Hessian is faster and only costs steps, but on an
    # ill-conditioned design its step can fail: that fit then gets a float64 Hessian.
    exact = torch.zeros(len(target), dtype=torch.bool, device=device)
    stuck = exact.clone()
    failed = []
    for block in torch.arange(len(target), device=device).split(max(1, MAX_BYTES // size)):
        v = w[:, block]
        loss, gradient = evaluate(v, block)
        for _ in range(max_iter):
            left = torch.nonzero(~(gradient.abs().amax(0) <= gradient_tol) & ~stuck[block])[:, 0]  # a NaN is left
            if len(left) == 0:
                break
            H = evaluate(v[:, left], block[left], hessian=True)
            H.diagonal(dim1=1, dim2=2).add_(penalty[:, block[left]].T)
            H.diagonal(dim1=1, dim2=2)[:, :-1] += constant.double()  # weight 0 for a constant column
            L, info = torch.linalg.cholesky_ex(H)
            del H
            bad = block[left[info != 0]]
            stuck[bad], exact[bad] = exact[bad], True
            left, L = left[info == 0], L[info == 0]
            if len(left) == 0:
                continue
            g = gradient[:, left]
            step = -torch.cholesky_solve(g.T[..., None], L)[..., 0].T
            slope, scale = (g * step).sum(0), 1.0
            todo = torch.arange(len(left), device=device)
            for _ in range(30):  # halve the step of a fit until its loss falls
                k = left[todo]
                trial = v[:, k] + scale * step[:, todo]
                new_loss, new_gradient = evaluate(trial, block[k])
                # the last term is the rounding of the loss near the optimum
                good = new_loss <= loss[k] + 1e-4 * scale * slope[todo] + 1e-14 * loss[k].abs()
                v[:, k[good]], loss[k[good]], gradient[:, k[good]] = trial[:, good], new_loss[good], new_gradient[:, good]
                todo, scale = todo[~good], scale / 2
                if len(todo) == 0:
                    break
            bad = block[left[todo]]
            stuck[bad], exact[bad] = exact[bad], True
        w[:, block] = v
        failed += block[~(gradient.abs().amax(0) <= gradient_tol)].tolist()
    if failed:
        pairs = [(float(alphas.flat[k]), k % N) for k in failed[:10]]
        message = (
            f"{len(failed)} of {len(target)} fits did not reach gradient_tol={gradient_tol:g}; first (alpha, target): "
            f"{pairs}. Use a larger alpha, remove collinear columns, or scale columns with very large values."
        )
        if raise_on_failure:
            raise RuntimeError(message)
        print(f"WARNING: {message}")
        w[:, failed] = float("nan")
    w[-1] -= center @ w[:-1]
    w = w.T.reshape(len(alphas), N, p + 1).cpu().numpy()
    W, b = w[..., :-1].swapaxes(1, 2), w[..., -1]
    return (W, b) if grid else (W[0], b[0])
