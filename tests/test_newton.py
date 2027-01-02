"""The Newton fit reaches sklearn's optimum, for bad columns too, and never fails silently.

python -m unittest discover tests
"""
import unittest
import unittest.mock

import numpy as np
import torch
from sklearn.linear_model import PoissonRegressor

from damn.fit import fit_poisson_glm_best_alpha, fit_poisson_glm_best_alpha_per_target, fit_poisson_glm_lbfgs, fit_poisson_glm_newton
from damn.optim import newton
from damn.sklearn import PoissonGLM

GRID = np.logspace(-6, 0, 4)
DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((4000, 5)).astype(np.float32)
    return X, rng.poisson(np.exp(X @ rng.normal(0, 0.3, (5, 3)) - 2.5))


def search(function, X, Y, grid=GRID, kind="newton", device="cpu"):
    np.random.seed(0)  # the same validation rows
    return function(X, Y, kind, alpha_grid=grid, device=device)


class NewtonTest(unittest.TestCase):
    def test_matches_sklearn(self):
        for offset in (0, 1e5):
            X, Y = data()
            X = X.astype(np.float64)
            X[:, 1] += offset
            X[:, 4] = 7  # constant
            alphas = np.array([1e-1, 1e-4, 1e-7])
            W, b = fit_poisson_glm_newton(X, Y, alphas[:, None], gradient_tol=1e-10, device="cpu")
            Z = X.astype(np.float64) - X.mean(0, dtype=np.float64)
            for a, w, c in zip(alphas, W, b):
                for j in range(3):
                    m = PoissonRegressor(alpha=2 * 3 * a, solver="newton-cholesky", tol=1e-11, max_iter=100).fit(Z, Y[:, j])
                    np.testing.assert_allclose(w[:, j], m.coef_, atol=1e-6)
                    np.testing.assert_allclose(X @ w[:, j] + c[j], Z @ m.coef_ + m.intercept_, atol=1e-5)

    def test_alpha_shapes_and_blocks(self):
        X, Y = data()
        grid = np.array([[1e-1, 1e-3, 1e-5], [1e-2, 1e-2, 1e-2]])
        W, b = fit_poisson_glm_newton(X, Y, grid, device="cpu")
        with unittest.mock.patch.object(newton, "MAX_BYTES", 1):  # one fit at a time
            W1, b1 = fit_poisson_glm_newton(X, Y, grid, device="cpu")
        np.testing.assert_allclose(W, W1, atol=1e-7)
        np.testing.assert_allclose(b, b1, atol=1e-7)
        for k, alpha in enumerate((grid[0], 1e-2)):  # one per target, and a scalar
            w, c = fit_poisson_glm_newton(X, Y, alpha, device="cpu")
            np.testing.assert_allclose(w, W[k], atol=1e-7)
            np.testing.assert_allclose(c, b[k], atol=1e-7)
        w, c = fit_poisson_glm_lbfgs(X, Y, alpha=grid[0], early_stopping="train", device="cpu", seed=0)[:2]
        np.testing.assert_allclose(w, W[0], atol=2e-2)

    def test_alpha_search_agrees_with_lbfgs(self):
        X, Y = data()
        for function in (fit_poisson_glm_best_alpha, fit_poisson_glm_best_alpha_per_target):
            W, b, alpha, history = search(function, X, Y)
            W2, b2, alpha2, history2 = search(function, X, Y, kind="lbfgs")
            np.testing.assert_array_equal(alpha, alpha2)
            np.testing.assert_allclose(W, W2, atol=2e-2)
            for a in GRID:
                for key in history[a]:
                    np.testing.assert_allclose(history[a][key][-1], history2[a][key][-1], atol=1e-4)

    def test_sklearn_wrapper(self):
        X, Y = data()
        alpha = np.array([1e-1, 1e-3, 1e-5])
        W, b = fit_poisson_glm_newton(X, Y, alpha, device="cpu")
        model = PoissonGLM("newton", alpha=alpha, device="cpu").fit(X, Y)
        np.testing.assert_allclose(model.coef_, W, atol=1e-7)
        model = PoissonGLM("newton", alpha="find", per_target_alpha=True, device="cpu", random_state=0).fit(X, Y)
        self.assertEqual(model.predict(X).shape, Y.shape)

    def test_ill_conditioned(self):
        """A float32 Hessian is not enough here; the fits must go on with float64."""
        rng = np.random.default_rng(0)
        a = rng.normal(size=2000)
        X = np.column_stack([a, a + 1e-5 * rng.normal(size=2000), np.full(2000, 7.0)])  # the constant needs weight 0
        Y = rng.poisson(np.exp(0.5 * a))
        for device in DEVICES:
            W, b = fit_poisson_glm_newton(X, Y, 0.0, device=device)
            r = np.exp(X @ W + b)[:, 0] - Y
            self.assertLess(np.abs((X - X.mean(0)).T @ r / len(Y)).max(), 1e-7)
            self.assertEqual(W[2, 0], 0)

    def test_line_search(self):
        """The first full Newton step would give a rate of exp(thousands) in row 0."""
        X = np.zeros((4000, 1))
        X[0] = 1
        Y = np.random.default_rng(0).poisson(0.1, 4000)
        Y[0] = 1000
        W, b = fit_poisson_glm_newton(X, Y, 0.0, device="cpu")
        np.testing.assert_allclose(np.exp(b[0] + W[0, 0]), 1000, rtol=1e-4)
        np.testing.assert_allclose(np.exp(b[0]), Y[1:].mean(), rtol=1e-4)

    def test_search_with_1d_target(self):
        X, Y = data()
        for function in (fit_poisson_glm_best_alpha, fit_poisson_glm_best_alpha_per_target):
            (W, b, alpha, _), (W2, b2, alpha2, _) = search(function, X, Y[:, 0]), search(function, X, Y[:, :1])
            np.testing.assert_array_equal(alpha, alpha2)
            np.testing.assert_array_equal(W, W2)

    def test_search_with_silent_target(self):
        X, Y = data()
        silent = np.column_stack([Y[:, 0], np.zeros(len(Y))])
        W, b, alpha, _ = search(fit_poisson_glm_best_alpha_per_target, X, silent)
        np.testing.assert_array_equal(W[:, 1], 0)
        self.assertAlmostEqual(b[1], np.log(1e-8))
        # the other target: the same fit as alone, where the same penalty is twice the alpha
        W1, b1, alpha1, _ = search(fit_poisson_glm_best_alpha_per_target, X, Y[:, :1], 2 * GRID)
        np.testing.assert_allclose(W[:, :1], W1, atol=1e-6)
        np.testing.assert_allclose(2 * alpha[:1], alpha1)
        with self.assertRaisesRegex(ValueError, "negative"):  # not a silent target
            search(fit_poisson_glm_best_alpha_per_target, X, -Y)

    @unittest.skipUnless("cuda" in DEVICES, "needs a CUDA GPU")
    def test_gpu_matches_cpu(self):
        X, Y = data()
        (W, b, alpha, _), (W2, b2, alpha2, _) = (search(fit_poisson_glm_best_alpha_per_target, X, Y, device=d) for d in DEVICES)
        np.testing.assert_array_equal(alpha, alpha2)
        np.testing.assert_allclose(W, W2, atol=1e-5)
        np.testing.assert_allclose(b, b2, atol=1e-5)

    def test_errors(self):
        X, Y = data()
        bad = X.copy()
        bad[3, 2] = np.nan
        silent = Y.copy()
        silent[:, 1] = 0
        for x, y, message in ((bad, Y, "non-finite"), (X, silent, r"\[1\]"), (X, -Y, "negative")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                fit_poisson_glm_newton(x, y, 1e-3, device="cpu")
        alpha = np.array([1e9, 1e-3, 1e9])  # only the second target needs more than one step
        with self.assertRaisesRegex(RuntimeError, r"1 of 3 fits .*\[\(0.001, 1\)\]"):
            fit_poisson_glm_newton(X, Y, alpha, max_iter=1, gradient_tol=1e-6, device="cpu")
        W, b = fit_poisson_glm_newton(X, Y, alpha, max_iter=1, gradient_tol=1e-6, device="cpu", raise_on_failure=False)
        np.testing.assert_array_equal(np.isnan(W).all(axis=0), [False, True, False])


if __name__ == "__main__":
    unittest.main()
