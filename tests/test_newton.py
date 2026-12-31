"""The Newton fit reaches sklearn's optimum, for bad columns too, and never fails silently.

python -m unittest discover tests
"""
import unittest
import unittest.mock

import numpy as np
from sklearn.linear_model import PoissonRegressor

from damn.fit import fit_poisson_glm_best_alpha, fit_poisson_glm_best_alpha_per_target, fit_poisson_glm_lbfgs, fit_poisson_glm_newton
from damn.optim import newton
from damn.sklearn import PoissonGLM


def data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((4000, 5)).astype(np.float32)
    return X, rng.poisson(np.exp(X @ rng.normal(0, 0.3, (5, 3)) - 2.5))


class NewtonTest(unittest.TestCase):
    def test_matches_sklearn(self):
        for offset in (0, 3000):
            X, Y = data()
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
        for k, alpha in enumerate((grid[0], 1e-2)):  # one per target, and a scalar
            w, c = fit_poisson_glm_newton(X, Y, alpha, device="cpu")
            np.testing.assert_allclose(w, W[k], atol=1e-7)
            np.testing.assert_allclose(c, b[k], atol=1e-7)
        w, c = fit_poisson_glm_lbfgs(X, Y, alpha=grid[0], early_stopping="train", device="cpu", seed=0)[:2]
        np.testing.assert_allclose(w, W[0], atol=2e-2)

    def test_alpha_search_agrees_with_lbfgs(self):
        X, Y = data()
        grid = np.logspace(-6, 0, 4)
        for search in (fit_poisson_glm_best_alpha, fit_poisson_glm_best_alpha_per_target):
            out = []
            for kind in ("newton", "lbfgs"):
                np.random.seed(0)  # the same validation rows
                out.append(search(X, Y, kind, alpha_grid=grid, device="cpu"))
            (W, b, alpha, history), (W2, b2, alpha2, history2) = out
            np.testing.assert_array_equal(alpha, alpha2)
            np.testing.assert_allclose(W, W2, atol=2e-2)
            for a in grid:
                for key in history[a]:
                    np.testing.assert_allclose(history[a][key][-1], history2[a][key][-1], atol=1e-4)

    def test_sklearn_wrapper(self):
        X, Y = data()
        W, b = fit_poisson_glm_newton(X, Y, 1e-3, device="cpu")
        model = PoissonGLM("newton", alpha=1e-3, device="cpu").fit(X, Y)
        np.testing.assert_allclose(model.coef_, W, atol=1e-7)
        model = PoissonGLM("newton", alpha="find", per_target_alpha=True, device="cpu", random_state=0).fit(X, Y)
        self.assertEqual(model.predict(X).shape, Y.shape)

    def test_errors(self):
        X, Y = data()
        bad = X.copy()
        bad[3, 2] = np.nan
        for x, y in ((bad, Y), (X, Y * 0), (X, -Y)):
            with self.assertRaises(ValueError):
                fit_poisson_glm_newton(x, y, 1e-3, device="cpu")
        with self.assertRaises(RuntimeError):
            fit_poisson_glm_newton(X, Y, 1e-3, max_iter=1, device="cpu")


if __name__ == "__main__":
    unittest.main()
