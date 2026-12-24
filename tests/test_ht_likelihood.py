# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""The scalar likelihood, its derivatives and its scale conventions."""
import numpy as np
import pytest
from scipy.stats import gennorm

import ht_cases as cases
from py_covx import HTConditional, HTSolverConfig, paired_marginals
from py_covx.ht import fit
from py_covx.ht._solver_config import validate_ht_lambda_grid

NS = (True, False, False, False)
X, Y, A = cases.draw(3, 200, [0.2, 0.5, 0.8], 0.3, 0.6, 0.7)
LAYOUT = fit._ParamLayout(3, NS)
ALPHA = np.array([0.25, 0.4, 0.7])
BETAS = (0.35, -0.3, 0.0)


def pack(beta, mu, sigma=0.8, alpha=ALPHA):
    return np.concatenate([alpha, [beta, mu, np.log(sigma)]])


def pnll(p, **options):
    return fit._ht_pnll_packed(p, X, Y, A, LAYOUT, **options)


def gradient(beta, mu, sigma=0.8, **options):
    """``(alpha, beta, mu, sigma)`` gradient from the two Newton blocks."""
    g1, g2 = (fit._grad_hess_block(b, X, Y, A, ALPHA, beta, mu, sigma, LAYOUT, **options)[0]
              for b in (1, 2))
    return np.concatenate([g1[:-1], [g2[0], g1[-1], g2[1]]])


def central(function, p, h=1e-6):
    return np.array([(function(p + h * e) - function(p - h * e)) / (2 * h)
                     for e in np.eye(p.size)])


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("mu", [0.0, 0.5])
@pytest.mark.parametrize("delta", [0.8, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("convention, power", [("single_power", 1), ("legacy_doubled", 2)])
def test_value_matches_scipy_density(beta, mu, delta, convention, power):
    scale = 0.8 * X ** (power * beta)
    kappa = gennorm(delta).std() ** -1  # unit-variance generalised normal
    expected = -gennorm.logpdf(Y, delta, loc=ALPHA[A] * X + mu * X**beta, scale=kappa * scale)
    assert pnll(pack(beta, mu), delta=delta, scale_convention=convention) == pytest.approx(
        expected.sum(), rel=1e-12)


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("delta", [2.0, 1.5, 1.2])
@pytest.mark.parametrize("lam", [0.0, 3.0])
def test_gradient_matches_finite_differences(beta, delta, lam):
    options = dict(delta=delta, lam=lam)
    p, sigma = pack(beta, 0.5), 0.8
    analytic = gradient(beta, 0.5, sigma, **options)
    # The packed coordinate is log(sigma), so its difference is sigma * G_sigma.
    numeric = central(lambda q: pnll(q, **options), p)
    np.testing.assert_allclose(numeric, analytic * [1, 1, 1, 1, 1, sigma],
                               rtol=1e-5, atol=1e-5)
    h = 1e-6
    by_sigma = (pnll(pack(beta, 0.5, sigma + h), **options)
                - pnll(pack(beta, 0.5, sigma - h), **options)) / (2 * h)
    assert by_sigma == pytest.approx(analytic[-1], rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("delta", [1.5, 2.0, 2.7])
@pytest.mark.parametrize("penalty_form", ["centred", "ridge"])
def test_exact_hessian_matches_gradient_differences(delta, penalty_form):
    options = dict(lam=2.0, delta=delta, penalty_form=penalty_form)

    def grad(v):  # order (alpha, mu, beta, sigma)
        return np.concatenate([
            fit._grad_hess_block(b, X, Y, A, v[:3], v[4], v[3], v[5], LAYOUT, **options)[0]
            for b in (1, 2)])

    v = np.append(ALPHA, [0.5, 0.35, 0.8])
    exact = fit._merit_hessian(X, Y, A, v[:3], v[4], v[3], v[5], LAYOUT, **options)
    np.testing.assert_allclose(exact, central(grad, v), rtol=1e-6, atol=1e-4)


@pytest.mark.parametrize("delta", [1.05, 1.5, 1.99])
def test_hessian_is_finite_at_zero_residual(delta):
    y = Y.copy()
    y[0] = 1.25
    x = np.append(2.0, X[1:])
    alpha = np.full(3, 0.5)
    args = (alpha, 0.0, 0.25, 0.8, LAYOUT)
    h = fit._merit_hessian(x, y, A, *args, lam=0.0, delta=delta, penalty_form="centred")
    assert np.isfinite(h).all()
    np.testing.assert_allclose(h, h.T, rtol=1e-12)
    # The stand-in is the exact curvature a small distance from zero.
    y[0] += 0.8 * fit.CURVATURE_MIN_U
    near = fit._merit_hessian(x, y, A, *args, lam=0.0, delta=delta, penalty_form="centred")
    np.testing.assert_allclose(h, near, rtol=0.02, atol=0.5)


def test_gradient_is_finite_at_zero_residual():
    y = Y.copy()
    y[0] = ALPHA[A[0]] * X[0] + 0.5 * X[0] ** 0.35
    for block in (1, 2):
        g, _ = fit._grad_hess_block(block, X, y, A, ALPHA, 0.35, 0.5, 0.8, LAYOUT, delta=1.2)
        assert np.isfinite(g).all()


def test_conventions_at_zero_beta():
    p, h = pack(0.0, 0.5), 1e-6
    single, doubled = (dict(scale_convention=c) for c in fit_conventions())
    assert pnll(p, **single) == pnll(p, **doubled)
    slope = {}
    for name, options in (("single", single), ("doubled", doubled)):
        slope[name] = (pnll(pack(h, 0.5), **options) - pnll(pack(-h, 0.5), **options)) / (2 * h)
    assert slope["single"] == pytest.approx(gradient(0.0, 0.5)[3], rel=1e-5)
    # The extra power adds sum(log x * (1 - delta * t)), t = |r / (kappa s)|**delta.
    t = ((Y - ALPHA[A] * X - 0.5) / 0.8) ** 2 / 2
    extra = np.sum(np.log(X) * (1 - 2 * t))
    assert abs(extra) > 1.0
    assert slope["doubled"] - slope["single"] == pytest.approx(extra, rel=1e-5)


def fit_conventions():
    from py_covx.ht import SCALE_CONVENTIONS
    return SCALE_CONVENTIONS


@pytest.mark.parametrize("b", [0.2, -0.2, 0.45])
def test_zero_mu_identity(b):
    assert pnll(pack(b, 0.0), scale_convention="legacy_doubled") == pytest.approx(
        pnll(pack(2 * b, 0.0), scale_convention="single_power"), rel=1e-13)


def test_domain_gives_infinity():
    for p in (pack(0.3, 0.5, alpha=np.array([0.1, 1.3, 0.2])), pack(1.1, 0.5),
              pack(-0.6, 0.5), np.append(pack(0.3, 0.5)[:-1], -np.inf)):
        assert pnll(p) == np.inf


def all_entry_points(x, y, a, **options):
    """Calls that must reject bad input: evaluator, fitters and CV."""
    layout = fit._ParamLayout(3, NS)
    cv = dict(lambda_grid=np.array([0.1, 1.0]), n_cv_folds=3, cv_seed=0)
    return [
        lambda: fit._ht_pnll_packed(pack(0.3, 0.5), x, y, a, layout, **options),
        lambda: fit._fit_one_nelder_mead(x, y, a, layout, **options),
        lambda: fit._fit_one_newton_raphson(x, y, a, layout, **options),
        lambda: fit._fit_one_bootstrap(x, y, a, layout, **options),
        lambda: fit._select_lambda_cv(x, y, a, layout, algo="newton-raphson", **cv, **options),
        lambda: fit._select_lambda_cv(x, y, a, layout, algo="nelder-mead", **cv, **options),
    ]


@pytest.mark.parametrize("options", [
    {"scale_convention": "doubled"}, {"scale_convention": 2}, {"scale_convention": None},
    {"delta": 0.0}, {"delta": -1.0}, {"delta": float("nan")}, {"delta": float("inf")}])
def test_invalid_options_raise_everywhere(options, marginals):
    for call in all_entry_points(X, Y, A, **options):
        with pytest.raises(ValueError):
            call()
    with pytest.raises(ValueError):
        fit.fit_native(*marginals, ht_nep=(0.7, 0.8), non_stationary=NS, n_boot=3, **options)


@pytest.mark.parametrize("lam", [-1e-9, -1.0, np.nan, np.inf, -np.inf, "x", True])
def test_invalid_penalty_raises_everywhere(lam, marginals):
    for call in all_entry_points(X, Y, A, lam=lam)[:4]:
        with pytest.raises(ValueError, match="lam"):
            call()
    for options in ({}, {"algo": "newton-raphson"},
                    {"ht_solver_options": HTSolverConfig.legacy_v011()}):
        with pytest.raises(ValueError, match="lam"):
            fit.fit_native(*marginals, ht_nep=(0.7, 0.8), non_stationary=NS, n_boot=3,
                           lam=lam, **options)
    with pytest.raises(ValueError, match="lam"):
        HTConditional(*marginals, lam=lam)
    ht = HTConditional(*marginals)
    ht.lam = lam    # set after construction: caught when fitting
    with pytest.raises(ValueError, match="lam"):
        ht.fit()


def test_numeric_strings_are_used_as_numbers():
    """lam="1" passes validation, so every entry point must also compute with it."""
    p = np.append(np.full(LAYOUT.n_alpha, 0.3), [0.2, 0.1, 0.0])
    p[0] = 0.5
    text, number = {"lam": "1", "delta": "2"}, {"lam": 1.0, "delta": 2.0}
    assert fit._ht_pnll_packed(p, X, Y, A, LAYOUT, **text) == fit._ht_pnll_packed(
        p, X, Y, A, LAYOUT, **number)
    for solver in (fit._fit_one_nelder_mead, fit._fit_one_newton_raphson):
        got, want = (solver(X, Y, A, LAYOUT, **options) for options in (text, number))
        assert got["pnll"] == want["pnll"] and got["diagnostic"].lam == 1.0


@pytest.mark.parametrize("grid", [
    [], np.empty((0, 3)), [-1.0], [0.1, -1e-9], [0.1, np.nan], [np.inf, 1.0], ["a"]])
def test_invalid_penalty_grid_raises_everywhere(grid, marginals, record):
    series = record["hs"], record["tp"], "months"
    unfitted = HTConditional.from_timeseries(*series)
    calls = [
        lambda: fit._select_lambda_cv(X, Y, A, LAYOUT, algo="newton-raphson",
                                      lambda_grid=grid, n_cv_folds=3, cv_seed=0),
        lambda: fit.fit_native(*marginals, ht_nep=(0.7, 0.8), non_stationary=NS,
                               n_boot=3, lam=None, lambda_grid=grid),
        lambda: fit.fit_native(*marginals, ht_nep=(0.7, 0.8), non_stationary=NS,
                               n_boot=3, lam=1.0, lambda_grid=grid),
        lambda: HTConditional(*marginals, lambda_grid=grid),
        lambda: HTConditional.from_timeseries(*series, lambda_grid=grid),
        lambda: unfitted.fit_marginals(n_boot=1, lambda_grid=grid),
        lambda: paired_marginals(*series, n_boot=1, lambda_grid=grid),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="lambda_grid|could not convert"):
            call()


@pytest.mark.parametrize("cv", [{"nSmth": 0}, {"nSmth": -1}, {"SmthLB": np.nan},
                                {"SmthUB": np.inf}])
def test_invalid_grid_from_the_cv_mapping(cv, marginals):
    with np.errstate(all="ignore"), pytest.raises(ValueError):
        HTConditional(*marginals, cv=cv)


def test_penalty_grid_keeps_its_order():
    """v0.1.1 took a grid in any order, and a single number."""
    np.testing.assert_array_equal(validate_ht_lambda_grid([1.0, 0.0, 10.0]), [1.0, 0.0, 10.0])
    np.testing.assert_array_equal(validate_ht_lambda_grid(2), [2.0])


@pytest.mark.parametrize("column, value", [
    (0, 0.0), (0, -1.0), (0, np.nan), (0, np.inf), (1, np.nan), (1, -np.inf)])
def test_invalid_exceedances_raise(column, value):
    data = [X.copy(), Y.copy()]
    data[column][5] = value
    for call in all_entry_points(*data, A):
        with pytest.raises(ValueError, match="exceedances"):
            call()


@pytest.mark.parametrize("convention", fit_conventions())
def test_ridge_needs_newton(convention, marginals):
    with pytest.raises(ValueError, match="ridge"):
        fit._fit_one_bootstrap(X, Y, A, LAYOUT, algo="nelder-mead", penalty_form="ridge",
                               scale_convention=convention)
    with pytest.raises(ValueError, match="ridge"):
        HTConditional(*marginals, algo="nelder-mead", penalty_form="ridge",
                      scale_convention=convention)
