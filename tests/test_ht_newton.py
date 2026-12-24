# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Convergence, oracle agreement and diagnostics of the single-fit solvers."""
import numpy as np
import pytest
from scipy.optimize import lsq_linear, minimize, minimize_scalar

import ht_cases as cases
from py_covx import HTSolverConfig
from py_covx.ht import fit
from py_covx.ht._solver_config import nm_iteration_limit

NS = (True, False, False, False)
LIMIT, RANGE = fit.DEFAULT_ALPHA_LIMIT, (fit.DEFAULT_MIN_BETA, fit.DEFAULT_MAX_BETA)
TIGHT_NM = HTSolverConfig(nm_maxiter=40000, nm_xatol=1e-9, nm_fatol=1e-10)

# name: draw() arguments; interior and boundary optima, one and several bins.
ORACLE = {
    **cases.SINGLE_BIN,
    "three_bins": (11, 900, [0.2, 0.5, 0.8], 0.3, 0.4, 0.6),
    "near_zero_beta": (12, 1500, [0.4], 0.0, 0.7, 0.8),
    "beta_lower": (13, 800, [0.3, 0.6], -0.9, 0.5, 0.6),
    "beta_upper": (14, 800, [0.3, 0.6], 1.3, 0.2, 0.4),
    "alpha_upper": (15, 800, [1.6, 0.5], 0.3, 0.1, 0.5),
    "alpha_lower": (16, 800, [-1.6], 0.2, 0.1, 0.5),
}


def layout_for(a):
    return fit._ParamLayout(int(a.max()) + 1, NS)


def newton(x, y, a, layout=None, **options):
    return fit._fit_one_newton_raphson(x, y, a, layout or layout_for(a), **options)


def profile_oracle(x, y, a, *, beta_range=RANGE, alpha_limit=LIMIT):
    """Exact Gaussian unpenalised fit, independent of the package's code.

    Dividing by ``x**beta`` leaves least squares in (alpha, mu) for each beta;
    ``beta * sum(log x)`` is the Jacobian of that division.
    """
    n, k = x.size, int(a.max()) + 1
    member = np.eye(k)[a]
    lower = np.append(np.full(k, alpha_limit[0]), -np.inf)
    upper = np.append(np.full(k, alpha_limit[1]), np.inf)

    def solve(beta):
        design = np.column_stack([member * x[:, None] ** (1 - beta), np.ones(n)])
        res = lsq_linear(design, y * x**-beta, bounds=(lower, upper), method="bvls",
                         tol=1e-14)
        s2 = 2 * res.cost / n
        nll = n / 2 * (np.log(2 * np.pi * s2) + 1) + beta * np.log(x).sum()
        return nll, res.x, np.sqrt(s2)

    grid = np.linspace(*beta_range, 61)
    best = int(np.argmin([solve(b)[0] for b in grid]))
    bracket = grid[max(best - 1, 0)], grid[min(best + 1, 60)]
    inner = minimize_scalar(lambda b: solve(b)[0], bounds=bracket, method="bounded",
                            options={"xatol": 1e-11})
    beta = min((*beta_range, float(inner.x)), key=lambda b: solve(b)[0])
    nll, coef, sigma = solve(beta)
    return {"nll": nll, "alpha": coef[:k], "beta": beta, "mu": coef[k], "sigma": sigma}


def assert_same_model(result, oracle, x, y, a, *, tol):
    """Compare what the data identify; at beta = 1 only alpha + mu is."""
    assert result["nll"] == pytest.approx(oracle["nll"], abs=1e-6)
    assert result["beta"] == pytest.approx(oracle["beta"], abs=tol)
    assert result["sigma"] == pytest.approx(oracle["sigma"], rel=tol)
    at = np.array([1.5, 4.0, 9.0])
    for k in range(oracle["alpha"].size):
        mean, expected = (r["alpha"][k] * at + r["mu"] * at ** r["beta"]
                          for r in (result, oracle))
        np.testing.assert_allclose(mean, expected, rtol=10 * tol, atol=10 * tol)
    np.testing.assert_allclose(result["sigma"] * at ** result["beta"],
                               oracle["sigma"] * at ** oracle["beta"], rtol=10 * tol)
    z = (y - oracle["alpha"][a] * x - oracle["mu"] * x ** oracle["beta"]) / (
        oracle["sigma"] * x ** oracle["beta"])
    np.testing.assert_allclose(result["residuals"], z, atol=50 * tol)
    if oracle["beta"] == 1.0:
        np.testing.assert_allclose(result["alpha"] + result["mu"],
                                   oracle["alpha"] + oracle["mu"], atol=10 * tol)
    else:
        np.testing.assert_allclose(result["alpha"], oracle["alpha"], atol=10 * tol)
        assert result["mu"] == pytest.approx(oracle["mu"], abs=10 * tol)


# ------------------------------------------------------- independent oracle


@pytest.mark.parametrize("name", ORACLE)
def test_newton_matches_profile_oracle(name):
    x, y, a = cases.draw(*ORACLE[name])
    result, oracle = newton(x, y, a), profile_oracle(x, y, a)
    d = result["diagnostic"]
    assert result["success"] and d.ok and d.stationarity_ok and d.kkt_residual <= 1e-6
    assert d.failure_reasons == ()
    assert_same_model(result, oracle, x, y, a, tol=1e-4)
    expected = {"beta_lower": ("beta:lower",), "beta_upper": ("beta:upper",),
                "alpha_upper": ("alpha[0]:upper",), "alpha_lower": ("alpha[0]:lower",)}
    assert set(expected.get(name, ())) <= set(d.at_bounds)
    if name in cases.SINGLE_BIN:
        assert d.at_bounds == ()


@pytest.mark.parametrize("name", ["seed101", "seed202_negative_beta", "three_bins"])
def test_nelder_mead_matches_profile_oracle(name):
    x, y, a = cases.draw(*ORACLE[name])
    result = fit._fit_one_nelder_mead(x, y, a, layout_for(a), ht_solver_options=TIGHT_NM)
    assert result["success"]
    assert_same_model(result, profile_oracle(x, y, a), x, y, a, tol=1e-4)


@pytest.mark.parametrize("name", cases.SINGLE_BIN)
def test_v011_false_success(name):
    """The damped loop reports success next to its start; robust mode does not."""
    x, y, a = cases.draw(*cases.SINGLE_BIN[name])
    legacy = newton(x, y, a, ht_solver_options=HTSolverConfig.legacy_v011())
    robust = newton(x, y, a)
    old, new = legacy["diagnostic"], robust["diagnostic"]
    assert old.raw_success and not old.stationarity_ok
    assert old.grad_inf_norm > 50 and old.kkt_residual > 1e4 * new.kkt_residual
    assert abs(legacy["beta"]) < 0.01 and abs(robust["beta"]) > 0.1
    assert robust["nll"] < legacy["nll"] - 5


@pytest.mark.parametrize("lam", [0.5, 50.0])
def test_penalised_newton_and_nelder_mead_agree(lam):
    x, y, a = cases.draw(11, 900, [0.2, 0.5, 0.8], 0.3, 0.4, 0.6)
    nr = newton(x, y, a, lam=lam)
    nm = fit._fit_one_nelder_mead(x, y, a, layout_for(a), lam=lam, ht_solver_options=TIGHT_NM)
    assert nr["success"] and nm["success"]
    for key in ("nll", "pnll"):
        assert nr[key] == pytest.approx(nm[key], abs=1e-5)
    for key in ("alpha", "beta", "mu", "sigma"):
        np.testing.assert_allclose(nr[key], nm[key], atol=2e-3)


# ------------------------------------------------------- step and stop rules


@pytest.mark.parametrize("beta_range", [(0.3, 1.0), (-0.5, -0.2)])
def test_start_is_feasible_when_range_excludes_zero(beta_range):
    x, y, a = cases.draw(21, 600, [0.4, 0.7], 0.5 if beta_range[0] > 0 else -0.3, 0.4, 0.6)
    result = newton(x, y, a, beta_range=beta_range)
    assert result["success"] and beta_range[0] <= result["beta"] <= beta_range[1]
    assert_same_model(result, profile_oracle(x, y, a, beta_range=beta_range),
                      x, y, a, tol=1e-4)


@pytest.mark.parametrize("box", [{"beta_range": (0.5, 0.2)}, {"alpha_limit": (1.0, -1.0)}])
def test_infeasible_start(box):
    x, y, a = cases.draw(21, 100, [0.4], 0.5, 0.4, 0.6)
    d = newton(x, y, a, **box)["diagnostic"]
    assert not d.ok and d.failure_reasons[0] == "infeasible_start" and d.nit == 0


def test_every_step_lowers_the_merit_inside_the_box(monkeypatch):
    x, y, a = cases.draw(15, 800, [1.6, 0.5], 0.3, 0.1, 0.5)
    seen = []
    original = fit._projected_gradient

    def spy(alpha, beta, mu, sigma, *data, **options):
        seen.append((fit._nr_merit(alpha, beta, mu, sigma, *data, **options),
                     alpha.copy(), beta, sigma))
        return original(alpha, beta, mu, sigma, *data, **options)

    monkeypatch.setattr(fit, "_projected_gradient", spy)
    assert newton(x, y, a, lam=0.3, penalty_form="ridge")["success"]
    merits = [s[0] for s in seen[:-1]]  # the last call repeats the final point
    assert len(merits) > 2 and (np.diff(merits) < 0).all()
    for _, alpha, beta, sigma in seen:
        assert (alpha >= LIMIT[0]).all() and (alpha <= LIMIT[1]).all()
        assert RANGE[0] <= beta <= RANGE[1] and sigma > 0


def test_already_stationary_start_takes_no_step(monkeypatch):
    x, y, a = cases.draw(*cases.SINGLE_BIN["seed101"])
    r = newton(x, y, a)
    p = np.concatenate([r["alpha"], [r["beta"], r["mu"], np.log(r["sigma"])]])
    monkeypatch.setattr(fit, "_starting_solution_nr", lambda *args, **kwargs: p)
    again = newton(x, y, a)
    assert again["success"] and again["diagnostic"].nit == 0


def test_bound_held_parameter_does_not_trap_the_others(monkeypatch):
    """Start at beta's bound with sigma far off: only sigma and (alpha, mu) can move."""
    x, y, a = cases.draw(14, 800, [0.3, 0.6], 1.3, 0.2, 0.4)
    start = np.array([1.2, -1.2, 1.0, 0.0, np.log(8.0)])
    monkeypatch.setattr(fit, "_starting_solution_nr", lambda *args, **kwargs: start)
    result = newton(x, y, a)
    assert result["success"] and "beta:upper" in result["diagnostic"].at_bounds
    assert_same_model(result, profile_oracle(x, y, a), x, y, a, tol=1e-4)


def test_steepest_descent_when_newton_steps_fail(monkeypatch):
    """With an unusable Hessian the gradient fallback must still lower the merit."""
    x, y, a = cases.draw(*cases.SINGLE_BIN["seed101"])
    original = fit._grad_hess_block

    def broken(*args, **kwargs):
        g, h = original(*args, **kwargs)
        return g, np.full_like(h, np.nan)

    monkeypatch.setattr(fit, "_grad_hess_block", broken)
    monkeypatch.setattr(fit, "_merit_hessian", lambda *args, **kwargs: np.full((4, 4), np.nan))
    few = newton(x, y, a, ht_solver_options={"nr_maxiter": 1})["diagnostic"]
    many = newton(x, y, a, ht_solver_options={"nr_maxiter": 40})["diagnostic"]
    assert many.merit_obj < few.merit_obj


def test_non_positive_definite_hessian_is_regularised(monkeypatch):
    x, y, a = cases.draw(*cases.SINGLE_BIN["seed101"])
    reference = newton(x, y, a)
    original = fit._grad_hess_block

    def indefinite(*args, **kwargs):
        g, h = original(*args, **kwargs)
        return g, h - 1.5 * np.linalg.eigvalsh(h).max() * np.eye(h.shape[0])

    monkeypatch.setattr(fit, "_grad_hess_block", indefinite)
    result = newton(x, y, a)
    assert result["success"] and result["diagnostic"].non_pd_count > 0
    assert result["nll"] == pytest.approx(reference["nll"], abs=1e-6)


def test_blocked_steps_are_never_success(monkeypatch):
    """Zero movement with a gradient left: v0.1.1 called this converged."""
    x, y, a = cases.draw(*cases.SINGLE_BIN["seed101"])
    original = fit._grad_hess_block

    def singular(*args, **kwargs):
        g, h = original(*args, **kwargs)
        return g, np.zeros_like(h)

    monkeypatch.setattr(fit, "_grad_hess_block", singular)
    legacy = newton(x, y, a, ht_solver_options=HTSolverConfig.legacy_v011())["diagnostic"]
    assert legacy.raw_success and legacy.final_step_norm == 0.0 and not legacy.stationarity_ok

    # Let no candidate lower the merit, so robust mode cannot move either.
    monkeypatch.setattr(fit, "_starting_solution_nr",
                        lambda *args, **kwargs: np.array([0.5, 0.2, 0.3, 0.0]))
    monkeypatch.setattr(fit, "_nr_merit", lambda *args, **kwargs: 1.0)
    d = newton(x, y, a)["diagnostic"]
    assert not d.ok and not d.raw_success and d.final_step_norm == 0.0
    assert set(d.failure_reasons) == {
        "line_search_failed", "nonzero_gradient_at_stop", "non_pd_hessian"}


def test_empty_bin_without_penalty():
    """An empty bin makes the (alpha, mu) Hessian singular; v0.1.1 skipped the block."""
    x, y, a = cases.draw(31, 500, [0.3, 0.6], 0.3, 0.4, 0.6)
    result = newton(x, y, a, fit._ParamLayout(3, NS))
    d = result["diagnostic"]
    assert result["success"] and d.non_pd_count > 0 and d.kkt_residual <= 1e-6
    assert result["nll"] == pytest.approx(profile_oracle(x, y, a)["nll"], abs=1e-6)


def test_last_allowed_sweep_can_converge():
    x, y, a = cases.draw(*cases.SINGLE_BIN["seed723"])
    nit = newton(x, y, a)["diagnostic"].nit
    assert nit > 1
    exact = newton(x, y, a, ht_solver_options={"nr_maxiter": nit})["diagnostic"]
    assert exact.ok and exact.nit == nit and exact.failure_reasons == ()
    short = newton(x, y, a, ht_solver_options={"nr_maxiter": nit - 1})["diagnostic"]
    assert not short.ok and short.kkt_residual > short.tolerances["gtol"]
    assert short.failure_reasons == ("maxiter_exceeded", "nonzero_gradient_at_stop")


# Each summed loss is within 13 of zero although its 3000 terms are not small.
# Dividing the gradient by the loss itself made all of these fail.
@pytest.mark.parametrize("seed, alpha, beta, sigma", [
    (17, 0.3, 0.1, 0.2256), (185, 0.3, 0.1, 0.2253), (248, 0.6, 0.1, 0.2256),
    (259, 0.3, -0.2, 0.2781), (338, 0.6, 0.1, 0.2254)])
def test_summed_loss_near_zero(seed, alpha, beta, sigma):
    x, y, a = cases.draw(seed, 3000, [alpha], beta, 0.5, sigma)
    result = newton(x, y, a)
    d = result["diagnostic"]
    assert abs(d.merit_obj) < 13
    assert d.ok and d.kkt_residual == d.grad_inf_norm / 3000
    oracle = profile_oracle(x, y, a)
    assert result["nll"] == pytest.approx(oracle["nll"], abs=1e-9)
    assert_same_model(result, oracle, x, y, a, tol=1e-5)


def test_kkt_scale():
    """The size of the sum, not of its value, sets the scale."""
    for merit in (0.0, 1e-9, -99.0):
        assert fit.kkt_scale(100, merit) == 100
    assert fit.kkt_scale(100, -500.0) == 500 and fit.kkt_scale(0, 0.0) == 1


def test_accepted_fits_have_no_merit_left_to_gain():
    """Guards against a tolerance that is too loose: compare with a tight one."""
    rng = np.random.default_rng(5)
    for _ in range(60):
        k, n = int(rng.integers(1, 9)), int(rng.choice([60, 600, 3000]))
        x, y, a = cases.draw(int(rng.integers(1e9)), n, rng.uniform(-0.3, 1.1, k),
                             rng.uniform(-0.5, 1.0), rng.uniform(-1.5, 1.5),
                             rng.choice([0.2, 0.7, 1.5]))
        layout, lam = fit._ParamLayout(k, NS), float(rng.choice([0, 0.01, 1, 100]))
        normal = newton(x, y, a, layout, lam=lam)
        tight = newton(x, y, a, layout, lam=lam, ht_solver_options={"gtol": 1e-12})
        assert normal["success"]
        assert normal["pnll"] - tight["pnll"] < 1e-5


@pytest.mark.parametrize("bad_call, sweeps", [(1, 0), (2, 1)])
def test_nonfinite_gradient_is_named(bad_call, sweeps, monkeypatch):
    x, y, a = cases.draw(*cases.SINGLE_BIN["seed101"])
    original, calls = fit._projected_gradient, []

    def overflowing(*args, **kwargs):
        calls.append(1)
        g = original(*args, **kwargs)
        return np.full_like(g, np.nan) if len(calls) >= bad_call else g

    monkeypatch.setattr(fit, "_projected_gradient", overflowing)
    result = newton(x, y, a)
    d = result["diagnostic"]
    assert not (result["success"] or d.ok or d.raw_success or d.stationarity_ok)
    assert "nonfinite_gradient" in d.failure_reasons and d.nit == sweeps
    assert np.isnan(d.kkt_residual) and np.isfinite(d.nll)


@pytest.mark.parametrize("delta", [1.0, 0.7])
def test_nonsmooth_delta(delta):
    x, y, a = cases.draw(*cases.SINGLE_BIN["seed101"])
    with pytest.raises(ValueError, match="delta > 1"):
        newton(x, y, a, delta=delta)
    d = fit._fit_one_nelder_mead(x, y, a, layout_for(a), delta=delta)["diagnostic"]
    assert d.ok and np.isnan(d.kkt_residual) and not d.stationarity_ok


@pytest.mark.parametrize("delta", [1.5, 3.0])
def test_smooth_non_gaussian_delta(delta):
    x, y, a = cases.draw(22, 400, [0.3, 0.6], 0.3, 0.4, 0.6)
    nr = newton(x, y, a, delta=delta)
    nm = fit._fit_one_nelder_mead(x, y, a, layout_for(a), delta=delta, ht_solver_options=TIGHT_NM)
    assert nr["success"] and nr["nll"] == pytest.approx(nm["nll"], abs=1e-5)


def test_random_problems_converge():
    """A failed fit withholds a whole model, so failures must stay rare."""
    rng = np.random.default_rng(77)
    diagnostics = []
    for _ in range(300):
        k = int(rng.integers(1, 9))
        x, y, a = cases.draw(int(rng.integers(1e9)), int(rng.choice([25, 60, 150, 600])),
                             rng.uniform(-0.3, 1.1, k), rng.uniform(-0.5, 1.0),
                             rng.uniform(-1.5, 1.5), rng.choice([0.05, 0.2, 0.7, 1.5]))
        diagnostics.append(newton(
            x, y, a, fit._ParamLayout(k, NS), lam=float(rng.choice([0, 1e-4, 0.01, 1, 100])),
            penalty_form=str(rng.choice(["centred", "ridge"])))["diagnostic"])
    assert all(d.ok for d in diagnostics)
    for d in diagnostics:
        assert d.ok == (d.kkt_residual <= 1e-6)


# ------------------------------------------------------- diagnostics


def merits(result, x, y, a, layout, *, lam, scale):
    p = np.concatenate([result["alpha"],
                        [result["beta"], result["mu"], np.log(result["sigma"])]])
    return tuple(fit._ht_pnll_packed(p, x, y, a, layout, lam=v, scale_convention=scale)
                 for v in (0.0, lam))


@pytest.mark.parametrize("scale", ["single_power", "legacy_doubled"])
@pytest.mark.parametrize("penalty_form", ["centred", "ridge"])
@pytest.mark.parametrize("mode", ["robust", "legacy_damped"])
def test_newton_diagnostic(scale, penalty_form, mode):
    x, y, a = cases.draw(11, 900, [0.2, 0.5, 0.8], 0.3, 0.4, 0.6)
    layout, lam = layout_for(a), 2.0
    options = {"nr_mode": mode}
    r = newton(x, y, a, lam=lam, scale_convention=scale, penalty_form=penalty_form,
               ht_solver_options=options)
    d = r["diagnostic"]
    nll, pnll = merits(r, x, y, a, layout, lam=lam, scale=scale)
    single, centred = merits(r, x, y, a, layout, lam=lam, scale="single_power")
    ridge = single + 0.5 * lam * np.sum(r["alpha"] ** 2)
    assert (d.nll, d.pnll) == pytest.approx((nll, pnll), rel=1e-12)
    assert d.merit_obj == pytest.approx(ridge if penalty_form == "ridge" else centred, rel=1e-12)
    assert d.objective_gradient_consistent == (
        scale == "single_power" and penalty_form == "centred")
    assert (d.algo, d.scale_convention, d.penalty_form, d.nr_mode, d.lam, d.delta, d.n_exc) == (
        "newton-raphson", scale, penalty_form, mode, lam, 2.0, 900)
    assert d.kkt_residual == d.grad_inf_norm / max(1.0, d.n_exc, abs(d.merit_obj))
    assert d.stationarity_ok == (mode == "robust") and d.ok and d.raw_success and d.domain_ok
    assert d.nit > 0 and d.ngev > 0 and d.final_step_norm > 0
    assert (d.nfev > 0) == (mode == "robust")
    assert ("dlt0_betasigma" in d.tolerances) == (mode == "legacy_damped")
    assert (*d.alpha_term, d.beta_term, d.mu_term, d.sigma_term) == (
        *r["alpha"], r["beta"], r["mu"], r["sigma"])


@pytest.mark.parametrize("case", ["one_bin", "stationary", "zero_lam"])
def test_ridge_without_an_active_penalty(case):
    alphas = [0.4] if case == "one_bin" else [0.2, 0.5, 0.8]
    x, y, a = cases.draw(11, 500, alphas, 0.3, 0.4, 0.6)
    layout = fit._ParamLayout(len(alphas), (case != "stationary", False, False, False))
    lam = 0.0 if case == "zero_lam" else 5.0
    ridge, centred = (newton(x, y, a, layout, lam=lam, penalty_form=p)
                      for p in ("ridge", "centred"))
    d = ridge["diagnostic"]
    assert d.ok and d.objective_gradient_consistent and d.merit_obj == d.pnll == d.nll
    np.testing.assert_array_equal(ridge["alpha"], centred["alpha"])


# ------------------------------------------------------- Nelder-Mead at the bounds

# A single unbounded run stopped 4 to 107 above the minimum on all but one of
# these (beta1), and SciPy called it a success.
NM_BOUND = {
    "alpha1": ([1.3], 0.3, (1, 5, 11)),
    "alpha4": ([1.0, 1.3, 0.9, 1.2], 0.3, (0, 3, 7)),
    "beta1": ([0.4], 1.3, (1,)),
    "beta4": ([0.3, 0.6, 0.5, 0.2], 1.3, (1, 3, 8)),
}


@pytest.mark.parametrize("name", NM_BOUND)
def test_nelder_mead_reaches_a_minimum_at_a_bound(name):
    alpha, beta, seeds = NM_BOUND[name]
    for seed in seeds:
        x, y, a = cases.draw(seed, 300, alpha, beta, 0.4, 0.5)
        nm = fit._fit_one_nelder_mead(x, y, a, layout_for(a), lam=0.1)
        nr = newton(x, y, a, lam=0.1)
        assert nm["success"] and nr["success"] and nr["diagnostic"].at_bounds
        assert nm["pnll"] == pytest.approx(nr["pnll"], abs=1e-3)


def test_legacy_nelder_mead_is_one_unbounded_run(monkeypatch):
    x, y, a = cases.draw(1, 300, [1.3], 0.3, 0.4, 0.5)
    calls, original = [], fit.minimize

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(fit, "minimize", spy)
    old = fit._fit_one_nelder_mead(x, y, a, layout_for(a),
                                   ht_solver_options=HTSolverConfig.legacy_v011())
    assert len(calls) == 1 and calls[0]["bounds"] is None
    assert "initial_simplex" not in calls[0]["options"]
    new = fit._fit_one_nelder_mead(x, y, a, layout_for(a))
    assert len(calls) > 3 and all(c["bounds"] is not None for c in calls[1:])
    assert old["success"] and old["nll"] > new["nll"] + 1


def test_nelder_mead_that_keeps_improving_is_not_accepted(monkeypatch):
    monkeypatch.setattr(fit, "NM_MAX_RESTARTS", 1)
    x, y, a = cases.draw(1, 300, [1.3], 0.3, 0.4, 0.5)
    d = fit._fit_one_nelder_mead(x, y, a, layout_for(a))["diagnostic"]
    assert not d.ok and d.failure_reasons == ("restarts_exceeded",)


@pytest.mark.parametrize("beta_range", [(0.1, 1.0), (-0.5, -0.1)])
def test_nelder_mead_with_a_range_that_excludes_zero(beta_range):
    x, y, a = cases.draw(*cases.SINGLE_BIN["seed101"])
    r = fit._fit_one_nelder_mead(x, y, a, layout_for(a), beta_range=beta_range)
    assert r["success"]
    assert r["nll"] == pytest.approx(newton(x, y, a, beta_range=beta_range)["nll"], abs=1e-3)
    bad = fit._fit_one_nelder_mead(x, y, a, layout_for(a), beta_range=(0.5, 0.2))["diagnostic"]
    assert not bad.ok and bad.failure_reasons[0] == "infeasible_start"


def test_nelder_mead_diagnostic():
    x, y, a = cases.draw(11, 400, [0.2, 0.5], 0.3, 0.4, 0.6)
    layout = layout_for(a)
    single, doubled = (fit._fit_one_nelder_mead(x, y, a, layout, lam=2.0, scale_convention=s)
                       for s in ("single_power", "legacy_doubled"))
    for r, scale in ((single, "single_power"), (doubled, "legacy_doubled")):
        d = r["diagnostic"]
        assert d.ok and d.raw_success and d.domain_ok and d.objective_gradient_consistent
        assert d.merit_obj == d.pnll > d.nll and d.nit > 0 and d.nfev > 0 and d.ngev == 0
        assert (d.nll, d.pnll) == pytest.approx(
            merits(r, x, y, a, layout, lam=2.0, scale=scale), rel=1e-12)
    assert single["diagnostic"].kkt_residual < 0.01
    assert np.isnan(doubled["diagnostic"].kkt_residual)
    assert np.isnan(doubled["diagnostic"].grad_inf_norm)
    assert not doubled["diagnostic"].stationarity_ok
    short = fit._fit_one_nelder_mead(x, y, a, layout, ht_solver_options={"nm_maxiter": 3})
    assert not short["success"] and short["diagnostic"].failure_reasons == ("maxiter_exceeded",)


@pytest.mark.parametrize("algo", fit.ALGOS)
@pytest.mark.parametrize("options", [HTSolverConfig(), HTSolverConfig.legacy_v011()])
def test_no_exceedances(algo, options):
    empty = np.array([])
    r = fit._fit_one_bootstrap(empty, empty, empty.astype(int), fit._ParamLayout(2, NS),
                               algo=algo, ht_solver_options=options)
    d = r["diagnostic"]
    assert not (r["success"] or d.ok or d.raw_success or d.stationarity_ok)
    assert d.n_exc == 0 and d.nll == np.inf and np.isnan(d.kkt_residual)
    assert d.failure_reasons == ("no_exceedances",) and np.isnan(r["alpha"]).all()


# ------------------------------------------------------- the flat line at beta = 1

# draw() arguments. The best fit has beta < 1, but a solver that stops at the first
# stationary point it meets with beta = 1 ends 0.1 to 2.9 above it.
FLAT_LINE = {
    "one_bin_both": (2172, 400, [0.1], 1.16, -0.1, 0.7),
    "three_bins_both": (1071, 200, [0.7, -0.3, 0.8], 1.06, 0.5, 0.4),
    "three_bins_newton": (2138, 400, [0.6, 0.1, 0.4], 1.11, -0.2, 0.3),
    "two_bins_newton": (2156, 800, [0.4, 0.2], 1.25, -0.6, 0.3),
    "one_bin_nelder_mead": (1090, 800, [-0.3], 1.07, 0.3, 0.4),
}
# The best fit has beta = 1.
AT_ONE = {
    "beta_upper": ORACLE["beta_upper"],
    "one_bin": (3, 400, [0.2], 1.4, 0.3, 0.5),
    "three_bins": (5, 600, [0.5, 0.1, 0.3], 1.4, 0.3, 0.5),
}


def multistart(x, y, a, layout, *, lam, penalty_form="centred", scale="single_power"):
    """Lowest penalised objective over L-BFGS-B starts that cover beta near 1."""
    ridge = penalty_form == "ridge"

    def objective(p):
        value = fit._ht_pnll_packed(p, x, y, a, layout, lam=0.0 if ridge else lam,
                                    scale_convention=scale)
        return value + ridge * 0.5 * lam * float(p[:layout.n_alpha] @ p[:layout.n_alpha])

    k = layout.n_alpha
    bounds = [LIMIT] * k + [RANGE, (None, None), (-10, 10)]
    slope = float((x @ y) / (x @ x))
    runs = [minimize(objective, [*[alpha] * k, beta, slope - alpha, np.log(0.5)],
                     method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-13})
            for alpha in (-1.1, 0.0, 1.1) for beta in (0.3, 0.8, 0.97)]
    return min(runs, key=lambda run: run.fun)


@pytest.mark.parametrize("algo", fit.ALGOS)
@pytest.mark.parametrize("name", FLAT_LINE)
def test_descent_from_beta_one_is_found(name, algo):
    x, y, a = cases.draw(*FLAT_LINE[name])
    oracle = profile_oracle(x, y, a)
    r = fit._fit_one_bootstrap(x, y, a, layout_for(a), algo=algo)
    assert oracle["beta"] < 0.99 and r["success"]
    assert r["nll"] == pytest.approx(oracle["nll"], abs=1e-3)
    assert r["beta"] == pytest.approx(oracle["beta"], abs=0.02)
    assert "beta:upper" not in r["diagnostic"].at_bounds


@pytest.mark.parametrize("algo", fit.ALGOS)
@pytest.mark.parametrize("name", AT_ONE)
def test_best_fit_at_beta_one_is_kept(name, algo):
    x, y, a = cases.draw(*AT_ONE[name])
    oracle = profile_oracle(x, y, a)
    r = fit._fit_one_bootstrap(x, y, a, layout_for(a), algo=algo)
    assert oracle["beta"] == 1.0 and r["success"] and r["beta"] > 1 - 1e-7
    assert "beta:upper" in r["diagnostic"].at_bounds
    assert r["nll"] == pytest.approx(oracle["nll"], abs=1e-4)


@pytest.mark.parametrize("algo", fit.ALGOS)
def test_empty_bin_does_not_hide_the_descent(algo):
    """With no penalty the alpha of a bin without data is arbitrary, even at a limit."""
    x, y, a = cases.draw(*FLAT_LINE["one_bin_both"])
    for alpha in (LIMIT[0], 0.0, LIMIT[1]):
        with pytest.MonkeyPatch.context() as patch:
            starts = {"_starting_solution": fit._starting_solution,
                      "_starting_solution_nr": fit._starting_solution_nr}
            for name, original in starts.items():
                def start(*args, _original=original, **kwargs):
                    p = _original(*args, **kwargs)
                    p[1] = alpha
                    return p
                patch.setattr(fit, name, start)
            r = fit._fit_one_bootstrap(x, y, a, fit._ParamLayout(2, NS), algo=algo)
        assert r["success"]
        assert r["nll"] == pytest.approx(profile_oracle(x, y, a)["nll"], abs=1e-3)


@pytest.mark.parametrize("algo, penalty_form", [
    ("newton-raphson", "centred"), ("newton-raphson", "ridge"), ("nelder-mead", "centred")])
@pytest.mark.parametrize("lam", [1e-3, 0.3, 30.0])
@pytest.mark.parametrize("name", ["three_bins_both", "two_bins_newton", "beta_upper"])
def test_penalised_fit_near_beta_one(name, lam, algo, penalty_form):
    x, y, a = cases.draw(*{**FLAT_LINE, **AT_ONE}[name])
    layout = layout_for(a)
    best = multistart(x, y, a, layout, lam=lam, penalty_form=penalty_form)
    r = fit._fit_one_bootstrap(x, y, a, layout, algo=algo, lam=lam, penalty_form=penalty_form)
    assert r["success"] and r["diagnostic"].merit_obj <= best.fun + 1e-3


def test_nelder_mead_descends_from_beta_one_without_a_gradient():
    """delta = 1 and the doubled scale have no gradient test, only the objective."""
    x, y, a = cases.draw(*FLAT_LINE["one_bin_nelder_mead"])
    layout = layout_for(a)

    def objective(p, **options):
        return fit._ht_pnll_packed(p, x, y, a, layout, **options)

    at_one = np.array([-1.2, 1.0, 1.2 + (x @ y) / (x @ x), np.log(0.5)])
    lower, upper = fit._bounds(layout, LIMIT, RANGE)
    for options in ({"delta": 1.0}, {"scale_convention": "legacy_doubled"}):
        value = objective(at_one, **options)
        better = fit._beta_one_descent(
            lambda p: objective(p, **options), at_one, a, layout, lower, upper)
        assert better is not None and objective(better, **options) < value
        assert better[1] < 1.0 and LIMIT[0] <= better[0] <= LIMIT[1]


def test_beta_one_check_applies_only_there_and_inside_the_box():
    x, y, a = cases.draw(*FLAT_LINE["one_bin_both"])
    layout = layout_for(a)
    seen = []

    def objective(p):
        seen.append(p.copy())
        return 0.0

    def check(beta, beta_range):
        seen.clear()
        p = np.array([0.4, beta, 0.1, 0.0])
        return fit._beta_one_descent(objective, p, a, layout,
                                     *fit._bounds(layout, LIMIT, beta_range))

    assert check(0.99, RANGE) is None and not seen
    assert check(1.0, (1.0, 1.0)) is None and len(seen) == 1
    for beta_range in (RANGE, (0.97, 1.0), (-0.5, 1.5)):
        assert check(1.0, beta_range) is None    # no trial is lower
        tried = np.array(seen[1:])               # the first is the point itself
        assert set(np.round(tried[:, 0], 12)) == set(LIMIT)
        np.testing.assert_allclose(tried[:, 0] + tried[:, 2], 0.5)
        assert (tried[:, 1] >= beta_range[0]).all() and (tried[:, 1] <= beta_range[1]).all()
        assert (tried[:, 1] > 1.0).any() == (beta_range[1] > 1.0)


def test_descent_from_beta_one_that_does_not_finish_is_a_failure():
    """Stopping at nr_maxiter after leaving beta = 1 must not look like success."""
    x, y, a = cases.draw(*FLAT_LINE["one_bin_both"])
    full = newton(x, y, a)["diagnostic"]
    for sweeps in range(1, full.nit):
        d = newton(x, y, a, ht_solver_options={"nr_maxiter": sweeps})["diagnostic"]
        assert not d.ok and d.failure_reasons[0] == "maxiter_exceeded"
    assert newton(x, y, a, ht_solver_options={"nr_maxiter": full.nit})["success"]


# ------------------------------------------------------- Nelder-Mead iteration limit


def test_nelder_mead_limit_grows_with_the_parameters():
    def limit(n_params, **options):
        return nm_iteration_limit(HTSolverConfig(**options), n_params)

    assert [limit(n) for n in (4, 6, 7, 11, 15)] == [5000, 5000, 6860, 26620, 67500]
    assert limit(15, nm_maxiter=300) == 300
    assert limit(15, nr_mode="legacy_damped") == 5000
    assert limit(15, nr_mode="legacy_damped", nm_maxiter=300) == 300
    assert nm_iteration_limit(HTSolverConfig.legacy_v011(), 15) == 5000


def test_twelve_bins_need_more_than_5000_iterations():
    """A 12-bin fit that the fixed limit of 5000 stopped short, and its recorded limit."""
    rng = np.random.default_rng(50_016)
    k, n = int(rng.choice([4, 8, 12])), int(rng.choice([60, 150, 400, 1200]))
    a = rng.choice(k, size=n, p=rng.dirichlet(np.full(k, 0.6)))
    alpha = np.clip(rng.normal(0.4, 0.35, k), -1.1, 1.1)
    beta, mu, sigma = rng.uniform(0.8, 1.1), rng.uniform(-0.8, 0.8), rng.uniform(0.2, 1.2)
    x = 1.2 + rng.exponential(size=n)
    y = alpha[a] * x + x**beta * (mu + sigma * rng.standard_normal(n))
    layout = fit._ParamLayout(k, NS)
    capped, default = (fit._fit_one_nelder_mead(x, y, a, layout, lam=1.0, ht_solver_options=o)
                       for o in ({"nm_maxiter": 5000}, None))
    assert k == 12
    assert capped["diagnostic"].failure_reasons == ("maxiter_exceeded",)
    assert capped["diagnostic"].tolerances["nm_maxiter"] == 5000
    assert default["success"] and default["diagnostic"].tolerances["nm_maxiter"] == 67500
    best = newton(x, y, a, layout, lam=1.0)
    assert default["pnll"] == pytest.approx(best["pnll"], abs=1e-4)
