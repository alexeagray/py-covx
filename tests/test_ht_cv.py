# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Penalty selection: scoring, fold gating and reuse across replicates."""
from types import SimpleNamespace

import numpy as np
import pytest

import ht_cases as cases
from py_covx import HTSolverConfig
from py_covx.ht import fit

NS = (True, False, False, False)
LAYOUT = fit._ParamLayout(3, NS)
X, Y, A = cases.draw(41, 240, [0.2, 0.5, 0.8], 0.3, 0.4, 0.6)
GRID = np.array([0.01, 1.0, 100.0])
ALGOS = list(fit.ALGOS)
STRICT, RELAXED = HTSolverConfig(), HTSolverConfig(cv_require_success=False)
LEGACY = HTSolverConfig.legacy_v011()


def select(algo, x=X, y=Y, a=A, *, grid=GRID, folds=3, **options):
    return fit._select_lambda_cv(x, y, a, LAYOUT, lambda_grid=grid, n_cv_folds=folds,
                                 cv_seed=0, algo=algo, **options)


def fail_folds(monkeypatch, lams, *, n_full=X.size, nll=None):
    """Mark fold fits at ``lams`` unconverged, keeping their finite parameters."""
    original = fit._fit_one_bootstrap

    def patched(x_exc, *args, **kwargs):
        result = original(x_exc, *args, **kwargs)
        if x_exc.size < n_full and kwargs["lam"] in lams:
            result = {**result, "success": False}
            if nll is not None:
                result["nll"] = nll
        return result

    monkeypatch.setattr(fit, "_fit_one_bootstrap", patched)


def run(algo, options, *, n_boot=3, prep=None, **kwargs):
    """``fit_native`` on synthetic exceedances, no marginals involved."""
    prep = prep or cases.prepared(X, Y, A, n_boot=n_boot)
    with cases.frozen_exceedances(prep):
        return fit.fit_native(
            SimpleNamespace(n_bins=3), None, ht_nep=(0.8, 0.8), non_stationary=NS,
            n_boot=n_boot, algo=algo, lambda_grid=GRID, n_cv_folds=3,
            ht_solver_options=options, **{"lam": None, **kwargs})


# ------------------------------------------------------- one selection


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("scale", ["single_power", "legacy_doubled"])
def test_scores_are_the_unpenalised_held_out_likelihood(algo, scale):
    lam, lof, diagnostic = select(algo, scale_convention=scale)
    fold = np.random.default_rng(0).integers(0, 3, size=X.size)
    expected = np.zeros(GRID.size)
    for i in range(3):
        train, held = fold != i, fold == i
        for j, value in enumerate(GRID):
            r = fit._fit_one_bootstrap(X[train], Y[train], A[train], LAYOUT, algo=algo,
                                       lam=value, scale_convention=scale)
            power = 1 if scale == "single_power" else 2
            s = r["sigma"] * X[held] ** (power * r["beta"])
            z = (Y[held] - r["alpha"][A[held]] * X[held] - r["mu"] * X[held] ** r["beta"]) / s
            expected[j] += np.sum(0.5 * np.log(2 * np.pi) + np.log(s) + z**2 / 2)
    np.testing.assert_allclose(lof, expected, rtol=1e-10)
    assert lam == GRID[np.argmin(expected)] == diagnostic.selected_lambda
    assert (diagnostic.status, diagnostic.scale_convention) == ("ok", scale)
    assert (diagnostic.n_folds, diagnostic.n_usable_folds, diagnostic.fold_solves) == (3, 3, 9)
    assert diagnostic.fold_failed_selected == diagnostic.fold_failed_other == 0
    assert diagnostic.lack_of_fit == tuple(lof) and diagnostic.lambda_grid == tuple(GRID)


@pytest.mark.parametrize("algo", ALGOS)
def test_singleton_grid(algo):
    lam, lof, diagnostic = select(algo, grid=[7.0])
    assert lam == 7.0 and list(lof) == [0.0]
    assert diagnostic.status == "singleton_grid" and diagnostic.fold_solves == 0


@pytest.mark.parametrize("algo", ALGOS)
def test_failed_unselected_candidate(algo, monkeypatch):
    fail_folds(monkeypatch, {GRID[0]})
    lam, lof, diagnostic = select(algo)
    assert lof[0] == np.inf and np.isfinite(lof[1:]).all() and lam in GRID[1:]
    assert diagnostic.status == "partial_fold_failures"
    assert (diagnostic.fold_failed_selected, diagnostic.fold_failed_other) == (0, 3)


@pytest.mark.parametrize("algo", ALGOS)
def test_all_failed_depends_on_gating(algo, monkeypatch):
    """``all_failed`` means no finite summed score is left after gating."""
    _, plain, _ = select(algo)
    fail_folds(monkeypatch, set(GRID))
    lam, lof, diagnostic = select(algo, ht_solver_options=STRICT)
    assert np.isnan(lam) and np.isnan(diagnostic.selected_lambda) and (lof == np.inf).all()
    assert (diagnostic.status, diagnostic.fold_failed_selected) == ("all_failed", 9)
    lam, lof, diagnostic = select(algo, ht_solver_options=RELAXED)
    np.testing.assert_array_equal(lof, plain)
    assert lam == GRID[np.argmin(plain)] and diagnostic.status == "partial_fold_failures"
    assert (diagnostic.fold_failed_selected, diagnostic.fold_failed_other) == (3, 6)


@pytest.mark.parametrize("algo", ALGOS)
def test_relaxed_gating_still_drops_non_finite_folds(algo, monkeypatch):
    fail_folds(monkeypatch, set(GRID), nll=np.inf)
    lam, _, diagnostic = select(algo, ht_solver_options=RELAXED)
    assert np.isnan(lam) and diagnostic.status == "all_failed"
    lam, _, diagnostic = select(algo, ht_solver_options=LEGACY)
    assert lam == GRID.max() == diagnostic.selected_lambda and diagnostic.status == "all_failed"


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("n", [0, 1])
def test_no_usable_folds(algo, n):
    for options, expected in ((STRICT, np.nan), (RELAXED, np.nan), (LEGACY, GRID.max())):
        lam, lof, diagnostic = select(algo, X[:n], Y[:n], A[:n], ht_solver_options=options)
        np.testing.assert_equal(lam, expected)
        assert np.isnan(lof).all() and diagnostic.status == "no_usable_folds"
        assert diagnostic.n_usable_folds == diagnostic.fold_solves == 0


# ------------------------------------------------------- reuse across replicates


@pytest.mark.parametrize("algo", ALGOS)
def test_once_mode_reuses_an_accepted_penalty(algo):
    state = run(algo, STRICT)
    assert state["SolveOk"].all() and np.unique(state["OptSmth"]).size == 1
    assert [d.status for d in state["CVDiagnostics"]] == [
        "ok", "reused_from_replicate_0", "reused_from_replicate_0"]
    assert [d.reused_from_replicate for d in state["CVDiagnostics"]] == [None, 0, 0]
    assert np.isnan(state["CVLackOfFit"][:, 1:]).all()


@pytest.mark.parametrize("algo", ALGOS)
def test_once_mode_failed_other_under_strict_gating(algo, monkeypatch):
    fail_folds(monkeypatch, {GRID[0]})
    state = run(algo, STRICT)
    assert np.isfinite(state["OptSmth"]).all() and np.unique(state["OptSmth"]).size == 1
    assert state["FinalOk"].all() and not state["SolveOk"].any()
    assert state["ReplicateFailureReasons"] == [("cv_failed_other",)] * 3
    assert [d.fold_failed_other for d in state["CVDiagnostics"]] == [3, 3, 3]
    assert np.isnan(state["Bet"]).all()
    # The final fits still ran, and their terminal points are kept.
    assert all(d.ok and np.isfinite(d.beta_term) for d in state["FitDiagnostics"])


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("lams", [{GRID[0]}, set(GRID)], ids=["one", "all"])
def test_once_mode_reuse_under_relaxed_gating(algo, lams, monkeypatch):
    """Finite fold failures are counted, and invalidate no replicate."""
    plain = run(algo, STRICT)
    fail_folds(monkeypatch, lams)
    state = run(algo, RELAXED)
    assert state["SolveOk"].all() and state["ReplicateFailureReasons"] == [()] * 3
    for key in ("OptSmth", "Alp", "Bet", "Mu", "Sig", "CVLackOfFit"):
        np.testing.assert_array_equal(state[key], plain[key])
    for d in state["CVDiagnostics"]:
        assert d.fold_failed_selected + d.fold_failed_other == 3 * len(lams)
    assert [d.status for d in state["CVDiagnostics"]][1:] == ["reused_from_replicate_0"] * 2


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("options", [STRICT, RELAXED], ids=["strict", "relaxed"])
def test_once_mode_without_a_reusable_penalty(algo, options, monkeypatch):
    fail_folds(monkeypatch, set(GRID), nll=np.inf)
    calls = []
    original = fit._select_lambda_cv
    monkeypatch.setattr(fit, "_select_lambda_cv",
                        lambda *a, **k: calls.append(1) or original(*a, **k))
    state = run(algo, options)
    assert len(calls) == 1  # never repeated on a later replicate
    assert np.isnan(state["OptSmth"]).all() and not state["FinalOk"].any()
    assert state["ReplicateFailureReasons"] == [
        ("cv_failed_selected",), ("no_reusable_cv_penalty",), ("no_reusable_cv_penalty",)]
    assert [d.status for d in state["CVDiagnostics"]] == [
        "all_failed", "no_reusable_cv_penalty", "no_reusable_cv_penalty"]
    assert state["CVDiagnostics"][2].reused_from_replicate == 0


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("scale", ["single_power", "legacy_doubled"])
def test_relaxed_gating_keeps_the_final_check(algo, scale):
    """Both solvers withhold an unconverged final fit; only Newton uses the gradient."""
    budget = {"cv_require_success": False, "nr_maxiter": 1, "nm_maxiter": 5}
    state = run(algo, HTSolverConfig(**budget), scale_convention=scale)
    assert np.isfinite(state["OptSmth"]).all()
    assert not state["FinalOk"].any() and not state["SolveOk"].any()
    assert all("maxiter_exceeded" in r for r in state["ReplicateFailureReasons"])
    accepted = run(algo, RELAXED, scale_convention=scale)
    assert accepted["SolveOk"].all()
    for d in accepted["FitDiagnostics"]:
        if algo == "newton-raphson":
            assert d.stationarity_ok
        elif scale == "legacy_doubled":
            assert np.isnan(d.kkt_residual) and not d.stationarity_ok


# ------------------------------------------------------- isolation


BROKEN = {
    "empty": ("no_exceedances", 0),
    "nan_associated": ("invalid_exceedances", X.size),
    "non_positive_conditioning": ("invalid_exceedances", X.size),
}


def broken_prep(kind, replicate, n_boot=3):
    prep = cases.prepared(X, Y, A, n_boot=n_boot)
    # Distinct replicates, so a mix-up between them would show.
    prep["Y"] = prep["Y"] + 0.01 * np.arange(n_boot)
    if kind == "empty":
        prep["exc_mask"][:, replicate] = False
    elif kind == "nan_associated":
        prep["Y"][3, replicate] = np.nan
    elif kind == "non_positive_conditioning":
        prep["X"][3, replicate] = -0.5
    return prep


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("kind", BROKEN)
@pytest.mark.parametrize("cv", [{"lam": 1.0}, {"cv_mode": "once"}, {"cv_mode": "per_replicate"}],
                         ids=["fixed", "once", "per_replicate"])
def test_one_failed_replicate_leaves_the_others_unchanged(algo, kind, cv):
    good = run(algo, STRICT, prep=broken_prep(None, 1), **cv)
    state = run(algo, STRICT, prep=broken_prep(kind, 1), **cv)
    reason, n_exc = BROKEN[kind]
    assert list(state["SolveOk"]) == [True, False, True]
    assert state["ReplicateFailureReasons"][0] == state["ReplicateFailureReasons"][2] == ()
    assert state["ReplicateFailureReasons"][1][0] == reason
    failed = state["FitDiagnostics"][1]
    assert failed.n_exc == n_exc and failed.nll == np.inf and np.isnan(failed.kkt_residual)
    for key in ("Alp", "Bet", "Mu", "Sig"):
        assert np.isnan(state[key][..., 1]).all()
        np.testing.assert_array_equal(state[key][..., [0, 2]], good[key][..., [0, 2]])
    for i in (0, 2):
        np.testing.assert_array_equal(state["Rsd"][i], good["Rsd"][i])
        np.testing.assert_array_equal(state["RsdInd"][i], A)
    assert state["Rsd"][1].shape == state["RsdInd"][1].shape == (0,)
    assert state["Rsd"][1].dtype == float and state["RsdInd"][1].dtype == int


@pytest.mark.parametrize("algo", ALGOS)
def test_failed_first_replicate(algo):
    """It takes the others down only when they need its penalty."""
    prep = broken_prep("empty", 0)
    state = run(algo, STRICT, prep=prep, cv_mode="once")
    assert not state["SolveOk"].any()
    assert state["ReplicateFailureReasons"] == [
        ("no_exceedances", "no_usable_folds"),
        ("no_reusable_cv_penalty",), ("no_reusable_cv_penalty",)]
    state = run(algo, STRICT, prep=prep, cv_mode="per_replicate")
    assert list(state["SolveOk"]) == [False, True, True]


@pytest.mark.parametrize("algo", ALGOS)
def test_per_replicate_cv_failure_is_isolated(algo, monkeypatch):
    original, seen = fit._select_lambda_cv, []

    def second_fails(*args, **kwargs):
        lam, lof, d = original(*args, **kwargs)
        seen.append(kwargs["cv_seed"])
        if len(seen) == 2:
            from dataclasses import replace
            d = replace(d, status="partial_fold_failures", fold_failed_other=1)
        return lam, lof, d

    monkeypatch.setattr(fit, "_select_lambda_cv", second_fails)
    state = run(algo, STRICT, cv_mode="per_replicate")
    assert seen == [0, 1, 2]
    assert list(state["SolveOk"]) == [True, False, True] and state["FinalOk"].all()
    assert state["ReplicateFailureReasons"] == [(), ("cv_failed_other",), ()]
    assert np.isnan(state["Sig"][0, 0, 1]) and state["Rsd"][1].size == 0


def test_legacy_mode_publishes_failed_replicates():
    options = HTSolverConfig(nr_mode="legacy_damped", nr_maxiter=2, cv_require_success=False)
    state = run("newton-raphson", options)
    assert not state["FinalOk"].any() and np.isfinite(state["Bet"]).all()
    assert all(r.size == X.size for r in state["Rsd"])


def test_unknown_cv_mode():
    with pytest.raises(ValueError, match="cv_mode"):
        run("newton-raphson", STRICT, cv_mode="twice", lam=1.0)


@pytest.mark.parametrize("seed, sigma", [(2, 0.1963), (3, 0.1951), (6, 0.1956), (11, 0.1962)])
def test_summed_loss_near_zero_does_not_withhold_the_model(seed, sigma):
    """Fold losses cross zero here. The old gradient scale failed a fold of each."""
    x, y, a = cases.draw(seed, 1200, [0.2, 0.4, 0.6, 0.8], 0.3, 0.4, sigma)
    marginal = SimpleNamespace(n_bins=4, n_boot=1)
    with cases.frozen_exceedances(cases.prepared(x, y, a)):
        state = fit.fit_native(marginal, marginal, ht_nep=(0.7, 0.8), non_stationary=NS,
                               n_boot=1, lam=None, algo="newton-raphson")
    d = state["CVDiagnostics"][0]
    assert d.status == "ok" and d.fold_solves == 100
    assert d.fold_failed_selected == d.fold_failed_other == 0
    assert state["SolveOk"].all() and state["ReplicateFailureReasons"] == [()]
