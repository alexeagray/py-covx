# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""``HTConditional`` records, caches, failure guards and predictions."""
import copy
from importlib.util import find_spec

import numpy as np
import pytest

import ht_cases as cases
from py_covx import HTConditional, HTSolverConfig, htdns_contour
from py_covx.ht import contour, fit
from py_covx.ht.simulate import simulate_is

SMALL = dict(n_sml=800, n_grd=20)
HAS_MATPLOTLIB = find_spec("matplotlib") is not None
PARAMETERS = ("Alp", "Bet", "Mu", "Sig")
# One sweep is never enough here, so every replicate fails.
STARVED = {"nr_maxiter": 1}


def model(marginals, **options):
    return HTConditional(*marginals, **{"lam": 1.0, **options}).fit(seed=cases.HT_SEED)


def lock_points(ht):
    return contour._lock_points_native(ht._raw, ht.mrg_x, ht.mrg_y, np.array(cases.PERIODS))


# ------------------------------------------------------- records


@pytest.mark.parametrize("options", [{"lam": None}, {}, {"algo": "nelder-mead"}])
def test_records(marginals, options):
    ht = model(marginals, **options)
    raw = ht._raw
    assert ht.solve_ok.all() and ht.final_ok.all()
    for name, key in (("solve_ok", "SolveOk"), ("final_ok", "FinalOk"), ("nll", "NLL"),
                      ("pnll", "PNLL"), ("fit_diagnostics", "FitDiagnostics"),
                      ("cv_diagnostics", "CVDiagnostics"),
                      ("replicate_failure_reasons", "ReplicateFailureReasons")):
        assert getattr(ht, name) is raw[key] and len(raw[key]) == 3
        with pytest.raises(AttributeError):
            setattr(ht, name, None)
        with pytest.raises(RuntimeError, match="not been fitted"):
            getattr(HTConditional(*marginals), name)
    assert (raw["ScaleConvention"], raw["PenaltyForm"], raw["SolverConfig"]) == (
        "single_power", "centred", HTSolverConfig())
    assert ht.scale_convention == "single_power" and ht.ht_solver_options == HTSolverConfig()
    for i, d in enumerate(ht.fit_diagnostics):
        assert (d.nll, d.pnll) == (ht.nll[i], ht.pnll[i])
        assert d.kkt_residual == raw["KKTResidual"][i] and d.lam == raw["OptSmth"][i]
    assert all((d is None) == ("lam" not in options) for d in ht.cv_diagnostics)


def test_from_timeseries_forwards_options(record):
    ht = HTConditional.from_timeseries(
        record["hs"], record["tp"], "months", scale_convention="legacy_doubled",
        ht_solver_options={"gtol": 1e-5}, penalty_form="ridge")
    assert ht.last_contour is None and ht.penalty_form == "ridge"
    assert ht.scale_convention == "legacy_doubled" and ht.ht_solver_options.gtol == 1e-5


# ------------------------------------------------------- failure guards


def test_quarantine_and_guards(marginals):
    ht = model(marginals, ht_solver_options=STARVED)
    assert not ht.solve_ok.any()
    for values in (ht.alpha, ht.beta, ht.mu, ht.sigma):
        assert np.isnan(values).all()
    assert all(r.shape == i.shape == (0,) for r, i in zip(ht.residuals, ht._raw["RsdInd"]))
    assert all(np.isfinite(d.beta_term) for d in ht.fit_diagnostics)

    # A contour from elsewhere must not be served for a failed fit.
    good = model(marginals).contour([100.0], **SMALL)
    ht._last_contour = good
    x, y = marginals
    calls = {
        "simulate": lambda: ht.simulate(800),
        "simulate_is": lambda: simulate_is(ht._raw, x, y, n_rls=100),
        "lock_points": lambda: lock_points(ht),
        "htdns_contour": lambda: htdns_contour(ht, x, y, return_periods=[100.0], **SMALL),
        "contour": lambda: ht.contour([100.0], **SMALL),
        "design_conditions": lambda: ht.design_conditions([100.0]),
        "associated_value": lambda: ht.associated_value(100.0),
    }
    for name, call in calls.items():
        with pytest.raises(ValueError, match="replicate 0: maxiter_exceeded") as error:
            call()
        assert "replicate 2" in str(error.value), name


def test_plot_guard(marginals):
    pytest.importorskip("matplotlib").use("Agg")
    ht = model(marginals)
    result = ht.contour([100.0], **SMALL)
    ht.plot_contours_with_peaks()
    ht.ht_solver_options = HTSolverConfig(**STARVED)
    ht.fit(seed=cases.HT_SEED)
    ht._last_contour = result
    for options in ({}, {"contour_result": result}):
        with pytest.raises(ValueError, match="cannot plot contours"):
            ht.plot_contours_with_peaks(**options)


def test_one_failed_replicate_is_named(marginals):
    ht = model(marginals)
    ht._raw["SolveOk"][1] = False
    ht._raw["ReplicateFailureReasons"][1] = ("cv_failed_other",)
    with pytest.raises(ValueError, match=r"1 of 3 .*\(replicate 1: cv_failed_other\)"):
        ht.design_conditions([100.0])


@pytest.mark.parametrize("refit", ["fit", "fit_ht"])
def test_refit_clears_the_contour(marginals, refit):
    ht = model(marginals)
    ht.contour([100.0], **SMALL)
    assert ht.last_contour is not None
    getattr(ht, refit)(seed=cases.HT_SEED + 1)
    assert ht.last_contour is None
    # Then a failing refit after another contour: no stale table.
    ht.contour([100.0], **SMALL)
    ht.ht_solver_options = HTSolverConfig(**STARVED)
    getattr(ht, refit)(seed=cases.HT_SEED)
    assert ht.last_contour is None
    with pytest.raises(ValueError, match="design conditions"):
        ht.design_conditions([100.0])


# ------------------------------------------------------- results of an earlier fit


@pytest.fixture
def contoured(marginals):
    """A fitted model with a cached contour and marginals of its own to refit."""
    ht = model(copy.deepcopy(marginals))
    ht.contour([100.0], **SMALL)
    return ht


def refit_marginals(ht, **options):
    return ht.fit_marginals(**{"n_boot": 3, "n_cv_folds": 2, "seed": cases.FIT_SEED, **options})


def assert_no_results(ht, match):
    """Nothing from an earlier fit can be read, cached or computed again."""
    assert ht.last_contour is None
    calls = [
        lambda: ht.simulate(800), lambda: ht.contour([100.0], **SMALL),
        lambda: ht.design_conditions([100.0]), lambda: ht.associated_value(100.0),
        *plots_of(ht),
        *(lambda name=name: getattr(ht, name) for name in (
            "alpha", "beta", "mu", "sigma", "residuals", "threshold", "nep", "solve_ok",
            "final_ok", "nll", "pnll", "fit_diagnostics", "cv_diagnostics",
            "replicate_failure_reasons")),
    ]
    for call in calls:
        with pytest.raises(RuntimeError, match=match):
            call()


def assert_works(ht):
    assert ht.fit_ht(seed=cases.HT_SEED).solve_ok.all()
    assert np.isfinite(ht.design_conditions([100.0], **SMALL).iloc[-1, 2:4].astype(float)).all()


def plots_of(ht):
    """The plots of conditional results, or nothing without matplotlib."""
    if not HAS_MATPLOTLIB:
        return ()
    return ht.plot_contours_with_peaks, ht.plot_standard_scatter, ht.plot_parameter_distributions


NOT_FITTED = "not been fitted|must be fitted|must be called before"


@pytest.mark.parametrize("refit", ["fit", "fit_ht"])
@pytest.mark.parametrize("failure", ["validation", "solver", "pairing"])
def test_failed_refit_leaves_no_earlier_result(contoured, refit, failure, monkeypatch):
    ht = contoured
    with monkeypatch.context() as patch:
        if failure == "validation":
            patch.setattr(ht, "lam", -1.0)
        elif failure == "solver":
            patch.setattr(fit, "prepare_exceedances", lambda *a, **k: 1 / 0)
        else:
            patch.setattr(ht.mrg_y, "n_boot", 7)
        with pytest.raises((ValueError, ZeroDivisionError)):
            getattr(ht, refit)(seed=cases.HT_SEED)
        assert_no_results(ht, NOT_FITTED)
    assert_works(ht)


@pytest.mark.parametrize("n_boot", [3, 2, 5])
def test_new_marginals_need_a_new_conditional_fit(contoured, n_boot):
    refit_marginals(contoured, n_boot=n_boot)
    assert_no_results(contoured, NOT_FITTED)
    assert_works(contoured)
    assert contoured.beta.shape[-1] == contoured.n_boot == n_boot


@pytest.mark.parametrize("side", ["mrg_x", "mrg_y"])
def test_failed_marginal_refit_blocks_the_model(contoured, side, monkeypatch):
    """Same seed and n_boot: a half-new pair would pass every other check."""
    ht = contoured

    def fail_part_way(**kwargs):
        marginal = getattr(ht, side)
        marginal.nep = marginal.nep.copy()
        raise ZeroDivisionError

    with monkeypatch.context() as patch:
        patch.setattr(getattr(ht, side), "fit", fail_part_way)
        with pytest.raises(ZeroDivisionError):
            refit_marginals(ht, nep_range=(0.75, 0.85))
    assert_no_results(ht, "fit_marginals|" + NOT_FITTED)
    for call in (ht.fit, ht.fit_ht, lambda: ht.return_value_conditioning(100.0),
                 *([ht.plot_return_values] if HAS_MATPLOTLIB else [])):
        with pytest.raises(RuntimeError, match="fit_marginals"):
            call()
    refit_marginals(ht)
    assert_works(ht)


@pytest.mark.parametrize("bad", [
    {"lambda_grid": []}, {"n_boot": 0}, {"nep_range": (0.9, 0.7)}, {"nep_range": (0.7, 1.5)},
    {"gp_solver": "unknown"}])
def test_rejected_marginal_options_clear_only_the_conditional_fit(contoured, bad):
    with pytest.raises(ValueError):
        refit_marginals(contoured, **bad)
    assert_no_results(contoured, NOT_FITTED)
    assert_works(contoured)    # the marginals themselves were not touched


@pytest.mark.parametrize("side", ["mrg_x", "mrg_y"])
@pytest.mark.parametrize("n_boot", [3, 5])
def test_marginal_refitted_directly(contoured, side, n_boot):
    ht = contoured
    getattr(ht, side).fit(nep_range=(0.75, 0.85), n_boot=n_boot, n_cv_folds=2,
                          seed=cases.FIT_SEED, gp_solver="powell")
    assert_no_results(ht, "marginals changed")
    if n_boot == 3:
        assert_works(ht)
    else:
        with pytest.raises(ValueError, match="n_boot mismatch"):
            ht.fit()


def test_contour_rejects_other_marginals(contoured, marginals):
    x, y = contoured.mrg_x, contoured.mrg_y
    same = htdns_contour(contoured, *marginals, return_periods=[100.0], **SMALL)
    np.testing.assert_array_equal(same.lock_points, contoured.last_contour.lock_points)
    with pytest.raises(ValueError, match="not the marginals"):
        htdns_contour(contoured, y, x, return_periods=[100.0], **SMALL)


def test_legacy_mode_does_not_block_predictions(marginals):
    options = HTSolverConfig(nr_mode="legacy_damped", nr_maxiter=2, cv_require_success=False)
    ht = model(marginals, ht_solver_options=options)
    assert not ht.solve_ok.all() and np.isfinite(ht.beta).all()
    assert np.isfinite(ht.design_conditions([100.0], **SMALL).iloc[-1, 2:4].astype(float)).all()


# ------------------------------------------------------- residuals and predictions


@pytest.mark.parametrize("algo", fit.ALGOS)
@pytest.mark.parametrize("scale", ["single_power", "legacy_doubled"])
@pytest.mark.parametrize("beta, mu", [(0.4, 0.8), (-0.3, 0.5), (0.0, -0.6)])
def test_residual_round_trip(algo, scale, beta, mu):
    x, y, a = cases.draw(51, 400, [0.3, 0.7], beta, mu, 0.6)
    r = fit._fit_one_bootstrap(x, y, a, fit._ParamLayout(2, (True, False, False, False)),
                               algo=algo, scale_convention=scale)
    assert r["success"]
    back = r["alpha"][a] * x + x ** r["beta"] * (r["mu"] + r["sigma"] * r["residuals"])
    np.testing.assert_allclose(back, y, rtol=0, atol=1e-12)


def test_round_trip_at_exactly_zero_beta():
    x, y, a = cases.draw(51, 50, [0.3], 0.0, 0.5, 0.6)
    layout = fit._ParamLayout(1, (True, False, False, False))
    z = fit._residuals_from_fit(np.array([0.3]), 0.0, 0.5, 0.6, x, y, a, layout)
    np.testing.assert_allclose(0.3 * x + 0.5 + 0.6 * z, y, atol=1e-14)


def test_predictions_ignore_the_convention_label(marginals):
    """Same parameters and residuals: same simulation, lock points, contour, envelope."""
    plt = pytest.importorskip("matplotlib.pyplot")
    ht = model(marginals)
    results = []
    for label in ("single_power", "legacy_doubled"):
        ht._raw["ScaleConvention"] = ht.scale_convention = label
        c = ht.contour([100.0], **SMALL)
        fig = ht.plot_standard_scatter()
        lines = [line.get_ydata() for ax in fig.axes for line in ax.lines]
        plt.close(fig)
        results.append([c.simulation.org, c.lock_points, *(b[0] for b in c.contours), *lines])
    for one, two in zip(*results, strict=True):
        np.testing.assert_array_equal(one, two)


@pytest.mark.parametrize("penalty_form", ["centred", "ridge"])
def test_fixed_penalty_newton_ignores_the_convention(marginals, penalty_form):
    one, two = (model(marginals, scale_convention=s, penalty_form=penalty_form)
                for s in ("single_power", "legacy_doubled"))
    for key in PARAMETERS:
        np.testing.assert_array_equal(one._raw[key], two._raw[key])
    for a, b in zip(one.residuals, two.residuals):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(lock_points(one), lock_points(two))
    assert (one.nll != two.nll).all()
    assert not any(d.objective_gradient_consistent for d in two.fit_diagnostics)


def test_cross_validated_newton_follows_the_convention(marginals):
    one, two = (model(marginals, lam=None, scale_convention=s)
                for s in ("single_power", "legacy_doubled"))
    assert (one._raw["CVLackOfFit"][:, 0] != two._raw["CVLackOfFit"][:, 0]).all()


def test_nelder_mead_tail_moves_to_the_consistent_fit():
    """The 95% quantile at x = 12, against Newton and, on average, the truth."""
    truth = (0.3, 0.4, 0.8, 0.8)
    layout = fit._ParamLayout(1, (True, False, False, False))

    def p95(alpha, beta, mu, sigma, z):
        return float(np.squeeze(alpha)) * 12 + 12**beta * (mu + sigma * z)

    errors = {"newton": [], "single_power": [], "legacy_doubled": []}
    for seed in range(723, 735):
        x, y, a = cases.draw(seed, 3000, *truth)
        fits = {"newton": fit._fit_one_newton_raphson(x, y, a, layout)}
        for scale in ("single_power", "legacy_doubled"):
            fits[scale] = fit._fit_one_nelder_mead(x, y, a, layout, scale_convention=scale)
        for name, r in fits.items():
            args = [r[k] for k in ("alpha", "beta", "mu", "sigma")]
            errors[name].append([p95(*args, z) - p95(*truth, 1.6449)
                                 for z in (1.6449, np.quantile(r["residuals"], 0.95))])
    single, doubled, newton = (np.array(errors[k]) for k in (
        "single_power", "legacy_doubled", "newton"))
    np.testing.assert_allclose(single, newton, atol=0.02)
    assert (np.abs(doubled - newton) > 0.2).all()
    # Columns: Gaussian quantile, empirical residual quantile.
    assert (np.abs(single.mean(axis=0)) < 0.5 * np.abs(doubled.mean(axis=0))).all(), (
        single.mean(axis=0), doubled.mean(axis=0))
