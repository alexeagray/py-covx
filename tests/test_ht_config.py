# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Solver options, diagnostic records and public defaults."""
import dataclasses
import inspect

import pytest

import py_covx
import py_covx.ht
from py_covx import HTConditional, HTCVDiagnostic, HTFitDiagnostic, HTSolverConfig
from py_covx.ht import fit
from py_covx.ht._solver_config import resolve_ht_solver_options


def test_public_names():
    for name in ("HTSolverConfig", "HTFitDiagnostic", "HTCVDiagnostic", "HTScaleConvention",
                 "SCALE_CONVENTIONS", "DEFAULT_SCALE_CONVENTION"):
        assert name in py_covx.__all__ and name in py_covx.ht.__all__
        assert getattr(py_covx, name) is getattr(py_covx.ht, name)
    assert py_covx.DEFAULT_SCALE_CONVENTION == "single_power"
    assert py_covx.SCALE_CONVENTIONS == ("single_power", "legacy_doubled")


def test_config_defaults_and_legacy():
    config = HTSolverConfig()
    assert dataclasses.asdict(config) == {
        "nr_mode": "robust", "gtol": 1e-6, "xtol": 1e-8, "ftol": 1e-10,
        "nr_maxiter": 1000, "max_backtracks": 30, "armijo_c1": 1e-4, "pd_tol": 1e-10,
        "nr_tol": 1e-2, "dlt0_alphamu": 0.2, "dlt0_betasigma": 0.01,
        "nm_maxiter": None, "nm_xatol": 1e-4, "nm_fatol": 1e-5, "cv_require_success": True}
    legacy = HTSolverConfig.legacy_v011()
    assert legacy == HTSolverConfig(
        nr_mode="legacy_damped", nr_tol=1e-2, dlt0_alphamu=0.2, dlt0_betasigma=0.01,
        nr_maxiter=1000, cv_require_success=False)


@pytest.mark.parametrize("record", [HTSolverConfig, HTFitDiagnostic, HTCVDiagnostic])
def test_records_are_frozen(record):
    assert record.__dataclass_params__.frozen
    with pytest.raises(dataclasses.FrozenInstanceError):
        HTSolverConfig().gtol = 1.0


@pytest.mark.parametrize("bad", [
    {"unknown": 1}, {"nr_mode": "fast"}, {"nr_mode": None}, {"nr_mode": ["robust"]},
    {"gtol": 0.0}, {"gtol": -1e-6}, {"gtol": float("nan")}, {"gtol": True}, {"gtol": "x"},
    {"xtol": 0}, {"ftol": float("inf")}, {"pd_tol": 0}, {"armijo_c1": 1.0},
    {"nr_maxiter": 0}, {"nr_maxiter": 10.0}, {"nr_maxiter": True}, {"nm_maxiter": -1},
    {"max_backtracks": 0}, {"nr_tol": 0}, {"dlt0_alphamu": 0}, {"dlt0_betasigma": -0.01},
    {"nm_xatol": 0}, {"nm_fatol": 0},
    {"cv_require_success": 1}, {"cv_require_success": "yes"}, {"cv_require_success": None},
])
def test_invalid_options(bad):
    with pytest.raises(ValueError):
        resolve_ht_solver_options(bad)


def test_option_forms(marginals):
    assert resolve_ht_solver_options(None) == HTSolverConfig()
    assert resolve_ht_solver_options({"gtol": 1e-5}).gtol == 1e-5
    with pytest.raises(ValueError, match="mapping"):
        resolve_ht_solver_options("robust")
    with pytest.raises(ValueError):
        HTConditional(*marginals, ht_solver_options={"nr_mode": "fast"})
    with pytest.raises(ValueError, match="scale_convention"):
        HTConditional(*marginals, scale_convention="doubled")


def test_public_and_low_level_defaults():
    def defaults(function):
        return {k: p.default for k, p in inspect.signature(function).parameters.items()}

    shared = {"penalty_form": "centred", "scale_convention": "single_power",
              "ht_solver_options": None}
    for function in (HTConditional.__init__, HTConditional.from_timeseries):
        assert defaults(function).items() >= {
            **shared, "algo": "newton-raphson", "lam": None}.items()
    for function in (fit.fit_native, fit._fit_one_bootstrap):
        assert defaults(function).items() >= {
            **shared, "algo": "nelder-mead", "lam": 0.0}.items()
    assert defaults(fit._fit_one_newton_raphson).items() >= {**shared, "lam": 0.0}.items()
    for function in (fit._ht_pnll_packed, fit._fit_one_nelder_mead):
        assert defaults(function).items() >= {
            "lam": 0.0, "scale_convention": "single_power"}.items()


def test_legacy_scale_keeps_centred_penalty(marginals):
    ht = HTConditional(*marginals, scale_convention="legacy_doubled")
    assert ht.penalty_form == "centred" and ht.ht_solver_options == HTSolverConfig()
