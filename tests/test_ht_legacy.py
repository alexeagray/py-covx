# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Explicit legacy options against results frozen from the v0.1.1 tag.

The penalised fits run on the frozen Laplace-scale exceedances, so marginal
optimiser drift between SciPy versions cannot reach them. On the frozen
versions and platform the match is exact.
"""
import hashlib
import json
import platform
from importlib import metadata

import numpy as np
import pytest

import ht_cases as cases
from py_covx import HTConditional, HTSolverConfig
from py_covx.ht import contour, fit

FROZEN = json.loads(cases.FIXTURE.read_text())
LEGACY = dict(scale_convention="legacy_doubled", ht_solver_options=HTSolverConfig.legacy_v011())
MADE_WITH = FROZEN["provenance"]
EXACT = (platform.platform() == MADE_WITH["platform"]
         and platform.python_version() == MADE_WITH["python"]
         and all(metadata.version(n) == v for n, v in MADE_WITH["packages"].items()))


def decode(value):
    data = [np.nan if v is None else v for v in value["data"]]
    return np.array(data, dtype=value["dtype"]).reshape(value["shape"])


def check(actual, frozen, *, rtol, atol):
    if EXACT:
        np.testing.assert_array_equal(actual, decode(frozen))
    else:
        np.testing.assert_allclose(actual, decode(frozen), rtol=rtol, atol=atol)


def check_state(state, frozen, *, tol):
    for key in ("Alp", "Bet", "Mu", "Sig"):
        check(state[key], frozen[key], rtol=tol, atol=tol)
    for key in ("OptSmth", "CVLackOfFit"):
        check(state[key], frozen[key], rtol=tol, atol=0)
    for key in ("Rsd", "RsdInd"):
        assert len(state[key]) == len(frozen[key])
        for actual, expected in zip(state[key], frozen[key]):
            check(actual, expected, rtol=10 * tol, atol=10 * tol)


def test_fixture_provenance():
    path = cases.ROOT / "reference/inputs/paired.csv"
    assert MADE_WITH["tag"] == "v0.1.1"
    assert hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == MADE_WITH["input_sha256"]
    assert set(FROZEN["paired"]) == set(cases.PAIRED)
    assert set(FROZEN["single_bin"]) == set(cases.SINGLE_BIN)


@pytest.mark.parametrize("name", cases.PAIRED)
def test_paired(name, marginals):
    prep = {k: decode(v) for k, v in FROZEN["paired_exceedances"].items()}
    prep["thr"], prep["nep"] = (decode(FROZEN["paired"][name][k]) for k in ("Thr", "NEP"))
    with cases.frozen_exceedances(prep):
        ht = HTConditional(*marginals, **cases.PAIRED[name], **LEGACY).fit(seed=cases.HT_SEED)
    # Nelder-Mead stops at xatol 1e-4, so its end point depends on rounding.
    check_state(ht._raw, FROZEN["paired"][name],
                tol=1e-3 if name.startswith("nm") else 1e-6)
    points = contour._lock_points_native(
        ht._raw, *marginals, np.array(cases.PERIODS), seed=cases.LOCK_SEED)
    check(points, FROZEN["paired"][name]["lock_points"], rtol=5e-3, atol=0)
    for diagnostic in ht.fit_diagnostics:
        newton = diagnostic.algo == "newton-raphson"
        assert diagnostic.nit > 0 and diagnostic.nr_mode == "legacy_damped"
        assert np.isfinite(diagnostic.kkt_residual) == newton
        assert diagnostic.objective_gradient_consistent != newton


def test_paired_end_to_end(marginals):
    """The same without frozen margins, through the public constructor."""
    ht = HTConditional(*marginals, **LEGACY).fit(seed=cases.HT_SEED)
    frozen = FROZEN["paired"]["centred_nr_cv"]
    for key in ("Alp", "Bet", "Mu", "Sig"):
        check(ht._raw[key], frozen[key], rtol=0.01, atol=0.01)


def test_no_exceedances(marginals):
    """v0.1.1 fell back to the largest penalty and published NaN parameters."""
    ht = HTConditional(*marginals, ht_nep=(1 - 1e-12, 1 - 1e-12), **LEGACY).fit(
        seed=cases.HT_SEED)
    for key, frozen in FROZEN["no_exceedances"].items():
        np.testing.assert_array_equal(ht._raw[key], decode(frozen))
    assert ht.cv_diagnostics[0].status == "no_usable_folds"


@pytest.mark.parametrize("name", cases.SINGLE_BIN)
def test_single_bin(name):
    frozen = FROZEN["single_bin"][name]
    x, y, a = cases.draw(*cases.SINGLE_BIN[name])
    if EXACT:
        assert hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest() == frozen["x_y_sha256"]
    marginals = cases.single_bin_marginals()
    with cases.frozen_exceedances(cases.prepared(x, y, a)):
        state = fit.fit_native(
            *marginals, ht_nep=(0.8, 0.8), non_stationary=(True, False, False, False),
            n_boot=1, algo="newton-raphson", **LEGACY)
    check_state(state, frozen, tol=1e-6)
    diagnostic = state["FitDiagnostics"][0]
    assert diagnostic.raw_success is frozen["success"] is True
    assert diagnostic.nll == pytest.approx(frozen["nll"], rel=1e-9)
    points = contour._lock_points_native(
        state, *marginals, np.array(cases.PERIODS), seed=cases.LOCK_SEED)
    check(points, frozen["lock_points"], rtol=5e-3, atol=0)
