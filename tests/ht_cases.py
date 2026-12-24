# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Synthetic H&T problems shared by the freeze script and the tests.

Works against py-covx 0.1.1 and later: only names present in both are used.
"""
from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).with_name("data") / "v011_ht.json"

FIT_SEED, HT_SEED, LOCK_SEED = 11, 33, 0
PERIODS = (10.0, 100.0)
THRESHOLD = 1.2

# name: (seed, n, alpha, beta, mu, sigma). In each one v0.1.1 Newton-Raphson
# reports success next to beta = 0 with a large beta gradient left.
SINGLE_BIN = {
    "seed723": (723, 3000, 0.3, 0.4, 0.8, 0.8),
    "seed101": (101, 800, 0.5, 0.5, 0.5, 0.6),
    "seed202_negative_beta": (202, 1000, 0.4, -0.3, 0.5, 0.6),
    "seed303_negative_mu": (303, 1200, 0.2, 0.3, -0.4, 0.7),
    "seed505": (505, 1500, 0.1, 0.2, 1.0, 0.5),
}

# HTConditional options per paired case, without the v0.1.1 switches.
PAIRED = {
    "centred_nr_cv": {},
    "ridge_nr_cv": {"penalty_form": "ridge"},
    "nm_fixed": {"algo": "nelder-mead", "lam": 1.0},
    "nm_cv": {"algo": "nelder-mead"},
    "centred_nr_cv_per_replicate": {"cv_mode": "per_replicate"},
}


def draw(seed, n, alpha, beta, mu, sigma, *, threshold=THRESHOLD):
    """Exceedances from ``y = alpha x + x**beta (mu + sigma z)``; alpha per bin."""
    rng = np.random.default_rng(seed)
    alpha = np.atleast_1d(np.asarray(alpha, dtype=float))
    x = threshold + rng.exponential(size=n)
    z = rng.standard_normal(n)
    a = rng.integers(0, alpha.size, size=n)
    return x, alpha[a] * x + x**beta * (mu + sigma * z), a


def paired_marginals_case():
    """The paired marginals of ``reference/harness.py`` with Powell tails."""
    from py_covx import paired_marginals

    record = pd.read_csv(ROOT / "reference/inputs/paired.csv",
                         parse_dates=["time"]).set_index("time")
    return paired_marginals(record["hs"], record["tp"], "directions",
                            covariate=record["direction"], n_bins=4,
                            n_boot=3, n_cv_folds=4, seed=FIT_SEED)


def single_bin_marginals():
    """One-bin, one-replicate marginals that carry a lock-point transform."""
    from py_covx import PPCMarginal

    rng = np.random.default_rng(9)
    out = []
    for scale in (2.0, 1.0):
        peaks = 1.0 + scale * rng.exponential(size=200)
        out.append(PPCMarginal.from_peaks(
            peaks, np.zeros(200, dtype=int), n_bins=1, record_years=20.0,
        ).fit(n_boot=1, n_cv_folds=2, seed=FIT_SEED, gp_solver="powell"))
    return tuple(out)


def prepared(x, y, a, *, threshold=THRESHOLD, n_boot=1):
    """A ``prepare_exceedances`` result in which every row is an exceedance."""
    def tile(v):
        return np.repeat(np.asarray(v)[:, None], n_boot, axis=1)

    return {"X": tile(x), "Y": tile(y), "A": tile(a).astype(int),
            "thr": np.full(n_boot, threshold), "nep": np.full(n_boot, 0.8),
            "exc_mask": np.ones((np.size(x), n_boot), dtype=bool)}


@contextlib.contextmanager
def frozen_exceedances(prep):
    """Make ``fit_native`` read ``prep`` instead of transforming marginals."""
    from py_covx.ht import fit

    original = fit.prepare_exceedances
    fit.prepare_exceedances = lambda *args, **kwargs: {
        k: np.array(v) for k, v in prep.items()}
    try:
        yield
    finally:
        fit.prepare_exceedances = original
