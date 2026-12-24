# Copyright © [2023] Shell Global Solutions International B.V. All Rights Reserved.
# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
#
# Modified work: a Python port of parts of covXtreme (MarginalModel.m, PeakPicking.m),
# https://github.com/covXtreme/covXtreme, commit 016a69aefaf8aa92307a8a9ff7a014d0c357e464.
# Changes: new Python helper that follows the upstream rule for paired peaks.
# See NOTICE.md.
"""Paired-peak helper: build twin PPCMarginal instances for H&T conditional fits.

covXtreme picks storm peaks on the *conditioning* variable only; the
associated variable's value is read at the same timestamps. The two
marginals must share peak times, bin allocation, and bootstrap indices —
otherwise the conditional model has nothing to condition on.

This helper enforces those invariants in one place. The single-variable
``PPCMarginal`` API is untouched; pairing is opt-in and explicit.
"""
from __future__ import annotations

import weakref
from typing import Any

import numpy as np
import pandas as pd

from py_covx._gp_solver import GPSolverName, validate_solver_and_options
from py_covx.bins import Bins
from py_covx.marginal import (
    YEAR,
    CovariateKind,
    CvMode,
    PPCMarginal,
    decluster_peaks,
)
from py_covx.ht._solver_config import validate_ht_lambda_grid

# Salt added to the Y-side NEP seed so the paired marginals draw
# independent threshold-NEP sequences (covXtreme draws each marginal's
# NEPs from separate RNG state, MarginalModel.m:137; only BSInd is
# shared). Any fixed offset distinct from the seed+1 (bs_ind) and
# seed+17 (CV) streams works; value is arbitrary but frozen for
# reproducibility.
NEP_SEED_SALT = 104_729


def paired_marginals(
    x_series: pd.Series,
    y_series: pd.Series,
    covariate_kind: CovariateKind,
    *,
    covariate: pd.Series | None = None,
    n_bins: int | None = None,
    decluster: str = "72h",
    barrier_quantile: float = 0.70,
    nep_range: tuple[float, float] = (0.70, 0.90),
    n_boot: int = 100,
    n_cv_folds: int = 10,
    lambda_grid: np.ndarray | None = None,
    cv_mode: CvMode = "once",
    seed: int = 1,
    gp_solver: GPSolverName = "powell",
    gp_solver_options: Any = None,
) -> tuple[PPCMarginal, PPCMarginal]:
    """Build a paired (X, Y) :class:`PPCMarginal` pair for the H&T workflow.

    Picks storm peaks on ``x_series`` (the conditioning variable; e.g. Hs),
    reads ``y_series`` at the same timestamps (the associated variable; e.g. Tp),
    bins both against the same covariate, and fits both with the same
    bootstrap seed. The deterministic seed derivation in
    :meth:`PPCMarginal.fit` then makes the bootstrap-index matrix
    ``bs_ind`` byte-identical between the two marginals — exactly what
    :class:`~py_covx.ht.conditional.HTConditional` needs. The
    threshold-NEP draws, by contrast, are **independent** between the
    two sides (Y's NEP stream is salted with :data:`NEP_SEED_SALT`),
    matching covXtreme where each MarginalModel draws its own NEPs but
    shares ``BSInd``.

    The returned marginals also carry private provenance attributes
    (``_paired_with``: weakref to the twin, ``_peak_times``: the shared
    ``DatetimeIndex`` of the picked peaks) so downstream code can audit
    pairing without touching the public API.

    Parameters
    ----------
    x_series
        Conditioning variable timeseries with a ``DatetimeIndex``.
    y_series
        Associated variable timeseries; must share the index of ``x_series``.
    covariate_kind
        ``"directions"`` or ``"months"`` — applied to the peak set.
    covariate
        Aligned per-observation covariate. Required for ``"directions"``;
        defaults to month-of-year for ``"months"``.
    n_bins
        Bin count. Defaults to 8 for directions, 12 for months.
    decluster, barrier_quantile
        Peak-picking parameters forwarded to :func:`decluster_peaks`. Applied
        to ``x_series`` only — Y inherits the same peak times.
    nep_range, n_boot, n_cv_folds, lambda_grid, cv_mode, seed
        Bootstrap hyperparameters forwarded to both fits. The same
        ``seed`` is used for both so the bootstrap indices align; the
        Y side's NEP stream is salted so threshold uncertainty is not
        artificially correlated across the pair.

    Returns
    -------
    (mrg_x, mrg_y) : tuple[PPCMarginal, PPCMarginal]
        Both fitted, with matching ``peaks_bin``, ``bin_labels``, and
        ``bs_ind``.

    Raises
    ------
    TypeError
        If either input lacks a ``DatetimeIndex``.
    ValueError
        If the two series indices differ, or if the post-fit ``bs_ind`` /
        ``peaks_bin`` arrays fail to align (defensive cross-check). Also if
        ``lambda_grid`` is empty or holds a negative or non-finite value.
    """
    if lambda_grid is not None:
        lambda_grid = validate_ht_lambda_grid(lambda_grid)
    if not isinstance(x_series.index, pd.DatetimeIndex):
        raise TypeError("x_series must have a DatetimeIndex")
    if not isinstance(y_series.index, pd.DatetimeIndex):
        raise TypeError("y_series must have a DatetimeIndex")
    if not x_series.index.equals(y_series.index):
        raise ValueError(
            "x_series and y_series must share the same DatetimeIndex; "
            f"got lengths {len(x_series)} vs {len(y_series)}"
        )

    if covariate_kind == "directions":
        if covariate is None:
            raise ValueError(
                "covariate is required when covariate_kind='directions'"
            )
        bins = Bins.directions(n=n_bins or 8)
    elif covariate_kind == "months":
        if covariate is None:
            covariate = pd.Series(
                x_series.index.month.values, index=x_series.index, name="month",
            )
        if n_bins not in (None, 12):
            raise ValueError(
                f"monthly bins must be 12, got n_bins={n_bins}"
            )
        bins = Bins.months()
    else:
        raise ValueError(f"unknown covariate_kind: {covariate_kind!r}")

    if len(covariate) != len(x_series):
        raise ValueError(
            f"covariate length {len(covariate)} != series length {len(x_series)}"
        )

    pk_pos = decluster_peaks(
        x_series, sep=decluster, barrier_quantile=barrier_quantile,
    )
    peak_times = x_series.index[pk_pos]
    x_peaks = x_series.values[pk_pos].astype(float)
    y_peaks = y_series.values[pk_pos].astype(float)
    cov_at_peaks = np.asarray(covariate)[pk_pos]
    peaks_bin = bins.bin_index(cov_at_peaks)
    record_years = float((x_series.index[-1] - x_series.index[0]) / YEAR)

    mrg_x = PPCMarginal.from_peaks(
        x_peaks, peaks_bin,
        n_bins=bins.n_bins, record_years=record_years,
        bin_labels=bins.labels,
    )
    mrg_y = PPCMarginal.from_peaks(
        y_peaks, peaks_bin,
        n_bins=bins.n_bins, record_years=record_years,
        bin_labels=bins.labels,
    )

    # Provenance bits used by the MM-struct emitter and audit code. Set
    # before .fit() so any error path still leaves both sides paired.
    for side in (mrg_x, mrg_y):
        side.bins = bins
        side.covariate_kind = covariate_kind
        side.decluster_window = decluster
        side.barrier_quantile = float(barrier_quantile)
        side._peak_times = peak_times
        side._covariate_at_peaks = cov_at_peaks.copy()

    solver_name, _, resolved_opts = validate_solver_and_options(
        gp_solver, gp_solver_options
    )
    fit_kwargs: dict[str, Any] = dict(
        nep_range=nep_range,
        n_boot=n_boot,
        n_cv_folds=n_cv_folds,
        lambda_grid=lambda_grid,
        cv_mode=cv_mode,
        seed=seed,
        gp_solver=solver_name,
        gp_solver_options=resolved_opts,
    )
    mrg_x.fit(**fit_kwargs)
    mrg_y.fit(**fit_kwargs, nep_seed=seed + NEP_SEED_SALT)

    if not np.array_equal(mrg_x.bs_ind, mrg_y.bs_ind):
        raise ValueError(
            "post-fit bs_ind mismatch between paired marginals — internal "
            "invariant broken (expected identical RNG streams from same "
            f"seed={seed} and n_dat={x_peaks.size})"
        )
    if not np.array_equal(mrg_x.peaks_bin, mrg_y.peaks_bin):
        raise ValueError(
            "post-fit peaks_bin mismatch between paired marginals — "
            "shared bin allocation got perturbed during .fit()"
        )

    mrg_x._paired_with = weakref.ref(mrg_y)
    mrg_y._paired_with = weakref.ref(mrg_x)
    return mrg_x, mrg_y
