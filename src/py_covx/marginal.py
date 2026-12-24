# Copyright © [2023] Shell Global Solutions International B.V. All Rights Reserved.
# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
#
# Modified work: a Python port of parts of covXtreme (MarginalModel.m, PeakPicking.m),
# https://github.com/covXtreme/covXtreme, commit 016a69aefaf8aa92307a8a9ff7a014d0c357e464.
# Changes: translated. New peak picker, solver options, failure records and barrier check.
# See NOTICE.md.
"""PPC marginal model: Gamma body + shared-shape penalised GP tail with bootstrap.

Mirrors the marginal piece of covXtreme's MATLAB ``MarginalModel.m``. Bootstrap
non-parametric resample with replacement; per-replicate NEP (threshold
non-exceedance probability) sampled uniformly from a user range; per-bin Gamma
body refit; shared GP shape and per-bin GP scale fitted under a shrink-to-mean
ridge penalty whose weight is chosen by k-fold CV on the first replicate and
reused for the rest (matching MATLAB ``CVMth=0`` default).

:func:`decluster_peaks` is the storm-peak picker (MATLAB counterpart:
``PeakPicking.m``, though the algorithm differs by design — see its
docstring). Return values live in :mod:`py_covx.return_values`
(``MarginalModel.sample_RV_MC``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import find_peaks
from scipy.stats import gamma as gamma_dist

from py_covx._gp_solver import (
    DEFAULT_GP_SOLVER,
    GPSolveDiagnostic,
    GPSolverConfig,
    GPSolverName,
    NelderMeadConfig,
    UNSET_GP_SOLVER,
    gp_nll_safe,
    solve_gp_lbfgsb_feasible,
    solve_gp_nelder_mead,
    validate_lambda_grid,
    validate_scalar_lambda,
    validate_solver_and_options,
)
from py_covx.bins import Bins


CvMode = Literal["once", "per_replicate"]
CovariateKind = Literal["directions", "months"]


YEAR = pd.Timedelta("365.2425D")


def covxtreme_peaks(
    timeseries: pd.Series,
    *,
    covariate=None,
    associated=None,
    barrier_quantile: float = 0.70,
) -> np.ndarray:
    """Original zero-based positions of covXtreme spell maxima.

    Supply aligned vectors or row-by-field matrices. Missing rows disappear
    before computing the barrier and adjacency, even across long time gaps.
    Use the positions to take coincident fields from the original inputs.
    """
    return _spell_selection(timeseries, covariate, associated, barrier_quantile)[0]


def _spell_selection(timeseries, covariate, associated, barrier_quantile):
    """Return positions and the exact complete-row barrier for provenance."""
    if not 0 <= barrier_quantile <= 1:
        raise ValueError("barrier_quantile must be in [0, 1]")
    y = timeseries.to_numpy(dtype=float, na_value=np.nan)
    complete = ~np.isnan(y)
    for fields in (covariate, associated):
        if fields is None:
            continue
        if isinstance(fields, (pd.Series, pd.DataFrame)):
            if not fields.index.equals(timeseries.index):
                raise ValueError("field index must match timeseries")
            fields = fields.to_numpy(dtype=float, na_value=np.nan)
        values = np.asarray(fields, dtype=float)
        if values.ndim not in (1, 2) or len(values) != len(y):
            raise ValueError("fields must have one row per observation")
        missing = np.isnan(values)
        complete &= ~(missing if values.ndim == 1 else missing.any(axis=1))

    rows = np.flatnonzero(complete)
    if not rows.size:
        return rows, np.nan
    retained = y[rows]
    # Octave 11.3 type 5. NumPy's equivalent difference interpolation
    # can move a tied observation across the strict barrier by one ULP.
    rank = float(barrier_quantile) * retained.size + 0.5
    if rank <= 1:
        barrier = retained.min()
    elif rank >= retained.size:
        barrier = retained.max()
    else:
        lower = int(rank)
        fraction = rank - lower
        ordered = np.partition(retained, (lower - 1, lower))
        barrier = (1 - fraction) * ordered[lower - 1] + fraction * ordered[lower]
    edges = np.flatnonzero(np.diff(np.r_[False, retained > barrier, False]))
    return np.array([
        rows[start + np.argmax(retained[start:stop])]
        for start, stop in edges.reshape(-1, 2)
    ], dtype=np.intp), float(barrier)


def decluster_peaks(
    timeseries: pd.Series,
    *,
    sep: str = "72h",
    barrier_quantile: float = 0.70,
) -> tuple[np.ndarray, np.ndarray]:
    """Threshold-independent storm-peak picking via ``scipy.signal.find_peaks``.

    Local maxima of the series, separated by at least ``sep`` time and above
    a height barrier set at ``barrier_quantile`` of the full series.

    This deliberately differs from covXtreme's ``PeakPicking.m``
    (NEP-threshold up-crossing / down-crossing storm segmentation): the
    time-separation + low-barrier convention is threshold-independent,
    so the same peak set serves every bootstrap NEP. For spell selection
    use :func:`covxtreme_peaks`.

    Parameters
    ----------
    timeseries
        pandas Series of values with a ``DatetimeIndex``.
    sep
        Minimum time separation between peaks (e.g. ``"72h"``).
    barrier_quantile
        Quantile of the full series used as the height barrier — a low
        filter that excludes noise wobbles. Not the GP threshold.

    Returns
    -------
    peak_positions : np.ndarray[int]
        Index positions (0-based) of the picked peaks in the input series.
    """
    if not isinstance(timeseries.index, pd.DatetimeIndex):
        raise TypeError("timeseries must have a DatetimeIndex")
    step = timeseries.index.to_series().diff().median()
    distance = max(1, int(pd.Timedelta(sep) / step))
    barrier = timeseries.quantile(barrier_quantile)
    pk_pos, _ = find_peaks(timeseries.values, distance=distance, height=barrier)
    return pk_pos


class PPCMarginal:
    """Penalised piecewise-constant Gamma-GP marginal model over covariate bins.

    ``storm_barrier`` is ``None`` on the raw engine path (:meth:`__init__`,
    :meth:`from_peaks`): no barrier check applies, and the outputs do not
    change. A model of a storm catalogue
    (built by code outside this package) gets the barrier of the
    catalogue. Then each fixed and learned bin threshold below the barrier
    makes the bin invalid before the excesses are formed. An invalid bin is
    not in the likelihood, the scale penalty or the cross-validation: the
    fit uses the valid bins only, with compacted indices, and the invalid
    bin gets no scale (``below_barrier`` records it).
    """

    #: The barrier of the storms of the model (``None``: no barrier check).
    storm_barrier: float | None = None

    def __init__(
        self,
        timeseries: pd.Series,
        covariate_kind: CovariateKind,
        *,
        covariate: pd.Series | np.ndarray | None = None,
        n_bins: int | None = None,
        barrier_quantile: float = 0.70,
        decluster: str = "72h",
        picker: Literal["native", "covxtreme"] = "native",
        associated: pd.Series | pd.DataFrame | np.ndarray | None = None,
    ):
        """Lock in declustered peaks and bin allocation from a raw timeseries.

        Two-phase construction. This constructor extracts storm peaks from
        ``timeseries`` (using the chosen picker) and assigns each peak
        to a covariate bin, but does **not** run the bootstrap. Call
        :meth:`fit` with the bootstrap hyperparameters to produce the
        ensemble; use :meth:`from_timeseries` to go through both phases in
        one call. For pre-extracted peaks (no backing timeseries), use
        :meth:`from_peaks`.

        Parameters
        ----------
        timeseries
            Raw values with a ``DatetimeIndex`` (e.g. 3-hourly Hs).
        covariate_kind
            ``"directions"`` (degrees in [0, 360)) or ``"months"`` (1..12).
        covariate
            Per-observation covariate values aligned with ``timeseries``.
            Required for ``"directions"``; for ``"months"`` defaults to
            ``timeseries.index.month``.
        n_bins
            Bin count. Defaults to 8 for directions, 12 for months.
        barrier_quantile, decluster
            Barrier probability and native-only separation.
        picker
            "native" uses local maxima. "covxtreme" selects spell maxima.
        associated
            Optional aligned fields for complete-row filtering in covxtreme mode.
        """
        if not isinstance(timeseries.index, pd.DatetimeIndex):
            raise TypeError("timeseries must have a DatetimeIndex")

        if covariate_kind == "directions":
            if covariate is None:
                raise ValueError(
                    "covariate is required when covariate_kind='directions'"
                )
            bins = Bins.directions(n=n_bins or 8)
        elif covariate_kind == "months":
            if covariate is None:
                covariate = pd.Series(
                    timeseries.index.month.values, index=timeseries.index,
                    name="month",
                )
            if n_bins not in (None, 12):
                raise ValueError(f"monthly bins must be 12, got n_bins={n_bins}")
            bins = Bins.months()
        else:
            raise ValueError(f"unknown covariate_kind: {covariate_kind!r}")

        if len(covariate) != len(timeseries):
            raise ValueError(
                f"covariate length {len(covariate)} != timeseries length "
                f"{len(timeseries)}"
            )

        if picker == "covxtreme":
            pk_pos, self.picking_barrier = _spell_selection(
                timeseries, covariate=covariate, associated=associated,
                barrier_quantile=barrier_quantile,
            )
            if not pk_pos.size:
                raise ValueError("no covXtreme peaks above the barrier")
        elif picker == "native":
            if associated is not None:
                raise ValueError("associated filtering requires picker='covxtreme'")
            pk_pos = decluster_peaks(
                timeseries, sep=decluster, barrier_quantile=barrier_quantile,
            )
        else:
            raise ValueError(f"unknown picker: {picker!r}")
        peak_values = timeseries.values[pk_pos].astype(float)
        idx = timeseries.index[pk_pos]
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        # Event identity of the origin: the peak time in UTC ns.
        self.peak_time_ns = idx.astype("datetime64[ns]").asi8.copy()
        cov_at_peaks = np.asarray(covariate)[pk_pos]
        peaks_bin = bins.bin_index(cov_at_peaks)
        record_years = float(
            (timeseries.index[-1] - timeseries.index[0]) / YEAR
        )

        self._lock_peaks(
            peak_values, peaks_bin,
            n_bins=bins.n_bins,
            record_years=record_years,
            bin_labels=bins.labels,
        )

        # Timeseries-only provenance for audit / regeneration.
        self.bins = bins
        self.source_timeseries = timeseries
        self.source_covariate = covariate
        self.picker = picker
        self.decluster_window = decluster if picker == "native" else None
        self.barrier_quantile = float(barrier_quantile)
        self.covariate_kind = covariate_kind

    # ----------------------------------------------- shared peak-locking step

    def _lock_peaks(
        self,
        peak_values,
        peaks_bin,
        *,
        n_bins: int,
        record_years: float,
        bin_labels: Sequence[str] | None = None,
    ) -> None:
        """Shared peak / bin / metadata initialisation.

        Used by :meth:`__init__` (after declustering) and
        :meth:`from_peaks` (with already-extracted peaks). Sets the
        attributes that the bootstrap loop in :meth:`fit` reads:
        ``peaks``, ``peaks_bin``, ``n_bins``, ``bin_labels``,
        ``record_years``, ``gamma_loc``, ``bn_max``.
        """
        y = np.asarray(peak_values, float)
        b = np.asarray(peaks_bin, int)
        if y.shape != b.shape:
            raise ValueError("peak_values and peaks_bin must have the same shape")
        if y.ndim != 1:
            raise ValueError("peak_values must be 1-D")
        if n_bins < 1:
            raise ValueError("n_bins must be >= 1")

        self.n_bins = n_bins
        if bin_labels is None:
            self.bin_labels = [str(k) for k in range(n_bins)]
        else:
            if len(bin_labels) != n_bins:
                raise ValueError(
                    f"bin_labels length {len(bin_labels)} != n_bins {n_bins}"
                )
            self.bin_labels = list(bin_labels)
        self.record_years = float(record_years)
        self.peaks = y.copy()
        self.peaks_bin = b.copy()

        # Gamma location: per-bin, fixed from full data
        # (MarginalModel.m:219: min(x) - 0.001 * range(x)).
        self.gamma_loc = np.zeros(n_bins)
        self.bn_max = np.full(n_bins, np.nan)
        for k in range(n_bins):
            yk = y[b == k]
            if yk.size > 0:
                self.gamma_loc[k] = yk.min() - 1e-3 * (yk.max() - yk.min())
                self.bn_max[k] = yk.max()

    # ------------------------------------------------------- alt constructors

    @classmethod
    def from_peaks(
        cls,
        peak_values,
        peaks_bin,
        *,
        n_bins: int,
        record_years: float,
        bin_labels: Sequence[str] | None = None,
    ) -> "PPCMarginal":
        """Construct from pre-extracted peaks + bin allocation.

        Skips declustering; for tests, MATLAB-parity fixtures, and curated
        peak workflows that do not have a backing timeseries. Returns an
        unfitted instance ready for :meth:`fit`. Mirrors pyextremes'
        ``EVA.from_extremes``.

        ``bin_labels`` is optional presentation metadata (a length-``n_bins``
        sequence of strings). Defaults to the bin integers as strings
        (``["0", "1", ...]``) so every fitted model carries labels and
        label-keyed accessors (``.return_value(bins="N")``) have a uniform
        contract.
        """
        instance = cls.__new__(cls)
        instance._lock_peaks(
            peak_values, peaks_bin,
            n_bins=n_bins,
            record_years=record_years,
            bin_labels=bin_labels,
        )
        return instance

    @classmethod
    def from_timeseries(
        cls,
        timeseries: pd.Series,
        covariate_kind: CovariateKind,
        *,
        covariate: pd.Series | None = None,
        n_bins: int | None = None,
        decluster: str = "72h",
        picker: Literal["native", "covxtreme"] = "native",
        associated: pd.Series | pd.DataFrame | np.ndarray | None = None,
        barrier_quantile: float = 0.70,
        nep_range: tuple[float, float] = (0.70, 0.90),
        n_boot: int = 100,
        n_cv_folds: int = 10,
        lambda_grid: np.ndarray | None = None,
        cv_mode: CvMode = "once",
        seed: int = 1,
        gp_solver: Any = UNSET_GP_SOLVER,
        gp_solver_options: Any = None,
    ) -> "PPCMarginal":
        """Construct, decluster, and fit in a single call from a raw timeseries.

        Thin convenience wrapper that chains :meth:`__init__` (data prep)
        and :meth:`fit` (bootstrap). Equivalent to::

            PPCMarginal(timeseries, covariate_kind, ...).fit(...)

        Returns a fully fitted instance.
        """
        return cls(
            timeseries,
            covariate_kind,
            covariate=covariate,
            n_bins=n_bins,
            barrier_quantile=barrier_quantile,
            decluster=decluster,
            picker=picker,
            associated=associated,
        ).fit(
            nep_range=nep_range,
            n_boot=n_boot,
            n_cv_folds=n_cv_folds,
            lambda_grid=lambda_grid,
            cv_mode=cv_mode,
            seed=seed,
            gp_solver=gp_solver,
            gp_solver_options=gp_solver_options,
        )

    # ------------------------------------------------------------------ fit

    def fit(
        self,
        *,
        nep_range: tuple[float, float] = (0.70, 0.90),
        n_boot: int = 100,
        n_cv_folds: int = 10,
        lambda_grid: np.ndarray | None = None,
        cv_mode: CvMode = "once",
        seed: int = 1,
        nep_seed: int | None = None,
        gp_solver: Any = UNSET_GP_SOLVER,
        gp_solver_options: Any = None,
    ) -> "PPCMarginal":
        """Run the bootstrap loop on the locked-in peaks.

        The data must already be locked in by the constructor
        (:meth:`__init__` from a timeseries, or :meth:`from_peaks` from
        pre-extracted peaks). This method consumes only the bootstrap
        hyperparameters and writes the ensemble arrays (``xi``, ``nu``,
        ``psi``, ``rate``, ``gamma_shape``, ``gamma_scale``, ``nep``,
        ``lam``, ``bs_ind``) onto the instance.

        ``nep_seed`` (default ``None`` → ``seed``) seeds the NEP draw
        stream separately from the bootstrap-index stream (``seed + 1``).
        Paired fits use it to give each marginal an independent
        threshold-NEP sequence while keeping ``bs_ind`` byte-identical —
        covXtreme draws the two marginals' NEPs from independent RNG
        state but shares ``BSInd`` (MarginalModel.m:137, 216-218).
        """
        if not hasattr(self, "peaks"):
            raise RuntimeError(
                "data not locked in; construct via PPCMarginal(timeseries, ...) "
                "or PPCMarginal.from_peaks(...) before calling .fit()"
            )
        if not 0.0 <= nep_range[0] <= nep_range[1] <= 1.0:
            raise ValueError(
                f"nep_range must satisfy 0 <= lo <= hi <= 1, got {nep_range}"
            )
        if n_boot < 1:
            raise ValueError(f"n_boot must be >= 1, got {n_boot}")

        solver_name, solver_defaulted, resolved_opts = validate_solver_and_options(
            gp_solver, gp_solver_options
        )
        grid = (
            np.logspace(-4, 4, 10)
            if lambda_grid is None
            else np.asarray(lambda_grid, float)
        )
        if solver_name != "powell":
            grid = validate_lambda_grid(grid)

        self.gp_solver: GPSolverName = solver_name
        self.gp_solver_defaulted: bool = solver_defaulted
        self.gp_solver_options: GPSolverConfig | NelderMeadConfig | None = resolved_opts
        self.nep_range = nep_range
        self.n_boot = n_boot
        self.n_cv_folds = n_cv_folds
        self.lambda_grid = grid
        self.cv_mode = cv_mode
        self.seed = seed
        self.nep_seed = seed if nep_seed is None else nep_seed

        y = self.peaks
        b = self.peaks_bin
        n_dat = y.size

        # NEP per replicate: replicate 0 = midpoint, rest uniform on range, sorted
        # (matches MATLAB MarginalModel.m:137).
        lo, hi = self.nep_range
        rng_nep = np.random.default_rng(self.nep_seed)
        self.nep = np.empty(self.n_boot)
        self.nep[0] = 0.5 * (lo + hi)
        if self.n_boot > 1:
            self.nep[1:] = np.sort(rng_nep.uniform(lo, hi, size=self.n_boot - 1))

        # Bootstrap indices: column 0 = identity, rest = randi with replacement
        # (MarginalModel.m:215). Seeded RNG distinct from NEP RNG.
        rng_bs = np.random.default_rng(self.seed + 1)
        self.bs_ind = np.empty((n_dat, self.n_boot), dtype=int)
        self.bs_ind[:, 0] = np.arange(n_dat)
        if self.n_boot > 1:
            self.bs_ind[:, 1:] = rng_bs.integers(0, n_dat, size=(n_dat, self.n_boot - 1))

        # Preallocate ensemble arrays
        self.gamma_shape = np.full((self.n_bins, self.n_boot), np.nan)
        self.gamma_scale = np.full((self.n_bins, self.n_boot), np.nan)
        self.psi = np.full((self.n_bins, self.n_boot), np.nan)
        self.rate = np.full((self.n_bins, self.n_boot), np.nan)
        self.xi = np.full(self.n_boot, np.nan)
        self.nu = np.full((self.n_bins, self.n_boot), np.nan)
        self.lam = np.full(self.n_boot, np.nan)
        # Bins with a threshold below the storm barrier (always False with no
        # barrier, the raw engine path).
        self.below_barrier = np.zeros((self.n_bins, self.n_boot), dtype=bool)

        # Optimiser flags of each replicate. Under legacy "powell" this is a
        # record only; under non-legacy solvers, ~solve_ok quarantines public
        # xi/nu to NaN while preserving feasible failed iterates in diagnostics.
        self.final_ok = np.ones(self.n_boot, dtype=bool)
        self.cv_solves = np.zeros(self.n_boot, dtype=int)
        self.cv_failed = np.zeros(self.n_boot, dtype=int)
        self.cv_solves_other = np.zeros(self.n_boot, dtype=int)
        self.cv_failed_other = np.zeros(self.n_boot, dtype=int)

        # Actual CV solves executed (separated from impacted replicates under cv_mode="once")
        self.cv_actual_solves: int = 0
        self.cv_actual_failed: int = 0
        self.cv_actual_solves_other: int = 0
        self.cv_actual_failed_other: int = 0
        self.cv_uninformative = np.zeros(self.n_boot, dtype=bool)
        self.cv_diagnostics: list[dict[str, Any]] = [{} for _ in range(self.n_boot)]
        self.final_diagnostics: list[GPSolveDiagnostic | None] = [None] * self.n_boot
        self._quarantined_final: list[tuple[float, np.ndarray] | None] = [None] * self.n_boot
        self.unidentified_bins: list[tuple[int, ...]] = [() for _ in range(self.n_boot)]
        self.replicate_failure_reasons: list[tuple[str, ...]] = [() for _ in range(self.n_boot)]
        self.replicate_no_solve_reasons: list[tuple[str, ...]] = [() for _ in range(self.n_boot)]

        # CV RNG, distinct stream
        self._rng_cv = np.random.default_rng(self.seed + 17)

        for i_bt in range(self.n_boot):
            self._fit_one_replicate(y, b, i_bt)

        return self

    # ---------------------------------------------------- single replicate

    def _fit_one_replicate(self, y_full: np.ndarray, b_full: np.ndarray, i_bt: int):
        idx = self.bs_ind[:, i_bt]
        y = y_full[idx]
        b = b_full[idx]

        # Per-bin Gamma body fit on (y - gamma_loc), then threshold = NEP-quantile.
        # On rare resamples a bin may produce numerically degenerate input for the
        # Gamma MLE (e.g. ICCV step in brentq overshoots to inf/NaN); fall back to
        # the empirical NEP-quantile in that case so the bootstrap loop continues.
        for k in range(self.n_bins):
            mask = b == k
            yk = y[mask]
            if yk.size < 2:
                continue
            shifted = np.maximum(yk - self.gamma_loc[k], 1e-12)
            try:
                with np.errstate(divide="ignore", invalid="ignore"):
                    a, _loc, sc = gamma_dist.fit(shifted, floc=0.0)
                psi_k = self.gamma_loc[k] + gamma_dist.ppf(
                    self.nep[i_bt], a, loc=0.0, scale=sc,
                )
                if not (np.isfinite(a) and np.isfinite(sc) and np.isfinite(psi_k)):
                    raise ValueError("non-finite Gamma fit")
                self.gamma_shape[k, i_bt] = a
                self.gamma_scale[k, i_bt] = sc
                self.psi[k, i_bt] = psi_k
            except (ValueError, RuntimeError, FloatingPointError):
                # Empirical fallback: use the data's NEP-quantile directly,
                # leave gamma parameters as NaN to flag the fallback.
                self.psi[k, i_bt] = float(np.quantile(yk, self.nep[i_bt]))

        # Per-bin Poisson rate = total peaks (not exceedances) per year
        # (MarginalModel.m:253).
        counts = np.bincount(b, minlength=self.n_bins)
        self.rate[:, i_bt] = counts / self.record_years

        # Barrier check of the learned thresholds, before the excesses and
        # the cross-validation (catalogue-origin models only).
        invalid = self._below_barrier(self.psi[:, i_bt])
        self.below_barrier[:, i_bt] = invalid
        if invalid.any():
            self._fit_valid_bins(y, b, i_bt, invalid)
            return

        # Exceedances over per-bin threshold
        thr_b = self.psi[b, i_bt]
        exc_mask = y > thr_b
        rsd = y[exc_mask] - thr_b[exc_mask]
        a_exc = b[exc_mask]

        # Per-bin observation-max above threshold (constant per bin),
        # used for the GP upper-bound feasibility check (MATLAB:1188).
        per_bin_max_above = np.full(self.n_bins, -np.inf)
        for k in np.unique(a_exc):
            per_bin_max_above[k] = self.bn_max[k] - self.psi[k, i_bt]

        # Choose lambda via CV on the first replicate; reuse for the rest
        # unless cv_mode='per_replicate' (MATLAB CVMth default).
        reusable = self._select_lambda(rsd, a_exc, per_bin_max_above, i_bt, self.n_bins)
        if not reusable:
            return
        if self._is_nonlegacy_solver():
            xi_hat, nu_hat, ok, diag = self._fit_gp_solve_with_diag(
                rsd, a_exc, per_bin_max_above, self.lam[i_bt], n_bins=self.n_bins,
            )
            self._publish_nonlegacy_final(i_bt, xi_hat, nu_hat, ok, diag, keep=None)
        else:
            xi_hat, nu_hat, ok = self._fit_gp_solve(
                rsd, a_exc, per_bin_max_above, self.lam[i_bt],
            )
            self.final_ok[i_bt] = ok
            self.xi[i_bt] = xi_hat
            self.nu[:, i_bt] = nu_hat

    def _is_nonlegacy_solver(self) -> bool:
        return getattr(self, "gp_solver", "powell") != "powell"

    def _publish_nonlegacy_final(
        self,
        i_bt: int,
        xi_hat: float,
        nu_hat: np.ndarray,
        ok: bool,
        diag: GPSolveDiagnostic,
        *,
        keep: np.ndarray | None,
    ) -> None:
        """Record diagnostics and quarantine public xi/nu whenever ~solve_ok[i_bt]."""
        self.final_ok[i_bt] = ok
        self.final_diagnostics[i_bt] = diag
        if keep is None:
            unid_full = tuple(int(k) for k in diag.unidentified_bins)
        else:
            unid_full = tuple(int(keep[j]) for j in diag.unidentified_bins)
        self.unidentified_bins[i_bt] = unid_full

        if self.solve_ok[i_bt]:
            self.xi[i_bt] = xi_hat
            if keep is None:
                self.nu[:, i_bt] = nu_hat
            else:
                self.nu[keep, i_bt] = nu_hat
            self.replicate_failure_reasons[i_bt] = ()
            return

        # Quarantine public outputs on any final or CV failure (including cv_failed_other > 0).
        if ok and np.isfinite(xi_hat):
            full_nu = np.full(self.n_bins, np.nan)
            if keep is None:
                full_nu[:] = nu_hat
            else:
                full_nu[keep] = nu_hat
            self._quarantined_final[i_bt] = (float(xi_hat), full_nu)
        self.xi[i_bt] = np.nan
        self.nu[:, i_bt] = np.nan

        reasons: list[str] = []
        if not ok:
            for r in diag.failure_reasons:
                if r not in reasons:
                    reasons.append(r)
        if int(self.cv_failed[i_bt]) > 0:
            reasons.append("cv_failed_selected")
        if int(self.cv_failed_other[i_bt]) > 0:
            reasons.append("cv_failed_other")
        self.replicate_failure_reasons[i_bt] = tuple(reasons)

    def _select_lambda(self, rsd, a_exc, per_bin_max_above, i_bt: int,
                       n_bins: int) -> bool:
        """Set the penalty of replicate ``i_bt`` and its solve counts.

        Cross-validation on the first replicate, reused for the rest unless
        ``cv_mode='per_replicate'`` (MATLAB CVMth default). Returns False only
        on non-legacy ``cv_mode='once'`` when replicate 0 left no finite
        reusable penalty (explicitly quarantining replicate ``i_bt``).
        """
        counts = ("cv_solves", "cv_failed", "cv_solves_other", "cv_failed_other")
        nonlegacy = self._is_nonlegacy_solver()
        if self.cv_mode == "per_replicate" or i_bt == 0:
            if nonlegacy:
                lam, s_sel, f_sel, s_oth, f_oth, cv_diag = self._cv_select_lambda_nonlegacy(
                    rsd, a_exc, per_bin_max_above, n_bins=n_bins,
                )
                values = [s_sel, f_sel, s_oth, f_oth]
                self.cv_diagnostics[i_bt] = cv_diag
                self.cv_uninformative[i_bt] = bool(cv_diag.get("cv_uninformative", False))
                nsr = cv_diag.get("no_solve_reason")
                if nsr:
                    self.replicate_no_solve_reasons[i_bt] = (str(nsr),)
            else:
                lam, *values = self._cv_select_lambda_solves(
                    rsd, a_exc, per_bin_max_above, n_bins=n_bins)
            self.lam[i_bt] = lam
            self.cv_actual_solves += int(values[0])
            self.cv_actual_failed += int(values[1])
            self.cv_actual_solves_other += int(values[2])
            self.cv_actual_failed_other += int(values[3])
        else:
            if nonlegacy and not np.isfinite(self.lam[0]):
                self.lam[i_bt] = np.nan
                self.final_ok[i_bt] = False
                self.xi[i_bt] = np.nan
                self.nu[:, i_bt] = np.nan
                self.cv_uninformative[i_bt] = True
                self.cv_diagnostics[i_bt] = {
                    "status": "no_reusable_cv_penalty",
                    "no_solve_reason": "no_reusable_cv_penalty",
                    "cv_uninformative": True,
                    "source_replicate": 0,
                    "source_status": self.cv_diagnostics[0].get("status"),
                }
                self.replicate_failure_reasons[i_bt] = ("no_reusable_cv_penalty",)
                self.replicate_no_solve_reasons[i_bt] = ("no_reusable_cv_penalty",)
                return False
            self.lam[i_bt] = self.lam[0]
            values = [getattr(self, k)[0] for k in counts]
            if nonlegacy:
                self.cv_uninformative[i_bt] = bool(self.cv_uninformative[0])
                self.cv_diagnostics[i_bt] = {
                    **self.cv_diagnostics[0],
                    "reused_from_replicate": 0,
                }
        for key, v in zip(counts, values):
            getattr(self, key)[i_bt] = v
        return True

    @property
    def solve_ok(self) -> np.ndarray:
        """Each replicate whose final solve and every cross-validation solve
        succeeded (a record: no value reads it).

        A failed solve at any penalty counts: its lack of fit takes part in
        the selection, so the selected penalty is not proven.
        """
        return (np.asarray(self.final_ok, bool) & (np.asarray(self.cv_failed) == 0)
                & (np.asarray(self.cv_failed_other) == 0))

    # ------------------------------------------------ barrier and exclusion

    def _below_barrier(self, thresholds: np.ndarray) -> np.ndarray:
        """Bins with a finite threshold below ``storm_barrier``.

        Always False with no barrier (the raw engine path). A threshold equal
        to the barrier passes. A bin with no threshold (too few peaks) is not
        below the barrier: its other support checks apply.
        """
        thr = np.asarray(thresholds, float)
        if self.storm_barrier is None:
            return np.zeros(thr.shape, dtype=bool)
        with np.errstate(invalid="ignore"):
            return np.isfinite(thr) & (thr < float(self.storm_barrier))

    def _fit_valid_bins(self, y: np.ndarray, b: np.ndarray, i_bt: int,
                        invalid: np.ndarray) -> None:
        """Fit one replicate on the valid bins only, with compacted indices.

        The invalid bins are out of the excesses, the likelihood, the scale
        penalty and the cross-validation, and they get no scale. With no
        valid bin, no likelihood is evaluated.
        """
        keep = np.flatnonzero(~invalid)
        if keep.size == 0:
            if self._is_nonlegacy_solver():
                self.cv_diagnostics[i_bt] = {
                    "status": "no_valid_bins",
                    "no_solve_reason": "no_valid_bins",
                    "cv_uninformative": False,
                    "n_usable_folds": 0,
                    "n_empty_folds": 0,
                }
                self.replicate_no_solve_reasons[i_bt] = ("no_valid_bins",)
            return  # xi, nu and lam stay NaN
        compact = np.full(self.n_bins, -1)
        compact[keep] = np.arange(keep.size)
        thr_b = self.psi[b, i_bt]
        exc_mask = (y > thr_b) & ~invalid[b]
        rsd = y[exc_mask] - thr_b[exc_mask]
        a_exc = compact[b[exc_mask]]
        per_bin_max_above = np.full(keep.size, -np.inf)
        for j in np.unique(a_exc):
            k = keep[j]
            per_bin_max_above[j] = self.bn_max[k] - self.psi[k, i_bt]
        reusable = self._select_lambda(rsd, a_exc, per_bin_max_above, i_bt, int(keep.size))
        if not reusable:
            return
        if self._is_nonlegacy_solver():
            xi_hat, nu_c, ok, diag = self._fit_gp_solve_with_diag(
                rsd, a_exc, per_bin_max_above, self.lam[i_bt], n_bins=keep.size,
            )
            self._publish_nonlegacy_final(i_bt, xi_hat, nu_c, ok, diag, keep=keep)
        else:
            xi_hat, nu_c, ok = self._fit_gp_solve(
                rsd, a_exc, per_bin_max_above, self.lam[i_bt], n_bins=keep.size,
            )
            self.final_ok[i_bt] = ok
            self.xi[i_bt] = xi_hat
            self.nu[keep, i_bt] = nu_c

    # ------------------------------------------------------------ CV + GP

    def _cv_select_lambda(
        self, rsd: np.ndarray, a_exc: np.ndarray, per_bin_max_above: np.ndarray,
        n_bins: int | None = None,
    ) -> float:
        return self._cv_select_lambda_solves(rsd, a_exc, per_bin_max_above,
                                             n_bins=n_bins)[0]

    def _cv_select_lambda_solves(
        self, rsd: np.ndarray, a_exc: np.ndarray, per_bin_max_above: np.ndarray,
        n_bins: int | None = None,
    ) -> tuple[float, int, int, int, int]:
        """:meth:`_cv_select_lambda` and the counts of its solves.

        Returns ``(lambda, solves, failed, solves_other, failed_other)``:
        the selected penalty, the solves at that penalty and how many failed
        (optimiser ``success`` False), and the same at the other penalties.
        The selection, the solves and the draws of the cross-validation
        stream are those of :meth:`_cv_select_lambda`.
        """
        n_bins = self.n_bins if n_bins is None else int(n_bins)
        n_exc = rsd.size
        # Single-λ grid: nothing to select (MATLAB nSmth==1 branch,
        # MarginalModel.m:1112).
        if self.lambda_grid.size == 1:
            return float(self.lambda_grid[0]), 0, 0, 0, 0
        # No exceedances at all: nothing to CV — fall back to the LARGEST
        # λ (pool per-bin scales toward a common value). MATLAB has no
        # explicit guard here; covXtreme runs the CV regardless of sample
        # size (MarginalModel.m:1122-1146), which we now also do for any
        # non-empty exceedance set.
        if n_exc == 0:
            return float(self.lambda_grid[-1]), 0, 0, 0, 0
        # Random group assignment, matching MATLAB ICV = randi(nCV, nExc, 1)
        groups = self._rng_cv.integers(0, self.n_cv_folds, size=n_exc)

        lack_of_fit = np.zeros(self.lambda_grid.size)
        solves = np.zeros(self.lambda_grid.size, dtype=int)
        failed = np.zeros(self.lambda_grid.size, dtype=int)
        for i_cv in range(self.n_cv_folds):
            train_mask = groups != i_cv
            test_mask = ~train_mask
            if not train_mask.any() or not test_mask.any():
                # Empty fold contributes 0 lack-of-fit, as in MATLAB
                # (the NLL sum over an empty prediction set is 0).
                continue
            for i_lam, lam in enumerate(self.lambda_grid):
                # Recompute per-bin max-above on the training subset only
                train_max = np.full(n_bins, -np.inf)
                for k in np.unique(a_exc[train_mask]):
                    train_max[k] = per_bin_max_above[k]  # bin max is global
                xi_hat, nu_hat, ok = self._fit_gp_solve(
                    rsd[train_mask], a_exc[train_mask], train_max, lam, n_bins=n_bins,
                )
                solves[i_lam] += 1
                failed[i_lam] += not ok
                if not np.isfinite(xi_hat):
                    lack_of_fit[i_lam] += np.inf
                    continue
                # Hold-out NLL evaluated at the trained parameters, unpenalised
                ll = _gp_nll_vectorised(
                    rsd[test_mask], a_exc[test_mask], xi_hat, nu_hat,
                )
                lack_of_fit[i_lam] += ll if np.isfinite(ll) else np.inf
        if not np.isfinite(lack_of_fit).any():
            # Every (fold, λ) degenerate — pool maximally rather than
            # defaulting to the unregularised end of the grid.
            i_sel = self.lambda_grid.size - 1
        else:
            i_sel = int(np.argmin(lack_of_fit))
        return (float(self.lambda_grid[i_sel]), int(solves[i_sel]), int(failed[i_sel]),
                int(solves.sum() - solves[i_sel]), int(failed.sum() - failed[i_sel]))

    def _cv_select_lambda_nonlegacy(
        self,
        rsd: np.ndarray,
        a_exc: np.ndarray,
        per_bin_max_above: np.ndarray,
        n_bins: int | None = None,
    ) -> tuple[float, int, int, int, int, dict[str, Any]]:
        """Non-legacy CV selection separating ordinary finite, all-infinite, and no-solve cases."""
        n_bins = self.n_bins if n_bins is None else int(n_bins)
        n_exc = rsd.size
        grid = self.lambda_grid

        # Single fixed lambda: bypass CV cleanly (informative, zero solves/failures).
        if grid.size == 1:
            lam_val = float(grid[0])
            return lam_val, 0, 0, 0, 0, {
                "status": "single_lambda_grid",
                "no_solve_reason": "single_lambda_grid",
                "cv_uninformative": False,
                "n_usable_folds": 0,
                "n_empty_folds": 0,
                "selected_lambda": lam_val,
                "selected_index": 0,
                "holdout_inf_reasons": {},
                "solver_failure_reasons": {},
            }

        # Zero exceedances: no CV solves, fall back to maximal pooling.
        if n_exc == 0:
            i_sel = int(np.argmax(grid))
            lam_val = float(grid[i_sel])
            return lam_val, 0, 0, 0, 0, {
                "status": "zero_exceedances",
                "no_solve_reason": "zero_exceedances",
                "cv_uninformative": True,
                "n_usable_folds": 0,
                "n_empty_folds": 0,
                "selected_lambda": lam_val,
                "selected_index": i_sel,
                "holdout_inf_reasons": {},
                "solver_failure_reasons": {},
            }

        groups = self._rng_cv.integers(0, self.n_cv_folds, size=n_exc)
        use_train_only = (
            self.gp_solver == "lbfgsb_feasible"
            and isinstance(self.gp_solver_options, GPSolverConfig)
            and self.gp_solver_options.cv_support_mode == "train_only"
        )

        lack_of_fit = np.zeros(grid.size, dtype=float)
        solves = np.zeros(grid.size, dtype=int)
        failed = np.zeros(grid.size, dtype=int)
        holdout_inf_reasons: dict[str, int] = {}
        solver_failure_reasons: dict[str, int] = {}
        n_usable_folds = 0
        n_empty_folds = 0

        for i_cv in range(self.n_cv_folds):
            train_mask = groups != i_cv
            test_mask = ~train_mask
            if not train_mask.any() or not test_mask.any():
                n_empty_folds += 1
                continue
            n_usable_folds += 1

            r_tr = rsd[train_mask]
            a_tr = a_exc[train_mask]
            r_te = rsd[test_mask]
            a_te = a_exc[test_mask]

            train_max = np.full(n_bins, -np.inf)
            if use_train_only:
                for k in np.unique(a_tr):
                    train_max[k] = float(np.max(r_tr[a_tr == k]))
            else:
                for k in np.unique(a_tr):
                    train_max[k] = per_bin_max_above[k]

            for i_lam, lam in enumerate(grid):
                xi_hat, nu_hat, ok, diag = self._fit_gp_solve_with_diag(
                    r_tr, a_tr, train_max, float(lam), n_bins=n_bins,
                )
                solves[i_lam] += 1
                if not ok:
                    failed[i_lam] += 1
                    for reason in diag.failure_reasons:
                        solver_failure_reasons[reason] = solver_failure_reasons.get(reason, 0) + 1
                    lack_of_fit[i_lam] += np.inf
                    continue

                ll, holdout_reason = gp_nll_safe(
                    r_te, a_te, xi_hat, nu_hat,
                    unidentified_bins=diag.unidentified_bins,
                )
                if np.isfinite(ll):
                    lack_of_fit[i_lam] += ll
                else:
                    lack_of_fit[i_lam] += np.inf
                    key = holdout_reason or "non_finite_holdout"
                    holdout_inf_reasons[key] = holdout_inf_reasons.get(key, 0) + 1

        if n_usable_folds == 0:
            i_sel = int(np.argmax(grid))
            lam_val = float(grid[i_sel])
            return lam_val, 0, 0, 0, 0, {
                "status": "no_usable_folds",
                "no_solve_reason": "no_usable_folds",
                "cv_uninformative": True,
                "n_usable_folds": 0,
                "n_empty_folds": n_empty_folds,
                "selected_lambda": lam_val,
                "selected_index": i_sel,
                "holdout_inf_reasons": holdout_inf_reasons,
                "solver_failure_reasons": solver_failure_reasons,
            }

        if not np.isfinite(lack_of_fit).any():
            i_sel = int(np.argmax(grid))
            status = "all_infinite_fallback"
            cv_uninformative = True
        else:
            i_sel = int(np.argmin(lack_of_fit))
            status = "finite_selection"
            cv_uninformative = False

        lam_val = float(grid[i_sel])
        s_sel = int(solves[i_sel])
        f_sel = int(failed[i_sel])
        s_oth = int(solves.sum() - solves[i_sel])
        f_oth = int(failed.sum() - failed[i_sel])
        return lam_val, s_sel, f_sel, s_oth, f_oth, {
            "status": status,
            "no_solve_reason": None,
            "cv_uninformative": cv_uninformative,
            "n_usable_folds": n_usable_folds,
            "n_empty_folds": n_empty_folds,
            "selected_lambda": lam_val,
            "selected_index": i_sel,
            "lack_of_fit": [float(v) for v in lack_of_fit],
            "holdout_inf_reasons": holdout_inf_reasons,
            "solver_failure_reasons": solver_failure_reasons,
        }

    def _fit_gp_solve_with_diag(
        self,
        rsd: np.ndarray,
        a_exc: np.ndarray,
        per_bin_max_above: np.ndarray,
        lam: float,
        *,
        n_bins: int | None = None,
        solver: GPSolverName | None = None,
        solver_options: GPSolverConfig | NelderMeadConfig | None = None,
    ) -> tuple[float, np.ndarray, bool, GPSolveDiagnostic]:
        """Dispatch non-legacy GP tail solve and return diagnostic record."""
        n_bins = self.n_bins if n_bins is None else int(n_bins)
        eff_solver = getattr(self, "gp_solver", DEFAULT_GP_SOLVER) if solver is None else solver
        eff_opts = (
            getattr(self, "gp_solver_options", None)
            if solver is None
            else solver_options
        )
        if eff_solver == "lbfgsb_feasible":
            cfg = eff_opts if isinstance(eff_opts, GPSolverConfig) else GPSolverConfig()
            return solve_gp_lbfgsb_feasible(
                rsd, a_exc, per_bin_max_above, float(lam), n_bins=n_bins, config=cfg,
            )
        if eff_solver == "nelder_mead":
            cfg = eff_opts if isinstance(eff_opts, NelderMeadConfig) else NelderMeadConfig()
            return solve_gp_nelder_mead(
                rsd, a_exc, per_bin_max_above, float(lam), n_bins=n_bins, config=cfg,
            )
        raise ValueError(f"_fit_gp_solve_with_diag called with legacy solver {eff_solver!r}")

    def _fit_gp(
        self, rsd: np.ndarray, a_exc: np.ndarray,
        per_bin_max_above: np.ndarray, lam: float, n_bins: int | None = None,
    ) -> tuple[float, np.ndarray]:
        xi_hat, nu_hat, _ = self._fit_gp_solve(rsd, a_exc, per_bin_max_above, lam,
                                               n_bins=n_bins)
        return xi_hat, nu_hat

    def _fit_gp_solve(
        self, rsd: np.ndarray, a_exc: np.ndarray,
        per_bin_max_above: np.ndarray, lam: float, n_bins: int | None = None,
        *,
        gp_solver: GPSolverName | None = None,
        gp_solver_options: GPSolverConfig | NelderMeadConfig | None = None,
    ) -> tuple[float, np.ndarray, bool]:
        """:meth:`_fit_gp` and the ``success`` flag of the optimiser.

        The estimates are those of :meth:`_fit_gp`. The flag is False with
        no excess. The bootstrap fit records the flags (``final_ok``,
        ``cv_failed``, ``cv_failed_other``). Under legacy ``"powell"``, no value of the fit reads them.
        """
        n_bins = self.n_bins if n_bins is None else int(n_bins)
        eff_solver = getattr(self, "gp_solver", DEFAULT_GP_SOLVER) if gp_solver is None else gp_solver
        if eff_solver != "powell":
            eff_opts = (
                getattr(self, "gp_solver_options", None)
                if gp_solver is None
                else gp_solver_options
            )
            xi_hat, nu_hat, ok, _ = self._fit_gp_solve_with_diag(
                rsd, a_exc, per_bin_max_above, lam,
                n_bins=n_bins, solver=eff_solver, solver_options=eff_opts,
            )
            return xi_hat, nu_hat, ok

        if rsd.size == 0:
            return np.nan, np.full(n_bins, np.nan), False

        # Method-of-moments init (MarginalModel.m:1099)
        xbar = rsd.mean()
        s2 = rsd.var() if rsd.size > 1 else 1.0
        if s2 <= 0:
            s2 = 1.0
        sigma0 = max(xbar * (xbar ** 2 / s2 + 1.0), 1e-3)
        xi0 = 0.0
        p0 = np.concatenate([[xi0], np.log(np.full(n_bins, sigma0))])

        result = minimize(
            _gp_pnll_packed_vectorised,
            p0,
            args=(rsd, a_exc, per_bin_max_above, lam, n_bins),
            method="Powell",
            options={"xtol": 1e-4, "ftol": 1e-5, "maxiter": 5000, "disp": False},
        )
        xi_hat = float(result.x[0])
        nu_hat = np.exp(result.x[1:])
        return xi_hat, nu_hat, bool(result.success)

    def fit_tail_at_threshold(
        self,
        thresholds,
        *,
        lam: float = 0.0,
        return_ok: bool = False,
        gp_solver: Any = UNSET_GP_SOLVER,
        gp_solver_options: Any = None,
    ):
        """Fit the shared-shape GP tail on all peaks at fixed bin thresholds.

        An opt-in tail fit: no bootstrap, no NEP draw and no Gamma body.
        The penalised likelihood and the optimiser are those of :meth:`fit`.
        With one bin, or with ``lam=0``, the scale penalty has no effect.
        Nothing on the instance changes.

        With a ``storm_barrier`` (a catalogue-origin model), a bin with a
        threshold below the barrier is invalid. It is out of the excesses,
        the likelihood and the scale penalty, and it gets no scale: the fit
        uses the valid bins only, with compacted indices
        (:meth:`below_barrier_bins`). With no valid bin, no likelihood is
        evaluated.

        Returns
        -------
        (xi, nu)
            The shared GP shape and the GP scale of each bin (NaN for a bin
            with no exceedances or below the barrier).
        (xi, nu, ok)
            With ``return_ok=True``: ``ok`` is the ``success`` flag of the
            optimiser (False with no excess). With no valid bin no solve is
            done, and ``ok`` is True.
        """
        if not hasattr(self, "peaks"):
            raise RuntimeError("data not locked in")
        solver_name, _, resolved_opts = validate_solver_and_options(
            gp_solver, gp_solver_options
        )
        lam_val = validate_scalar_lambda(lam) if solver_name != "powell" else float(lam)
        thr = np.broadcast_to(np.asarray(thresholds, float), (self.n_bins,))
        invalid = self._below_barrier(thr)
        if invalid.any():
            xi, nu, ok = self._fit_tail_valid_bins(
                thr, invalid, lam_val,
                gp_solver=solver_name, gp_solver_options=resolved_opts,
            )
            return (xi, nu, ok) if return_ok else (xi, nu)
        y, b = self.peaks, self.peaks_bin
        exc = y > thr[b]
        rsd = y[exc] - thr[b][exc]
        a_exc = b[exc]
        per_bin_max_above = np.full(self.n_bins, -np.inf)
        for k in np.unique(a_exc):
            per_bin_max_above[k] = self.bn_max[k] - thr[k]
        xi, nu, ok = self._fit_gp_solve(
            rsd, a_exc, per_bin_max_above, lam_val,
            gp_solver=solver_name, gp_solver_options=resolved_opts,
        )
        empty = np.bincount(a_exc, minlength=self.n_bins) == 0
        nu = np.where(empty, np.nan, nu)
        return (xi, nu, ok) if return_ok else (xi, nu)

    def below_barrier_bins(self, thresholds) -> np.ndarray:
        """The bins of ``thresholds`` below ``storm_barrier`` (all False with none)."""
        return self._below_barrier(
            np.broadcast_to(np.asarray(thresholds, float), (self.n_bins,)))

    def _fit_tail_valid_bins(
        self,
        thr: np.ndarray,
        invalid: np.ndarray,
        lam: float,
        *,
        gp_solver: GPSolverName | None = None,
        gp_solver_options: GPSolverConfig | NelderMeadConfig | None = None,
    ) -> tuple[float, np.ndarray, bool]:
        keep = np.flatnonzero(~invalid)
        nu = np.full(self.n_bins, np.nan)
        if keep.size == 0:
            return np.nan, nu, True
        compact = np.full(self.n_bins, -1)
        compact[keep] = np.arange(keep.size)
        y, b = self.peaks, self.peaks_bin
        exc = (y > thr[b]) & ~invalid[b]
        rsd = y[exc] - thr[b][exc]
        a_exc = compact[b[exc]]
        per_bin_max_above = np.full(keep.size, -np.inf)
        for j in np.unique(a_exc):
            per_bin_max_above[j] = self.bn_max[keep[j]] - thr[keep[j]]
        xi, nu_c, ok = self._fit_gp_solve(
            rsd, a_exc, per_bin_max_above, lam,
            n_bins=keep.size,
            gp_solver=gp_solver,
            gp_solver_options=gp_solver_options,
        )
        empty = np.bincount(a_exc, minlength=keep.size) == 0
        nu[keep] = np.where(empty, np.nan, nu_c)
        return xi, nu, ok

    # ----------------------------------------------------------- return values

    def return_value(
        self,
        T: float,
        bins: int | str | Sequence[int | str] | None = None,
        n_mc: int = 10_000,
        quantiles: tuple[float, ...] = (0.025, 0.5, 0.975),
        return_samples: bool = False,
        seed: int | None = None,
    ):
        """Monte Carlo T-year return value over a bin subset.

        ``bins`` accepts an integer index, a string label, a sequence of
        either, or ``None`` for the omni (all-bin) aggregate. Labels are
        resolved against ``self.bin_labels``; an unknown label raises
        ``ValueError`` with the available labels listed. An out-of-range
        index raises ``ValueError`` with the valid range.

        Delegates to :func:`py_covx.return_values.return_value`.
        """
        from py_covx.return_values import return_value as _rv

        resolved = self._resolve_bins(bins)
        return _rv(
            self,
            bins=resolved,
            T=T,
            n_mc=n_mc,
            quantiles=quantiles,
            return_samples=return_samples,
            seed=seed,
        )

    def _resolve_bins(self, bins) -> list[int]:
        """Resolve a polymorphic ``bins`` spec to a list of integer indices."""
        if bins is None:
            return list(range(self.n_bins))
        if isinstance(bins, str):
            return [self._label_to_index(bins)]
        if isinstance(bins, (int, np.integer)):
            self._validate_index(int(bins))
            return [int(bins)]
        out: list[int] = []
        for b in bins:
            if isinstance(b, str):
                out.append(self._label_to_index(b))
            else:
                idx = int(b)
                self._validate_index(idx)
                out.append(idx)
        return out

    def _label_to_index(self, label: str) -> int:
        try:
            return self.bin_labels.index(label)
        except ValueError:
            raise ValueError(
                f"label {label!r} not in model.bin_labels; "
                f"available: {self.bin_labels}"
            ) from None

    def _validate_index(self, idx: int) -> None:
        if not 0 <= idx < self.n_bins:
            raise ValueError(
                f"bin index {idx} out of range [0, {self.n_bins})"
            )

    # ------------------------------------------------------------------ plots

    def plot_return_values(
        self,
        bin_labels=None,
        bin_subsets=None,
        return_periods=None,
        n_mc: int = 4_000,
        quantile_levels=(0.025, 0.5, 0.975),
        ax=None,
        figsize=(8.0, 6.0),
        title: str = "Return value curves",
        subtitle: str = "",
        number: str = "",
        ylabel: str = "Return value",
        seed: int = 0,
    ):
        """Plot per-subset return-value curves with bootstrap CI fans.

        Wraps :func:`py_covx.plots.plot_return_values`. When ``ax`` is None,
        creates an album-header figure with the supplied ``title`` /
        ``subtitle`` / ``number`` and carves an Axes from it.

        Default ``bin_subsets`` is ``{"omni": all bins}``.
        """
        from py_covx.plots.return_values import plot_return_values
        from py_covx.plots.style import album_header_plot

        if bin_subsets is None:
            bin_subsets = {"omni": list(range(self.n_bins))}
        _header = ax is None
        if _header:
            fig, ax = album_header_plot(title=title, subtitle=subtitle,
                                         number=number, figsize=figsize)
        return plot_return_values(
            self,
            bin_subsets=bin_subsets,
            return_periods=return_periods,
            n_mc=n_mc,
            quantile_levels=quantile_levels,
            ax=ax,
            figsize=figsize,
            ylabel=ylabel,
            seed=seed,
        )

    def plot_strip(
        self,
        bin_labels=None,
        show_threshold: bool = True,
        ax=None,
        figsize=(8.0, 5.0),
        title: str = "Peaks by bin",
        subtitle: str = "",
        number: str = "",
        ylabel: str = "Peak value",
    ):
        """Sina-style strip plot of stored peaks by bin index.

        ``bin_labels`` defaults to integer bin indices. When
        ``show_threshold`` is True, draws the per-bin median ``psi`` as a
        horizontal tick within each bin column.
        """
        from py_covx.plots.strip import plot_strip
        from py_covx.plots.style import album_header_plot

        if not hasattr(self, "peaks"):
            raise RuntimeError(
                "model.peaks is not stored; call fit() before plot_strip()"
            )
        if bin_labels is None:
            bin_labels = [str(k) for k in range(self.n_bins)]

        psi_med = None
        if show_threshold:
            psi_med = np.array([
                float(np.nanmedian(self.psi[k, :]))
                if np.isfinite(self.psi[k, :]).any() else np.nan
                for k in range(self.n_bins)
            ])

        _header = ax is None
        if _header:
            fig, ax = album_header_plot(title=title, subtitle=subtitle,
                                         number=number, figsize=figsize)
        return plot_strip(
            peaks=self.peaks,
            peaks_bin=self.peaks_bin,
            bin_labels=bin_labels,
            psi_median=psi_med,
            ax=ax,
            figsize=figsize,
            ylabel=ylabel,
        )

    def plot_ensemble(
        self,
        bin_labels=None,
        ax=None,
        figsize=(8.0, 8.0),
        title: str = "Ensemble health",
        subtitle: str = "",
        number: str = "",
    ):
        """Three-panel xi / nu / psi ensemble overview.

        Wraps :func:`py_covx.plots.plot_ensemble`. When ``ax`` is None, builds
        an album-header figure and carves three stacked axes from it.
        """
        from py_covx.plots.ensemble import plot_ensemble
        from py_covx.plots.style import album_header_plot

        if bin_labels is None:
            bin_labels = [str(k) for k in range(self.n_bins)]

        _header = ax is None
        if _header:
            fig, base = album_header_plot(title=title, subtitle=subtitle,
                                           number=number, figsize=figsize)
            base.remove()
            # Three stacked axes below the header (header occupies y > 0.86)
            ax_xi = fig.add_axes([0.10, 0.62, 0.82, 0.18])
            ax_nu = fig.add_axes([0.10, 0.36, 0.82, 0.18])
            ax_psi = fig.add_axes([0.10, 0.08, 0.82, 0.18])
            ax = (ax_xi, ax_nu, ax_psi)
        return plot_ensemble(
            self, bin_labels=bin_labels, ax=ax, figsize=figsize,
        )


# ------------------------------------------------------- vectorised NLL


def _gp_nll_vectorised(
    rsd: np.ndarray, a_exc: np.ndarray, xi: float, nu: np.ndarray,
) -> float:
    """Unpenalised GP negative log-likelihood, summed over all exceedances.

    Vectorised across bins via per-exceedance scale broadcasting.
    """
    if rsd.size == 0:
        return 0.0
    sig_per_exc = nu[a_exc]
    if (sig_per_exc <= 0).any() or np.isnan(sig_per_exc).any():
        return np.inf

    z = rsd / sig_per_exc
    if abs(xi) < 1e-8:
        # Gumbel limit: f(x) = (1/sigma) exp(-z)
        log_pdf = -np.log(sig_per_exc) - z
    else:
        one_plus_xi_z = 1.0 + xi * z
        if (one_plus_xi_z <= 0).any():
            return np.inf
        log_pdf = -np.log(sig_per_exc) - (1.0 / xi + 1.0) * np.log(one_plus_xi_z)
    if not np.isfinite(log_pdf).all():
        return np.inf
    return float(-log_pdf.sum())


def _gp_pnll_packed_vectorised(
    params: np.ndarray,
    rsd: np.ndarray,
    a_exc: np.ndarray,
    per_bin_max_above: np.ndarray,
    lam: float,
    n_bins: int,
) -> float:
    """Penalised packed-parameter NLL for the optimiser."""
    xi = params[0]
    log_sigma = params[1:]
    if log_sigma.size != n_bins:
        return np.inf
    sigma = np.exp(log_sigma)

    if xi < -0.5:
        return np.inf

    # Upper-bound feasibility check for xi < 0 (MATLAB GPLikeNonStationary:1188)
    if xi < 0:
        upper = -sigma / xi
        if (per_bin_max_above > upper).any():
            return np.inf

    nll = _gp_nll_vectorised(rsd, a_exc, xi, sigma)
    if not np.isfinite(nll):
        return np.inf

    # Shrink-to-mean ridge (MarginalModel.m:1196). No leading 0.5 factor.
    penalty = lam * float(np.sum((sigma - sigma.mean()) ** 2))
    return nll + penalty
