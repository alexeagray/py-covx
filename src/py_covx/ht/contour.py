# Copyright © [2023] Shell Global Solutions International B.V. All Rights Reserved.
# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
#
# Modified work: a Python port of parts of covXtreme (Contour.m, HeffernanTawn.m, MarginalModel.m),
# https://github.com/covXtreme/covXtreme, commit 016a69aefaf8aa92307a8a9ff7a014d0c357e464.
# Changes: translated for the HTDns method only. New density evaluation. Refuses fits
# with failed replicates.
# See NOTICE.md.
"""HTDns environmental contour from a fitted ``HTConditional`` model.

Pure NumPy/SciPy port of covXtreme's ``Contour(HT, Mrg, OptCnt)`` +
``makeContours`` with ``OptCnt.Mth = {'HTDns'}``: importance-sampled
simulation, KDE iso-density curve, NumPy-friendly result dataclass.

Lock point per ``(bin, return_period)`` is ``(x_q50_T, conditional_median_y
at x_q50_T)``, exactly as ``Contour.GetLockPoint`` computes it via
``HT.GetSummary('quantile', 0.5)``. The omni row is the rate-weighted
Monte Carlo over all bins; rate weighting is already baked into
``Mrg(1).Rat`` inside ``MarginalModel.sample_RV_MC``, so the omni lock is
just the last row of ``LvlOrg``. No additional weighting in this layer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Sequence

import numpy as np

from py_covx.ht._solver_config import require_ht_solve_ok
from py_covx.ht.conditional import HTSimulation
from py_covx.ht.margins import (
    _gamgp_inv_per_obs,
    gamgp_inv,
    laplace_cdf,
    laplace_inv,
)
from py_covx.ht.simulate import _cov_resample_pick, _draw_residuals, simulate_is

if TYPE_CHECKING:
    from py_covx.ht.conditional import HTConditional
    from py_covx.marginal import PPCMarginal


@dataclass(frozen=True)
class HTDnsContourResult:
    """Result of a HTDns contour computation.

    Attributes
    ----------
    return_periods
        Return-period levels (years) at which contours were computed.
        Shape ``(n_lvl,)``.
    bin_labels
        Length ``n_bins + 1``. Last entry is ``"Omni"``.
    contours
        Nested list ``contours[i_bin][i_lvl] -> ndarray (2, n_pnt)`` giving
        the contour vertices on the original (physical) scale. Multi-segment
        contours are NaN-column-separated within the same array. Missing
        bin/level combinations (e.g. empty bins) are ``None``.
    lock_points
        Shape ``(n_bins + 1, n_lvl, 2)``: ``(x_lock, y_lock)`` per
        ``(bin, return_period)``.
    simulation
        The importance-sampled H&T realisations on which the contour was
        computed. Exposed for downstream weighting / diagnostics.
    """

    return_periods: np.ndarray
    bin_labels: list[str]
    contours: list[list[np.ndarray | None]]
    lock_points: np.ndarray
    simulation: HTSimulation = field(repr=False)


def htdns_contour(
    ht: "HTConditional",
    mrg_x: "PPCMarginal",
    mrg_y: "PPCMarginal",
    *,
    return_periods: Sequence[float],
    n_sml: int = 1_000_000,
    n_pnt: int = 200,
    n_grd: int = 50,
    bnd_wdt_scl: float = 0.02,
    seed: int = 0,
) -> HTDnsContourResult:
    """HTDns environmental contour for a fitted H&T model.

    Parameters
    ----------
    ht
        Fitted :class:`HTConditional`.
    mrg_x, mrg_y
        The same paired marginals supplied to ``ht``. Used to set
        ``Mrg(1).RtrPrd`` so MATLAB's HT/Contour know which return periods
        to compute the lock points at.
    return_periods
        Return-period levels (years).
    n_sml
        Number of importance-sampled realisations.
    n_pnt
        Number of points on each contour line.
    n_grd
        Number of grid cells per axis for the density estimate.
    bnd_wdt_scl
        Bandwidth scale for the kernel density estimator.
    seed
        Drives the importance-sampling RNG.

    Returns
    -------
    HTDnsContourResult
    """
    rtr = np.asarray(return_periods, dtype=float).ravel()
    if rtr.size == 0:
        raise ValueError("return_periods must contain at least one entry")

    return _htdns_native(
        ht, mrg_x, mrg_y, return_periods=rtr,
        n_sml=n_sml, n_pnt=n_pnt, n_grd=n_grd,
        bnd_wdt_scl=bnd_wdt_scl, seed=seed,
    )


def _htdns_native(
    ht: "HTConditional",
    mrg_x: "PPCMarginal", mrg_y: "PPCMarginal",
    *,
    return_periods: np.ndarray,
    n_sml: int, n_pnt: int, n_grd: int,
    bnd_wdt_scl: float, seed: int,
) -> HTDnsContourResult:
    """HTDns contour: importance-sample + KDE iso-density.

    See :func:`htdns_contour` for the wrapper. ``n_pnt`` is currently
    ignored (the iso-density curve has whatever vertex count the contour
    generator emits).
    """
    raw = ht._raw
    if raw is None or "Alp" not in raw:
        raise RuntimeError(
            "HTConditional.fit() must be called before htdns_contour(...)"
        )
    ht._require_solve_ok("compute a contour")
    if not ht._marginals_unchanged(mrg_x, mrg_y):
        raise ValueError(
            "mrg_x and mrg_y are not the marginals of the conditional fit"
        )

    # n_sml is approximate — split across bins so we get ~n_sml total.
    n_rls = max(1, int(n_sml) // max(mrg_x.n_bins, 1))
    sim = simulate_is(
        raw, mrg_x, mrg_y, n_rls=n_rls, seed=seed,
        sample_local_resid=ht.sample_local_resid,
    )
    contours, lock_points = htdns_contour_native(
        sim, mrg_x, mrg_y,
        return_periods=return_periods,
        n_grd=n_grd,
        bnd_wdt_scl=bnd_wdt_scl,
        ht_state=raw,                # critical: conditional lock-point math
        sample_local_resid=ht.sample_local_resid,
    )
    sim_dc = HTSimulation(
        A=sim["A"], i_bt=sim["I"], org=sim["Org"],
        stn_mrg=sim["StnMrg"], unf=sim["Unf"],
    )
    labels = list(mrg_x.bin_labels) + ["Omni"]
    return HTDnsContourResult(
        return_periods=return_periods.copy(),
        bin_labels=labels,
        contours=contours,
        lock_points=lock_points,
        simulation=sim_dc,
    )

# ----------------------------------------------------------------------
# Lock points + KDE iso-density curve (Contour.m: GetLockPoint via
# MarginalModel.sample_RV_MC + SampleYgX_Stn + GetSummary; HTDensity
# + makeContours for the curve itself).
# ----------------------------------------------------------------------

def _summary_median(v: np.ndarray) -> float:
    """Median with covXtreme's ``GetSummary`` conventions (HeffernanTawn.m:751):
    NaN counts as -Inf in the ordering; a non-finite median reports as NaN.
    """
    v = np.where(np.isnan(v), -np.inf, v)
    med = float(np.median(v))
    return med if np.isfinite(med) else float("nan")


def _lock_points_native(
    ht_state: dict,
    mrg_x: "PPCMarginal", mrg_y: "PPCMarginal",
    return_periods: np.ndarray,
    *,
    n_rls_per_bin: int = 10_000,
    seed: int = 0,
    return_sml: bool = False,
    sample_local_resid: bool = True,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Lock points: ``(median X_T-yr, conditional median Y | X = X_T-yr)``
    per (bin, return period).

    Mirrors covXtreme's ``HT.GetSummary('quantile', 0.5)`` on ``HT.RVSml``
    (the return-value simulation populated by
    ``RVSimulations`` → ``SimulateMC(Mrg, "retValX", ...)``).

    The associated value is the conditional median Y|X. It is not the
    T-yr value of the marginal Y, which is the **marginal Y** quantile at
    the probability used for X.

    Algorithm (following ``MarginalModel.sample_RV_MC`` +
    ``HeffernanTawn.SampleYgX_Stn`` + ``GetSummary``):

    1. Pick one random bootstrap replicate per realisation, **shared
       across bins and return periods** (MarginalModel.m:381) so the
       omni argmax compares bins within a single replicate.
    2. Per (bin k, return period T): sample X's non-exceedance
       probability from the T-yr-maximum law
       ``U = 1 + log(rand)/(rate[k]·T)`` with ``U < 0`` flagging
       non-occurrence of the bin's T-yr event (MarginalModel.m:388-392).
       Bins with zero rate in a replicate never occur.
    3. Compute X on Laplace standard margins via ``laplace_inv(U)``.
       (Quantiles are preserved by the marginal-to-Laplace transform.)
    4. Above the H&T threshold: apply the H&T model on Laplace margins,
       ``Y_lap = α(k) · X_lap + X_lap^β · (μ + σ · Z)``, with ``Z``
       drawn from the replicate's empirical residual pool.
       At or below the threshold: keep X and draw Y empirically from
       the replicate's below-threshold (X, Y) pairs in the same bin,
       weighted by squared-exponential distance in X
       (``SampleYgX_Stn`` → ``CovResampling``,
       ``ResampleDistScale = sqrt(500)``; HeffernanTawn.m:33,809-818,
       866-891). An empty bin pool yields -Inf, matching MATLAB's
       ``ZSamp(isnan(ZSamp)) = -Inf`` substitution.
    5. Transform back to original margins via the composite Gamma-GP
       inverse. Non-occurrence (-Inf on Laplace scale) maps through
       ``laplace_cdf → 0 → gamgp_inv(0) = gamma_loc``, exactly as
       MATLAB's ``INV(0) = GmmLct`` round trip in ``SimulateMC``.
    6. Per-bin lock point: medians of (X_orig, Y_orig) over **all**
       realisations — non-occurrence included — per ``GetSummary``
       (NaN → -Inf in the ordering; a non-finite median reports NaN).
    7. Omni: per-realisation argmax-X across bins (coherent because the
       replicate index is shared), with the corresponding Y, then the
       same medians.

    Parameters
    ----------
    ht_state
        Dict produced by :func:`fit_native` with keys ``Alp``, ``Bet``,
        ``Mu``, ``Sig``, ``Thr``, ``NEP``, ``Rsd``, ``A``, ``X``, ``Y``.
    mrg_x, mrg_y
        Paired fitted marginals.
    return_periods
        Years.
    n_rls_per_bin
        Number of T-yr realisations sampled per bin.
    seed
        RNG seed.
    return_sml
        If True, also return the realisation arrays (covXtreme's
        ``RVSml`` analogue): dict with ``I`` (n_rls,) shared replicate
        index and ``X``/``Y`` (n_bins + 1, n_rls, n_lvl) original-margin
        realisations (last row omni). Used by tests and diagnostics.

    Returns
    -------
    lvl_org : (n_bins + 1, n_lvl, 2)
        Lock points ``[:, :, 0]`` = X (e.g. Hs), ``[:, :, 1]`` = Y
        (e.g. Tp). The last row is Omni. If ``return_sml``, the tuple
        ``(lvl_org, sml)`` instead.

    Raises
    ------
    ValueError
        If a robust-mode fit has a failed replicate.
    """
    require_ht_solve_ok(ht_state, "compute lock points")
    return_periods = np.asarray(return_periods, dtype=float)
    n_lvl = return_periods.size
    n_bins = mrg_x.n_bins
    n_boot = mrg_x.n_boot
    rng = np.random.default_rng(seed)

    alpha_arr = np.asarray(ht_state["Alp"], dtype=float)   # (n_alpha, 1, n_boot)
    beta_arr  = np.asarray(ht_state["Bet"], dtype=float).reshape(-1)  # (n_boot,)
    mu_arr    = np.asarray(ht_state["Mu"],  dtype=float).reshape(-1)
    sigma_arr = np.asarray(ht_state["Sig"], dtype=float).reshape(-1)
    thr_arr   = np.atleast_1d(np.asarray(ht_state["Thr"], dtype=float)).reshape(-1)
    rsd_per_boot = ht_state["Rsd"]
    rsd_ind_per_boot = ht_state.get("RsdInd")
    n_alpha = alpha_arr.shape[0]
    X_boot = np.asarray(ht_state["X"], dtype=float)          # (n_dat, n_boot)
    Y_boot = np.asarray(ht_state["Y"], dtype=float)          # (n_dat, n_boot)
    A_boot = np.asarray(ht_state["A"], dtype=int)            # (n_dat, n_boot)

    rate = np.asarray(mrg_x.rate, dtype=float)               # (n_bins, n_boot)
    lvl_org = np.full((n_bins + 1, n_lvl, 2), np.nan)
    if return_sml:
        sml_x = np.full((n_bins + 1, n_rls_per_bin, n_lvl), np.nan)
        sml_y = np.full((n_bins + 1, n_rls_per_bin, n_lvl), np.nan)

    # One bootstrap replicate per realisation, shared across bins and
    # return periods (MarginalModel.m:381: Sml.I = randi(nBoot,1,nRls)) —
    # the omni argmax must compare bins within a single replicate.
    i_bt = rng.integers(0, n_boot, size=n_rls_per_bin)
    thr_per_rls = thr_arr[i_bt]

    for il, T in enumerate(return_periods):
        per_bin_x = np.full((n_bins, n_rls_per_bin), np.nan)
        per_bin_y = np.full((n_bins, n_rls_per_bin), np.nan)

        for k in range(n_bins):
            r_per = rate[k, i_bt]

            # T-yr-maximum law (MarginalModel.m:388-392):
            # U = 1 + log(rand)/(rate·T); U < 0 → the bin's T-yr event
            # does not occur in this realisation. rate == 0 gives
            # U = -inf, i.e. an empty bin never occurs.
            with np.errstate(divide="ignore", invalid="ignore"):
                u = 1.0 + np.log(rng.uniform(size=n_rls_per_bin)) / (r_per * T)
            occ = u >= 0.0

            x_lap = np.full(n_rls_per_bin, -np.inf)
            x_lap[occ] = laplace_inv(u[occ])
            y_lap = np.full(n_rls_per_bin, -np.inf)

            above = occ & (x_lap > thr_per_rls)
            below = occ & ~above

            # H&T model above the threshold — per-boot α / β / μ / σ,
            # residuals drawn from the chosen bootstrap's pool.
            if above.any():
                i_above = i_bt[above]
                alpha_per = (
                    alpha_arr[k, 0, i_above] if n_alpha > 1
                    else alpha_arr[0, 0, i_above]
                )
                beta_per  = beta_arr[i_above]
                mu_per    = mu_arr[i_above]
                sigma_per = sigma_arr[i_above]

                # Residuals: bin-local with global fallback by default
                # (SampleYgX_Stn -> BinResampling, HeffernanTawn.m:797-808).
                Z = np.zeros(int(above.sum()))
                for ib in np.unique(i_above):
                    mask_b = i_above == ib
                    rsd_b = np.asarray(rsd_per_boot[ib], dtype=float)
                    rsd_ind_b = (
                        np.asarray(rsd_ind_per_boot[ib], dtype=int)
                        if rsd_ind_per_boot is not None else None
                    )
                    Z[mask_b] = _draw_residuals(
                        rng, rsd_b, rsd_ind_b,
                        np.full(int(mask_b.sum()), k, dtype=int),
                        local=sample_local_resid,
                    )

                xa = x_lap[above]
                with np.errstate(invalid="ignore"):
                    y_lap[above] = (alpha_per * xa
                                    + (xa ** beta_per) * (mu_per + sigma_per * Z))

            # At/below the threshold: keep X, resample Y from the
            # replicate's below-threshold (X, Y) pairs in this bin,
            # weighted by squared-exponential distance in X
            # (SampleYgX_Stn → CovResampling, HeffernanTawn.m:809-818,
            # 866-891). Empty bin pool → -inf (MATLAB's NaN → -Inf).
            if below.any():
                idx_below = np.flatnonzero(below)
                for ib in np.unique(i_bt[idx_below]):
                    rows = idx_below[i_bt[idx_below] == ib]
                    pool_mask = (X_boot[:, ib] <= thr_arr[ib]) & (A_boot[:, ib] == k)
                    x_pool = X_boot[pool_mask, ib]
                    y_pool = Y_boot[pool_mask, ib]
                    if x_pool.size == 0:
                        continue
                    picks = _cov_resample_pick(x_pool, x_lap[rows], rng)
                    y_lap[rows] = y_pool[picks]

            # Back-transform to original margins per replicate. The
            # composite inverse at p = 0 returns gamma_loc, matching
            # MATLAB's INV(0) = GmmLct for non-occurrence / -inf rows.
            x_unif = laplace_cdf(x_lap)
            y_unif = laplace_cdf(y_lap)
            x_orig = np.full(n_rls_per_bin, np.nan)
            y_orig = np.full(n_rls_per_bin, np.nan)
            for ib in np.unique(i_bt):
                mask_b = i_bt == ib
                a_arr = np.full(int(mask_b.sum()), k, dtype=int)
                x_orig[mask_b] = _gamgp_inv_per_obs(x_unif[mask_b], mrg_x, a_arr, int(ib))
                y_orig[mask_b] = _gamgp_inv_per_obs(y_unif[mask_b], mrg_y, a_arr, int(ib))

            per_bin_x[k] = x_orig
            per_bin_y[k] = y_orig

        # Per-bin lock points: medians over ALL realisations
        # (GetSummary: NaN → -Inf in the ordering, non-finite → NaN out).
        for k in range(n_bins):
            lvl_org[k, il, 0] = _summary_median(per_bin_x[k])
            lvl_org[k, il, 1] = _summary_median(per_bin_y[k])

        # Omni: per-realisation argmax X across bins (replicate index is
        # shared across bins, so the comparison is within one replicate),
        # taking the corresponding Y.
        X_stack = np.where(np.isnan(per_bin_x), -np.inf, per_bin_x)
        Y_stack = np.where(np.isnan(per_bin_y), -np.inf, per_bin_y)
        argmax_b = np.argmax(X_stack, axis=0)
        cols = np.arange(n_rls_per_bin)
        omni_x = X_stack[argmax_b, cols]
        omni_y = Y_stack[argmax_b, cols]
        lvl_org[n_bins, il, 0] = _summary_median(omni_x)
        lvl_org[n_bins, il, 1] = _summary_median(omni_y)

        if return_sml:
            sml_x[:n_bins, :, il] = per_bin_x
            sml_y[:n_bins, :, il] = per_bin_y
            sml_x[n_bins, :, il] = np.where(np.isfinite(omni_x), omni_x, np.nan)
            sml_y[n_bins, :, il] = np.where(np.isfinite(omni_y), omni_y, np.nan)

    if return_sml:
        return lvl_org, {"I": i_bt, "X": sml_x, "Y": sml_y}
    return lvl_org


def htdns_contour_native(
    sim: dict,
    mrg_x: "PPCMarginal", mrg_y: "PPCMarginal",
    *,
    return_periods: np.ndarray,
    n_grd: int = 50,
    bnd_wdt_scl: float = 0.02,
    ht_state: dict | None = None,
    sample_local_resid: bool = True,
) -> tuple[list[list[np.ndarray | None]], np.ndarray]:
    """HTDns: iso-density contour through the lock point for each (bin, RP).

    Mirrors ``Contour.HTDensity`` (Contour.m:300): grid the simulated cloud
    on the original scale, kernel-smooth weighted by ``fog = exp(sum logfog)
    * W``, find the contour line at the density value of the lock-point cell.

    Parameters
    ----------
    sim
        Importance-sampled simulation from :func:`simulate_is`.
    mrg_x, mrg_y
        Paired fitted marginals.
    return_periods
        Years.
    n_grd, bnd_wdt_scl
        Density-grid resolution + KDE bandwidth scale.
    ht_state
        Fitted H&T state (dict from :func:`fit_native`). When provided,
        lock points are computed conditionally via :func:`_lock_points_native`
        (matches covXtreme's ``HT.GetSummary``). When omitted, falls back
        to the legacy marginal-only approximation; callers should always
        pass ``ht_state`` for correct results.

    Returns
    -------
    contours : list[list[np.ndarray | None]]
        ``contours[i_bin][i_lvl]`` is a ``(2, n_pnt)`` array of vertices or
        None if no contour was found.
    lock_points : (n_bins + 1, n_lvl, 2)
    """
    return_periods = np.asarray(return_periods, dtype=float)
    n_lvl = return_periods.size
    n_bins = mrg_x.n_bins

    A = np.asarray(sim["A"], dtype=int)
    Org = np.asarray(sim["Org"], dtype=float)
    logfog = np.asarray(sim["logfog"], dtype=float)
    W = np.asarray(sim["W"], dtype=float)

    finite_x = np.isfinite(Org[:, 0])
    finite_y = np.isfinite(Org[:, 1])

    if ht_state is not None:
        lock_points = _lock_points_native(
            ht_state, mrg_x, mrg_y, return_periods,
            sample_local_resid=sample_local_resid,
        )
    else:
        # Legacy fallback — incorrect for the associated value; kept only
        # so old callers don't crash. Emits a one-time deprecation warning.
        import warnings
        warnings.warn(
            "htdns_contour_native called without ht_state; the legacy "
            "lock-point fallback overestimates the associated value. "
            "Pass ht_state=HTConditional._raw for the correct conditional "
            "median Y|X.",
            DeprecationWarning, stacklevel=2,
        )
        lock_points = np.full((n_bins + 1, n_lvl, 2), np.nan)

    contours: list[list[np.ndarray | None]] = []
    for i_bin in range(n_bins + 1):
        row: list[np.ndarray | None] = []
        is_omni = i_bin == n_bins
        if is_omni:
            mask = finite_x & finite_y
        else:
            mask = (A == i_bin) & finite_x & finite_y
        if not mask.any():
            for _ in range(n_lvl):
                row.append(None)
            contours.append(row)
            continue

        x_in = Org[mask, 0]
        y_in = Org[mask, 1]
        w_in = np.exp(np.sum(logfog[mask], axis=1)) * W[mask]
        w_in = np.maximum(w_in, 0.0)
        if w_in.sum() <= 0:
            for _ in range(n_lvl):
                row.append(None)
            contours.append(row)
            continue
        w_in = w_in / w_in.sum()

        for il, T in enumerate(return_periods):
            lp = lock_points[i_bin, il]
            if not np.isfinite(lp).all():
                row.append(None)
                continue

            ylim_fct = 1.3
            xmin = float(x_in.min())
            xmax = float(max(lp[0] * ylim_fct, x_in.max()))
            ymin = float(y_in.min())
            ymax = float(max(y_in.max() * ylim_fct, lp[1] * ylim_fct))
            edge_x = np.linspace(xmin, xmax, n_grd + 1)
            edge_y = np.linspace(ymin, ymax, n_grd + 1)
            grd_x = 0.5 * (edge_x[:-1] + edge_x[1:])
            grd_y = 0.5 * (edge_y[:-1] + edge_y[1:])
            GX, GY = np.meshgrid(grd_x, grd_y, indexing="ij")

            # Weighted product-Gaussian KDE bandwidth: bnd_wdt_scl * range
            bw_x = bnd_wdt_scl * (x_in.max() - x_in.min())
            bw_y = bnd_wdt_scl * (y_in.max() - y_in.min())
            if bw_x <= 0 or bw_y <= 0:
                row.append(None)
                continue
            # Vectorised weighted KDE evaluation across the (n_grd*n_grd) grid.
            gx_flat = GX.ravel()
            gy_flat = GY.ravel()
            # Compute density at each grid cell. Use chunks to avoid
            # n_data*n_grid^2 blowup.
            n_data = x_in.size
            chunk = max(1, 8_000_000 // max(n_data, 1))
            f = np.zeros(gx_flat.size)
            inv2x = 0.5 / (bw_x ** 2)
            inv2y = 0.5 / (bw_y ** 2)
            const = 1.0 / (2.0 * np.pi * bw_x * bw_y)
            for s in range(0, gx_flat.size, chunk):
                ex = (gx_flat[s:s + chunk, None] - x_in[None, :]) ** 2 * inv2x
                ey = (gy_flat[s:s + chunk, None] - y_in[None, :]) ** 2 * inv2y
                f[s:s + chunk] = const * (w_in * np.exp(-(ex + ey))).sum(axis=1)
            f = f.reshape(n_grd, n_grd)

            # Density at the lock-point grid cell
            lx_idx = int(np.clip(np.searchsorted(edge_x, lp[0]) - 1, 0, n_grd - 1))
            ly_idx = int(np.clip(np.searchsorted(edge_y, lp[1]) - 1, 0, n_grd - 1))
            lvl = float(f[lx_idx, ly_idx])
            if not np.isfinite(lvl) or lvl <= 0:
                row.append(None)
                continue

            # Extract iso-density contour at the lock-point density level.
            from contourpy import contour_generator
            gen = contour_generator(GX, GY, f, line_type="Separate")
            vertices_list = gen.lines(lvl)
            if vertices_list is None or len(vertices_list) == 0:
                row.append(None)
                continue

            # Concatenate all closed segments with NaN-column separators —
            # the covXtreme layout.
            chunks = []
            for v in vertices_list:
                v = np.asarray(v, dtype=float)
                if v.size == 0:
                    continue
                chunks.append(v.T)  # (2, n)
            if not chunks:
                row.append(None)
                continue
            out_parts: list[np.ndarray] = []
            for j, c in enumerate(chunks):
                if j > 0:
                    out_parts.append(np.full((2, 1), np.nan))
                out_parts.append(c)
            row.append(np.concatenate(out_parts, axis=1))

        contours.append(row)

    return contours, lock_points
