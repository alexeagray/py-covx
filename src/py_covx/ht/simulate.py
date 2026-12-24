# Copyright © [2023] Shell Global Solutions International B.V. All Rights Reserved.
# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
#
# Modified work: a Python port of parts of covXtreme (HeffernanTawn.m),
# https://github.com/covXtreme/covXtreme, commit 016a69aefaf8aa92307a8a9ff7a014d0c357e464.
# Changes: translated for two variables. The global residual pool is an option. Refuses
# fits with failed replicates.
# See NOTICE.md.
"""Importance-sampled simulation + residual/covariate resampling.

MATLAB counterpart: the simulation half of ``HeffernanTawn.m`` —
``SimulateIS`` (:251), ``BinResampling`` (bin-local residual draws
with global fallback, :826) and ``CovResampling``
(squared-exponential X-distance pair weighting, :866).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from py_covx.ht._solver_config import require_ht_solve_ok
from py_covx.ht.margins import (
    _gamgp_inv_per_obs,
    _gamgp_inv_survivor_per_obs,
    gamgp_inv,
    laplace_cdf,
    laplace_inv,
    laplace_logpdf,
    laplace_sf,
)

if TYPE_CHECKING:
    from py_covx.marginal import PPCMarginal


RESAMPLE_DIST_SCALE = np.sqrt(500.0)  # CovResampling weighting (HeffernanTawn.m:33)

def _cov_resample_pick(
    x_pool: np.ndarray, x_at: np.ndarray, rng: np.random.Generator,
) -> np.ndarray:
    """Squared-exponential X-distance-weighted row picks from a pool
    (``CovResampling``, HeffernanTawn.m:866-891, weight
    ``exp(-0.5 · sqrt(500) · |x_pool - x|)``; zero total weight falls
    back to a uniform draw). Returns pool indices, one per ``x_at`` row.
    """
    w = np.exp(-0.5 * RESAMPLE_DIST_SCALE
               * np.abs(x_pool[None, :] - x_at[:, None]))
    w_sum = w.sum(axis=1)
    uniform_rows = w_sum <= 0
    if uniform_rows.any():
        w[uniform_rows] = 1.0
        w_sum[uniform_rows] = float(x_pool.size)
    cdf = np.cumsum(w / w_sum[:, None], axis=1)
    draws = rng.uniform(size=x_at.size)
    return np.minimum((cdf < draws[:, None]).sum(axis=1), x_pool.size - 1)


def _draw_residuals(
    rng: np.random.Generator,
    rsd_pool: np.ndarray, rsd_bins: np.ndarray | None,
    a_rows: np.ndarray, *, local: bool,
) -> np.ndarray:
    """Residual draws for rows with bin allocation ``a_rows`` from one
    bootstrap's pool.

    ``local=True`` mirrors ``SampleYgX_Stn`` → ``BinResampling``
    (HeffernanTawn.m:797-808): sample from the matching covariate bin,
    falling back to the global pool for bins with no residuals.
    ``local=False`` samples the global pool. Empty pool → zeros.
    """
    n = a_rows.size
    if rsd_pool.size == 0:
        return np.zeros(n)
    if not local or rsd_bins is None:
        return rsd_pool[rng.integers(0, rsd_pool.size, size=n)]
    z = np.empty(n)
    for k in np.unique(a_rows):
        rows = a_rows == k
        pool_k = rsd_pool[rsd_bins == k]
        if pool_k.size > 0:
            z[rows] = pool_k[rng.integers(0, pool_k.size, size=int(rows.sum()))]
        else:
            z[rows] = rsd_pool[rng.integers(0, rsd_pool.size, size=int(rows.sum()))]
    return z


def simulate_is(
    ht_state: dict,
    mrg_x: "PPCMarginal", mrg_y: "PPCMarginal",
    *, n_rls: int, seed: int = 0, sample_local_resid: bool = True,
) -> dict:
    """Importance-sampled realisations from a fitted native H&T state.

    Mirrors covXtreme's ``HeffernanTawn.SimulateIS`` (HeffernanTawn.m:251) in
    its essential behaviour:

    - One realisation per (bin, replicate-draw): the simulation produces
      ``n_rls * n_bins`` rows; each row's bin allocation is fixed and the
      bootstrap index is shared across all bins for a given outer draw.
    - The conditioning variable on standard margins is sampled uniformly
      over ``[F_L^{-1}(1e-7), F_L^{-1}(1-1e-7)]`` (importance distribution).
      The IS weight per row is ``exp(log f_L(G) + log range) * W_bin``.
    - For rows with ``G > threshold_iBt``: apply the H&T model
      ``Y = α G + G^β (μ + σ Z)``. With ``sample_local_resid=True``
      (default, and covXtreme's as-executed behaviour — ``SampleYgX_Stn``
      always bin-matches regardless of ``SmpLclRsdOn``), Z is drawn from
      the bin's residuals with global fallback; ``False`` draws from the
      replicate's global pool (a deliberate escape hatch, not a
      covXtreme mode).
    - For rows with ``G <= threshold``: re-sample empirical Y from
      below-threshold observations in the matching bin/boot, weighted by
      squared-exponential distance in X (``CovResampling``,
      ``ResampleDistScale = sqrt(500)``).

    Then transform back to original margins via the composite Gamma-GP
    inverse for each marginal.

    Returns
    -------
    dict
        Mirroring the subset of ``HT.Sml`` fields used by HTDns:
        ``A`` (n_total,), ``I`` (n_total,), ``W`` (n_total,),
        ``logfog`` (n_total, 2), ``StnMrg`` (n_total, 2), ``Unf`` (n_total, 2),
        ``Org`` (n_total, 2).

    Raises
    ------
    ValueError
        If a robust-mode fit has a failed replicate.
    """
    require_ht_solve_ok(ht_state, "simulate")
    n_bins = mrg_x.n_bins
    n_boot = mrg_x.n_boot
    n_total = int(n_rls) * n_bins

    rng = np.random.default_rng(seed)

    # MATLAB layout: A = [1,1,..(nRls),2,2,...,nBin,nBin,...] when col-major
    # flattened. Equivalent Python row-major form: bin slowest, realisation
    # fastest — but for our use (HTDns aggregates by A only) the actual order
    # doesn't matter, only the per-row association of (A, I, X, Y).
    A = np.repeat(np.arange(n_bins), n_rls)
    I_per_rls = rng.integers(0, n_boot, size=n_rls)
    I = np.tile(I_per_rls, n_bins)

    rate = np.asarray(mrg_x.rate, dtype=float)
    rate_norm = rate / np.maximum(rate.sum(axis=0, keepdims=True), 1e-300)
    W = rate_norm[A, I]

    eps_low = 1e-7
    bnd_low = float(laplace_inv(np.array(eps_low)))
    bnd_high = float(laplace_inv(np.array(1.0 - eps_low)))
    G = rng.uniform(bnd_low, bnd_high, size=n_total)

    logfog = np.zeros((n_total, 2))
    logfog[:, 0] = laplace_logpdf(G) + np.log(bnd_high - bnd_low)
    # Column 1 stays 0: Y on standard margins is sampled (not importance
    # sampled), so no importance correction needed there.

    StnMrg = np.full((n_total, 2), np.nan)
    StnMrg[:, 0] = G

    # Cached H&T fit ensemble
    alpha_arr = np.asarray(ht_state["Alp"], dtype=float)   # (n_alpha, 1, n_boot)
    beta_arr = np.asarray(ht_state["Bet"], dtype=float)    # (1, 1, n_boot)
    mu_arr = np.asarray(ht_state["Mu"], dtype=float)
    sigma_arr = np.asarray(ht_state["Sig"], dtype=float)
    thr_arr = np.asarray(ht_state["Thr"], dtype=float).ravel()  # (n_boot,)
    rsd_per_boot = ht_state["Rsd"]                          # list[(n_exc_b,)]
    rsd_ind_per_boot = ht_state.get("RsdInd")               # list[(n_exc_b,)] | None
    n_alpha = alpha_arr.shape[0]

    # Boot-level data for below-threshold resampling
    X_boot = np.asarray(ht_state["X"], dtype=float)         # (n_dat, n_boot)
    Y_boot = np.asarray(ht_state["Y"], dtype=float)         # (n_dat, n_boot)
    A_boot = np.asarray(ht_state["A"], dtype=int)           # (n_dat, n_boot)

    for i_bt in range(n_boot):
        mask_b = I == i_bt
        if not mask_b.any():
            continue
        thr = float(thr_arr[i_bt])
        above = mask_b & (G > thr)
        below = mask_b & ~(G > thr)

        if above.any():
            a_above = A[above]
            n_above = int(above.sum())
            if n_alpha == 1:
                alpha_per = np.full(n_above, float(alpha_arr[0, 0, i_bt]))
            else:
                alpha_per = alpha_arr[a_above, 0, i_bt]
            beta_b = float(beta_arr[0, 0, i_bt])
            mu_b = float(mu_arr[0, 0, i_bt])
            sigma_b = float(sigma_arr[0, 0, i_bt])

            rsd_b = np.asarray(rsd_per_boot[i_bt], dtype=float)
            rsd_ind_b = (
                np.asarray(rsd_ind_per_boot[i_bt], dtype=int)
                if rsd_ind_per_boot is not None else None
            )
            Z = _draw_residuals(
                rng, rsd_b, rsd_ind_b, a_above, local=sample_local_resid,
            )

            x_above = G[above]
            y_above = (
                alpha_per * x_above
                + (x_above ** beta_b) * (mu_b + sigma_b * Z)
            )
            StnMrg[above, 1] = y_above

        if below.any():
            below_mask_data = X_boot[:, i_bt] <= thr
            if below_mask_data.any():
                x_data_b = X_boot[below_mask_data, i_bt]
                y_data_b = Y_boot[below_mask_data, i_bt]
                a_data_b = A_boot[below_mask_data, i_bt]
                a_below = A[below]
                g_below = G[below]
                n_below = int(below.sum())
                y_below_sim = np.full(n_below, -np.inf)
                for k in range(n_bins):
                    pos = np.flatnonzero(a_below == k)
                    in_bin = a_data_b == k
                    if pos.size == 0 or not in_bin.any():
                        continue
                    # X-distance-weighted pair resampling (SampleYgX_Stn →
                    # CovResampling, HeffernanTawn.m:809-818): keep the
                    # simulated X, take Y from a nearby observed pair.
                    picks = _cov_resample_pick(
                        x_data_b[in_bin], g_below[pos], rng,
                    )
                    y_below_sim[pos] = y_data_b[in_bin][picks]
                StnMrg[below, 1] = y_below_sim

    # NaN/inf cleanup matches covXtreme: any uninitialised rows go to -inf.
    bad = ~np.isfinite(StnMrg[:, 1])
    if bad.any():
        StnMrg[bad, 1] = -np.inf

    Unf = laplace_cdf(StnMrg)
    Org = np.full_like(Unf, np.nan)
    for i_bt in range(n_boot):
        mask_b = I == i_bt
        if not mask_b.any():
            continue
        a_b = A[mask_b]
        Org[mask_b, 0] = _gamgp_inv_per_obs(Unf[mask_b, 0], mrg_x, a_b, i_bt)
        Org[mask_b, 1] = _gamgp_inv_per_obs(Unf[mask_b, 1], mrg_y, a_b, i_bt)

        # Unf == 1 (Laplace CDF round-off for extreme StnMrg) → recover a
        # finite Org via the survivor path (HeffernanTawn.SimulateIS,
        # HeffernanTawn.m:296-302), instead of letting gamgp_inv return inf.
        for d, mrg in ((0, mrg_x), (1, mrg_y)):
            j = mask_b & (Unf[:, d] >= 1.0)
            if j.any():
                q = np.maximum(laplace_sf(StnMrg[j, d]), np.finfo(float).tiny)
                Org[j, d] = _gamgp_inv_survivor_per_obs(q, mrg, A[j], i_bt)

    return {"A": A, "I": I, "W": W, "logfog": logfog,
            "StnMrg": StnMrg, "Unf": Unf, "Org": Org}


