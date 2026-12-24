# Copyright © [2023] Shell Global Solutions International B.V. All Rights Reserved.
# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
#
# Modified work: a Python port of parts of covXtreme (MarginalModel.m),
# https://github.com/covXtreme/covXtreme, commit 016a69aefaf8aa92307a8a9ff7a014d0c357e464.
# Changes: translated. The analytic check and the missing-support rules are new.
# See NOTICE.md.
"""Return-value computation for fitted PPC marginal models.

Two paths:

* :func:`return_value` — Monte Carlo, mirroring MATLAB
  ``MarginalModel.sample_RV_MC`` (``MarginalModel.m:355``). Sample per-bin
  draws from the composite Gamma-GP for a single replicate, take the
  bin-wise max as the aggregate, repeat across replicates, percentile.
* :func:`return_value_analytic` — bisection on the per-bin annual
  exceedance mixture (``Σ rate_b · GP_SF(h) = 1/T``), single-replicate
  point estimate. Kept as a sanity check against the MC sampler.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import gamma as gamma_dist, genpareto

from ._gp_solver import (
    canonicalize_bin_indices,
    canonicalize_replicate_index,
    is_nonlegacy_model,
    requested_unidentified_bins,
)
from .marginal import PPCMarginal


@dataclass
class ReturnValueResult:
    """Container for bootstrap-distributed return values."""

    T: float
    bins: list[int]
    quantiles: dict[float, float]
    samples: np.ndarray | None = None  # raw aggregate ensemble, optional


def missing_bin_reason(model: PPCMarginal, bins) -> str:
    """Identify incomplete Gamma-GP inputs before sampling any maxima."""
    k = np.asarray(bins, dtype=int)
    valid = np.isfinite(model.psi[k])
    for field in (model.rate, model.nu):
        valid &= np.isfinite(field[k]) & (field[k] > 0)
    valid &= np.isfinite(model.xi) & (model.nep >= 0) & (model.nep < 1)
    # At zero NEP the entire distribution is the GP tail.
    body = np.isfinite(model.gamma_loc[k, None])
    for field in (model.gamma_shape, model.gamma_scale):
        body = body & np.isfinite(field[k]) & (field[k] > 0)
    valid &= (model.nep == 0) | body
    missing = ~valid.all(axis=0)
    if not missing.any():
        return ""
    labels = ", ".join(str(model.bin_labels[i]) for i in k[~valid.all(axis=1)])
    return (f"missing Gamma-GP support for {labels} in "
            f"{missing.sum()} of {model.n_boot} replicates")


def _gamgp_inv(
    p: np.ndarray,
    xi: float,
    nu: np.ndarray,
    psi: np.ndarray,
    gamma_shape: np.ndarray,
    gamma_scale: np.ndarray,
    gamma_loc: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Composite Gamma-GP inverse CDF (matches MATLAB ``gamgpinv``).

    All array inputs broadcast against ``p``. ``tau`` is the NEP scalar.
    """
    p = np.asarray(p)
    if tau == 0:
        return psi + genpareto.ppf(p, xi, loc=0.0, scale=nu)

    # Below-threshold (Gamma) branch
    f_thr = gamma_dist.cdf(psi - gamma_loc, gamma_shape, loc=0.0, scale=gamma_scale)
    p_gam = np.clip(p * f_thr / tau, 0.0, 1.0)
    x_below = gamma_loc + gamma_dist.ppf(p_gam, gamma_shape, loc=0.0, scale=gamma_scale)

    # Above-threshold (GP) branch
    p_gp = np.clip((p - tau) / (1.0 - tau), 0.0, 1.0)
    x_above = psi + genpareto.ppf(p_gp, xi, loc=0.0, scale=nu)

    return np.where(p < tau, x_below, x_above)


def return_value(
    model: PPCMarginal,
    bins: list[int] | np.ndarray,
    T: float,
    n_mc: int = 10_000,
    quantiles: tuple[float, ...] = (0.025, 0.5, 0.975),
    return_samples: bool = False,
    seed: int | None = None,
) -> ReturnValueResult:
    """Monte Carlo T-year return value over the given covariate subset.

    For each replicate and each MC realisation, draw one composite-CDF
    quantile per bin (``p = 1 + log(U)/λT`` per MATLAB convention), invert
    to the original scale, take the maximum over the subset bins. The
    aggregate samples are pooled across replicates, then percentiled.
    """
    bins = np.asarray(list(bins), dtype=int)
    if bins.size == 0:
        raise ValueError("bins must be non-empty")
    if T <= 0:
        raise ValueError("T must be positive")
    bins = canonicalize_bin_indices(model.n_bins, bins)

    if is_nonlegacy_model(model):
        solve_ok = np.asarray(model.solve_ok, bool)
        has_failed_rep = not bool(solve_ok.all())
        has_req_unid = any(
            bool(requested_unidentified_bins(model, bins, r))
            for r in range(model.n_boot)
        )
        if has_failed_rep or has_req_unid or missing_bin_reason(model, bins):
            nan_samples = np.full(model.n_boot * n_mc, np.nan) if return_samples else None
            return ReturnValueResult(
                T=T,
                bins=bins.tolist(),
                quantiles={q: float("nan") for q in quantiles},
                samples=nan_samples,
            )

    rng = np.random.default_rng(seed)

    aggregate_samples = np.empty(model.n_boot * n_mc)
    offset = 0

    for i_bt in range(model.n_boot):
        xi = model.xi[i_bt]
        if not np.isfinite(xi):
            aggregate_samples[offset : offset + n_mc] = np.nan
            offset += n_mc
            continue

        nu_b = model.nu[bins, i_bt]
        psi_b = model.psi[bins, i_bt]
        rate_b = model.rate[bins, i_bt]
        gs_b = model.gamma_shape[bins, i_bt]
        gc_b = model.gamma_scale[bins, i_bt]
        gl_b = model.gamma_loc[bins]
        tau = model.nep[i_bt]

        # Skip replicates where every requested bin has an undefined GP scale
        # or threshold (e.g. an empty-bin resample). Aggregate over the rest.
        usable = np.isfinite(nu_b) & np.isfinite(psi_b) & (rate_b > 0)
        if not usable.any():
            aggregate_samples[offset : offset + n_mc] = np.nan
            offset += n_mc
            continue
        nu_b = np.where(usable, nu_b, np.nan)
        psi_b = np.where(usable, psi_b, np.nan)
        rate_b = np.where(usable, rate_b, 0.0)

        # rate * T = Poisson mean of peaks in T years
        lt = rate_b * T

        # Per-MC, per-bin draws
        u = rng.uniform(0.0, 1.0, size=(bins.size, n_mc))
        # CDF level for the max of approx lt Poisson-distributed peaks
        # (MarginalModel.m:389)
        with np.errstate(divide="ignore", invalid="ignore"):
            p_cdf = 1.0 + np.log(u) / lt[:, None]
        p_cdf = np.where(np.isfinite(p_cdf) & (p_cdf > 0), p_cdf, np.nan)

        # Invert composite per-bin
        h = _gamgp_inv(
            p_cdf,
            xi=xi,
            nu=nu_b[:, None],
            psi=psi_b[:, None],
            gamma_shape=gs_b[:, None],
            gamma_scale=gc_b[:, None],
            gamma_loc=gl_b[:, None],
            tau=tau,
        )
        # Bin-wise max -> aggregate (NaN-safe; NaN indicates non-occurrence)
        h = np.where(np.isnan(h), -np.inf, h)
        agg = h.max(axis=0)
        agg = np.where(np.isfinite(agg), agg, np.nan)
        aggregate_samples[offset : offset + n_mc] = agg
        offset += n_mc

    finite = aggregate_samples[np.isfinite(aggregate_samples)]
    if finite.size == 0:
        q_values = {q: float("nan") for q in quantiles}
    else:
        q_values = {q: float(np.quantile(finite, q)) for q in quantiles}

    return ReturnValueResult(
        T=T,
        bins=bins.tolist(),
        quantiles=q_values,
        samples=aggregate_samples if return_samples else None,
    )


def return_value_analytic(
    model: PPCMarginal,
    bins: list[int] | np.ndarray,
    T: float,
    replicate: int = 0,
    tol: float = 1e-4,
    max_iter: int = 200,
) -> float:
    """Single-replicate analytic return value via mixture bisection.

    Solve ``Σ_{b ∈ bins} (rate_b · (1 - τ)) · GP_SF(h - psi_b) = 1/T``
    where the per-replicate threshold non-exceedance ``τ`` converts the
    total-peaks rate to an exceedance rate. Useful as a sanity check on
    :func:`return_value`.
    """
    bins = np.asarray(list(bins), dtype=int)
    if bins.size == 0:
        raise ValueError("bins must be non-empty")
    if T <= 0:
        raise ValueError("T must be positive")
    bins = canonicalize_bin_indices(model.n_bins, bins)
    replicate = canonicalize_replicate_index(model.n_boot, replicate)

    if is_nonlegacy_model(model):
        if not bool(model.solve_ok[replicate]):
            return float("nan")
        if requested_unidentified_bins(model, bins, replicate):
            return float("nan")
    xi = model.xi[replicate]
    nu_b = model.nu[bins, replicate]
    psi_b = model.psi[bins, replicate]
    rate_b = model.rate[bins, replicate]
    tau = model.nep[replicate]
    if is_nonlegacy_model(model):
        if not np.isfinite(xi):
            return float("nan")
        usable = np.isfinite(nu_b) & (nu_b > 0.0) & np.isfinite(psi_b) & np.isfinite(rate_b)
        if not (usable & (rate_b > 0)).all():
            return float("nan")

    target = 1.0 / T

    def annual_exc(h):
        return float(np.sum(rate_b * (1.0 - tau) * genpareto.sf(h, xi, loc=psi_b, scale=nu_b)))

    if not np.isfinite(psi_b).any():
        return float("nan")
    lo = float(np.nanmin(psi_b))
    hi = float(np.nanmax(psi_b)) + 100.0
    if not np.isfinite(annual_exc(lo)):
        return float("nan")
    # widen hi until annual_exc(hi) < target
    for _ in range(50):
        val_hi = annual_exc(hi)
        if not np.isfinite(val_hi):
            return float("nan")
        if val_hi < target:
            break
        hi *= 2.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        val_mid = annual_exc(mid)
        if not np.isfinite(val_mid):
            return float("nan")
        if val_mid > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)
