# Copyright © [2023] Shell Global Solutions International B.V. All Rights Reserved.
# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
#
# Modified work: a Python port of parts of covXtreme (MarginalModel.m),
# https://github.com/covXtreme/covXtreme, commit 016a69aefaf8aa92307a8a9ff7a014d0c357e464.
# Changes: translated for Laplace margins, with direct upper-tail calculations.
# See NOTICE.md.
"""Margin transforms: Laplace, GP, Gamma, and the composite Gamma-GP family.

MATLAB counterpart: the transform methods on ``MarginalModel.m`` —
``INV_Standard`` (:657), ``INV_Standard_survivor`` (:671),
``CDF_Standard`` (:685), ``LogPDF_Standard`` (:723) for the Laplace
margin; ``gamgpcdf`` (:1404), ``gamgpinv`` (:1466),
``gamgpinvsurvivor`` (:1486) plus the exact-survivor companions for the
composite Gamma-body / GP-tail, all on the orthogonal Cox-Reid
parameterisation covXtreme uses (``Bet = Omg * conventional_scale``).
:func:`mrg_to_laplace` is the bootstrap-aware ``Margins`` transform
(MarginalModel.m:263) for one ``PPCMarginal`` and one replicate.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.special import gammainc, gammaincc, gammainccinv, gammaincinv

from py_covx._gp_solver import (
    canonicalize_bin_indices,
    canonicalize_replicate_index,
    is_nonlegacy_model,
    requested_unidentified_bins,
)

if TYPE_CHECKING:
    from py_covx.marginal import PPCMarginal


def _check_mrg_replicate_usable(
    mrg: "PPCMarginal", a: np.ndarray, i_bt: int
) -> tuple[np.ndarray, int]:
    """Canonicalize indices and reject failed or unidentified-bin inputs on non-legacy models."""
    r = canonicalize_replicate_index(mrg.n_boot, i_bt)
    a_arr = np.asarray(a, dtype=int)
    a_canon = (
        canonicalize_bin_indices(mrg.n_bins, a_arr)
        if a_arr.size > 0
        else a_arr
    )
    if not is_nonlegacy_model(mrg):
        return a_canon, r
    if not bool(mrg.solve_ok[r]):
        reasons = (
            mrg.replicate_failure_reasons[r]
            if hasattr(mrg, "replicate_failure_reasons") and r < len(mrg.replicate_failure_reasons)
            else ()
        )
        raise ValueError(
            f"cannot apply margin transform on replicate {r}: "
            f"GP solver failed (reasons={reasons})"
        )
    req_unid = requested_unidentified_bins(mrg, np.unique(a_canon), r)
    if req_unid:
        raise ValueError(
            f"cannot apply margin transform on replicate {r}: "
            f"requested unidentified lambda=0 bin(s) {list(req_unid)}"
        )
    return a_canon, r

# ----------------------------------------------------------- Laplace margin

def laplace_inv(u: np.ndarray) -> np.ndarray:
    """Inverse CDF of standard Laplace (mean 0, scale 1).

    Matches ``MarginalModel.INV_Standard`` for the Laplace case
    (MarginalModel.m:663): ``x = sign(0.5 - u) * log(2 * min(1-u, u))``.

    Parameters
    ----------
    u
        Uniform-margin values in [0, 1]. Endpoints (0 or 1) map to ±inf.

    Returns
    -------
    np.ndarray
        Standard-Laplace-margin values, same shape as ``u``.
    """
    u = np.asarray(u, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.sign(0.5 - u) * np.log(2.0 * np.minimum(1.0 - u, u))
    return x


def laplace_inv_survivor(q: np.ndarray) -> np.ndarray:
    """Inverse of survival function for standard Laplace.

    Mirrors ``MarginalModel.INV_Standard_survivor`` (MarginalModel.m:678):
    ``x = sign(q - 0.5) * log(2 * min(q, 1-q))``. Used when the uniform
    transform produces 1 (round-off), to recover the upper-tail value
    via 1 - CDF directly.
    """
    q = np.asarray(q, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.sign(q - 0.5) * np.log(2.0 * np.minimum(q, 1.0 - q))
    return x


def laplace_cdf(x: np.ndarray) -> np.ndarray:
    """CDF of standard Laplace.

    Piecewise definition that's exact at x=0 (the MATLAB formula in
    ``MarginalModel.CDF_Standard`` collapses to 0 at exactly x=0 due to
    ``sign(0) = 0`` — practically harmless in floating point but cleaner
    to handle properly here).
    """
    x = np.asarray(x, dtype=float)
    return np.where(x >= 0, 1.0 - 0.5 * np.exp(-x), 0.5 * np.exp(x))


def laplace_logpdf(x: np.ndarray) -> np.ndarray:
    """log-PDF of standard Laplace."""
    x = np.asarray(x, dtype=float)
    return -np.log(2.0) - np.abs(x)


def laplace_sf(x: np.ndarray) -> np.ndarray:
    """Survivor function of standard Laplace (``Survivor_Standard``,
    MarginalModel.m). Computed directly — not as 1 - CDF — so the upper
    tail stays accurate where the CDF rounds to 1.
    """
    x = np.asarray(x, dtype=float)
    return np.where(x >= 0, 0.5 * np.exp(-x), 1.0 - 0.5 * np.exp(x))


# ------------------------------------------------------ GP / Gamma / composite

def gp_cdf(x: np.ndarray, xi: np.ndarray | float, sigma: np.ndarray | float,
           thr: np.ndarray | float) -> np.ndarray:
    """GP CDF (covXtreme parameterisation; MarginalModel.m:1289)."""
    x = np.asarray(x, dtype=float)
    z = (x - thr) / sigma
    one_plus_xi_z = 1.0 + xi * z
    one_plus_xi_z = np.where(one_plus_xi_z <= 0, 0.0, one_plus_xi_z)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = 1.0 - one_plus_xi_z ** (-1.0 / xi)
    # Gumbel limit (|xi| < 1e-5)
    if np.isscalar(xi):
        if abs(xi) < 1e-5:
            p = 1.0 - np.exp(-z)
    else:
        gumbel = np.abs(xi) < 1e-5
        if np.any(gumbel):
            p = np.where(gumbel, 1.0 - np.exp(-z), p)
    p = np.where(x <= thr, 0.0, p)
    return p


def gp_inv(p: np.ndarray, xi: np.ndarray | float, sigma: np.ndarray | float,
           thr: np.ndarray | float) -> np.ndarray:
    """GP inverse CDF (MarginalModel.m:1202)."""
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = ((1.0 - p) ** (-xi) - 1.0) / xi
    if np.isscalar(xi):
        if abs(xi) < 1e-5:
            z = -np.log(1.0 - p)
    else:
        gumbel = np.abs(xi) < 1e-5
        if np.any(gumbel):
            z = np.where(gumbel, -np.log(1.0 - p), z)
    return thr + sigma * z


def gam_cdf(x: np.ndarray, alp: np.ndarray | float, bet: np.ndarray | float,
            gmm_loc: np.ndarray | float) -> np.ndarray:
    """Gamma CDF in covXtreme's orthogonal (Cox-Reid) parameterisation.

    covXtreme: ``P = gammainc(Z, Alp)`` where ``Z = (X - GmmLct) * Alp/Bet``.
    Equivalent to scipy's ``gamma.cdf(X, a=Alp, loc=GmmLct, scale=Bet/Alp)``.
    Bet here is ``Omg * conventional_scale``.
    """
    x = np.asarray(x, dtype=float)
    z = np.maximum(x - gmm_loc, 0.0)
    z = z * (alp / bet)
    return gammainc(alp, z)


def gam_inv(p: np.ndarray, alp: np.ndarray | float, bet: np.ndarray | float,
            gmm_loc: np.ndarray | float) -> np.ndarray:
    """Gamma inverse CDF (orthogonal parameterisation, MarginalModel.m:1368)."""
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 0.0, 1.0)
    q = gammaincinv(alp, p)
    return q * (bet / alp) + gmm_loc


def gp_sf(x: np.ndarray, xi: np.ndarray | float, sigma: np.ndarray | float,
          thr: np.ndarray | float) -> np.ndarray:
    """GP survivor function (``gpsurvivor``, MarginalModel.m:1310).

    Computed directly so the deep upper tail stays accurate where
    ``1 - gp_cdf`` cancels to 0.
    """
    x = np.asarray(x, dtype=float)
    z = (x - thr) / sigma
    t1 = 1.0 + xi * z
    t1 = np.where(t1 <= 0, 0.0, t1)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = t1 ** (-1.0 / xi)
    if np.isscalar(xi):
        if abs(xi) < 1e-5:
            q = np.exp(-z)
    else:
        gumbel = np.abs(xi) < 1e-5
        if np.any(gumbel):
            q = np.where(gumbel, np.exp(-z), q)
    return np.where(x <= thr, 1.0, q)


def gp_inv_sf(q: np.ndarray, xi: np.ndarray | float, sigma: np.ndarray | float,
              thr: np.ndarray | float) -> np.ndarray:
    """GP inverse from survival probability (``gpinvsurvivor``,
    MarginalModel.m:1219)."""
    q = np.asarray(q, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (q ** (-xi) - 1.0) / xi
    if np.isscalar(xi):
        if abs(xi) < 1e-5:
            z = -np.log(q)
    else:
        gumbel = np.abs(xi) < 1e-5
        if np.any(gumbel):
            z = np.where(gumbel, -np.log(q), z)
    return thr + sigma * z


def gam_sf(x: np.ndarray, alp: np.ndarray | float, bet: np.ndarray | float,
           gmm_loc: np.ndarray | float) -> np.ndarray:
    """Gamma survivor (orthogonal parameterisation; ``gamsurvivor``,
    MarginalModel.m:1359). ``gammaincc`` is the regularised upper
    incomplete gamma — MATLAB's ``gammainc(z, a, 'upper')``.
    """
    x = np.asarray(x, dtype=float)
    z = np.maximum(x - gmm_loc, 0.0) * (alp / bet)
    return gammaincc(alp, z)


def gamgp_survivor(x: np.ndarray, xi: float, sigma: np.ndarray | float,
                   thr: np.ndarray | float, alp: np.ndarray | float,
                   bet: np.ndarray | float, gmm_loc: np.ndarray | float,
                   tau: float) -> np.ndarray:
    """Composite Gamma-GP survivor function (``gamgpsurvivor``,
    MarginalModel.m:1419): below threshold ``gam_sf * tau / gam_cdf(thr)``,
    above ``gp_sf * (1 - tau)``.
    """
    x = np.asarray(x, dtype=float)
    q1 = gam_sf(x, alp, bet, gmm_loc) * tau / np.maximum(
        gam_cdf(thr, alp, bet, gmm_loc), 1e-300,
    )
    q2 = gp_sf(x, xi, sigma, thr) * (1.0 - tau)
    return np.where(x < thr, q1, q2)


def gamgp_inv_survivor(q: np.ndarray, xi: float, sigma: np.ndarray | float,
                       thr: np.ndarray | float, alp: np.ndarray | float,
                       bet: np.ndarray | float, gmm_loc: np.ndarray | float,
                       tau: float) -> np.ndarray:
    """Composite Gamma-GP inverse from survival probability
    (``gamgpinvsurvivor``, MarginalModel.m:1486)."""
    q = np.asarray(q, dtype=float)
    p = 1.0 - q
    gam_at_thr = gam_cdf(thr, alp, bet, gmm_loc)
    # Gamma branch: survival prob within the rescaled body.
    q_gam = np.clip(
        q * gam_at_thr / np.maximum(tau, 1e-300)
        + (tau - gam_at_thr) / np.maximum(tau, 1e-300),
        0.0, 1.0,
    )
    # gaminvsurvivor: upper-tail inverse of the regularised gamma.
    x1 = gammainccinv(alp, q_gam) * (bet / alp) + gmm_loc
    below = p < tau
    q_gp = q / (1.0 - tau)
    x2 = gp_inv_sf(q_gp, xi, sigma, thr)
    return np.where(below, x1, x2)


def gamgp_cdf(x: np.ndarray, xi: float, sigma: np.ndarray | float,
              thr: np.ndarray | float, alp: np.ndarray | float,
              bet: np.ndarray | float, gmm_loc: np.ndarray | float,
              tau: float) -> np.ndarray:
    """Composite Gamma (below tau-quantile) + GP (above) CDF.

    Mirrors ``MarginalModel.gamgpcdf`` (MarginalModel.m:1404):
    - Below threshold: ``gamcdf(X) * tau / gamcdf(thr)``
    - Above threshold: ``gpcdf(X) * (1 - tau) + tau``
    """
    x = np.asarray(x, dtype=float)
    below = x < thr
    gam_at_thr = gam_cdf(thr, alp, bet, gmm_loc)
    p_below = gam_cdf(x, alp, bet, gmm_loc) * tau / np.maximum(gam_at_thr, 1e-300)
    p_above = gp_cdf(x, xi, sigma, thr) * (1.0 - tau) + tau
    return np.where(below, p_below, p_above)


def gamgp_inv(p: np.ndarray, xi: float, sigma: np.ndarray | float,
              thr: np.ndarray | float, alp: np.ndarray | float,
              bet: np.ndarray | float, gmm_loc: np.ndarray | float,
              tau: float) -> np.ndarray:
    """Composite Gamma-GP inverse CDF (MarginalModel.m:1466)."""
    p = np.asarray(p, dtype=float)
    gam_at_thr = gam_cdf(thr, alp, bet, gmm_loc)
    p_gam = np.clip(p * gam_at_thr / np.maximum(tau, 1e-300), 0.0, 1.0)
    x1 = gam_inv(p_gam, alp, bet, gmm_loc)
    below = p < tau
    p_gp = np.maximum((p - tau) / (1.0 - tau), 0.0)
    x2 = gp_inv(p_gp, xi, sigma, thr)
    return np.where(below, x1, x2)


# -------------------------------------------------- marginal-to-Laplace

def mrg_to_laplace(mrg: "PPCMarginal", i_bt: int) -> tuple[np.ndarray, np.ndarray]:
    """Transform a PPCMarginal's bootstrap-resampled peaks to Laplace margins.

    Mirrors ``MarginalModel.Margins(obj, iBt)`` (MarginalModel.m:263) for the
    Laplace case: applies the per-bin Gamma-body / GP-tail CDF to the
    bootstrap-resampled peaks of replicate ``i_bt``, then transforms to
    standard Laplace via :func:`laplace_inv`. Round-off at u=1 is recovered
    via the survivor path to avoid +inf.

    Parameters
    ----------
    mrg
        Fitted :class:`~py_covx.PPCMarginal`.
    i_bt
        Bootstrap-replicate index (0-based).

    Returns
    -------
    (y_unif, y_lap) : tuple[np.ndarray, np.ndarray]
        Uniform-margin and Laplace-margin values, both shape ``(n_dat,)``,
        for the bootstrap-resampled peaks of replicate ``i_bt``.
    """
    if not hasattr(mrg, "xi"):
        raise RuntimeError("PPCMarginal must be fitted before mrg_to_laplace")
    i_bt = canonicalize_replicate_index(mrg.n_boot, i_bt)
    n_dat = mrg.peaks.size
    bs_ind = mrg.bs_ind[:, i_bt]
    y = mrg.peaks[bs_ind]
    a = mrg.peaks_bin[bs_ind]
    a, i_bt = _check_mrg_replicate_usable(mrg, a, i_bt)

    # Per-observation parameters
    xi = float(mrg.xi[i_bt])
    sigma = mrg.nu[a, i_bt]
    thr = mrg.psi[a, i_bt]
    # Orthogonal Gamma: Bet = Omg * conventional_scale (gamma_scale on py-covx)
    alp = mrg.gamma_shape[a, i_bt]
    bet = alp * mrg.gamma_scale[a, i_bt]
    gmm_loc = mrg.gamma_loc[a]
    tau = float(mrg.nep[i_bt])

    y_unif = gamgp_cdf(y, xi, sigma, thr, alp, bet, gmm_loc, tau)
    # Clip away from exactly 0 / 1 before the inverse Laplace to avoid ±inf;
    # for u -> 1 recover the tail via the survivor path.
    eps = 1e-15
    near_one = y_unif >= 1.0 - eps
    y_unif_clipped = np.clip(y_unif, eps, 1.0 - eps)
    y_lap = laplace_inv(y_unif_clipped)
    if near_one.any():
        # Exact survivor recomputation (MarginalModel.m:294-298): the
        # composite survivor is computed directly, avoiding the 1 - CDF
        # cancellation that drove y_unif to 1 in the first place. Clamp
        # at the smallest positive normal double so the Laplace value
        # stays finite (MATLAB instead errors on inf).
        q = gamgp_survivor(
            y[near_one], xi, sigma[near_one], thr[near_one],
            alp[near_one], bet[near_one], gmm_loc[near_one], tau,
        )
        q = np.maximum(q, np.finfo(float).tiny)
        y_lap[near_one] = laplace_inv_survivor(q)
    return y_unif, y_lap



def _gamgp_inv_per_obs(
    p: np.ndarray, mrg: "PPCMarginal", a: np.ndarray, i_bt: int,
) -> np.ndarray:
    """Composite-CDF inverse, vectorised over a per-observation (bin, p) array
    using the given replicate's marginal parameters.
    """
    a, i_bt = _check_mrg_replicate_usable(mrg, a, i_bt)
    xi = float(mrg.xi[i_bt])
    sigma = mrg.nu[a, i_bt]
    thr = mrg.psi[a, i_bt]
    alp = mrg.gamma_shape[a, i_bt]
    bet = alp * mrg.gamma_scale[a, i_bt]
    gmm_loc = mrg.gamma_loc[a]
    tau = float(mrg.nep[i_bt])
    return gamgp_inv(p, xi, sigma, thr, alp, bet, gmm_loc, tau)


def _gamgp_inv_survivor_per_obs(
    q: np.ndarray, mrg: "PPCMarginal", a: np.ndarray, i_bt: int,
) -> np.ndarray:
    """Composite inverse from survival probability, per-observation
    (counterpart of :func:`_gamgp_inv_per_obs` for the upper-tail
    round-off path; ``MarginalModel.INV_survivor``).
    """
    a, i_bt = _check_mrg_replicate_usable(mrg, a, i_bt)
    xi = float(mrg.xi[i_bt])
    sigma = mrg.nu[a, i_bt]
    thr = mrg.psi[a, i_bt]
    alp = mrg.gamma_shape[a, i_bt]
    bet = alp * mrg.gamma_scale[a, i_bt]
    gmm_loc = mrg.gamma_loc[a]
    tau = float(mrg.nep[i_bt])
    return gamgp_inv_survivor(q, xi, sigma, thr, alp, bet, gmm_loc, tau)

