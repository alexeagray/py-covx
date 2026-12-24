# Copyright © [2023] Shell Global Solutions International B.V. All Rights Reserved.
# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
#
# Modified work: a Python port of parts of covXtreme (HeffernanTawn.m),
# https://github.com/covXtreme/covXtreme, commit 016a69aefaf8aa92307a8a9ff7a014d0c357e464.
# Changes: translated for two variables. New penalty option and SciPy Nelder-Mead path.
# See NOTICE.md.
"""Heffernan-Tawn penalised-likelihood fit: NLL, Newton-Raphson, CV-on-λ.

MATLAB counterpart: the fitting half of ``HeffernanTawn.m`` —
``likelihood`` (:1107), ``Gradient`` / expected Fisher (:1165),
``fit_newtonraphson`` (:983), ``fit_fminsearch`` (:962, the
Nelder-Mead analogue), ``startingSolution`` (:1050), and the
smoothness-CV λ loop inside ``Fit_private`` (:893). ``fit_native`` is
the top-level per-bootstrap driver (the loop in ``HeffernanTawn.Fit``,
:208).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from py_covx.ht.margins import laplace_inv, mrg_to_laplace

if TYPE_CHECKING:
    from py_covx.marginal import PPCMarginal


# Defaults matching covXtreme's HeffernanTawn class (HeffernanTawn.m:31-41)
DEFAULT_ALPHA_LIMIT = (-1.2, 1.2)
DEFAULT_MIN_BETA = -0.5
DEFAULT_MAX_BETA = 1.0
DEFAULT_DELTA = 2.0           # δ=2 → Gaussian residuals
# covXtreme CV grid: logspace(SmthLB, SmthUB, nSmth) = (-4, 4, 10)
# (HeffernanTawn.m:66-67)
DEFAULT_LAMBDA_GRID = np.logspace(-4.0, 4.0, 10)
# alpha-smoothness penalty conventions for the Newton-Raphson fitter.
# "centred" follows the penalty the covXtreme LIKELIHOOD reports
# (HeffernanTawn.m:1147); "ridge" follows the as-executed covXtreme
# GRADIENT code (HeffernanTawn.m:1219), i.e. what MATLAB/Octave NR
# actually does. See _grad_hess_block for the full story.
PENALTY_FORMS = ("centred", "ridge")

# ------------------------------------------- threshold + exceedance bookkeeping

def prepare_exceedances(
    mrg_x: "PPCMarginal", mrg_y: "PPCMarginal",
    *, ht_nep: tuple[float, float], n_boot: int, seed: int,
) -> dict:
    """Per-replicate H&T threshold + exceedance bookkeeping.

    Mirrors the bookkeeping inside ``HeffernanTawn.Fit`` (HeffernanTawn.m:218):
    transform both marginals to standard scale; compute the per-replicate
    H&T threshold as the Laplace ICDF of a uniformly-sampled HT NEP;
    pick out exceedances of the conditioning variable.

    Parameters
    ----------
    mrg_x, mrg_y
        Paired fitted marginals (must share ``bs_ind`` and ``peaks_bin``).
    ht_nep
        ``(lo, hi)`` range for the H&T NEP; sampled uniformly per replicate.
    n_boot
        Bootstrap count (consistency-checked against the marginals).
    seed
        RNG seed for the HT NEP draws.

    Returns
    -------
    dict with keys
        ``X`` : (n_dat, n_boot) Laplace-margin conditioning values per boot
        ``Y`` : (n_dat, n_boot) Laplace-margin associated values per boot
        ``A`` : (n_dat, n_boot) bin allocation per boot (0-based)
        ``thr`` : (n_boot,) HT threshold (Laplace scale) per boot
        ``nep`` : (n_boot,) HT NEP per boot
        ``exc_mask`` : (n_dat, n_boot) bool — which (peak, boot) are exceedances
    """
    if mrg_x.n_boot != n_boot or mrg_y.n_boot != n_boot:
        raise ValueError(
            f"n_boot mismatch: marginals have {mrg_x.n_boot}/{mrg_y.n_boot}, "
            f"requested {n_boot}"
        )

    n_dat = mrg_x.peaks.size

    X = np.empty((n_dat, n_boot))
    Y = np.empty((n_dat, n_boot))
    A = np.empty((n_dat, n_boot), dtype=int)

    for i_bt in range(n_boot):
        _, x_lap = mrg_to_laplace(mrg_x, i_bt)
        _, y_lap = mrg_to_laplace(mrg_y, i_bt)
        X[:, i_bt] = x_lap
        Y[:, i_bt] = y_lap
        A[:, i_bt] = mrg_x.peaks_bin[mrg_x.bs_ind[:, i_bt]]

    # HT NEP sampled uniformly per replicate (matches HeffernanTawn.m:161).
    rng = np.random.default_rng(seed)
    nep = rng.uniform(ht_nep[0], ht_nep[1], size=n_boot)
    thr = laplace_inv(nep)

    exc_mask = X > thr[None, :]
    return {"X": X, "Y": Y, "A": A, "thr": thr, "nep": nep, "exc_mask": exc_mask}


# --------------------------------------------------- H&T penalised likelihood

class _ParamLayout:
    """Layout of the packed parameter vector for one bootstrap fit.

    For D=2 (single associated variable) we pack:

        [alpha_1, ..., alpha_{n_alpha}, beta, mu, log_sigma]

    where ``n_alpha = n_bins`` if alpha is non-stationary and 1 otherwise.
    Beta, mu, sigma are always assumed stationary at this stage (py-covx
    deliberately implements only the recommended ``non_stationary=
    (True, False, False, False)`` configuration; the other three flags
    are accepted by the API for compatibility but raise if used).
    """

    def __init__(self, n_bins: int, non_stationary: tuple[bool, bool, bool, bool]):
        if any(non_stationary[1:]):
            raise NotImplementedError(
                "py-covx currently supports non-stationary alpha only "
                "(non_stationary=(True/False, False, False, False)); "
                f"got {non_stationary}"
            )
        self.n_bins = int(n_bins)
        self.alpha_ns = bool(non_stationary[0])
        self.n_alpha = self.n_bins if self.alpha_ns else 1
        self.n_total = self.n_alpha + 3   # +β, μ, log_sigma

    def unpack(self, p: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        alpha = np.asarray(p[: self.n_alpha], dtype=float)
        beta = float(p[self.n_alpha])
        mu = float(p[self.n_alpha + 1])
        log_sigma = float(p[self.n_alpha + 2])
        sigma = float(np.exp(log_sigma))
        return alpha, beta, mu, sigma

    def alpha_per_obs(self, alpha: np.ndarray, a_exc: np.ndarray) -> np.ndarray:
        return alpha[a_exc] if self.alpha_ns else np.full(a_exc.size, alpha[0])


def _ht_pnll_packed(
    p: np.ndarray,
    x_exc: np.ndarray,
    y_exc: np.ndarray,
    a_exc: np.ndarray,
    layout: _ParamLayout,
    *,
    lam: float = 0.0,
    delta: float = DEFAULT_DELTA,
    alpha_limit: tuple[float, float] = DEFAULT_ALPHA_LIMIT,
    beta_range: tuple[float, float] = (DEFAULT_MIN_BETA, DEFAULT_MAX_BETA),
) -> float:
    """Penalised H&T negative log-likelihood for one bootstrap.

    Matches the formula in ``HeffernanTawn.likelihood`` (HeffernanTawn.m:1140)
    including the ``StdTerm = sigma * X^(2*beta)`` factor (note this differs
    from the user-guide eq. 2 which has ``sigma * X^beta`` — we follow the
    code so native and Octave fits are directly comparable).

        NLL = sum_i [
            -log(δ) + log(2) + gammaln(1/δ)
            + log(κ · σ · y1^(2β))
            + (|y2 - α y1 - μ y1^β| / (κ · σ · y1^(2β)))^δ
        ]

    where κ² = Γ(1/δ) / Γ(3/δ).

    Penalty (when alpha non-stationary):
        + λ · mean((alpha_b - mean(alpha))²)
    """
    alpha, beta, mu, sigma = layout.unpack(p)

    # Hard out-of-range checks (matches checkParam, HeffernanTawn.m:1381).
    if (alpha.min() < alpha_limit[0]) or (alpha.max() > alpha_limit[1]):
        return np.inf
    if (beta < beta_range[0] - 1e-12) or (beta > beta_range[1]):
        return np.inf
    if sigma <= 0:
        return np.inf

    alpha_dat = layout.alpha_per_obs(alpha, a_exc)
    xb = x_exc ** beta                                # y1^β
    res = y_exc - alpha_dat * x_exc - mu * xb         # y2 - α y1 - μ y1^β
    std_term = sigma * (xb ** 2)                      # σ · y1^(2β) (matches covXtreme)
    kappa = float(np.sqrt(np.exp(gammaln(1.0 / delta) - gammaln(3.0 / delta))))

    # Element-wise NLL contributions
    constant = -np.log(delta) + np.log(2.0) + gammaln(1.0 / delta)
    log_term = np.log(kappa * std_term)
    norm_res = np.abs(res) / (kappa * std_term)
    pow_term = norm_res ** delta

    nll = float(np.sum(constant + log_term + pow_term))
    if not np.isfinite(nll):
        return np.inf

    if layout.alpha_ns and layout.n_alpha > 1 and lam > 0:
        nll = nll + lam * float(np.mean((alpha - alpha.mean()) ** 2))
    return nll


def _starting_solution(
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray, layout: _ParamLayout,
    *, alpha_limit: tuple[float, float] = DEFAULT_ALPHA_LIMIT,
    beta0: float = 0.0,
) -> np.ndarray:
    """Initial guess for the H&T optimiser.

    Follows covXtreme's ``updateStartingSolution`` (HeffernanTawn.m:1418):
    assume β = 0, regress Y on (per-bin X, constant) for an LSQ α + μ,
    take σ from the residual std.
    """
    n = x_exc.size
    if layout.alpha_ns:
        # Per-bin indicator * X for the α columns
        B = np.zeros((n, layout.n_bins))
        B[np.arange(n), a_exc] = 1.0
        BX = B * x_exc[:, None]
    else:
        BX = x_exc[:, None]
    one_xb = (x_exc[:, None] ** beta0)          # column of X^β0 = X^0 = ones
    Q = np.concatenate([BX, one_xb], axis=1)    # (n, n_alpha + 1)
    # Tiny ridge for numerical stability
    QtQ = Q.T @ Q + 1e-6 * np.eye(Q.shape[1])
    QtY = Q.T @ y_exc
    try:
        sol = np.linalg.solve(QtQ, QtY)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(Q, y_exc, rcond=None)[0]
    alpha_init = np.clip(
        sol[: layout.n_alpha],
        alpha_limit[0] + 1e-6, alpha_limit[1] - 1e-6,
    )
    mu_init = float(sol[layout.n_alpha])

    # Residual std → σ
    pred = Q @ sol
    resid = y_exc - pred
    sigma_init = float(max(resid.std(ddof=0), 1e-3))

    return np.concatenate([alpha_init, [beta0, mu_init, np.log(sigma_init)]])


Algo = str  # "nelder-mead" or "newton-raphson"


def _empty_fit(layout: _ParamLayout) -> dict:
    return {
        "alpha": np.full(layout.n_alpha, np.nan),
        "beta": float("nan"), "mu": float("nan"), "sigma": float("nan"),
        "residuals": np.array([]),
        "success": False, "nll": float("inf"),
    }


def _residuals_from_fit(
    alpha: np.ndarray, beta: float, mu: float, sigma: float,
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray,
    layout: _ParamLayout,
) -> np.ndarray:
    """Standardised residuals: ``(y - α x - μ x^β) / (σ x^β)``.

    Matches the way covXtreme stores ``HT.Rsd`` and is the input to the
    importance-sampler / contour code in :mod:`py_covx.ht.contour`.
    """
    alpha_dat = layout.alpha_per_obs(alpha, a_exc)
    xb = x_exc ** beta
    return (y_exc - alpha_dat * x_exc - mu * xb) / (sigma * xb)


def _fit_one_nelder_mead(
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray, layout: _ParamLayout,
    *,
    lam: float = 0.0,
    delta: float = DEFAULT_DELTA,
    alpha_limit: tuple[float, float] = DEFAULT_ALPHA_LIMIT,
    beta_range: tuple[float, float] = (DEFAULT_MIN_BETA, DEFAULT_MAX_BETA),
    maxiter: int = 5000,
    xatol: float = 1e-4,
    fatol: float = 1e-5,
) -> dict:
    """Fit (α, β, μ, σ) on one bootstrap via SciPy adaptive Nelder–Mead."""
    if x_exc.size == 0:
        return _empty_fit(layout)

    p0 = _starting_solution(
        x_exc, y_exc, a_exc, layout, alpha_limit=alpha_limit,
    )

    res = minimize(
        lambda p: _ht_pnll_packed(
            p, x_exc, y_exc, a_exc, layout,
            lam=lam, delta=delta,
            alpha_limit=alpha_limit, beta_range=beta_range,
        ),
        p0,
        method="Nelder-Mead",
        options={
            "xatol": xatol, "fatol": fatol, "maxiter": maxiter,
            "adaptive": True, "disp": False,
        },
    )

    alpha, beta, mu, sigma = layout.unpack(res.x)
    return {
        "alpha": alpha, "beta": float(beta), "mu": float(mu),
        "sigma": float(sigma),
        "residuals": _residuals_from_fit(alpha, beta, mu, sigma,
                                         x_exc, y_exc, a_exc, layout),
        "success": bool(res.success),
        "nll": float(res.fun),
    }


# -------------------------------------------- Newton–Raphson (HeffernanTawn.m:983)

def _grad_hess_block(
    block: int,
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray,
    alpha: np.ndarray, beta: float, mu: float, sigma: float,
    layout: _ParamLayout,
    *,
    lam: float = 0.0,
    delta: float = DEFAULT_DELTA,
    penalty_form: str = "centred",
) -> tuple[np.ndarray, np.ndarray]:
    """Gradient + expected-Fisher-information Hessian for one Newton block.

    Mirrors ``HeffernanTawn.Gradient`` (HeffernanTawn.m:1165–1371). The MATLAB
    code defines the inner "scale" as ``StdTerm = κ · σ · X^β`` here, which
    matches the H&T (2004) paper conditional std ``Std(Y|X) = σ · X^β`` and
    the user-guide eq. 2. The MATLAB likelihood evaluator at :1139 uses a
    different scaling — ``κ · σ · X^{2β}`` — so the gradient and likelihood
    computations are not derivatives of the same scalar objective. Whether
    that split is a deliberate variance-parameterisation choice in the
    likelihood evaluator or an undocumented oversight is unclear from the
    MATLAB source alone. We follow the gradient code here (i.e. agree with
    the H&T paper convention); the Nelder–Mead path in :func:`_fit_one_nelder_mead`
    minimises whatever ``_ht_pnll_packed`` reports (currently mirroring the
    MATLAB likelihood), so NM and NR converge to slightly different points
    until the likelihood/gradient discrepancy is resolved upstream.

    Parameters
    ----------
    block
        ``1`` for (α, μ); ``2`` for (β, σ). The cross-block Fisher entries
        are zero in expectation, so block-coordinate-descent is exact.
    alpha
        Current α vector, shape ``(n_alpha,)``.
    beta, mu, sigma
        Current stationary scalars (the only non-stationarity supported is
        on α; see :class:`_ParamLayout`).
    lam
        α-smoothness penalty weight (applied only when α is non-stationary
        and ``block == 1``).
    delta
        Gauss-generalised residual shape (default 2 → Gaussian).

    Returns
    -------
    G : ndarray
        Gradient. Shape ``(n_alpha + 1,)`` for block 1 (α + μ), ``(2,)``
        for block 2 (β + σ).
    H : ndarray
        Expected-Fisher Hessian. Shape ``(n_alpha + 1, n_alpha + 1)`` for
        block 1, ``(2, 2)`` for block 2. Block 1 uses a ridge-augmented
        diagonal when α is non-stationary; block 2 is always 2×2.
    """
    n = x_exc.size
    n_alpha = layout.n_alpha
    ns_alpha = layout.alpha_ns

    alpha_dat = layout.alpha_per_obs(alpha, a_exc)
    kappa = float(np.sqrt(np.exp(gammaln(1.0 / delta) - gammaln(3.0 / delta))))
    xb = x_exc ** beta
    std_term = kappa * xb * sigma           # MATLAB Gradient.StdTerm
    log_x = np.log(x_exc)

    res = y_exc - alpha_dat * x_exc - mu * xb
    abs_res = np.abs(res)
    # |R|^(δ-2) handles δ=2 → ones; safe-guard for very small |R|
    with np.errstate(divide="ignore", invalid="ignore"):
        abs_pow_d_minus2 = np.where(abs_res > 0, abs_res ** (delta - 2.0), 0.0)
    abs_pow_d = abs_res ** delta
    inv_std_pow_d = 1.0 / (std_term ** delta)

    if block == 1:
        # -- gradient α
        t_alpha = -x_exc * delta * res * abs_pow_d_minus2 * inv_std_pow_d
        G_alpha = np.bincount(a_exc, weights=t_alpha, minlength=n_alpha)
        if not ns_alpha:
            G_alpha = np.array([t_alpha.sum()])
        # Penalty term. covXtreme's likelihood evaluator (HeffernanTawn.m:1147)
        # defines the penalty in CENTRED form  L · mean((α_k − mean α)²),
        # but its gradient code (HeffernanTawn.m:1219) applies the RIDGE
        # form  + L · α_k  instead — two mathematically different
        # objectives. Whether that split is intentional or an oversight is
        # undocumented in the MATLAB source. ``penalty_form`` selects which
        # convention this port follows:
        #
        # - "centred" (default): gradient (2L/n_α)·(α_k − mean α), the
        #   derivative of the penalty the likelihood evaluator reports —
        #   the optimiser converges to a stationary point of the reported
        #   objective, but does NOT byte-match MATLAB NR when λ matters
        #   (sparse bins pull toward mean(α)).
        # - "ridge": gradient + L·α_k and Fisher diagonal + L, exactly the
        #   as-executed MATLAB ``fit_newtonraphson`` (and what covXtreme run
        #   in MATLAB/Octave therefore produces) — sparse bins pull toward 0, and
        #   the converged α does not minimise the reported penalised
        #   likelihood (MATLAB's own inconsistency, reproduced by choice).
        if ns_alpha and lam > 0 and n_alpha > 1:
            if penalty_form == "ridge":
                G_alpha = G_alpha + lam * alpha
            else:
                a_mean = float(alpha.mean())
                G_alpha = G_alpha + (2.0 * lam / n_alpha) * (alpha - a_mean)

        # -- gradient μ (stationary)
        t_mu = -xb * delta * res * abs_pow_d_minus2 * inv_std_pow_d
        G_mu = np.array([t_mu.sum()])

        G = np.concatenate([G_alpha, G_mu])

        # -- Hessian E11 (α α) — expected Fisher
        # h_alpha[i] = (1/σ²) · X_i^(2−2β)
        h_alpha = (1.0 / sigma ** 2) * x_exc ** (2.0 - 2.0 * beta)
        if ns_alpha:
            diag_alpha = np.bincount(a_exc, weights=h_alpha, minlength=n_alpha)
            E11 = np.diag(diag_alpha)
            if lam > 0 and n_alpha > 1:
                if penalty_form == "ridge":
                    # MATLAB Fisher: diag(... + L·P) with P = 1
                    # (HeffernanTawn.m:1295).
                    E11 = E11 + lam * np.eye(n_alpha)
                else:
                    # Centred-penalty Hessian:
                    # (2L/n_alpha) · (I − (1/n_alpha) J)
                    c = 2.0 * lam / n_alpha
                    E11 = E11 + c * (
                        np.eye(n_alpha)
                        - np.full((n_alpha, n_alpha), 1.0 / n_alpha)
                    )
        else:
            E11 = np.array([[h_alpha.sum()]])

        # -- Hessian E33 (μ μ)
        h_mu = 1.0 / sigma ** 2
        E33 = np.array([[h_mu * n]])

        # -- E13 (α μ cross): per-bin column of h_α_mu[i] = X^(1-β)/σ²
        h_cross = (1.0 / sigma ** 2) * x_exc ** (1.0 - beta)
        if ns_alpha:
            E13 = np.bincount(a_exc, weights=h_cross,
                              minlength=n_alpha).reshape(-1, 1)
        else:
            E13 = np.array([[h_cross.sum()]])

        H = np.block([[E11,    E13],
                      [E13.T,  E33]])
        return G, H

    elif block == 2:
        # -- gradient β
        # t1 = log(X) − δ·R·|R|^(δ-2)·μ·X^β·log(X)/StdTerm^δ − δ·log(X)·|R|^δ/StdTerm^δ
        t_beta = (log_x
                  - delta * res * abs_pow_d_minus2 * mu * xb * log_x * inv_std_pow_d
                  - delta * log_x * abs_pow_d * inv_std_pow_d)
        G_beta = np.array([t_beta.sum()])

        # -- gradient σ
        t_sigma = 1.0 / sigma - delta * abs_pow_d / (sigma * std_term ** delta)
        G_sigma = np.array([t_sigma.sum()])

        G = np.concatenate([G_beta, G_sigma])

        # -- Hessian E22 (β β)
        h_beta = (log_x ** 2) * (2.0 + (mu ** 2) / (sigma ** 2))
        E22 = np.array([[h_beta.sum()]])
        # -- Hessian E44 (σ σ)
        E44 = np.array([[2.0 / sigma ** 2 * n]])
        # -- E24 (β σ cross): 2·log(X)/σ
        E24 = np.array([[2.0 * log_x.sum() / sigma]])

        H = np.block([[E22,   E24],
                      [E24.T, E44]])
        return G, H

    else:
        raise ValueError(f"block must be 1 or 2, got {block}")


def _check_param_in_domain(
    alpha: np.ndarray, beta: float, sigma: float,
    *, alpha_limit: tuple[float, float] = DEFAULT_ALPHA_LIMIT,
    beta_range: tuple[float, float] = (DEFAULT_MIN_BETA, DEFAULT_MAX_BETA),
) -> bool:
    """Mirror ``HeffernanTawn.checkParam`` (HeffernanTawn.m:1373).

    Returns True if any parameter is OUT of domain (i.e. the candidate
    should be rejected and step size halved).
    """
    if (alpha.min() < alpha_limit[0]) or (alpha.max() > alpha_limit[1]):
        return True
    if sigma < 0:
        return True
    if beta > beta_range[1] or beta < (beta_range[0] - 1e-12):
        return True
    return False


def _min_eig_blocks(
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray,
    alpha: np.ndarray, beta: float, mu: float, sigma: float,
    layout: _ParamLayout,
    *, lam: float, delta: float, penalty_form: str = "centred",
) -> float:
    """Min eigenvalue across both Newton blocks at the current parameters.

    Mirrors ``eigenCheck`` (HeffernanTawn.m:1395). The starting-solution
    routine rejects p0 if min-eig ≤ 0 (Hessian not positive-definite).
    """
    _, H1 = _grad_hess_block(1, x_exc, y_exc, a_exc, alpha, beta, mu, sigma,
                             layout, lam=lam, delta=delta,
                             penalty_form=penalty_form)
    _, H2 = _grad_hess_block(2, x_exc, y_exc, a_exc, alpha, beta, mu, sigma,
                             layout, lam=lam, delta=delta,
                             penalty_form=penalty_form)
    if not (np.isfinite(H1).all() and np.isfinite(H2).all()):
        return -np.inf
    try:
        e1 = float(np.linalg.eigvalsh(H1).min())
        e2 = float(np.linalg.eigvalsh(H2).min())
    except np.linalg.LinAlgError:
        return -np.inf
    return min(e1, e2)


def _starting_solution_nr(
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray, layout: _ParamLayout,
    *, lam: float, delta: float, penalty_form: str = "centred",
    alpha_limit: tuple[float, float] = DEFAULT_ALPHA_LIMIT,
    beta_range: tuple[float, float] = (DEFAULT_MIN_BETA, DEFAULT_MAX_BETA),
) -> np.ndarray:
    """NR-friendly starting solution: drops β until both block Hessians are PD.

    Mirrors ``startingSolution`` (HeffernanTawn.m:1050) and its `b0 -= 0.1`
    fallback loop.
    """
    beta0 = 0.0
    p0 = _starting_solution(
        x_exc, y_exc, a_exc, layout,
        alpha_limit=alpha_limit, beta0=beta0,
    )
    alpha0, beta0v, mu0, sigma0 = layout.unpack(p0)
    min_eig = _min_eig_blocks(
        x_exc, y_exc, a_exc, alpha0, beta0v, mu0, sigma0, layout,
        lam=lam, delta=delta, penalty_form=penalty_form,
    )
    if min_eig > 0:
        return p0
    # Walk β down toward MinBet in 0.1 increments until the Hessian is PD.
    for _ in range(100):
        beta0 -= 0.1
        if beta0 < beta_range[0]:
            beta0 = beta_range[0]
            break
        p0 = _starting_solution(
            x_exc, y_exc, a_exc, layout,
            alpha_limit=alpha_limit, beta0=beta0,
        )
        alpha0, beta0v, mu0, sigma0 = layout.unpack(p0)
        min_eig = _min_eig_blocks(
            x_exc, y_exc, a_exc, alpha0, beta0v, mu0, sigma0, layout,
            lam=lam, delta=delta, penalty_form=penalty_form,
        )
        if min_eig > 0:
            return p0
    return p0


def _fit_one_newton_raphson(
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray, layout: _ParamLayout,
    *,
    lam: float = 0.0,
    delta: float = DEFAULT_DELTA,
    penalty_form: str = "centred",
    alpha_limit: tuple[float, float] = DEFAULT_ALPHA_LIMIT,
    beta_range: tuple[float, float] = (DEFAULT_MIN_BETA, DEFAULT_MAX_BETA),
    maxiter: int = 1000,
    tol: float = 1e-2,
    dlt0_alphamu: float = 0.2,
    dlt0_betasigma: float = 0.01,
) -> dict:
    """Block-coordinate Newton–Raphson with step-size damping.

    Ports ``fit_newtonraphson`` (HeffernanTawn.m:983) almost line-for-line:

    1. Pick a starting solution whose Hessian blocks are positive-definite
       (walk β down toward ``MinBet`` if not).
    2. Alternate Newton steps on block 1 (α, μ) and block 2 (β, σ) with
       step sizes ``Dlt = [0.2, 0.01]``.
    3. After each step: if the candidate ``new_p`` leaves the parameter
       domain, halve the step size and try again on the next outer loop.
    4. Stop when the cumulative |Δp| over both blocks falls below ``tol``.
    """
    if x_exc.size == 0:
        return _empty_fit(layout)

    p = _starting_solution_nr(
        x_exc, y_exc, a_exc, layout,
        lam=lam, delta=delta, penalty_form=penalty_form,
        alpha_limit=alpha_limit, beta_range=beta_range,
    )
    alpha, beta, mu, sigma = layout.unpack(p)
    # Internal NR works on (β, σ) directly (not log σ) — convert back at exit.
    p_nr = np.concatenate([alpha, [beta, mu, sigma]])

    n_alpha = layout.n_alpha
    dlt = [dlt0_alphamu, dlt0_betasigma]
    dlt0 = [dlt0_alphamu, dlt0_betasigma]

    def unpack_nr(pn: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        return (np.asarray(pn[:n_alpha], dtype=float),
                float(pn[n_alpha]), float(pn[n_alpha + 1]), float(pn[n_alpha + 2]))

    success = False
    for _ in range(maxiter):
        chg = 0.0
        for iP_idx, iP in enumerate((1, 2)):
            alpha, beta, mu, sigma = unpack_nr(p_nr)
            min_eig = _min_eig_blocks(
                x_exc, y_exc, a_exc, alpha, beta, mu, sigma, layout,
                lam=lam, delta=delta, penalty_form=penalty_form,
            )
            if min_eig <= 0:
                # Skip this block this round (MATLAB does `continue`).
                continue
            G, H = _grad_hess_block(
                iP, x_exc, y_exc, a_exc,
                alpha, beta, mu, sigma, layout,
                lam=lam, delta=delta, penalty_form=penalty_form,
            )
            try:
                step = np.linalg.solve(H, G)
            except np.linalg.LinAlgError:
                dlt[iP_idx] *= 0.1
                chg = np.inf
                continue
            new_p = p_nr.copy()
            if iP == 1:
                # Block layout: α (n_alpha entries) + μ (last entry of triplet)
                new_p[:n_alpha] -= dlt[iP_idx] * step[:n_alpha]
                new_p[n_alpha + 1] -= dlt[iP_idx] * step[n_alpha]
            else:
                # Block layout: β, σ
                new_p[n_alpha] -= dlt[iP_idx] * step[0]
                new_p[n_alpha + 2] -= dlt[iP_idx] * step[1]
            new_alpha, new_beta, new_mu, new_sigma = unpack_nr(new_p)
            if _check_param_in_domain(
                new_alpha, new_beta, new_sigma,
                alpha_limit=alpha_limit, beta_range=beta_range,
            ):
                dlt[iP_idx] *= 0.1
                chg = np.inf
            else:
                dlt[iP_idx] = dlt0[iP_idx]
                chg = chg + float(np.abs(new_p - p_nr).sum())
                p_nr = new_p
        if chg < tol:
            success = True
            break

    alpha, beta, mu, sigma = unpack_nr(p_nr)
    nll = _ht_pnll_packed(
        np.concatenate([alpha, [beta, mu, np.log(max(sigma, 1e-300))]]),
        x_exc, y_exc, a_exc, layout,
        lam=lam, delta=delta,
        alpha_limit=alpha_limit, beta_range=beta_range,
    )
    return {
        "alpha": alpha, "beta": float(beta), "mu": float(mu),
        "sigma": float(sigma),
        "residuals": _residuals_from_fit(alpha, beta, mu, sigma,
                                         x_exc, y_exc, a_exc, layout),
        "success": bool(success),
        "nll": float(nll),
    }


# ---------------------------------------------------- algorithm dispatch

def _fit_one_bootstrap(
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray, layout: _ParamLayout,
    *,
    algo: Algo = "nelder-mead",
    lam: float = 0.0,
    delta: float = DEFAULT_DELTA,
    penalty_form: str = "centred",
    alpha_limit: tuple[float, float] = DEFAULT_ALPHA_LIMIT,
    beta_range: tuple[float, float] = (DEFAULT_MIN_BETA, DEFAULT_MAX_BETA),
    maxiter: int | None = None,
    xatol: float = 1e-4,
    fatol: float = 1e-5,
    nr_tol: float = 1e-2,
) -> dict:
    """Single-bootstrap fit — dispatches to NM or NR per ``algo``.

    ``penalty_form`` ("centred" | "ridge") selects the α-penalty
    convention for the NR gradient/Fisher — see :func:`_grad_hess_block`.
    It is a Newton-Raphson-only knob: MATLAB's ridge form exists only in
    its Gradient code, while ``fminsearch`` (the NM analogue) minimises
    the centred-penalty likelihood, so "ridge" + "nelder-mead" has no
    MATLAB counterpart and raises.
    """
    if penalty_form not in PENALTY_FORMS:
        raise ValueError(
            f"penalty_form must be one of {PENALTY_FORMS}, got {penalty_form!r}"
        )
    if penalty_form == "ridge" and algo != "newton-raphson":
        raise ValueError(
            "penalty_form='ridge' replicates the MATLAB Newton-Raphson "
            "gradient and is only meaningful with algo='newton-raphson'; "
            "MATLAB's fminsearch path minimises the centred-penalty "
            "likelihood"
        )
    if algo == "nelder-mead":
        return _fit_one_nelder_mead(
            x_exc, y_exc, a_exc, layout,
            lam=lam, delta=delta,
            alpha_limit=alpha_limit, beta_range=beta_range,
            maxiter=5000 if maxiter is None else maxiter,
            xatol=xatol, fatol=fatol,
        )
    if algo == "newton-raphson":
        return _fit_one_newton_raphson(
            x_exc, y_exc, a_exc, layout,
            lam=lam, delta=delta, penalty_form=penalty_form,
            alpha_limit=alpha_limit, beta_range=beta_range,
            maxiter=1000 if maxiter is None else maxiter,
            tol=nr_tol,
        )
    raise ValueError(f"unknown algo {algo!r}; choose 'nelder-mead' or 'newton-raphson'")


# ------------------------------------ CV-on-λ selector (Fit_private, :893)

def _select_lambda_cv(
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray, layout: _ParamLayout,
    *,
    lambda_grid: np.ndarray,
    n_cv_folds: int,
    cv_seed: int,
    algo: Algo,
    delta: float = DEFAULT_DELTA,
    penalty_form: str = "centred",
    alpha_limit: tuple[float, float] = DEFAULT_ALPHA_LIMIT,
    beta_range: tuple[float, float] = (DEFAULT_MIN_BETA, DEFAULT_MAX_BETA),
) -> tuple[float, np.ndarray]:
    """K-fold CV over the smoothness-penalty grid; returns best λ + grid LoF.

    Mirrors the CV block at ``HeffernanTawn.Fit_private`` (HeffernanTawn.m:923).
    The MATLAB code partitions the exceedances uniformly into ``nCV`` groups,
    fits H&T on each ``nCV − 1`` training subset for every λ, then evaluates
    the **unpenalised** NLL on the held-out fold. The fold-summed
    "lack of fit" picks the best λ.

    Edge cases:
    - If the grid has length 1, that λ is returned without CV (matches
      MATLAB ``obj.nSmth == 1`` branch).
    - If a per-fold fit fails (e.g. empty bin in the training subset), the
      lack-of-fit for that (fold, λ) is set to +inf and that λ is penalised.
    - A fold with an empty training or prediction subset contributes 0
      lack-of-fit (MATLAB's NLL sum over an empty set), so CV runs for
      any non-empty exceedance set — covXtreme has no small-sample
      guard. If no fold could be scored at all, fall back to the
      LARGEST λ (maximal pooling) with NaN LoF.
    """
    lambda_grid = np.asarray(lambda_grid, dtype=float).ravel()
    if lambda_grid.size == 1:
        return float(lambda_grid[0]), np.array([0.0])

    rng = np.random.default_rng(cv_seed)
    n_exc = x_exc.size

    fold = rng.integers(0, n_cv_folds, size=n_exc) if n_exc else np.empty(0, int)
    lof = np.zeros((n_cv_folds, lambda_grid.size))
    any_scored = False

    for i_cv in range(n_cv_folds):
        train = fold != i_cv
        prd = fold == i_cv
        if (not train.any()) or (not prd.any()):
            continue
        any_scored = True
        x_tr, y_tr, a_tr = x_exc[train], y_exc[train], a_exc[train]
        x_pr, y_pr, a_pr = x_exc[prd], y_exc[prd], a_exc[prd]
        # Fit per λ on training, score (unpenalised) on prediction.
        for il, lam in enumerate(lambda_grid):
            try:
                fit = _fit_one_bootstrap(
                    x_tr, y_tr, a_tr, layout,
                    algo=algo, lam=float(lam), delta=delta,
                    penalty_form=penalty_form,
                    alpha_limit=alpha_limit, beta_range=beta_range,
                )
            except Exception:
                lof[i_cv, il] = np.inf
                continue
            if not np.isfinite(fit["nll"]) or np.isnan(fit["alpha"]).any():
                lof[i_cv, il] = np.inf
                continue
            p_eval = np.concatenate([
                fit["alpha"],
                [fit["beta"], fit["mu"], np.log(max(fit["sigma"], 1e-300))],
            ])
            # Score with no penalty (lam=0) on the held-out fold.
            lof[i_cv, il] = _ht_pnll_packed(
                p_eval, x_pr, y_pr, a_pr, layout,
                lam=0.0, delta=delta,
                alpha_limit=alpha_limit, beta_range=beta_range,
            )

    if not any_scored:
        # No fold had both a training and a prediction subset (e.g. zero
        # exceedances): pool maximally rather than defaulting to the
        # unregularised end of the grid.
        return float(lambda_grid.max()), np.full(lambda_grid.size, np.nan)

    summed = np.sum(lof, axis=0)
    if not np.isfinite(summed).any():
        return float(lambda_grid.max()), summed
    best_idx = int(np.argmin(summed))
    return float(lambda_grid[best_idx]), summed


# ---------------------------------------------------- top-level native fit

def fit_native(
    mrg_x: "PPCMarginal", mrg_y: "PPCMarginal",
    *,
    ht_nep: tuple[float, float],
    non_stationary: tuple[bool, bool, bool, bool],
    n_boot: int,
    seed: int = 1,
    lam: float | None = 0.0,
    delta: float = DEFAULT_DELTA,
    algo: Algo = "nelder-mead",
    penalty_form: str = "centred",
    lambda_grid: np.ndarray | None = None,
    n_cv_folds: int = 10,
    cv_mode: str = "once",
    cv_seed: int = 0,
) -> dict:
    """H&T bootstrap fit returning arrays in covXtreme's ``HT`` struct layout.

    Parameters
    ----------
    mrg_x, mrg_y
        Paired fitted marginals.
    ht_nep
        ``(lo, hi)`` range for the H&T NEP per replicate.
    non_stationary
        Length-4 tuple ``(α, β, μ, σ)``. Only α non-stationary is supported
        (β/μ/σ must be False).
    n_boot
        Bootstrap count.
    seed
        RNG seed for the HT NEP draws.
    lam
        Smoothness penalty on α (when non-stationary). If ``None``, the
        penalty is selected by k-fold CV using ``lambda_grid`` — that's the
        recommended path (matches covXtreme). If a scalar is given, that
        value is used directly for every replicate (override / unit testing).
    delta
        GG residual shape (default 2 → Gaussian).
    algo
        ``"nelder-mead"`` (default, SciPy adaptive NM) or ``"newton-raphson"``
        (port of ``HeffernanTawn.fit_newtonraphson``). NR matches MATLAB's
        Newton iterates within numerical tolerance; NM is more forgiving
        but stops at a slightly different stationary point.
    penalty_form
        α-smoothness penalty convention for the NR gradient/Fisher:
        ``"centred"`` (default) is the derivative of the penalty
        covXtreme's likelihood reports (HeffernanTawn.m:1147 —
        self-consistent optimisation; sparse-bin α pulls toward the
        across-bin mean); ``"ridge"`` is the as-executed MATLAB Gradient
        code (HeffernanTawn.m:1219, ``+L·α_k`` / Fisher ``+L``), i.e.
        what MATLAB/Octave NR actually does — sparse-bin α pulls toward
        0 and the converged α does not minimise the reported penalised
        NLL. NR-only; raises with ``algo="nelder-mead"``.
    lambda_grid
        Penalty grid for CV. Default mirrors covXtreme's
        ``logspace(SmthLB, SmthUB, nSmth)`` with ``(SmthLB, SmthUB, nSmth) =
        (-4, 4, 10)`` (HeffernanTawn.m:66-67). Only used when ``lam=None``.
    n_cv_folds
        Number of CV folds (default 10).
    cv_mode
        ``"once"`` (covXtreme ``CVMth=0``): CV on the first replicate only,
        reuse the chosen λ for all subsequent bootstraps. ``"per_replicate"``
        (covXtreme ``CVMth=1``): redo CV every bootstrap (~``n_boot``×
        slower; rarely used in practice).
    cv_seed
        RNG seed for the CV fold assignment.

    Returns
    -------
    dict matching the Octave HT struct attribute layout, plus the
    CV-related diagnostic fields::

        Alp : (n_alpha, 1, n_boot) array of fitted α
        Bet, Mu, Sig : (1, 1, n_boot)
        Rsd : list of length n_boot of residual arrays
        Thr : (n_boot,) H&T threshold
        NEP : (n_boot,) HT NEP per replicate
        OptSmth : (n_boot,) selected λ per replicate (constant if cv_mode="once")
        CVLackOfFit : (nSmth, n_boot) per-grid LoF if CV was run, NaN where it
            wasn't
    """
    layout = _ParamLayout(mrg_x.n_bins, non_stationary)
    prep = prepare_exceedances(
        mrg_x, mrg_y, ht_nep=ht_nep, n_boot=n_boot, seed=seed,
    )

    if lambda_grid is None:
        lambda_grid = DEFAULT_LAMBDA_GRID
    lambda_grid = np.asarray(lambda_grid, dtype=float).ravel()
    use_cv = (lam is None)

    Alp = np.full((layout.n_alpha, 1, n_boot), np.nan)
    Bet = np.full((1, 1, n_boot), np.nan)
    Mu = np.full((1, 1, n_boot), np.nan)
    Sig = np.full((1, 1, n_boot), np.nan)
    residuals: list[np.ndarray] = []
    residual_bins: list[np.ndarray] = []   # covXtreme RsdInd: bin per residual
    opt_smth = np.full(n_boot, np.nan)
    cv_lof = np.full((lambda_grid.size, n_boot), np.nan)

    for i_bt in range(n_boot):
        mask = prep["exc_mask"][:, i_bt]
        x_exc = prep["X"][mask, i_bt]
        y_exc = prep["Y"][mask, i_bt]
        a_exc = prep["A"][mask, i_bt]

        # ----- pick λ for this replicate -----
        if not use_cv:
            lam_b = float(lam)
        elif cv_mode == "once":
            if i_bt == 0 or not np.isfinite(opt_smth[0]):
                lam_b, summed = _select_lambda_cv(
                    x_exc, y_exc, a_exc, layout,
                    lambda_grid=lambda_grid,
                    n_cv_folds=n_cv_folds,
                    cv_seed=cv_seed,
                    algo=algo, delta=delta, penalty_form=penalty_form,
                )
                cv_lof[:, i_bt] = summed
            else:
                lam_b = float(opt_smth[0])
        elif cv_mode == "per_replicate":
            lam_b, summed = _select_lambda_cv(
                x_exc, y_exc, a_exc, layout,
                lambda_grid=lambda_grid,
                n_cv_folds=n_cv_folds,
                cv_seed=cv_seed + i_bt,
                algo=algo, delta=delta, penalty_form=penalty_form,
            )
            cv_lof[:, i_bt] = summed
        else:
            raise ValueError(
                f"cv_mode must be 'once' or 'per_replicate', got {cv_mode!r}"
            )
        opt_smth[i_bt] = lam_b

        # ----- fit on the full exceedance set with the chosen λ -----
        fit = _fit_one_bootstrap(
            x_exc, y_exc, a_exc, layout,
            algo=algo, lam=lam_b, delta=delta, penalty_form=penalty_form,
        )
        Alp[:, 0, i_bt] = fit["alpha"]
        Bet[0, 0, i_bt] = fit["beta"]
        Mu[0, 0, i_bt] = fit["mu"]
        Sig[0, 0, i_bt] = fit["sigma"]
        residuals.append(fit["residuals"])
        residual_bins.append(np.asarray(a_exc, dtype=int))

    return {
        "Alp": Alp, "Bet": Bet, "Mu": Mu, "Sig": Sig,
        "Rsd": residuals, "RsdInd": residual_bins,
        "Thr": prep["thr"], "NEP": prep["nep"],
        "A": prep["A"], "X": prep["X"], "Y": prep["Y"],
        "exc_mask": prep["exc_mask"],
        "OptSmth": opt_smth,
        "CVLackOfFit": cv_lof,
        "LambdaGrid": lambda_grid,
        "Algo": algo,
    }

