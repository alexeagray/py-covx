# Copyright © [2023] Shell Global Solutions International B.V. All Rights Reserved.
# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
#
# Modified work: a Python port of parts of covXtreme (HeffernanTawn.m),
# https://github.com/covXtreme/covXtreme, commit 016a69aefaf8aa92307a8a9ff7a014d0c357e464.
# Changes: translated for two variables. New penalty and scale options, SciPy Nelder-Mead
# path, and a Newton-Raphson mode with line search and stationarity checks.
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

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from py_covx._gp_solver import validate_scalar_lambda
from py_covx.ht._solver_config import (
    DEFAULT_SCALE_CONVENTION,
    HTCVDiagnostic,
    HTFitDiagnostic,
    HTScaleConvention,
    HTSolverConfig,
    kkt_scale,
    nm_iteration_limit,
    resolve_ht_solver_options,
    validate_ht_lambda_grid,
    validate_scale_convention,
)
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
ALGOS = ("nelder-mead", "newton-raphson")

# Robust Newton-Raphson constants. A bound counts as active within BOUND_TOL.
BOUND_TOL = 1e-7
SIGMA_MIN = 1e-12
LM_RETRIES = 12
# For 1 < delta < 2 the curvature of |u|**delta is infinite at u = 0. The joint
# step evaluates it no closer to zero than this. Keep it tiny: as delta nears 1,
# the best fit itself has residuals very close to zero, and a larger value such
# as 1e-3 or 1e-8 then spoils the convergence.
CURVATURE_MIN_U = 1e-12

# Robust Nelder-Mead: edge of a restart simplex, and the restarts allowed.
NM_RESTART_STEP = 0.1
NM_MAX_RESTARTS = 30

# Search for descent from the flat line at beta = 1: how near beta must be, because
# Nelder-Mead can stop just short of 1; the steps in beta tried; and the smallest
# fall that counts, as a fraction of kkt_scale (above rounding error).
BETA_ONE_NEAR = 1e-3
BETA_ONE_STEPS = NM_RESTART_STEP * 0.5 ** np.arange(21)
BETA_ONE_MIN_FALL = 1e-12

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


def _validate_delta(delta: float) -> float:
    value = float(delta)
    if not (np.isfinite(value) and value > 0.0):
        raise ValueError(f"delta must be finite and > 0, got {delta!r}")
    return value


def _exceedances_valid(x_exc: np.ndarray, y_exc: np.ndarray) -> bool:
    return bool(np.isfinite(x_exc).all() and (x_exc > 0).all()
                and np.isfinite(y_exc).all())


def _validate_exceedances(x_exc: np.ndarray, y_exc: np.ndarray) -> None:
    if not _exceedances_valid(x_exc, y_exc):
        raise ValueError(
            "H&T exceedances must be finite with conditioning values > 0"
        )


def _validate_fit_options(
    algo: str, penalty_form: str, scale_convention: str, delta: float,
    options: HTSolverConfig | Mapping[str, Any] | None, lam: float = 0.0,
) -> tuple[HTSolverConfig, float, float]:
    """Reject unusable option combinations before any fitting.

    Returns the resolved options, and ``delta`` and ``lam`` as floats.
    """
    if algo not in ALGOS:
        raise ValueError(
            f"unknown algo {algo!r}; choose 'nelder-mead' or 'newton-raphson'"
        )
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
    validate_scale_convention(scale_convention)
    lam, delta = validate_scalar_lambda(lam), _validate_delta(delta)
    resolved = resolve_ht_solver_options(options)
    if (delta <= 1.0 and algo == "newton-raphson"
            and resolved.nr_mode == "robust"):
        raise ValueError(
            "robust Newton-Raphson needs delta > 1, where the likelihood has a "
            f"gradient at zero residuals; got {delta}. Use algo='nelder-mead'."
        )
    return resolved, delta, lam


def _penalty_active(layout: _ParamLayout, lam: float) -> bool:
    return layout.alpha_ns and layout.n_alpha > 1 and lam > 0


def _ht_pnll(
    alpha: np.ndarray, beta: float, mu: float, sigma: float,
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray,
    layout: _ParamLayout,
    *,
    lam: float, delta: float, scale_convention: str,
    alpha_limit: tuple[float, float], beta_range: tuple[float, float],
) -> float:
    """:func:`_ht_pnll_packed` on unpacked parameters and validated inputs."""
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
    if scale_convention == "legacy_doubled":
        std_term = sigma * (xb ** 2)                  # σ · y1^(2β)
    else:
        std_term = sigma * xb                         # σ · y1^β
    kappa = float(np.sqrt(np.exp(gammaln(1.0 / delta) - gammaln(3.0 / delta))))

    # Element-wise NLL contributions
    constant = -np.log(delta) + np.log(2.0) + gammaln(1.0 / delta)
    log_term = np.log(kappa * std_term)
    norm_res = np.abs(res) / (kappa * std_term)
    pow_term = norm_res ** delta

    nll = float(np.sum(constant + log_term + pow_term))
    if not np.isfinite(nll):
        return np.inf

    if _penalty_active(layout, lam):
        nll = nll + lam * float(np.mean((alpha - alpha.mean()) ** 2))
    return nll


def _ht_pnll_packed(
    p: np.ndarray,
    x_exc: np.ndarray,
    y_exc: np.ndarray,
    a_exc: np.ndarray,
    layout: _ParamLayout,
    *,
    lam: float = 0.0,
    delta: float = DEFAULT_DELTA,
    scale_convention: HTScaleConvention = DEFAULT_SCALE_CONVENTION,
    alpha_limit: tuple[float, float] = DEFAULT_ALPHA_LIMIT,
    beta_range: tuple[float, float] = (DEFAULT_MIN_BETA, DEFAULT_MAX_BETA),
) -> float:
    """Penalised H&T negative log-likelihood for one bootstrap.

        NLL = sum_i [
            -log(δ) + log(2) + gammaln(1/δ)
            + log(κ · s_i) + (|y2 - α y1 - μ y1^β| / (κ · s_i))^δ
        ]

    where κ² = Γ(1/δ) / Γ(3/δ). ``scale_convention`` sets the scale ``s_i``:

    - ``"single_power"`` (default): ``σ · y1^β``, as in the covXtreme user
      guide (eq. 2), the Newton-Raphson gradient, the residuals and every
      prediction in this package.
    - ``"legacy_doubled"``: ``σ · y1^(2β)``, as in the MATLAB likelihood
      (``HeffernanTawn.likelihood``, HeffernanTawn.m:1140) and py-covx 0.1.1.

    Penalty (when alpha non-stationary):
        + λ · mean((alpha_b - mean(alpha))²)

    Returns ``inf`` for parameters outside the domain. Raises ``ValueError``
    for ``delta <= 0``, for a negative or non-finite ``lam``, and for exceedances
    that are not finite and positive.
    """
    validate_scale_convention(scale_convention)
    delta, lam = _validate_delta(delta), validate_scalar_lambda(lam)
    _validate_exceedances(x_exc, y_exc)
    return _ht_pnll(
        *layout.unpack(p), x_exc, y_exc, a_exc, layout,
        lam=lam, delta=delta, scale_convention=scale_convention,
        alpha_limit=alpha_limit, beta_range=beta_range,
    )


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


def _unfitted(
    layout: _ParamLayout, *reasons: str,
    algo: str, lam: float, delta: float, penalty_form: str,
    scale_convention: HTScaleConvention, options: HTSolverConfig, n_exc: int = 0,
) -> dict:
    """The result of a fit that was not attempted, with the reasons."""
    alpha = np.full(layout.n_alpha, np.nan)
    return {
        "alpha": alpha,
        "beta": float("nan"), "mu": float("nan"), "sigma": float("nan"),
        "residuals": np.array([]),
        "success": False, "nll": float("inf"), "pnll": float("inf"),
        "diagnostic": HTFitDiagnostic(
            algo=algo, scale_convention=scale_convention,
            penalty_form=penalty_form, nr_mode=options.nr_mode,
            lam=float(lam), delta=float(delta), n_exc=int(n_exc),
            tolerances=_tolerances(algo, options, layout),
            objective_gradient_consistent=_objective_gradient_consistent(
                algo, layout, lam, penalty_form, scale_convention),
            failure_reasons=tuple(reasons), alpha_term=tuple(alpha.tolist()),
        ),
    }


def _tolerances(
    algo: str, options: HTSolverConfig, layout: _ParamLayout,
) -> dict[str, Any]:
    """The options that applied to one solve."""
    if algo == "nelder-mead":
        names = ("gtol", "nm_maxiter", "nm_xatol", "nm_fatol")
    elif options.nr_mode == "robust":
        names = ("gtol", "xtol", "ftol", "nr_maxiter", "max_backtracks",
                 "armijo_c1", "pd_tol")
    else:
        names = ("gtol", "nr_tol", "dlt0_alphamu", "dlt0_betasigma", "nr_maxiter")
    used = {name: getattr(options, name) for name in names}
    if algo == "nelder-mead":
        used["nm_maxiter"] = nm_iteration_limit(options, layout.n_total)
    return used


def _objective_gradient_consistent(
    algo: str, layout: _ParamLayout, lam: float, penalty_form: str,
    scale_convention: str,
) -> bool:
    """Whether the solver minimises the reported ``pnll`` itself."""
    if algo == "nelder-mead":
        return True
    return (scale_convention == "single_power"
            and (penalty_form == "centred" or not _penalty_active(layout, lam)))


def _nr_merit(
    alpha: np.ndarray, beta: float, mu: float, sigma: float,
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray,
    layout: _ParamLayout,
    *, lam: float, delta: float, penalty_form: str,
    alpha_limit: tuple[float, float], beta_range: tuple[float, float],
) -> float:
    """The scalar whose gradient :func:`_grad_hess_block` returns.

    Always the single-power likelihood, whatever ``scale_convention`` reports.
    """
    ridge = penalty_form == "ridge" and _penalty_active(layout, lam)
    value = _ht_pnll(
        alpha, beta, mu, sigma, x_exc, y_exc, a_exc, layout,
        lam=0.0 if ridge else lam, delta=delta, scale_convention="single_power",
        alpha_limit=alpha_limit, beta_range=beta_range,
    )
    return value + 0.5 * lam * float(np.sum(alpha ** 2)) if ridge else value


def _projected_gradient(
    alpha: np.ndarray, beta: float, mu: float, sigma: float,
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray,
    layout: _ParamLayout,
    *, lam: float, delta: float, penalty_form: str,
    alpha_limit: tuple[float, float], beta_range: tuple[float, float],
) -> np.ndarray:
    """Gradient in ``(α, β, μ, log σ)``, zeroed where a bound holds the fit.

    At an active lower bound only a negative component (descent into the
    domain) remains, and at an upper bound only a positive one.
    """
    args = (x_exc, y_exc, a_exc, alpha, beta, mu, sigma, layout)
    opts = dict(lam=lam, delta=delta, penalty_form=penalty_form)
    g1, _ = _grad_hess_block(1, *args, **opts)
    g2, _ = _grad_hess_block(2, *args, **opts)
    g_bounded = np.append(g1[:-1], g2[0])
    values = np.append(alpha, beta)
    lower, upper = _bounds(layout, alpha_limit, beta_range)
    g_bounded = np.where(values <= lower + BOUND_TOL, np.minimum(g_bounded, 0.0), g_bounded)
    g_bounded = np.where(values >= upper - BOUND_TOL, np.maximum(g_bounded, 0.0), g_bounded)
    return np.append(g_bounded, [g1[-1], sigma * g2[1]])


def _bounds(
    layout: _ParamLayout, alpha_limit: tuple[float, float],
    beta_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Box bounds of ``(α, β)``."""
    n = layout.n_alpha
    return (np.append(np.full(n, float(alpha_limit[0])), float(beta_range[0])),
            np.append(np.full(n, float(alpha_limit[1])), float(beta_range[1])))


def _beta_one_descent(
    objective: Callable[[np.ndarray], float], p: np.ndarray,
    a_exc: np.ndarray, layout: _ParamLayout,
    lower: np.ndarray, upper: np.ndarray,
) -> np.ndarray | None:
    """A better point than ``p`` reached from the flat line at β = 1, or None.

    At β = 1 the mean is ``(α + μ) x``. Adding t to every α and subtracting it
    from μ changes neither the likelihood nor the centred penalty, so the best
    fits with β = 1 form a line. The slope in β is not constant on that line: it
    is linear in μ. One point can therefore have zero projected gradient while
    another has descent into the box. Because the slope is linear, the two ends
    of the line, where an α meets its limit, show whether any point has descent.

    Bins without data do not limit the line; their α is clipped to the box. The
    test uses only values of ``objective``, so both solvers and every ``delta``
    and scale convention share it. A ridge penalty does change along the line,
    so leave it out of ``objective``.

    ``p`` starts with (α, β, μ), and ``lower`` and ``upper`` with the bounds of
    (α, β).
    """
    i_beta = layout.n_alpha
    if abs(p[i_beta] - 1.0) > BETA_ONE_NEAR:
        return None
    used = np.unique(a_exc) if layout.alpha_ns else np.array([0])
    ends = ((lower[used] - p[used]).max(), (upper[used] - p[used]).min())
    value = objective(p)
    best, best_value = None, value - BETA_ONE_MIN_FALL * kkt_scale(a_exc.size, value)
    for shift in ends:
        on_line = p.copy()
        on_line[:i_beta] = np.clip(p[:i_beta] + shift, lower[:i_beta], upper[:i_beta])
        on_line[i_beta + 1] -= shift
        for step in np.concatenate([-BETA_ONE_STEPS, BETA_ONE_STEPS]):
            trial = on_line.copy()
            trial[i_beta] = 1.0 + step
            if lower[i_beta] <= trial[i_beta] <= upper[i_beta]:
                trial_value = objective(trial)
                if trial_value < best_value:
                    best, best_value = trial, trial_value
    return best


def _finish_fit(
    algo: str, alpha: np.ndarray, beta: float, mu: float, sigma: float,
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray,
    layout: _ParamLayout,
    *, lam: float, delta: float, penalty_form: str,
    scale_convention: HTScaleConvention, options: HTSolverConfig,
    alpha_limit: tuple[float, float], beta_range: tuple[float, float],
    raw_success: bool | None, reasons: tuple[str, ...] = (), **effort: Any,
) -> dict:
    """Evaluate the terminal point and decide whether the fit is accepted.

    ``raw_success`` is the solver's own verdict. Robust Newton-Raphson passes
    ``None``: there the stationarity recomputed here is the only verdict.
    """
    data = (x_exc, y_exc, a_exc, layout)
    box = dict(alpha_limit=alpha_limit, beta_range=beta_range)
    params = (alpha, beta, mu, sigma)

    finite = bool(np.isfinite(alpha).all() and np.isfinite([beta, mu, sigma]).all())
    domain_ok = finite and sigma > 0 and not _check_param_in_domain(
        alpha, beta, sigma, **box)
    lower, upper = _bounds(layout, alpha_limit, beta_range)
    values = np.append(alpha, beta)
    names = [f"alpha[{k}]" for k in range(layout.n_alpha)] + ["beta"]
    at_bounds = tuple(
        f"{name}:{side}" for name, v, lo, hi in zip(names, values, lower, upper)
        for side, hit in (("lower", v <= lo + BOUND_TOL), ("upper", v >= hi - BOUND_TOL))
        if hit
    )

    # The legacy loop can end at sigma <= 0; keep its finite log for reporting.
    scored = (alpha, beta, mu, sigma if sigma > 0 else 1e-300)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        nll, pnll = (_ht_pnll(*scored, *data, lam=l, delta=delta,
                              scale_convention=scale_convention, **box)
                     for l in (0.0, lam))
        merit = pnll
        if algo == "newton-raphson":
            merit = _nr_merit(*scored, *data, lam=lam, delta=delta,
                              penalty_form=penalty_form, **box)
        grad_inf = kkt = float("nan")
        has_gradient = delta > 1.0 and (
            algo == "newton-raphson" or scale_convention == "single_power")
        if has_gradient and domain_ok:
            grad = _projected_gradient(*params, *data, lam=lam, delta=delta,
                                       penalty_form=penalty_form, **box)
            if np.isfinite(grad).all() and np.isfinite(merit):
                grad_inf = float(np.abs(grad).max())
                kkt = grad_inf / kkt_scale(x_exc.size, merit)
        residuals = _residuals_from_fit(*params, *data)

    stationarity_ok = bool(kkt <= options.gtol)
    if raw_success is None:
        raw_success = stationarity_ok
        if stationarity_ok:
            reasons = ()
        else:
            if np.isfinite(kkt):
                reasons += ("nonzero_gradient_at_stop",)
            elif domain_ok and np.isfinite(merit):
                reasons += ("nonfinite_gradient",)
            if effort.get("non_pd_count", 0):
                reasons += ("non_pd_hessian",)
    if not domain_ok:
        reasons += ("out_of_domain",)
    if not np.isfinite(nll):
        reasons += ("nonfinite_objective",)
    ok = bool(raw_success and domain_ok and np.isfinite(nll))
    return {
        "alpha": alpha, "beta": float(beta), "mu": float(mu),
        "sigma": float(sigma), "residuals": residuals,
        "success": ok, "nll": float(nll), "pnll": float(pnll),
        "diagnostic": HTFitDiagnostic(
            algo=algo, scale_convention=scale_convention,
            penalty_form=penalty_form, nr_mode=options.nr_mode,
            lam=float(lam), delta=float(delta), n_exc=int(x_exc.size),
            tolerances=_tolerances(algo, options, layout),
            ok=ok, raw_success=bool(raw_success),
            stationarity_ok=stationarity_ok, domain_ok=domain_ok,
            objective_gradient_consistent=_objective_gradient_consistent(
                algo, layout, lam, penalty_form, scale_convention),
            nll=float(nll), pnll=float(pnll), merit_obj=float(merit),
            kkt_residual=kkt, grad_inf_norm=grad_inf, at_bounds=at_bounds,
            failure_reasons=tuple(dict.fromkeys(reasons)),
            alpha_term=tuple(float(v) for v in alpha),
            beta_term=float(beta), mu_term=float(mu), sigma_term=float(sigma),
            **effort,
        ),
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


def _nm_run(objective, p0: np.ndarray, options: HTSolverConfig, *,
            bounds=None, simplex: np.ndarray | None = None):
    """One SciPy adaptive Nelder–Mead run."""
    extra = {} if simplex is None else {"initial_simplex": simplex}
    return minimize(
        objective, p0, method="Nelder-Mead", bounds=bounds,
        options={
            "xatol": options.nm_xatol, "fatol": options.nm_fatol,
            "maxiter": nm_iteration_limit(options, len(p0)), "adaptive": True, "disp": False,
            **extra,
        },
    )


def _nm_restarted(
    objective, p0: np.ndarray, lower: np.ndarray, upper: np.ndarray,
    options: HTSolverConfig, *, a_exc: np.ndarray, layout: _ParamLayout,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, int]]:
    """Bounded Nelder–Mead, restarted until fresh simplexes stop helping.

    A run can shrink onto a bound and stop there, far from the minimum. SciPy
    then reports success, because its simplex is small. So each result is
    tested with two new simplexes: one with a corner at the best point, and one
    placed ``NM_RESTART_STEP`` inside every bound, which can leave a face that
    the first cannot. If the best point has β close to 1, a third simplex starts from
    any better point that :func:`_beta_one_descent` finds. The fit is accepted
    when none of them lowers the objective by more than ``nm_fatol``.

    At β = 1 only α + μ is identified, so a simplex can keep moving along a flat
    line and never meet ``nm_xatol``. A run that ends at ``nm_maxiter`` therefore
    still counts if its simplex values agree within ``nm_fatol``.

    Returns the best point, the reasons for stopping short, and counts.
    """
    n = p0.size
    alpha_beta_box = (lower, upper)
    lower = np.append(lower, np.full(n - lower.size, -np.inf))
    upper = np.append(upper, np.full(n - upper.size, np.inf))
    if (lower > upper).any():
        return p0, ("infeasible_start",), dict(nit=0, nfev=0)
    bounds = list(zip(lower, upper))
    edge = np.minimum(NM_RESTART_STEP, 0.5 * (upper - lower))

    def fresh_simplex(best: np.ndarray, *, inside: bool) -> np.ndarray:
        corner = np.clip(best, lower + edge, upper - edge) if inside else best
        step = np.where(corner + edge <= upper, edge, -edge)
        return np.vstack([corner, corner + np.diag(step)])

    def settled(run) -> bool:
        return bool(run.success or np.ptp(run.final_simplex[1]) <= options.nm_fatol)

    nfev = 0

    def counted(p: np.ndarray) -> float:
        nonlocal nfev
        nfev += 1
        return objective(p)

    best = _nm_run(counted, np.clip(p0, lower, upper), options, bounds=bounds)
    nit = int(best.nit)
    converged = settled(best)
    idle = restarts = 0
    while converged and idle < 3:
        start = best.x
        if idle == 2:
            start = _beta_one_descent(
                counted, best.x, a_exc, layout, *alpha_beta_box)
            if start is None:
                break
        if restarts == NM_MAX_RESTARTS:
            return best.x, ("restarts_exceeded",), dict(nit=nit, nfev=nfev)
        restarts += 1
        trial = _nm_run(counted, start, options, bounds=bounds,
                        simplex=fresh_simplex(start, inside=idle == 1))
        nit, converged = nit + int(trial.nit), settled(trial)
        idle = 0 if trial.fun < best.fun - options.nm_fatol else idle + 1
        if trial.fun < best.fun:
            best = trial
    reasons = () if converged else ("maxiter_exceeded",)
    return best.x, reasons, dict(nit=nit, nfev=nfev)


def _fit_one_nelder_mead(
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray, layout: _ParamLayout,
    *,
    lam: float = 0.0,
    delta: float = DEFAULT_DELTA,
    scale_convention: HTScaleConvention = DEFAULT_SCALE_CONVENTION,
    ht_solver_options: HTSolverConfig | Mapping[str, Any] | None = None,
    alpha_limit: tuple[float, float] = DEFAULT_ALPHA_LIMIT,
    beta_range: tuple[float, float] = (DEFAULT_MIN_BETA, DEFAULT_MAX_BETA),
) -> dict:
    """Fit (α, β, μ, σ) on one bootstrap via SciPy adaptive Nelder–Mead.

    Robust mode uses :func:`_nm_restarted`. ``nr_mode="legacy_damped"`` keeps the
    single run of py-covx 0.1.1, where only the infinite likelihood outside the
    box holds the bounds. Accepted when the solver reports success at a point
    inside the domain with a finite likelihood. The recorded ``kkt_residual`` is
    information only.
    """
    options, delta, lam = _validate_fit_options(
        "nelder-mead", "centred", scale_convention, delta, ht_solver_options, lam)
    context = dict(lam=lam, delta=delta, penalty_form="centred",
                   scale_convention=scale_convention, options=options)
    if x_exc.size == 0:
        return _unfitted(layout, "no_exceedances", algo="nelder-mead", **context)
    _validate_exceedances(x_exc, y_exc)

    p0 = _starting_solution(
        x_exc, y_exc, a_exc, layout, alpha_limit=alpha_limit,
    )

    def objective(p: np.ndarray) -> float:
        return _ht_pnll(
            *layout.unpack(p), x_exc, y_exc, a_exc, layout,
            lam=lam, delta=delta, scale_convention=scale_convention,
            alpha_limit=alpha_limit, beta_range=beta_range,
        )

    if options.nr_mode == "robust":
        p, reasons, effort = _nm_restarted(
            objective, p0, *_bounds(layout, alpha_limit, beta_range), options,
            a_exc=a_exc, layout=layout)
    else:
        res = _nm_run(objective, p0, options)
        p, effort = res.x, dict(nit=int(res.nit), nfev=int(res.nfev))
        reasons = () if res.success else ("maxiter_exceeded",)
    return _finish_fit(
        "nelder-mead", *layout.unpack(p), x_exc, y_exc, a_exc, layout,
        alpha_limit=alpha_limit, beta_range=beta_range,
        raw_success=not reasons, reasons=reasons, **effort, **context,
    )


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

    Mirrors ``HeffernanTawn.Gradient`` (HeffernanTawn.m:1165–1371). Both use
    the scale ``κ · σ · X^β``, which matches the H&T (2004) conditional
    standard deviation ``Std(Y|X) = σ · X^β`` and the user-guide eq. 2. It is
    the exact derivative of :func:`_ht_pnll_packed` with
    ``scale_convention="single_power"`` (for ``penalty_form="centred"``).

    The MATLAB likelihood evaluator (:1139) uses ``κ · σ · X^{2β}`` instead.
    ``scale_convention="legacy_doubled"`` reproduces that evaluator, and this
    gradient deliberately does not follow it, as in MATLAB.

    The Hessian is the Gaussian expected Fisher information. For other
    ``delta`` it only scales the Newton step; the gradient is exact.

    Parameters
    ----------
    block
        ``1`` for (α, μ); ``2`` for (β, σ).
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
    # sign(R)·|R|^(δ-1): finite at R = 0 for δ > 1, unlike R·|R|^(δ-2)
    if delta == 2.0:
        signed_pow = res
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            signed_pow = np.where(
                abs_res > 0, np.sign(res) * abs_res ** (delta - 1.0), 0.0)
    abs_pow_d = abs_res ** delta
    inv_std_pow_d = 1.0 / (std_term ** delta)

    if block == 1:
        # -- gradient α
        t_alpha = -x_exc * delta * signed_pow * inv_std_pow_d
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
        t_mu = -xb * delta * signed_pow * inv_std_pow_d
        G_mu = np.array([t_mu.sum()])

        G = np.concatenate([G_alpha, G_mu])

        # -- Hessian E11 (α α) — expected Fisher
        # h_alpha[i] = (1/σ²) · X_i^(2−2β)
        h_alpha = (1.0 / sigma ** 2) * x_exc ** (2.0 - 2.0 * beta)
        if ns_alpha:
            diag_alpha = np.bincount(a_exc, weights=h_alpha, minlength=n_alpha)
            E11 = np.diag(diag_alpha)
            if lam > 0 and n_alpha > 1:
                E11 = E11 + _penalty_hessian(layout, lam, penalty_form)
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
        # t1 = log(X) − δ·sign(R)·|R|^(δ-1)·μ·X^β·log(X)/StdTerm^δ − δ·log(X)·|R|^δ/StdTerm^δ
        t_beta = (log_x
                  - delta * signed_pow * mu * xb * log_x * inv_std_pow_d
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


def _penalty_hessian(layout: _ParamLayout, lam: float, penalty_form: str) -> np.ndarray:
    """Second derivatives of the active α penalty."""
    n_alpha = layout.n_alpha
    if penalty_form == "ridge":
        # MATLAB Fisher: diag(... + L·P) with P = 1 (HeffernanTawn.m:1295).
        return lam * np.eye(n_alpha)
    # Centred-penalty Hessian: (2L/n_alpha) · (I − (1/n_alpha) J)
    return (2.0 * lam / n_alpha) * (
        np.eye(n_alpha) - np.full((n_alpha, n_alpha), 1.0 / n_alpha))


def _merit_hessian(
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray,
    alpha: np.ndarray, beta: float, mu: float, sigma: float,
    layout: _ParamLayout,
    *, lam: float, delta: float, penalty_form: str,
) -> np.ndarray:
    """Exact Hessian of :func:`_nr_merit` in the order ``(α, μ, β, σ)``.

    With ``w = (y - α x) x^-β`` and ``u = (w - μ)/σ``, each term of the merit is
    ``log σ + β log x + |u/κ|^δ``, so its second derivatives are
    ``f''·u_a·u_b + f'·u_ab`` for ``f(u) = |u/κ|^δ``, less ``1/σ²`` for σσ.

    For ``1 < δ < 2``, ``f''`` is infinite at ``u = 0``. There the curvature at
    ``|u| = CURVATURE_MIN_U`` stands in, which keeps the matrix finite and the
    weight positive. It only shapes the step: the line search still uses the
    exact merit and gradient.
    """
    n, n_alpha = x_exc.size, layout.n_alpha
    log_x = np.log(x_exc)
    c = x_exc ** (1.0 - beta)
    w = (y_exc - layout.alpha_per_obs(alpha, a_exc) * x_exc) * x_exc ** -beta
    u = (w - mu) / sigma
    kappa_pow = np.exp(0.5 * delta * (gammaln(1.0 / delta) - gammaln(3.0 / delta)))
    f1 = delta * np.sign(u) * np.abs(u) ** (delta - 1.0) / kappa_pow
    u_abs = np.abs(u) if delta >= 2.0 else np.maximum(np.abs(u), CURVATURE_MIN_U)
    f2 = delta * (delta - 1.0) * u_abs ** (delta - 2.0) / kappa_pow

    member = np.zeros((n, n_alpha))
    member[np.arange(n), a_exc if layout.alpha_ns else 0] = 1.0
    i_mu, i_beta, i_sigma = n_alpha, n_alpha + 1, n_alpha + 2
    J = np.column_stack([-c[:, None] * member, -np.ones(n), -log_x * w, -u]) / sigma
    H = J.T @ (f2[:, None] * J)

    curved = np.zeros_like(H)
    curved[:n_alpha, i_beta] = (f1 * log_x * c) @ member / sigma
    curved[:n_alpha, i_sigma] = (f1 * c) @ member / sigma ** 2
    curved[i_mu, i_sigma] = f1.sum() / sigma ** 2
    curved[i_beta, i_sigma] = (f1 * log_x * w).sum() / sigma ** 2
    H += curved + curved.T
    H[i_beta, i_beta] += (f1 * log_x ** 2 * w).sum() / sigma
    H[i_sigma, i_sigma] += (2.0 * (f1 * u).sum() - n) / sigma ** 2
    if _penalty_active(layout, lam):
        H[:n_alpha, :n_alpha] += _penalty_hessian(layout, lam, penalty_form)
    return H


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


def _nr_legacy_damped(
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray, layout: _ParamLayout,
    *,
    lam: float, delta: float, penalty_form: str, options: HTSolverConfig,
    alpha_limit: tuple[float, float], beta_range: tuple[float, float],
) -> tuple[tuple[np.ndarray, float, float, float], bool, dict[str, Any]]:
    """The py-covx 0.1.1 loop: block Newton–Raphson with fixed damping.

    Ports ``fit_newtonraphson`` (HeffernanTawn.m:983) almost line-for-line:

    1. Pick a starting solution whose Hessian blocks are positive-definite
       (walk β down toward ``MinBet`` if not).
    2. Alternate Newton steps on block 1 (α, μ) and block 2 (β, σ) with
       step sizes ``Dlt = [0.2, 0.01]``.
    3. After each step: if the candidate ``new_p`` leaves the parameter
       domain, cut the step size and try again on the next outer loop.
    4. Stop when the cumulative |Δp| over both blocks falls below ``nr_tol``.

    Step 4 tests the damped step and not the gradient, so the loop can report
    success far from a minimum. Kept unchanged to repeat earlier results.
    """
    p = _starting_solution_nr(
        x_exc, y_exc, a_exc, layout,
        lam=lam, delta=delta, penalty_form=penalty_form,
        alpha_limit=alpha_limit, beta_range=beta_range,
    )
    alpha, beta, mu, sigma = layout.unpack(p)
    # Internal NR works on (β, σ) directly (not log σ) — convert back at exit.
    p_nr = np.concatenate([alpha, [beta, mu, sigma]])

    n_alpha = layout.n_alpha
    dlt0 = [options.dlt0_alphamu, options.dlt0_betasigma]
    dlt = list(dlt0)
    nit = ngev = non_pd = 0
    moved = float("nan")

    def unpack_nr(pn: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        return (np.asarray(pn[:n_alpha], dtype=float),
                float(pn[n_alpha]), float(pn[n_alpha + 1]), float(pn[n_alpha + 2]))

    success = False
    for _ in range(options.nr_maxiter):
        nit += 1
        chg = moved = 0.0
        for iP_idx, iP in enumerate((1, 2)):
            alpha, beta, mu, sigma = unpack_nr(p_nr)
            min_eig = _min_eig_blocks(
                x_exc, y_exc, a_exc, alpha, beta, mu, sigma, layout,
                lam=lam, delta=delta, penalty_form=penalty_form,
            )
            ngev += 2
            if min_eig <= 0:
                # Skip this block this round (MATLAB does `continue`).
                non_pd += 1
                continue
            ngev += 1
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
                step_size = float(np.abs(new_p - p_nr).sum())
                chg = chg + step_size
                moved += step_size
                p_nr = new_p
        if chg < options.nr_tol:
            success = True
            break

    effort = dict(nit=nit, ngev=ngev, non_pd_count=non_pd, final_step_norm=moved)
    return unpack_nr(p_nr), success, effort


def _nr_robust(
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray, layout: _ParamLayout,
    *,
    lam: float, delta: float, penalty_form: str, options: HTSolverConfig,
    alpha_limit: tuple[float, float], beta_range: tuple[float, float],
) -> tuple[tuple[np.ndarray, float, float, float], tuple[str, ...], dict[str, Any]]:
    """Block Newton–Raphson in which every step lowers the merit.

    Each sweep takes one Newton step on (α, μ), one on (β, σ) and one on all
    parameters together. β and μ both move the mean, so the two blocks alone
    converge slowly when ``|μ|/σ`` is large. The joint step uses the exact
    Hessian, which also passes ``gtol`` before the falls in the merit drop
    below floating-point resolution.

    Every step is projected onto the box and halved until the merit falls by
    the Armijo fraction of the slope along the *projected* step. A parameter
    that a bound holds is left out of the Newton system. If a block step
    fails, the free parameters try their own Newton step and then steepest
    descent; the joint step has no such fallback. The sweeps end when
    the projected gradient meets ``gtol``, when nothing can move, or at
    ``nr_maxiter``. If ``gtol`` is met near β = 1, :func:`_beta_one_descent` looks
    for a better point. The sweeps start again from any that it finds, and the
    result is kept if its merit is lower. The caller recomputes the gradient to decide success.

    Returns the terminal point, the reasons for stopping short, and counts.
    """
    data = (x_exc, y_exc, a_exc)
    box = dict(alpha_limit=alpha_limit, beta_range=beta_range)
    opts = dict(lam=lam, delta=delta, penalty_form=penalty_form)
    n_alpha = layout.n_alpha
    i_sigma = n_alpha + 2
    # State vector: (α, β, μ, σ).
    blocks = {1: np.append(np.arange(n_alpha), n_alpha + 1),
              2: np.array([n_alpha, i_sigma])}
    joint = np.append(blocks[1], blocks[2])
    ridge = penalty_form == "ridge" and _penalty_active(layout, lam)
    lower, upper = _bounds(layout, alpha_limit, beta_range)
    lower = np.append(lower, [-np.inf, SIGMA_MIN])
    upper = np.append(upper, [np.inf, np.inf])
    count = dict(nit=0, nfev=0, ngev=0, backtrack_count=0, non_pd_count=0,
                 final_step_norm=float("nan"))

    def unpack(p: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        return p[:n_alpha], float(p[n_alpha]), float(p[n_alpha + 1]), float(p[i_sigma])

    def merit(p: np.ndarray) -> float:
        count["nfev"] += 1
        return _nr_merit(*unpack(p), *data, layout, **opts, **box)

    def projected_gradient(p: np.ndarray) -> np.ndarray:
        count["ngev"] += 2
        return _projected_gradient(*unpack(p), *data, layout, **opts, **box)

    def newton_direction(G: np.ndarray, H: np.ndarray) -> np.ndarray | None:
        """Descent direction from H, or from H + τI if H is not positive-definite."""
        if not (np.isfinite(G).all() and np.isfinite(H).all()):
            return None
        shift = 0.0
        for attempt in range(LM_RETRIES + 1):
            shifted = H + shift * np.eye(G.size)
            try:
                min_eig = float(np.linalg.eigvalsh(shifted).min())
                if min_eig > options.pd_tol:
                    step = np.linalg.solve(shifted, -G)
                    if np.isfinite(step).all() and G @ step < 0.0:
                        return step
            except np.linalg.LinAlgError:
                min_eig = 0.0
            if attempt == 0:
                count["non_pd_count"] += 1
                shift = max(1e-6, -1.1 * min_eig + 1e-6)
            else:
                shift *= 10.0
        return None

    def line_search(p, phi, idx, G, step, *, log_sigma=False):
        """Accept the longest halved step that lowers the merit, or None.

        With ``log_sigma`` the σ entries of ``G`` and ``step`` are in log σ.
        """
        gamma = 1.0
        for halvings in range(options.max_backtracks + 1):
            cand = p.copy()
            cand[idx] += gamma * step
            if log_sigma and i_sigma in idx:
                cand[i_sigma] = p[i_sigma] * np.exp(gamma * step[idx == i_sigma][0])
            sigma_ok = cand[i_sigma] > SIGMA_MIN
            cand = np.clip(cand, lower, upper)
            moved = cand[idx] - p[idx]
            if log_sigma:
                moved[idx == i_sigma] = np.log(cand[i_sigma] / p[i_sigma])
            if not moved.any():
                return None
            slope = float(G @ moved)
            if sigma_ok and slope < 0.0:
                phi_cand = merit(cand)
                if phi_cand < phi and phi_cand <= phi + options.armijo_c1 * slope:
                    return cand, phi_cand
            if halvings < options.max_backtracks:
                gamma *= 0.5
                count["backtrack_count"] += 1
        return None

    def held_by_bound(p, idx, G):
        """Parameters at a bound whose gradient pushes them out of the box."""
        return (idx != i_sigma) & (
            ((p[idx] <= lower[idx] + BOUND_TOL) & (G > 0))
            | ((p[idx] >= upper[idx] - BOUND_TOL) & (G < 0)))

    def block_step(p, phi, block):
        """One accepted step on ``block``, or None."""
        idx = blocks[block]
        count["ngev"] += 1
        G, H = _grad_hess_block(block, *data, *unpack(p), layout, **opts)
        if not np.isfinite(G).all():
            return None
        held = held_by_bound(p, idx, G)
        moving = ~held & (G != 0.0)
        if not moving.any():
            return None
        tried = None
        for keep in (~held, moving):
            if tried is not None and np.array_equal(keep, tried):
                continue
            tried = keep
            step = newton_direction(G[keep], H[np.ix_(keep, keep)])
            if step is not None:
                accepted = line_search(p, phi, idx[keep], G[keep], step)
                if accepted is not None:
                    return accepted
        G_log = np.where(idx == i_sigma, p[i_sigma] * G, G)[moving]
        return line_search(p, phi, idx[moving], G_log, -G_log, log_sigma=True)

    def joint_step(p, phi):
        """One accepted Newton step on every parameter, or None."""
        count["ngev"] += 2
        args = (*data, *unpack(p), layout)
        G = np.concatenate([_grad_hess_block(b, *args, **opts)[0] for b in (1, 2)])
        H = _merit_hessian(*args, **opts)
        keep = ~held_by_bound(p, joint, G)
        if not G[keep].any():
            return None
        step = newton_direction(G[keep], H[np.ix_(keep, keep)])
        return None if step is None else line_search(p, phi, joint[keep], G[keep], step)

    def residual(p: np.ndarray, phi: float) -> float:
        return float(np.abs(projected_gradient(p)).max()) / kkt_scale(x_exc.size, phi)

    def flat_merit(p: np.ndarray) -> float:
        """The merit, without a ridge penalty."""
        if not ridge:
            return merit(p)
        count["nfev"] += 1
        return _nr_merit(*unpack(p), *data, layout, **{**opts, "lam": 0.0}, **box)

    def sweeps(p, phi, kkt):
        """Sweep from ``p``. Returns the last point, its merit and any reasons
        for stopping before ``gtol`` was met."""
        before = phi
        while kkt > options.gtol:
            if count["nit"] == options.nr_maxiter:
                if (count["final_step_norm"] <= options.xtol
                        and before - phi <= options.ftol * max(1.0, abs(phi))):
                    return p, phi, ("maxiter_exceeded", "stalled")
                return p, phi, ("maxiter_exceeded",)
            count["nit"] += 1
            start, before = p, phi
            for step in (lambda p, phi: block_step(p, phi, 1),
                         lambda p, phi: block_step(p, phi, 2), joint_step):
                accepted = step(p, phi)
                if accepted is not None:
                    p, phi = accepted
            count["final_step_norm"] = float(np.abs(p - start).sum())
            if p is start:
                return p, phi, ("line_search_failed",)
            kkt = residual(p, phi)
        return p, phi, () if np.isfinite(kkt) else ("nonfinite_gradient",)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        p0 = _starting_solution_nr(*data, layout, **opts, **box)
        alpha, beta, mu, sigma = layout.unpack(p0)
        p = np.concatenate([alpha, [beta, mu, max(sigma, 1e-3)]])
        if (lower > upper).any():
            return unpack(p), ("infeasible_start",), count
        p = np.clip(p, lower, upper)
        phi = merit(p)
        if not np.isfinite(phi):
            return unpack(p), ("infeasible_start",), count
        kkt = residual(p, phi)
        if not np.isfinite(kkt):
            return unpack(p), ("infeasible_start", "nonfinite_gradient"), count

        p, phi, reasons = sweeps(p, phi, kkt)
        while not reasons:
            start = _beta_one_descent(flat_merit, p, a_exc, layout, lower, upper)
            if start is None:
                break
            phi_start, last_step = merit(start), count["final_step_norm"]
            trial = sweeps(start, phi_start, residual(start, phi_start))
            if not trial[1] < phi - BETA_ONE_MIN_FALL * kkt_scale(x_exc.size, phi):
                # Only a ridge penalty can make the new solution worse.
                count["final_step_norm"] = last_step
                break
            p, phi, reasons = trial
    return unpack(p), reasons, count


def _fit_one_newton_raphson(
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray, layout: _ParamLayout,
    *,
    lam: float = 0.0,
    delta: float = DEFAULT_DELTA,
    penalty_form: str = "centred",
    scale_convention: HTScaleConvention = DEFAULT_SCALE_CONVENTION,
    ht_solver_options: HTSolverConfig | Mapping[str, Any] | None = None,
    alpha_limit: tuple[float, float] = DEFAULT_ALPHA_LIMIT,
    beta_range: tuple[float, float] = (DEFAULT_MIN_BETA, DEFAULT_MAX_BETA),
) -> dict:
    """Fit (α, β, μ, σ) on one bootstrap by block Newton–Raphson.

    ``ht_solver_options.nr_mode`` picks :func:`_nr_robust` (default, needs
    ``delta > 1``) or :func:`_nr_legacy_damped`. Both follow the single-power
    gradient, so ``scale_convention`` changes only the reported ``nll`` and
    ``pnll``, never the fitted parameters.
    """
    options, delta, lam = _validate_fit_options(
        "newton-raphson", penalty_form, scale_convention, delta, ht_solver_options, lam)
    context = dict(lam=lam, delta=delta, penalty_form=penalty_form, options=options)
    if x_exc.size == 0:
        return _unfitted(layout, "no_exceedances", algo="newton-raphson",
                         scale_convention=scale_convention, **context)
    _validate_exceedances(x_exc, y_exc)
    box = dict(alpha_limit=alpha_limit, beta_range=beta_range)

    raw_success: bool | None = None
    if options.nr_mode == "robust":
        params, reasons, effort = _nr_robust(
            x_exc, y_exc, a_exc, layout, **context, **box)
    else:
        params, raw_success, effort = _nr_legacy_damped(
            x_exc, y_exc, a_exc, layout, **context, **box)
        reasons = () if raw_success else ("maxiter_exceeded",)
    return _finish_fit(
        "newton-raphson", *params, x_exc, y_exc, a_exc, layout,
        raw_success=raw_success, reasons=reasons,
        scale_convention=scale_convention, **context, **box, **effort,
    )


# ---------------------------------------------------- algorithm dispatch

def _fit_one_bootstrap(
    x_exc: np.ndarray, y_exc: np.ndarray, a_exc: np.ndarray, layout: _ParamLayout,
    *,
    algo: Algo = "nelder-mead",
    lam: float = 0.0,
    delta: float = DEFAULT_DELTA,
    penalty_form: str = "centred",
    scale_convention: HTScaleConvention = DEFAULT_SCALE_CONVENTION,
    ht_solver_options: HTSolverConfig | Mapping[str, Any] | None = None,
    alpha_limit: tuple[float, float] = DEFAULT_ALPHA_LIMIT,
    beta_range: tuple[float, float] = (DEFAULT_MIN_BETA, DEFAULT_MAX_BETA),
) -> dict:
    """Single-bootstrap fit — dispatches to NM or NR per ``algo``.

    ``penalty_form`` ("centred" | "ridge") selects the α-penalty
    convention for the NR gradient/Fisher — see :func:`_grad_hess_block`.
    It is a Newton-Raphson-only knob: MATLAB's ridge form exists only in
    its Gradient code, while ``fminsearch`` (the NM analogue) minimises
    the centred-penalty likelihood, so "ridge" + "nelder-mead" has no
    MATLAB counterpart and raises.

    The result holds the parameters, ``residuals``, ``success`` (accepted),
    ``nll``, ``pnll`` and ``diagnostic`` (:class:`HTFitDiagnostic`).
    """
    options, delta, lam = _validate_fit_options(
        algo, penalty_form, scale_convention, delta, ht_solver_options, lam)
    common = dict(lam=lam, delta=delta, scale_convention=scale_convention,
                  ht_solver_options=options,
                  alpha_limit=alpha_limit, beta_range=beta_range)
    if algo == "nelder-mead":
        return _fit_one_nelder_mead(x_exc, y_exc, a_exc, layout, **common)
    return _fit_one_newton_raphson(
        x_exc, y_exc, a_exc, layout, penalty_form=penalty_form, **common)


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
    scale_convention: HTScaleConvention = DEFAULT_SCALE_CONVENTION,
    ht_solver_options: HTSolverConfig | Mapping[str, Any] | None = None,
    alpha_limit: tuple[float, float] = DEFAULT_ALPHA_LIMIT,
    beta_range: tuple[float, float] = (DEFAULT_MIN_BETA, DEFAULT_MAX_BETA),
) -> tuple[float, np.ndarray, HTCVDiagnostic]:
    """K-fold CV over the smoothness-penalty grid.

    Returns the best λ, the lack of fit per λ and the diagnostic record.

    Mirrors the CV block at ``HeffernanTawn.Fit_private`` (HeffernanTawn.m:923).
    The MATLAB code partitions the exceedances uniformly into ``nCV`` groups,
    fits H&T on each ``nCV − 1`` training subset for every λ, then evaluates
    the **unpenalised** NLL on the held-out fold. The fold-summed
    "lack of fit" picks the best λ.

    Edge cases:
    - If the grid has length 1, that λ is returned without CV (matches
      MATLAB ``obj.nSmth == 1`` branch).
    - With ``cv_require_success=True`` (default), a fold whose fit fails is
      not scored and its λ gets infinite lack of fit. With ``False``, every
      fold with finite parameters and likelihood is scored. Both count the
      failures.
    - A fold with an empty training or prediction subset contributes 0
      lack-of-fit (MATLAB's NLL sum over an empty set), so CV runs for
      any non-empty exceedance set — covXtreme has no small-sample
      guard.
    - If no fold could be scored, or no λ has a finite summed lack of fit,
      the selected λ is NaN. ``nr_mode="legacy_damped"`` instead falls back to
      the LARGEST λ (maximal pooling), as py-covx 0.1.1 did.
    """
    options, delta, _ = _validate_fit_options(
        algo, penalty_form, scale_convention, delta, ht_solver_options)
    lambda_grid = validate_ht_lambda_grid(lambda_grid)
    _validate_exceedances(x_exc, y_exc)
    failed = np.zeros(lambda_grid.size, dtype=int)
    n_usable = 0

    def result(best: int | None, lack_of_fit: np.ndarray, status: str):
        if best is not None:
            lam_sel, n_sel = float(lambda_grid[best]), int(failed[best])
        else:
            legacy = options.nr_mode == "legacy_damped"
            lam_sel = float(lambda_grid.max()) if legacy else float("nan")
            n_sel = int(failed.sum())
        return lam_sel, lack_of_fit, HTCVDiagnostic(
            lambda_grid=tuple(lambda_grid.tolist()), selected_lambda=lam_sel,
            lack_of_fit=tuple(float(v) for v in lack_of_fit),
            n_folds=int(n_cv_folds), n_usable_folds=n_usable,
            fold_solves=n_usable * lambda_grid.size if status != "singleton_grid" else 0,
            fold_failed_selected=n_sel,
            fold_failed_other=int(failed.sum()) - n_sel,
            scale_convention=scale_convention, status=status,
        )

    if lambda_grid.size == 1:
        return result(0, np.array([0.0]), "singleton_grid")

    rng = np.random.default_rng(cv_seed)
    n_exc = x_exc.size

    fold = rng.integers(0, n_cv_folds, size=n_exc) if n_exc else np.empty(0, int)
    lof = np.zeros((n_cv_folds, lambda_grid.size))

    for i_cv in range(n_cv_folds):
        train = fold != i_cv
        prd = fold == i_cv
        if (not train.any()) or (not prd.any()):
            continue
        n_usable += 1
        x_tr, y_tr, a_tr = x_exc[train], y_exc[train], a_exc[train]
        x_pr, y_pr, a_pr = x_exc[prd], y_exc[prd], a_exc[prd]
        # Fit per λ on training, score (unpenalised) on prediction.
        for il, lam in enumerate(lambda_grid):
            score = np.inf
            fit = _fit_one_bootstrap(
                x_tr, y_tr, a_tr, layout,
                algo=algo, lam=float(lam), delta=delta,
                penalty_form=penalty_form, scale_convention=scale_convention,
                ht_solver_options=options,
                alpha_limit=alpha_limit, beta_range=beta_range,
            )
            usable = np.isfinite(fit["nll"]) and np.isfinite(
                [*fit["alpha"], fit["beta"], fit["mu"], fit["sigma"]]).all()
            if usable and (fit["success"] or not options.cv_require_success):
                # Score with no penalty (lam=0) on the held-out fold.
                score = _ht_pnll_packed(
                    np.concatenate([
                        fit["alpha"],
                        [fit["beta"], fit["mu"], np.log(max(fit["sigma"], 1e-300))],
                    ]),
                    x_pr, y_pr, a_pr, layout,
                    lam=0.0, delta=delta, scale_convention=scale_convention,
                    alpha_limit=alpha_limit, beta_range=beta_range,
                )
            failed[il] += int(not (fit["success"] and np.isfinite(score)))
            lof[i_cv, il] = score

    if n_usable == 0:
        return result(None, np.full(lambda_grid.size, np.nan), "no_usable_folds")
    summed = np.sum(lof, axis=0)
    if not np.isfinite(summed).any():
        return result(None, summed, "all_failed")
    return result(int(np.argmin(summed)), summed,
                  "partial_fold_failures" if failed.any() else "ok")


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
    scale_convention: HTScaleConvention = DEFAULT_SCALE_CONVENTION,
    ht_solver_options: HTSolverConfig | Mapping[str, Any] | None = None,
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
        GG residual shape (default 2 → Gaussian). Robust Newton-Raphson needs
        ``delta > 1``; Nelder-Mead takes any ``delta > 0``.
    algo
        ``"nelder-mead"`` (default here; :class:`HTConditional` defaults to
        Newton-Raphson) or ``"newton-raphson"``. With the default scale and
        penalty they minimise the same objective.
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
    scale_convention
        ``"single_power"`` (default) or ``"legacy_doubled"``. See
        :func:`_ht_pnll_packed`. Residuals always use ``σ x^β``. Independent of
        ``penalty_form``.
    ht_solver_options
        :class:`HTSolverConfig`, a mapping of its fields, or None for the
        robust defaults.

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
        FinalOk : (n_boot,) bool, the final fit was accepted
        SolveOk : (n_boot,) bool, FinalOk and an accepted penalty selection
        NLL, PNLL, KKTResidual : (n_boot,) values at the terminal point
        FitDiagnostics : list of HTFitDiagnostic
        CVDiagnostics : list of HTCVDiagnostic, or None for a fixed ``lam``
        ReplicateFailureReasons : list of tuples of reason names
        ScaleConvention, PenaltyForm, SolverConfig : the options used

    With ``nr_mode="robust"``, a replicate with ``SolveOk`` False has NaN
    parameters and empty ``Rsd`` and ``RsdInd``; its terminal point stays in
    ``FitDiagnostics``. ``nr_mode="legacy_damped"`` publishes every replicate.
    """
    options, delta, _ = _validate_fit_options(
        algo, penalty_form, scale_convention, delta, ht_solver_options,
        0.0 if lam is None else lam)
    if cv_mode not in ("once", "per_replicate"):
        raise ValueError(
            f"cv_mode must be 'once' or 'per_replicate', got {cv_mode!r}"
        )
    lambda_grid = validate_ht_lambda_grid(
        DEFAULT_LAMBDA_GRID if lambda_grid is None else lambda_grid)
    robust = options.nr_mode == "robust"
    layout = _ParamLayout(mrg_x.n_bins, non_stationary)
    prep = prepare_exceedances(
        mrg_x, mrg_y, ht_nep=ht_nep, n_boot=n_boot, seed=seed,
    )

    use_cv = (lam is None)

    Alp = np.full((layout.n_alpha, 1, n_boot), np.nan)
    Bet = np.full((1, 1, n_boot), np.nan)
    Mu = np.full((1, 1, n_boot), np.nan)
    Sig = np.full((1, 1, n_boot), np.nan)
    residuals: list[np.ndarray] = []
    residual_bins: list[np.ndarray] = []   # covXtreme RsdInd: bin per residual
    opt_smth = np.full(n_boot, np.nan)
    cv_lof = np.full((lambda_grid.size, n_boot), np.nan)

    final_ok = np.zeros(n_boot, dtype=bool)
    solve_ok = np.zeros(n_boot, dtype=bool)
    nll, pnll = np.full(n_boot, np.inf), np.full(n_boot, np.inf)
    kkt = np.full(n_boot, np.nan)
    fit_diagnostics: list[HTFitDiagnostic] = []
    cv_diagnostics: list[HTCVDiagnostic | None] = []
    failure_reasons: list[tuple[str, ...]] = []
    first_cv_reasons: tuple[str, ...] = ()
    fit_options = dict(algo=algo, delta=delta, penalty_form=penalty_form,
                       scale_convention=scale_convention)

    for i_bt in range(n_boot):
        mask = prep["exc_mask"][:, i_bt]
        x_exc = prep["X"][mask, i_bt]
        y_exc = prep["Y"][mask, i_bt]
        a_exc = prep["A"][mask, i_bt]
        # Unusable margins of one replicate fail that replicate, not the call.
        valid = _exceedances_valid(x_exc, y_exc)
        n_exc = int(x_exc.size)
        if not valid:
            x_exc, y_exc, a_exc = x_exc[:0], y_exc[:0], a_exc[:0]

        # ----- pick λ for this replicate -----
        cv_diag: HTCVDiagnostic | None = None
        cv_reasons: tuple[str, ...] = ()
        if not use_cv:
            lam_b = float(lam)
        elif cv_mode == "once" and i_bt > 0 and (robust or np.isfinite(opt_smth[0])):
            lam_b = float(opt_smth[0])
            first = cv_diagnostics[0]
            if np.isfinite(lam_b):
                cv_diag = replace(first, status="reused_from_replicate_0",
                                  reused_from_replicate=0)
                cv_reasons = first_cv_reasons
            else:
                cv_diag = replace(first, status="no_reusable_cv_penalty",
                                  reused_from_replicate=0)
                cv_reasons = ("no_reusable_cv_penalty",)
        else:
            lam_b, summed, cv_diag = _select_lambda_cv(
                x_exc, y_exc, a_exc, layout,
                lambda_grid=lambda_grid,
                n_cv_folds=n_cv_folds,
                cv_seed=cv_seed + (i_bt if cv_mode == "per_replicate" else 0),
                ht_solver_options=options, **fit_options,
            )
            cv_lof[:, i_bt] = summed
            if cv_diag.status == "no_usable_folds":
                cv_reasons = ("no_usable_folds",)
            elif cv_diag.status == "all_failed":
                cv_reasons = ("cv_failed_selected",)
            elif options.cv_require_success and cv_diag.fold_failed_other > 0:
                cv_reasons = ("cv_failed_other",)
            if i_bt == 0:
                first_cv_reasons = cv_reasons
        opt_smth[i_bt] = lam_b

        # ----- fit on the full exceedance set with the chosen λ -----
        if not valid or (use_cv and not np.isfinite(lam_b)):
            reasons = cv_reasons
            if not valid:
                reasons = ("invalid_exceedances", *reasons)
            elif n_exc == 0 and "no_reusable_cv_penalty" not in reasons:
                reasons = ("no_exceedances", *reasons)
            fit = _unfitted(layout, *reasons, lam=lam_b, options=options,
                            n_exc=n_exc, **fit_options)
        else:
            fit = _fit_one_bootstrap(
                x_exc, y_exc, a_exc, layout,
                lam=lam_b, ht_solver_options=options, **fit_options,
            )
        diag = fit["diagnostic"]
        final_ok[i_bt] = diag.ok
        solve_ok[i_bt] = diag.ok and not cv_reasons
        nll[i_bt], pnll[i_bt], kkt[i_bt] = diag.nll, diag.pnll, diag.kkt_residual
        fit_diagnostics.append(diag)
        cv_diagnostics.append(cv_diag)
        failure_reasons.append(
            tuple(dict.fromkeys(diag.failure_reasons + cv_reasons)))

        if robust and not solve_ok[i_bt]:
            # Withhold parameters, residuals and residual bins together.
            residuals.append(np.array([], dtype=float))
            residual_bins.append(np.array([], dtype=int))
            continue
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
        "ScaleConvention": scale_convention,
        "PenaltyForm": penalty_form,
        "SolverConfig": options,
        "FinalOk": final_ok, "SolveOk": solve_ok,
        "NLL": nll, "PNLL": pnll, "KKTResidual": kkt,
        "FitDiagnostics": fit_diagnostics,
        "CVDiagnostics": cv_diagnostics,
        "ReplicateFailureReasons": failure_reasons,
    }
