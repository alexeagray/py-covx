# Copyright © [2023] Shell Global Solutions International B.V. All Rights Reserved.
# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
#
# Modified work: a Python port of parts of covXtreme (MarginalModel.m),
# https://github.com/covXtreme/covXtreme, commit 016a69aefaf8aa92307a8a9ff7a014d0c357e464.
# Changes: the penalised likelihood and starting value were translated and rescaled.
# The L-BFGS-B and Nelder-Mead drivers and all diagnostics are new.
# See NOTICE.md.
"""Explicit, zero-fallback GP tail solvers and dimensionless mathematical contract.

Provides the shared default constant :data:`DEFAULT_GP_SOLVER` and the two
non-legacy GP tail solvers:

- ``"lbfgsb_feasible"``: dimensionless ``S_ref``-scaled two-domain feasible-box
  multi-start analytical-gradient L-BFGS-B (zero RNG, 8 ordered half-box starts
  with an exponential-tail warm start).
- ``"nelder_mead"``: budget-compatible SciPy Nelder–Mead comparator on the raw
  ``[xi, log(sigma)]`` legacy training objective (``adaptive=False``,
  ``maxfev = maxiter = 200 * (B_fitted + 1)``), disclosing simplex differences
  versus GNU Octave ``nmsmax`` and MATLAB ``fminsearch``.

Both non-legacy solvers enforce independent unclipped canonical rescoring
(all four acceptance predicates: ``raw_success``, ``finite_canonical_score``,
``support_valid``, ``numerical_ok``), safe unpenalised hold-out scoring,
``lambda == 0`` unidentified empty-bin masking, and zero cross-method fallback.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize

GPSolverName = Literal["lbfgsb_feasible", "nelder_mead", "powell"]
CVSupportMode = Literal["parity_global", "train_only"]

VALID_GP_SOLVERS: tuple[GPSolverName, ...] = (
    "lbfgsb_feasible",
    "nelder_mead",
    "powell",
)

#: Default GP tail solver of PPCMarginal.
DEFAULT_GP_SOLVER: GPSolverName = "lbfgsb_feasible"

#: Sentinel distinguishing omitted ``gp_solver`` from explicit selection.
UNSET_GP_SOLVER: Any = object()

_TAYLOR_THRESHOLD = 1e-4
_ENDPOINT_T_THRESHOLD = -0.5
_ACTIVE_SET_TOL = 1e-7
_SEAM_XI_TOL = 1e-7
_MATERIAL_DESCENT_TOL = -1e-4

#: Ordered 8-run deterministic multi-start bank:
#: (name, domain, xi0, sigma_source, warm_dependent)
_LBFGSB_BANK: tuple[tuple[str, Literal["neg", "pos"], float, Literal["mom", "warm"], bool], ...] = (
    ("S0_mom_neg", "neg", 0.0, "mom", False),
    ("S0_mom_pos", "pos", 0.0, "mom", False),
    ("S1_exp_warm_neg", "neg", 0.0, "warm", True),
    ("S2_xi_neg20", "neg", -0.20, "warm", True),
    ("S3_xi_neg38", "neg", -0.38, "warm", True),
    ("S4_xi_pos15", "pos", 0.15, "warm", True),
    ("S5_mom_neg20", "neg", -0.20, "mom", False),
    ("S6_xi_neg45", "neg", -0.45, "warm", True),
)


# ----------------------------------------------------------- config & validation


def _require_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real float, got bool {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float, got {value!r}") from exc
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _require_pos_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return out


@dataclass(frozen=True)
class GPSolverConfig:
    """Immutable configuration for ``gp_solver="lbfgsb_feasible"``."""

    eps_slack: float = 1e-8
    u_rel: float = 1e6
    xi_max: float = 5.0
    warm_maxfun: int = 500
    warm_maxiter: int = 250
    per_start_maxfun: int = 1000
    per_start_maxiter: int = 500
    ftol: float = 1e-13
    gtol: float = 1e-9
    tie_tol: float = 1e-10
    cv_support_mode: CVSupportMode = "parity_global"

    def __post_init__(self) -> None:
        eps_slack = _require_finite_float("eps_slack", self.eps_slack)
        u_rel = _require_finite_float("u_rel", self.u_rel)
        xi_max = _require_finite_float("xi_max", self.xi_max)
        ftol = _require_finite_float("ftol", self.ftol)
        gtol = _require_finite_float("gtol", self.gtol)
        tie_tol = _require_finite_float("tie_tol", self.tie_tol)
        if eps_slack <= 0.0:
            raise ValueError(f"eps_slack must be > 0, got {eps_slack}")
        if u_rel <= eps_slack:
            raise ValueError(f"u_rel ({u_rel}) must be > eps_slack ({eps_slack})")
        if xi_max <= 0.0:
            raise ValueError(f"xi_max must be > 0, got {xi_max}")
        if ftol < 0.0:
            raise ValueError(f"ftol must be >= 0, got {ftol}")
        if gtol < 0.0:
            raise ValueError(f"gtol must be >= 0, got {gtol}")
        if tie_tol < 0.0:
            raise ValueError(f"tie_tol must be >= 0, got {tie_tol}")
        if self.cv_support_mode not in ("parity_global", "train_only"):
            raise ValueError(
                f"unknown cv_support_mode {self.cv_support_mode!r}; "
                "expected 'parity_global' or 'train_only'"
            )
        object.__setattr__(self, "eps_slack", eps_slack)
        object.__setattr__(self, "u_rel", u_rel)
        object.__setattr__(self, "xi_max", xi_max)
        object.__setattr__(self, "ftol", ftol)
        object.__setattr__(self, "gtol", gtol)
        object.__setattr__(self, "tie_tol", tie_tol)
        object.__setattr__(self, "warm_maxfun", _require_pos_int("warm_maxfun", self.warm_maxfun))
        object.__setattr__(self, "warm_maxiter", _require_pos_int("warm_maxiter", self.warm_maxiter))
        object.__setattr__(
            self, "per_start_maxfun", _require_pos_int("per_start_maxfun", self.per_start_maxfun)
        )
        object.__setattr__(
            self, "per_start_maxiter", _require_pos_int("per_start_maxiter", self.per_start_maxiter)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "eps_slack": self.eps_slack,
            "u_rel": self.u_rel,
            "xi_max": self.xi_max,
            "warm_maxfun": self.warm_maxfun,
            "warm_maxiter": self.warm_maxiter,
            "per_start_maxfun": self.per_start_maxfun,
            "per_start_maxiter": self.per_start_maxiter,
            "ftol": self.ftol,
            "gtol": self.gtol,
            "tie_tol": self.tie_tol,
            "cv_support_mode": self.cv_support_mode,
        }


@dataclass(frozen=True)
class NelderMeadConfig:
    """Immutable configuration for budget-compatible ``gp_solver="nelder_mead"``.

    Uses SciPy ``minimize(..., method="Nelder-Mead")`` on the raw
    ``[xi, log(sigma)]`` legacy training objective with ``adaptive=False`` and
    default budget ``200 * (B_fitted + 1)`` (not GNU Octave ``nmsmax`` or
    MATLAB ``fminsearch`` trajectory parity).
    """

    p0_ddof: Literal[0, 1] = 1
    xatol: float = 1e-4
    fatol: float = 1e-4
    maxfev: int | None = None
    maxiter: int | None = None
    adaptive: bool = False
    eps_slack: float = 1e-8
    u_rel: float = 1e6
    xi_max: float = 5.0

    def __post_init__(self) -> None:
        if isinstance(self.p0_ddof, bool) or self.p0_ddof not in (0, 1):
            raise ValueError(f"p0_ddof must be 0 or 1, got {self.p0_ddof!r}")
        if not isinstance(self.adaptive, bool):
            raise ValueError(f"adaptive must be bool, got {self.adaptive!r}")
        xatol = _require_finite_float("xatol", self.xatol)
        fatol = _require_finite_float("fatol", self.fatol)
        eps_slack = _require_finite_float("eps_slack", self.eps_slack)
        u_rel = _require_finite_float("u_rel", self.u_rel)
        xi_max = _require_finite_float("xi_max", self.xi_max)
        if xatol <= 0.0:
            raise ValueError(f"xatol must be > 0, got {xatol}")
        if fatol <= 0.0:
            raise ValueError(f"fatol must be > 0, got {fatol}")
        if eps_slack <= 0.0:
            raise ValueError(f"eps_slack must be > 0, got {eps_slack}")
        if u_rel <= eps_slack:
            raise ValueError(f"u_rel ({u_rel}) must be > eps_slack ({eps_slack})")
        if xi_max <= 0.0:
            raise ValueError(f"xi_max must be > 0, got {xi_max}")
        object.__setattr__(self, "p0_ddof", int(self.p0_ddof))
        object.__setattr__(self, "xatol", xatol)
        object.__setattr__(self, "fatol", fatol)
        object.__setattr__(self, "eps_slack", eps_slack)
        object.__setattr__(self, "u_rel", u_rel)
        object.__setattr__(self, "xi_max", xi_max)
        if self.maxfev is not None:
            object.__setattr__(self, "maxfev", _require_pos_int("maxfev", self.maxfev))
        if self.maxiter is not None:
            object.__setattr__(self, "maxiter", _require_pos_int("maxiter", self.maxiter))

    def resolved_budget(self, n_bins: int) -> tuple[int, int]:
        default_cap = 200 * (int(n_bins) + 1)
        return (
            default_cap if self.maxfev is None else int(self.maxfev),
            default_cap if self.maxiter is None else int(self.maxiter),
        )

    def to_dict(self, n_bins: int | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "p0_ddof": self.p0_ddof,
            "xatol": self.xatol,
            "fatol": self.fatol,
            "maxfev": self.maxfev,
            "maxiter": self.maxiter,
            "adaptive": self.adaptive,
            "eps_slack": self.eps_slack,
            "u_rel": self.u_rel,
            "xi_max": self.xi_max,
        }
        if n_bins is not None:
            fev, iters = self.resolved_budget(n_bins)
            out["effective_maxfev"] = fev
            out["effective_maxiter"] = iters
        return out


def resolve_gp_solver(gp_solver: Any = UNSET_GP_SOLVER) -> tuple[GPSolverName, bool]:
    """Validate and resolve ``gp_solver``, returning ``(solver_name, defaulted)``."""
    if gp_solver is UNSET_GP_SOLVER:
        return DEFAULT_GP_SOLVER, True
    if not isinstance(gp_solver, str) or gp_solver not in VALID_GP_SOLVERS:
        raise ValueError(
            f"unknown gp_solver {gp_solver!r}; expected one of {VALID_GP_SOLVERS}"
        )
    return gp_solver, False  # type: ignore[return-value]


def validate_solver_and_options(
    gp_solver: Any = UNSET_GP_SOLVER,
    gp_solver_options: Any = None,
) -> tuple[GPSolverName, bool, GPSolverConfig | NelderMeadConfig | None]:
    """Validate ``gp_solver`` and ``gp_solver_options`` together."""
    solver, defaulted = resolve_gp_solver(gp_solver)
    if solver == "powell":
        if gp_solver_options is not None:
            raise ValueError(
                "gp_solver_options is incompatible with gp_solver='powell' "
                "(remove gp_solver_options when selecting legacy 'powell')"
            )
        return solver, defaulted, None

    if solver == "lbfgsb_feasible":
        if gp_solver_options is None:
            return solver, defaulted, GPSolverConfig()
        if isinstance(gp_solver_options, GPSolverConfig):
            return solver, defaulted, gp_solver_options
        if isinstance(gp_solver_options, Mapping):
            try:
                return solver, defaulted, GPSolverConfig(**dict(gp_solver_options))
            except TypeError as exc:
                raise ValueError(
                    f"incompatible gp_solver_options for 'lbfgsb_feasible': {exc}"
                ) from exc
        raise ValueError(
            "gp_solver_options for 'lbfgsb_feasible' must be GPSolverConfig, "
            f"a mapping, or None; got {type(gp_solver_options).__name__}"
        )

    # solver == "nelder_mead"
    if gp_solver_options is None:
        return solver, defaulted, NelderMeadConfig()
    if isinstance(gp_solver_options, NelderMeadConfig):
        return solver, defaulted, gp_solver_options
    if isinstance(gp_solver_options, Mapping):
        try:
            return solver, defaulted, NelderMeadConfig(**dict(gp_solver_options))
        except TypeError as exc:
            raise ValueError(
                f"incompatible gp_solver_options for 'nelder_mead': {exc}"
            ) from exc
    raise ValueError(
        "gp_solver_options for 'nelder_mead' must be NelderMeadConfig, "
        f"a mapping, or None; got {type(gp_solver_options).__name__}"
    )


def validate_lambda_grid(lambda_grid: Any) -> np.ndarray:
    """Validate non-empty 1-D finite non-negative non-decreasing ``lambda_grid``."""
    arr = np.asarray(lambda_grid, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(
            f"lambda_grid must be a non-empty 1-D array, got shape {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("lambda_grid must contain only finite values")
    if (arr < 0.0).any():
        raise ValueError("lambda_grid values must be non-negative")
    if arr.size > 1 and (np.diff(arr) < 0.0).any():
        raise ValueError("lambda_grid must be non-decreasing")
    return arr


def validate_scalar_lambda(lam: Any) -> float:
    """Validate finite non-negative scalar ``lam``."""
    val = _require_finite_float("lam", lam)
    if val < 0.0:
        raise ValueError(f"lam must be non-negative, got {val}")
    return val


# ----------------------------------------------------------- diagnostic records


@dataclass(frozen=True)
class CanonicalRescoreResult:
    """Independent unclipped canonical evaluation and classification of one iterate."""

    xi: float
    sigma: np.ndarray
    canonical_pnll: float
    canonical_nll: float
    canonical_penalty: float
    raw_success: bool
    finite_canonical_score: bool
    support_valid: bool
    numerical_ok: bool
    passed: bool
    success_with_invalid_support: bool
    unidentified_bins: tuple[int, ...]
    failure_reasons: tuple[str, ...]
    empty_bin_collapse_bins: tuple[int, ...]
    active_endpoint_contact_bins: tuple[int, ...]
    seam_or_inactive_floor_contact_bins: tuple[int, ...]
    delta_ub_contact_bins: tuple[int, ...]
    sigma_ub_contact_bins: tuple[int, ...]
    active_sigma_lb_contact_bins: tuple[int, ...]
    below_configured_floor_bins: tuple[int, ...]
    xi_lb_contact: bool
    xi_ub_contact: bool
    artificial_cap_hit: bool
    kkt_residual: float
    at_seam: bool
    seam_d_neg: float | None
    seam_d_pos: float | None
    material_descent_alert: bool


@dataclass(frozen=True)
class GPStartRecord:
    """Complete per-start initial/terminal diagnostic record."""

    name: str
    bank_index: int
    domain: Literal["neg", "pos", "raw"]
    status: Literal["ran", "skipped_warm_failed"]
    xi_init: float
    sigma_init: tuple[float, ...]
    xi_term: float
    sigma_term: tuple[float, ...]
    raw_success: bool
    finite_canonical_score: bool
    support_valid: bool
    numerical_ok: bool
    passed: bool
    success_with_invalid_support: bool
    canonical_pnll: float
    kkt_residual: float
    at_seam: bool
    seam_d_neg: float | None
    seam_d_pos: float | None
    material_descent_alert: bool
    nfev: int
    njev: int
    nit: int
    message: str
    failure_reasons: tuple[str, ...] = ()
    active_endpoint_contact_bins: tuple[int, ...] = ()
    seam_or_inactive_floor_contact_bins: tuple[int, ...] = ()
    delta_ub_contact_bins: tuple[int, ...] = ()
    sigma_ub_contact_bins: tuple[int, ...] = ()
    active_sigma_lb_contact_bins: tuple[int, ...] = ()
    below_configured_floor_bins: tuple[int, ...] = ()
    empty_bin_collapse_bins: tuple[int, ...] = ()
    xi_lb_contact: bool = False
    xi_ub_contact: bool = False
    artificial_cap_hit: bool = False


@dataclass(frozen=True)
class GPSolveDiagnostic:
    """Structured diagnostic outcome of a single GP tail solve."""

    solver: GPSolverName
    ok: bool
    s_ref: float
    lam: float
    n_bins: int
    n_exc: int
    winner_name: str | None
    canonical_pnll: float
    unidentified_bins: tuple[int, ...]
    failure_reasons: tuple[str, ...]
    warm_status: Literal["ok", "failed", "not_applicable"]
    warm_nfev: int
    warm_njev: int
    warm_message: str
    total_nfev: int
    total_njev: int
    starts: tuple[GPStartRecord, ...]
    effective_options: dict[str, Any] = field(default_factory=dict)
    kkt_residual: float = float("nan")
    at_seam: bool = False
    seam_d_neg: float | None = None
    seam_d_pos: float | None = None
    material_descent_alert: bool = False
    active_endpoint_contact_bins: tuple[int, ...] = ()
    seam_or_inactive_floor_contact_bins: tuple[int, ...] = ()
    delta_ub_contact_bins: tuple[int, ...] = ()
    sigma_ub_contact_bins: tuple[int, ...] = ()
    active_sigma_lb_contact_bins: tuple[int, ...] = ()
    below_configured_floor_bins: tuple[int, ...] = ()
    xi_lb_contact: bool = False
    xi_ub_contact: bool = False
    artificial_cap_hit: bool = False
    success_with_invalid_support_count: int = 0
    best_feasible_failed_xi: float = float("nan")
    best_feasible_failed_nu: tuple[float, ...] = ()
    best_feasible_failed_pnll: float = float("inf")


# ----------------------------------------------------------- scaling & MoM


def compute_s_ref(rsd: np.ndarray, per_bin_max_above: np.ndarray) -> float:
    """Strictly positive scale reference ``S_ref`` for dimensionless optimisation."""
    r = np.asarray(rsd, dtype=float)
    m = np.asarray(per_bin_max_above, dtype=float)
    mean_r = float(np.mean(r)) if r.size else 0.0
    med_r = float(np.median(r)) if r.size else 0.0
    m_pos = m[np.isfinite(m) & (m > 0.0)]
    max_m = float(m_pos.max()) if m_pos.size else 0.0
    tiny = float(np.finfo(float).tiny)
    return float(max(mean_r, med_r, max_m, tiny))


def compute_mom_sigma_tilde(r_tilde: np.ndarray) -> float:
    """Normalized dimensionless MoM initial scale (safe on constant/singleton samples)."""
    r = np.asarray(r_tilde, dtype=float)
    xbar = float(np.mean(r))
    s2 = float(np.var(r, ddof=1)) if r.size > 1 else 0.0
    if np.isfinite(s2) and s2 > 0.0:
        return float(max(xbar * (xbar * xbar / s2 + 1.0), 1e-3))
    return float(max(xbar, 1.0))


def compute_nm_p0(rsd: np.ndarray, n_bins: int, ddof: Literal[0, 1] = 1) -> np.ndarray:
    """Raw ``[xi0, log(sigma0), ...]`` start for Nelder-Mead with legacy singleton fallback."""
    r = np.asarray(rsd, dtype=float)
    xbar = float(np.mean(r))
    s2 = float(np.var(r, ddof=ddof)) if r.size > 1 else 1.0
    if not np.isfinite(s2) or s2 <= 0.0:
        s2 = 1.0
    sigma0 = max(xbar * (xbar * xbar / s2 + 1.0), 1e-3)
    return np.concatenate([[0.0], np.log(np.full(int(n_bins), sigma0, dtype=float))])


# ----------------------------------------------------------- Taylor & kernel


def gp_nll_and_grad_sigma(
    rsd: np.ndarray,
    a_exc: np.ndarray,
    xi: float,
    sigma: np.ndarray,
    *,
    lam: float = 0.0,
    n_bins: int | None = None,
) -> tuple[float, float, np.ndarray]:
    """Evaluate penalised GP NLL and analytical gradients w.r.t. ``(xi, sigma)``.

    Checks direct observation slack ``s_i = sigma[a_i] + xi * r_i > 0`` BEFORE
    any near-zero branch. Evaluates:
    - Exact ``xi == 0.0`` limit: ``log(sigma) + z``, ``d/dxi = z - z^2 / 2``,
      ``d/dsigma = (1 - z) / sigma``.
    - Taylor branch (``|t| = |xi * z| < 1e-4``): 5-term value ``j=0..4`` and
      separate 5-term shape derivative ``j=1..5``.
    - Endpoint branch (``t <= -0.5``): ``log(s_i) - log(sigma_i)`` and
      ``sigma_i / s_i`` so rounding ``1 + t -> 0`` never causes cancellation.
    - Standard branch (``t > -0.5`` and ``|t| >= 1e-4``): ``np.log1p(t)``.

    Omits the ridge penalty explicitly when ``lam == 0.0``.
    """
    sigma = np.asarray(sigma, dtype=float)
    B = sigma.size if n_bins is None else int(n_bins)
    zero_g = np.zeros(B, dtype=float)

    if not np.isfinite(xi):
        return float("inf"), float("nan"), np.full(B, np.nan)

    r = np.asarray(rsd, dtype=float)
    a = np.asarray(a_exc, dtype=int)

    if r.size == 0:
        nll = 0.0
        g_xi = 0.0
        g_sig = zero_g
    else:
        sig_i = sigma[a]
        if not np.isfinite(sig_i).all() or (sig_i <= 0.0).any():
            return float("inf"), float("nan"), np.full(B, np.nan)

        # Direct observation slack check BEFORE any near-zero branch.
        s_i = sig_i + xi * r
        if not np.isfinite(s_i).all() or (s_i <= 0.0).any():
            return float("inf"), float("nan"), np.full(B, np.nan)

        z = r / sig_i
        log_sig = np.log(sig_i)

        if xi == 0.0:
            ell = log_sig + z
            d_xi_i = z - 0.5 * z * z
            d_sig_i = (1.0 - z) / sig_i
        else:
            t = xi * z
            ell = np.empty_like(z)
            d_xi_i = np.empty_like(z)

            m_taylor = np.abs(t) < _TAYLOR_THRESHOLD
            m_end = (~m_taylor) & (t <= _ENDPOINT_T_THRESHOLD)
            m_std = (~m_taylor) & (~m_end)

            if np.any(m_taylor):
                zt = z[m_taylor]
                tt = t[m_taylor]
                a0 = zt
                a1 = -(zt / 2.0 - 1.0)
                a2 = zt / 3.0 - 0.5
                a3 = -(zt / 4.0 - 1.0 / 3.0)
                a4 = zt / 5.0 - 0.25
                a5 = -(zt / 6.0 - 0.2)
                # Value: j = 0..4
                ell[m_taylor] = log_sig[m_taylor] + (
                    (((a4 * tt + a3) * tt + a2) * tt + a1) * tt + a0
                )
                # Separate 5-term derivative: j = 1..5
                d_xi_i[m_taylor] = zt * (
                    ((((5.0 * a5 * tt + 4.0 * a4) * tt + 3.0 * a3) * tt + 2.0 * a2) * tt) + a1
                )

            if np.any(m_end):
                se = s_i[m_end]
                sige = sig_i[m_end]
                re = r[m_end]
                log_1pt = np.log(se) - log_sig[m_end]
                one_plus_inv_xi = 1.0 + 1.0 / xi
                ell[m_end] = log_sig[m_end] + one_plus_inv_xi * log_1pt
                d_xi_i[m_end] = -log_1pt / (xi * xi) + one_plus_inv_xi * (re / se)

            if np.any(m_std):
                zs = z[m_std]
                ts = t[m_std]
                log_1pt = np.log1p(ts)
                one_plus_inv_xi = 1.0 + 1.0 / xi
                ell[m_std] = log_sig[m_std] + one_plus_inv_xi * log_1pt
                d_xi_i[m_std] = -log_1pt / (xi * xi) + one_plus_inv_xi * (zs / (1.0 + ts))

            # Exact algebraic identity across all branches: (1 - z) / s_i
            d_sig_i = (1.0 - z) / s_i

        if not (np.isfinite(ell).all() and np.isfinite(d_xi_i).all() and np.isfinite(d_sig_i).all()):
            return float("inf"), float("nan"), np.full(B, np.nan)

        nll = float(np.sum(ell))
        g_xi = float(np.sum(d_xi_i))
        g_sig = np.bincount(a, weights=d_sig_i, minlength=B).astype(float)

    if lam != 0.0:
        if not np.isfinite(sigma).all():
            return float("inf"), float("nan"), np.full(B, np.nan)
        diff = sigma - float(np.mean(sigma))
        pen = float(lam * np.sum(diff * diff))
        if not np.isfinite(pen):
            return float("inf"), float("nan"), np.full(B, np.nan)
        nll = nll + pen
        g_sig = g_sig + (2.0 * lam) * diff

    if not (np.isfinite(nll) and np.isfinite(g_xi) and np.isfinite(g_sig).all()):
        return float("inf"), float("nan"), np.full(B, np.nan)
    return nll, g_xi, g_sig


def gp_nll_safe(
    rsd: np.ndarray,
    a_exc: np.ndarray,
    xi: float,
    nu: np.ndarray,
    *,
    unidentified_bins: Sequence[int] = (),
) -> tuple[float, str | None]:
    """Safe unpenalised GP NLL for hold-out scoring and canonical rescoring.

    Returns ``(nll, reason)`` where ``reason`` is ``None`` on finite success,
    ``"unidentified_bin_in_holdout"`` when any observation belongs to an
    unidentified bin, or another explicit reason string on invalid support.
    """
    r = np.asarray(rsd, dtype=float)
    a = np.asarray(a_exc, dtype=int)
    if r.size == 0:
        return 0.0, None
    if not np.isfinite(xi):
        return float("inf"), "non_finite_xi"

    if unidentified_bins:
        unid = set(int(k) for k in unidentified_bins)
        if any(int(k) in unid for k in np.unique(a)):
            return float("inf"), "unidentified_bin_in_holdout"

    sig_arr = np.asarray(nu, dtype=float)
    sig_i = sig_arr[a]
    if not np.isfinite(sig_i).all() or (sig_i <= 0.0).any():
        return float("inf"), "invalid_scale"

    # Direct observation slack check BEFORE any near-zero branch.
    s_i = sig_i + xi * r
    if not np.isfinite(s_i).all() or (s_i <= 0.0).any():
        return float("inf"), "observation_support_violation"

    z = r / sig_i
    log_sig = np.log(sig_i)

    if xi == 0.0:
        ell = log_sig + z
    else:
        t = xi * z
        ell = np.empty_like(z)
        m_taylor = np.abs(t) < _TAYLOR_THRESHOLD
        m_end = (~m_taylor) & (t <= _ENDPOINT_T_THRESHOLD)
        m_std = (~m_taylor) & (~m_end)

        if np.any(m_taylor):
            zt = z[m_taylor]
            tt = t[m_taylor]
            a0 = zt
            a1 = -(zt / 2.0 - 1.0)
            a2 = zt / 3.0 - 0.5
            a3 = -(zt / 4.0 - 1.0 / 3.0)
            a4 = zt / 5.0 - 0.25
            ell[m_taylor] = log_sig[m_taylor] + (
                (((a4 * tt + a3) * tt + a2) * tt + a1) * tt + a0
            )
        if np.any(m_end):
            log_1pt = np.log(s_i[m_end]) - log_sig[m_end]
            ell[m_end] = log_sig[m_end] + (1.0 + 1.0 / xi) * log_1pt
        if np.any(m_std):
            ell[m_std] = log_sig[m_std] + (1.0 + 1.0 / xi) * np.log1p(t[m_std])

    if not np.isfinite(ell).all():
        return float("inf"), "non_finite_nll"
    total = float(np.sum(ell))
    if not np.isfinite(total):
        return float("inf"), "non_finite_nll"
    return total, None


# ----------------------------------------------------------- KKT & rescoring


def _compute_kkt_and_seam(
    *,
    xi: float,
    sigma_tilde: np.ndarray,
    r_tilde: np.ndarray,
    a_exc: np.ndarray,
    m_tilde: np.ndarray,
    lam_tilde: float,
    identified_mask: np.ndarray,
    domain: Literal["neg", "pos", "raw"],
    eps_slack: float,
    u_rel: float,
    xi_max: float,
) -> tuple[float, bool, float | None, float | None, bool]:
    """Compute diagnostic-only normalized projected KKT residual and seam alert."""
    B = sigma_tilde.size
    # Build safe sigma vector for gradient evaluation (fill unidentified bins with 1.0
    # since lam_tilde == 0 and they have zero exceedances -> zero derivative).
    sigma_eval = np.where(identified_mask, sigma_tilde, 1.0)
    f_tilde, g_xi_sig, g_sig = gp_nll_and_grad_sigma(
        r_tilde, a_exc, xi, sigma_eval, lam=lam_tilde, n_bins=B,
    )
    if not (np.isfinite(f_tilde) and np.isfinite(g_xi_sig) and np.isfinite(g_sig).all()):
        return float("nan"), False, None, None, False

    denom = max(1.0, abs(f_tilde))
    eff_domain: Literal["neg", "pos"] = (
        domain if domain in ("neg", "pos") else ("neg" if xi < 0.0 else "pos")
    )

    if eff_domain == "neg":
        delta_tilde = sigma_tilde + xi * m_tilde
        g_xi_box = g_xi_sig - float(np.dot(m_tilde, g_sig))
        x_box = np.concatenate([[xi], delta_tilde])
        g_box = np.concatenate([[g_xi_box], g_sig])
        lb = np.concatenate([[-0.5], np.full(B, eps_slack)])
        ub = np.concatenate([[0.0], np.full(B, u_rel)])
    else:
        eta_tilde = np.log(sigma_eval)
        g_xi_box = g_xi_sig
        g_eta = sigma_eval * g_sig
        x_box = np.concatenate([[xi], eta_tilde])
        g_box = np.concatenate([[g_xi_box], g_eta])
        lb = np.concatenate([[0.0], np.full(B, np.log(eps_slack))])
        ub = np.concatenate([[xi_max], np.full(B, np.log(u_rel))])

    keep = np.concatenate([[True], identified_mask])
    xk = x_box[keep]
    gk = g_box[keep]
    lbk = lb[keep]
    ubk = ub[keep]

    r_proj = np.where(
        xk <= lbk + _ACTIVE_SET_TOL,
        np.minimum(0.0, gk),
        np.where(xk >= ubk - _ACTIVE_SET_TOL, np.maximum(0.0, gk), gk),
    )
    kkt_residual = float(np.max(np.abs(r_proj))) / denom

    at_seam = abs(xi) <= _SEAM_XI_TOL
    seam_d_neg: float | None = None
    seam_d_pos: float | None = None
    material_descent_alert = False
    if at_seam:
        # Into F_+: d(xi) = +1 at fixed sigma_tilde
        seam_d_pos = float(g_xi_sig / denom)
        # Into F_-: d(xi) = -1 at fixed delta_tilde (always feasible inside F_-)
        g_xi_delta = g_xi_sig - float(np.dot(m_tilde, g_sig))
        d_neg_delta = float(-g_xi_delta / denom)
        active = (m_tilde > 0.0) & identified_mask
        # Fixed sigma_tilde is also feasible into F_- when active bins sit above floor
        if not np.any(active) or np.all(sigma_tilde[active] > eps_slack + _ACTIVE_SET_TOL):
            d_neg_sigma = float(-g_xi_sig / denom)
            seam_d_neg = min(d_neg_delta, d_neg_sigma)
        else:
            seam_d_neg = d_neg_delta

        opposing = seam_d_pos if eff_domain == "neg" else seam_d_neg
        material_descent_alert = bool(opposing < _MATERIAL_DESCENT_TOL)

    return kkt_residual, at_seam, seam_d_neg, seam_d_pos, material_descent_alert


def rescore_canonical(
    *,
    xi: float,
    sigma_raw: np.ndarray | None,
    rsd: np.ndarray,
    a_exc: np.ndarray,
    per_bin_max_above: np.ndarray,
    lam: float,
    n_bins: int,
    raw_success: bool,
    log_sigma_raw: np.ndarray | None = None,
    s_ref: float | None = None,
    domain: Literal["neg", "pos", "raw"] = "raw",
    eps_slack: float = 1e-8,
    u_rel: float = 1e6,
    xi_max: float = 5.0,
) -> CanonicalRescoreResult:
    """Independently rescore a terminal iterate in raw unclipped parameters.

    Enforces all four acceptance predicates:
    1. ``raw_success``
    2. ``finite_canonical_score``
    3. ``support_valid`` (``xi >= -0.5``, positive finite identified scales,
       direct ``sigma + xi * r > 0``, and active-bin global ``sigma + xi * M >= 0``
       for ``xi < 0``)
    4. ``numerical_ok`` (no overflow/underflow/clipping on required coordinates,
       no confirmed normalized empty-bin collapse)
    """
    B = int(n_bins)
    r = np.asarray(rsd, dtype=float)
    a = np.asarray(a_exc, dtype=int)
    m_raw = np.asarray(per_bin_max_above, dtype=float)
    s_ref_val = compute_s_ref(r, m_raw) if s_ref is None else float(s_ref)
    lam_val = float(lam)

    bin_counts = np.bincount(a, minlength=B) if a.size else np.zeros(B, dtype=int)
    unidentified = tuple(int(k) for k in range(B) if lam_val == 0.0 and bin_counts[k] == 0)
    identified_mask = np.ones(B, dtype=bool)
    for k in unidentified:
        identified_mask[k] = False

    failure_reasons: list[str] = []
    numerical_ok = True

    if log_sigma_raw is not None:
        log_sig = np.asarray(log_sigma_raw, dtype=float).copy()
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            sig = np.exp(log_sig)
        # Check overflow / underflow on identified coordinates (all bins if lam > 0)
        for k in range(B):
            if not identified_mask[k]:
                continue
            if not np.isfinite(log_sig[k]):
                numerical_ok = False
                if "non_finite_log_sigma" not in failure_reasons:
                    failure_reasons.append("non_finite_log_sigma")
            elif not np.isfinite(sig[k]):
                numerical_ok = False
                if "exp_overflow" not in failure_reasons:
                    failure_reasons.append("exp_overflow")
            elif sig[k] == 0.0:
                numerical_ok = False
                if "exp_underflow" not in failure_reasons:
                    failure_reasons.append("exp_underflow")
    else:
        assert sigma_raw is not None
        sig = np.asarray(sigma_raw, dtype=float).copy()

    # Mask unidentified empty bins cleanly at lambda == 0
    sig_masked = sig.copy()
    for k in unidentified:
        sig_masked[k] = np.nan

    # 1. Support validation
    support_valid = True
    xi_val = float(xi)
    if not np.isfinite(xi_val):
        support_valid = False
        numerical_ok = False
        failure_reasons.append("non_finite_xi")
    elif xi_val < -0.5:
        support_valid = False
        failure_reasons.append("xi_below_minus_half")

    if identified_mask.any():
        id_sig = sig_masked[identified_mask]
        if not np.isfinite(id_sig).all():
            support_valid = False
            numerical_ok = False
            if "non_finite_scale" not in failure_reasons:
                failure_reasons.append("non_finite_scale")
        elif (id_sig <= 0.0).any():
            support_valid = False
            failure_reasons.append("non_positive_scale")

    # Strict observation slack check
    if r.size > 0 and np.isfinite(xi_val):
        sig_obs = sig_masked[a]
        if not np.isfinite(sig_obs).all() or (sig_obs <= 0.0).any():
            support_valid = False
        else:
            slack_obs = sig_obs + xi_val * r
            if not np.isfinite(slack_obs).all() or (slack_obs <= 0.0).any():
                support_valid = False
                failure_reasons.append("observation_support_violation")

    # Explicit active-bin global support check for xi < 0: sigma_k + xi * M_k >= 0
    active_global = np.isfinite(m_raw) & (m_raw > 0.0) & identified_mask
    if np.isfinite(xi_val) and xi_val < 0.0 and active_global.any():
        sig_act = sig_masked[active_global]
        m_act = m_raw[active_global]
        if not np.isfinite(sig_act).all():
            support_valid = False
        else:
            global_slack = sig_act + xi_val * m_act
            if not np.isfinite(global_slack).all() or (global_slack < 0.0).any():
                support_valid = False
                failure_reasons.append("global_support_violation")

    # 2. Canonical raw PNLL (unclipped)
    if support_valid:
        canonical_nll, nll_reason = gp_nll_safe(
            r, a, xi_val, sig_masked, unidentified_bins=unidentified,
        )
        if not np.isfinite(canonical_nll):
            if nll_reason and nll_reason not in failure_reasons:
                failure_reasons.append(nll_reason)
            canonical_penalty = float("nan")
            canonical_pnll = float("inf")
        else:
            if lam_val == 0.0:
                canonical_penalty = 0.0
            else:
                diff = sig_masked - float(np.mean(sig_masked))
                canonical_penalty = float(lam_val * np.sum(diff * diff))
            canonical_pnll = canonical_nll + canonical_penalty
    else:
        canonical_nll = float("inf")
        canonical_penalty = float("inf")
        canonical_pnll = float("inf")

    finite_canonical_score = bool(np.isfinite(canonical_pnll))
    if not finite_canonical_score and "non_finite_canonical_score" not in failure_reasons:
        failure_reasons.append("non_finite_canonical_score")

    # 3. Normalized collapse & bound-contact diagnostics
    m_tilde = np.where(np.isfinite(m_raw) & (m_raw > 0.0), m_raw / s_ref_val, 0.0)
    lam_tilde = lam_val * (s_ref_val * s_ref_val)
    sigma_tilde = sig_masked / s_ref_val

    empty_bin_collapse_bins: list[int] = []
    active_endpoint_contact_bins: list[int] = []
    seam_or_inactive_floor_contact_bins: list[int] = []
    delta_ub_contact_bins: list[int] = []
    sigma_ub_contact_bins: list[int] = []
    active_sigma_lb_contact_bins: list[int] = []
    below_configured_floor_bins: list[int] = []

    if lam_val > 0.0 and np.isfinite(sigma_tilde).all():
        sigma_tilde_mean = float(np.mean(sigma_tilde))
        scale_ref = max(1.0, lam_tilde * sigma_tilde_mean)
        for k in range(B):
            if bin_counts[k] == 0 and sigma_tilde[k] <= 1e-4:
                raw_grad = 2.0 * lam_tilde * abs(sigma_tilde[k] - sigma_tilde_mean)
                if raw_grad > 1e-6 * scale_ref:
                    empty_bin_collapse_bins.append(k)
        if empty_bin_collapse_bins:
            numerical_ok = False
            failure_reasons.append("empty_bin_collapse")

    if np.isfinite(xi_val):
        for k in range(B):
            if not identified_mask[k] or not np.isfinite(sigma_tilde[k]):
                continue
            st = float(sigma_tilde[k])
            mt = float(m_tilde[k])
            if xi_val < 0.0 and mt > 0.0:
                dt = st + xi_val * mt
                if 0.0 <= dt < eps_slack:
                    below_configured_floor_bins.append(k)
                if dt <= 11.0 * eps_slack:
                    active_endpoint_contact_bins.append(k)
            else:
                if st <= 11.0 * eps_slack:
                    seam_or_inactive_floor_contact_bins.append(k)
                    if mt > 0.0 and xi_val >= 0.0:
                        active_sigma_lb_contact_bins.append(k)

            if xi_val <= 0.0:
                dt_neg = st + xi_val * mt
                if dt_neg >= (1.0 - 1e-6) * u_rel:
                    delta_ub_contact_bins.append(k)
            if st >= (1.0 - 1e-6) * u_rel:
                sigma_ub_contact_bins.append(k)

    xi_lb_contact = bool(np.isfinite(xi_val) and xi_val <= -0.5 + 1e-7)
    xi_ub_contact = bool(
        np.isfinite(xi_val) and xi_val >= xi_max - 1e-6 * max(1.0, xi_max)
    )
    artificial_cap_hit = bool(
        xi_ub_contact
        or delta_ub_contact_bins
        or sigma_ub_contact_bins
        or active_sigma_lb_contact_bins
    )

    if not raw_success:
        failure_reasons.append("raw_optimizer_failed")

    passed = bool(raw_success and finite_canonical_score and support_valid and numerical_ok)
    success_with_invalid_support = bool(raw_success and not support_valid)

    # 4. Diagnostic-only KKT & seam directional derivative check
    if support_valid and finite_canonical_score:
        kkt_res, at_seam, seam_d_neg, seam_d_pos, mat_descent = _compute_kkt_and_seam(
            xi=xi_val,
            sigma_tilde=sigma_tilde,
            r_tilde=r / s_ref_val,
            a_exc=a,
            m_tilde=m_tilde,
            lam_tilde=lam_tilde,
            identified_mask=identified_mask,
            domain=domain,
            eps_slack=eps_slack,
            u_rel=u_rel,
            xi_max=xi_max,
        )
    else:
        kkt_res, at_seam, seam_d_neg, seam_d_pos, mat_descent = (
            float("nan"),
            False,
            None,
            None,
            False,
        )

    return CanonicalRescoreResult(
        xi=xi_val,
        sigma=sig_masked,
        canonical_pnll=canonical_pnll,
        canonical_nll=canonical_nll,
        canonical_penalty=canonical_penalty,
        raw_success=bool(raw_success),
        finite_canonical_score=finite_canonical_score,
        support_valid=support_valid,
        numerical_ok=numerical_ok,
        passed=passed,
        success_with_invalid_support=success_with_invalid_support,
        unidentified_bins=unidentified,
        failure_reasons=tuple(failure_reasons),
        empty_bin_collapse_bins=tuple(empty_bin_collapse_bins),
        active_endpoint_contact_bins=tuple(active_endpoint_contact_bins),
        seam_or_inactive_floor_contact_bins=tuple(seam_or_inactive_floor_contact_bins),
        delta_ub_contact_bins=tuple(delta_ub_contact_bins),
        sigma_ub_contact_bins=tuple(sigma_ub_contact_bins),
        active_sigma_lb_contact_bins=tuple(active_sigma_lb_contact_bins),
        below_configured_floor_bins=tuple(below_configured_floor_bins),
        xi_lb_contact=xi_lb_contact,
        xi_ub_contact=xi_ub_contact,
        artificial_cap_hit=artificial_cap_hit,
        kkt_residual=kkt_res,
        at_seam=at_seam,
        seam_d_neg=seam_d_neg,
        seam_d_pos=seam_d_pos,
        material_descent_alert=mat_descent,
    )


# ----------------------------------------------------------- L-BFGS-B driver


def _project_init(
    domain: Literal["neg", "pos"],
    xi_s: float,
    sigma_s_tilde: np.ndarray,
    m_tilde: np.ndarray,
    cfg: GPSolverConfig,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Feasible interior initialisation projection (kept strictly separate from terminal iterates)."""
    if domain == "neg":
        xi0 = float(np.clip(xi_s, -0.499, 0.0))
        delta0 = np.clip(
            np.maximum(sigma_s_tilde + xi0 * m_tilde, cfg.eps_slack + 1e-4),
            cfg.eps_slack,
            cfg.u_rel,
        )
        sigma0 = delta0 - xi0 * m_tilde
        return np.concatenate([[xi0], delta0]), xi0, sigma0

    xi0 = float(np.clip(xi_s, 0.0, cfg.xi_max))
    log_lb = np.log(cfg.eps_slack)
    log_ub = np.log(cfg.u_rel)
    eta0 = np.clip(
        np.log(np.maximum(sigma_s_tilde, np.finfo(float).tiny)),
        log_lb,
        log_ub,
    )
    sigma0 = np.exp(eta0)
    return np.concatenate([[xi0], eta0]), xi0, sigma0


def _run_warm_start(
    r_tilde: np.ndarray,
    a_exc: np.ndarray,
    lam_tilde: float,
    n_bins: int,
    sigma0_tilde: float,
    cfg: GPSolverConfig,
) -> tuple[bool, np.ndarray, int, int, str]:
    """Run exponential-tail (xi = 0) analytical-gradient L-BFGS-B warm start."""
    log_lb = float(np.log(cfg.eps_slack))
    log_ub = float(np.log(cfg.u_rel))
    eta0 = np.full(n_bins, np.clip(np.log(sigma0_tilde), log_lb, log_ub), dtype=float)
    bounds = [(log_lb, log_ub)] * n_bins

    def _fun_grad(eta: np.ndarray) -> tuple[float, np.ndarray]:
        sigma = np.exp(eta)
        val, _gxi, g_sig = gp_nll_and_grad_sigma(
            r_tilde, a_exc, 0.0, sigma, lam=lam_tilde, n_bins=n_bins,
        )
        if not np.isfinite(val):
            return 1e300, np.zeros(n_bins, dtype=float)
        return val, sigma * g_sig

    res = minimize(
        _fun_grad,
        eta0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={
            "maxfun": cfg.warm_maxfun,
            "maxiter": cfg.warm_maxiter,
            "ftol": cfg.ftol,
            "gtol": cfg.gtol,
        },
    )
    nfev = int(getattr(res, "nfev", 0) or 0)
    njev = int(getattr(res, "njev", nfev) or 0)
    msg = str(getattr(res, "message", ""))
    sigma_warm = np.exp(np.asarray(res.x, dtype=float))
    ok = bool(
        res.success
        and np.isfinite(res.fun)
        and np.isfinite(sigma_warm).all()
        and (sigma_warm > 0.0).all()
    )
    return ok, sigma_warm, nfev, njev, msg


def _run_lbfgsb_start(
    *,
    name: str,
    bank_index: int,
    domain: Literal["neg", "pos"],
    x0: np.ndarray,
    r_tilde: np.ndarray,
    a_exc: np.ndarray,
    m_tilde: np.ndarray,
    lam_tilde: float,
    n_bins: int,
    cfg: GPSolverConfig,
) -> tuple[bool, float, np.ndarray, np.ndarray | None, int, int, int, str]:
    """Run one half-box L-BFGS-B start; returns raw unclipped terminal parameters."""
    if domain == "neg":
        bounds = [(-0.5, 0.0)] + [(cfg.eps_slack, cfg.u_rel)] * n_bins

        def _fun_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            xi = float(x[0])
            delta = x[1:]
            sigma = delta - xi * m_tilde
            val, g_xi_sig, g_sig = gp_nll_and_grad_sigma(
                r_tilde, a_exc, xi, sigma, lam=lam_tilde, n_bins=n_bins,
            )
            if not np.isfinite(val):
                return 1e300, np.zeros_like(x)
            g_xi = g_xi_sig - float(np.dot(m_tilde, g_sig))
            return val, np.concatenate([[g_xi], g_sig])

    else:
        log_lb = float(np.log(cfg.eps_slack))
        log_ub = float(np.log(cfg.u_rel))
        bounds = [(0.0, cfg.xi_max)] + [(log_lb, log_ub)] * n_bins

        def _fun_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            xi = float(x[0])
            eta = x[1:]
            sigma = np.exp(eta)
            val, g_xi_sig, g_sig = gp_nll_and_grad_sigma(
                r_tilde, a_exc, xi, sigma, lam=lam_tilde, n_bins=n_bins,
            )
            if not np.isfinite(val):
                return 1e300, np.zeros_like(x)
            return val, np.concatenate([[g_xi_sig], sigma * g_sig])

    res = minimize(
        _fun_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={
            "maxfun": cfg.per_start_maxfun,
            "maxiter": cfg.per_start_maxiter,
            "ftol": cfg.ftol,
            "gtol": cfg.gtol,
        },
    )
    x_term = np.asarray(res.x, dtype=float)
    xi_term = float(x_term[0])
    nfev = int(getattr(res, "nfev", 0) or 0)
    njev = int(getattr(res, "njev", nfev) or 0)
    nit = int(getattr(res, "nit", 0) or 0)
    msg = str(getattr(res, "message", ""))
    if domain == "neg":
        sigma_tilde_term = x_term[1:] - xi_term * m_tilde
        return bool(res.success), xi_term, sigma_tilde_term, None, nfev, njev, nit, msg
    eta_term = x_term[1:]
    with np.errstate(over="ignore", under="ignore"):
        sigma_tilde_term = np.exp(eta_term)
    return bool(res.success), xi_term, sigma_tilde_term, eta_term, nfev, njev, nit, msg


def solve_gp_lbfgsb_feasible(
    rsd: np.ndarray,
    a_exc: np.ndarray,
    per_bin_max_above: np.ndarray,
    lam: float,
    n_bins: int,
    config: GPSolverConfig | None = None,
) -> tuple[float, np.ndarray, bool, GPSolveDiagnostic]:
    """Solve penalised GP MLE via dimensionless 8-start feasible-box L-BFGS-B."""
    cfg = GPSolverConfig() if config is None else config
    B = int(n_bins)
    r = np.asarray(rsd, dtype=float)
    a = np.asarray(a_exc, dtype=int)
    m_raw = np.asarray(per_bin_max_above, dtype=float)
    lam_val = validate_scalar_lambda(lam)

    if r.size == 0:
        diag = GPSolveDiagnostic(
            solver="lbfgsb_feasible",
            ok=False,
            s_ref=float("nan"),
            lam=lam_val,
            n_bins=B,
            n_exc=0,
            winner_name=None,
            canonical_pnll=float("inf"),
            unidentified_bins=tuple(range(B)) if lam_val == 0.0 else (),
            failure_reasons=("zero_exceedances",),
            warm_status="not_applicable",
            warm_nfev=0,
            warm_njev=0,
            warm_message="",
            total_nfev=0,
            total_njev=0,
            starts=(),
            effective_options=cfg.to_dict(),
        )
        return float("nan"), np.full(B, np.nan), False, diag

    s_ref = compute_s_ref(r, m_raw)
    r_tilde = r / s_ref
    m_tilde = np.where(np.isfinite(m_raw) & (m_raw > 0.0), m_raw / s_ref, 0.0)
    lam_tilde = lam_val * (s_ref * s_ref)

    sigma0_tilde = compute_mom_sigma_tilde(r_tilde)
    sigma_mom_vec = np.full(B, sigma0_tilde, dtype=float)

    # 1. Warm start
    warm_ok, sigma_warm_vec, warm_nfev, warm_njev, warm_msg = _run_warm_start(
        r_tilde, a, lam_tilde, B, sigma0_tilde, cfg,
    )
    warm_status: Literal["ok", "failed"] = "ok" if warm_ok else "failed"

    # 2. Ordered 8 half-box runs
    start_records: list[GPStartRecord] = []
    rescore_by_idx: dict[int, CanonicalRescoreResult] = {}
    total_nfev = warm_nfev
    total_njev = warm_njev

    for idx, (name, domain, xi_s, sigma_src, warm_dep) in enumerate(_LBFGSB_BANK):
        if warm_dep and not warm_ok:
            start_records.append(
                GPStartRecord(
                    name=name,
                    bank_index=idx,
                    domain=domain,
                    status="skipped_warm_failed",
                    xi_init=float(xi_s),
                    sigma_init=(),
                    xi_term=float("nan"),
                    sigma_term=(),
                    raw_success=False,
                    finite_canonical_score=False,
                    support_valid=False,
                    numerical_ok=False,
                    passed=False,
                    success_with_invalid_support=False,
                    canonical_pnll=float("inf"),
                    kkt_residual=float("nan"),
                    at_seam=False,
                    seam_d_neg=None,
                    seam_d_pos=None,
                    material_descent_alert=False,
                    nfev=0,
                    njev=0,
                    nit=0,
                    message="skipped: exponential warm start failed",
                    failure_reasons=("warm_start_failed",),
                )
            )
            continue

        base_sigma_tilde = sigma_warm_vec if sigma_src == "warm" else sigma_mom_vec
        x0, xi_init, sigma_init_tilde = _project_init(
            domain, xi_s, base_sigma_tilde, m_tilde, cfg,
        )
        raw_ok, xi_term, sigma_tilde_term, eta_tilde_term, nfev, njev, nit, msg = (
            _run_lbfgsb_start(
                name=name,
                bank_index=idx,
                domain=domain,
                x0=x0,
                r_tilde=r_tilde,
                a_exc=a,
                m_tilde=m_tilde,
                lam_tilde=lam_tilde,
                n_bins=B,
                cfg=cfg,
            )
        )
        total_nfev += nfev
        total_njev += njev

        # Physical unclipped parameters for independent canonical rescoring
        if eta_tilde_term is not None:
            log_sigma_phys = eta_tilde_term + np.log(s_ref)
            sigma_phys = None
        else:
            log_sigma_phys = None
            sigma_phys = s_ref * sigma_tilde_term

        rc = rescore_canonical(
            xi=xi_term,
            sigma_raw=sigma_phys,
            log_sigma_raw=log_sigma_phys,
            rsd=r,
            a_exc=a,
            per_bin_max_above=m_raw,
            lam=lam_val,
            n_bins=B,
            raw_success=raw_ok,
            s_ref=s_ref,
            domain=domain,
            eps_slack=cfg.eps_slack,
            u_rel=cfg.u_rel,
            xi_max=cfg.xi_max,
        )
        rescore_by_idx[idx] = rc
        start_records.append(
            GPStartRecord(
                name=name,
                bank_index=idx,
                domain=domain,
                status="ran",
                xi_init=xi_init,
                sigma_init=tuple(float(v) for v in (s_ref * sigma_init_tilde)),
                xi_term=rc.xi,
                sigma_term=tuple(float(v) for v in rc.sigma),
                raw_success=rc.raw_success,
                finite_canonical_score=rc.finite_canonical_score,
                support_valid=rc.support_valid,
                numerical_ok=rc.numerical_ok,
                passed=rc.passed,
                success_with_invalid_support=rc.success_with_invalid_support,
                canonical_pnll=rc.canonical_pnll,
                kkt_residual=rc.kkt_residual,
                at_seam=rc.at_seam,
                seam_d_neg=rc.seam_d_neg,
                seam_d_pos=rc.seam_d_pos,
                material_descent_alert=rc.material_descent_alert,
                nfev=nfev,
                njev=njev,
                nit=nit,
                message=msg,
                failure_reasons=rc.failure_reasons,
                active_endpoint_contact_bins=rc.active_endpoint_contact_bins,
                seam_or_inactive_floor_contact_bins=rc.seam_or_inactive_floor_contact_bins,
                delta_ub_contact_bins=rc.delta_ub_contact_bins,
                sigma_ub_contact_bins=rc.sigma_ub_contact_bins,
                active_sigma_lb_contact_bins=rc.active_sigma_lb_contact_bins,
                below_configured_floor_bins=rc.below_configured_floor_bins,
                empty_bin_collapse_bins=rc.empty_bin_collapse_bins,
                xi_lb_contact=rc.xi_lb_contact,
                xi_ub_contact=rc.xi_ub_contact,
                artificial_cap_hit=rc.artificial_cap_hit,
            )
        )

    # 3. Canonical winner selection
    passing = [rec for rec in start_records if rec.passed]
    invalid_raw_succ_count = sum(1 for rec in start_records if rec.success_with_invalid_support)

    if passing:
        f_min = min(rec.canonical_pnll for rec in passing)
        near_min = [rec for rec in passing if rec.canonical_pnll <= f_min + cfg.tie_tol]
        winner = min(
            near_min,
            key=lambda rec: (
                rec.kkt_residual if np.isfinite(rec.kkt_residual) else float("inf"),
                rec.bank_index,
            ),
        )
        w_rc = rescore_by_idx[winner.bank_index]
        diag = GPSolveDiagnostic(
            solver="lbfgsb_feasible",
            ok=True,
            s_ref=s_ref,
            lam=lam_val,
            n_bins=B,
            n_exc=int(r.size),
            winner_name=winner.name,
            canonical_pnll=w_rc.canonical_pnll,
            unidentified_bins=w_rc.unidentified_bins,
            failure_reasons=(),
            warm_status=warm_status,
            warm_nfev=warm_nfev,
            warm_njev=warm_njev,
            warm_message=warm_msg,
            total_nfev=total_nfev,
            total_njev=total_njev,
            starts=tuple(start_records),
            effective_options=cfg.to_dict(),
            kkt_residual=w_rc.kkt_residual,
            at_seam=w_rc.at_seam,
            seam_d_neg=w_rc.seam_d_neg,
            seam_d_pos=w_rc.seam_d_pos,
            material_descent_alert=w_rc.material_descent_alert,
            active_endpoint_contact_bins=w_rc.active_endpoint_contact_bins,
            seam_or_inactive_floor_contact_bins=w_rc.seam_or_inactive_floor_contact_bins,
            delta_ub_contact_bins=w_rc.delta_ub_contact_bins,
            sigma_ub_contact_bins=w_rc.sigma_ub_contact_bins,
            active_sigma_lb_contact_bins=w_rc.active_sigma_lb_contact_bins,
            below_configured_floor_bins=w_rc.below_configured_floor_bins,
            xi_lb_contact=w_rc.xi_lb_contact,
            xi_ub_contact=w_rc.xi_ub_contact,
            artificial_cap_hit=w_rc.artificial_cap_hit,
            success_with_invalid_support_count=invalid_raw_succ_count,
        )
        return float(w_rc.xi), w_rc.sigma.copy(), True, diag

    # Zero passing starts -> quarantine publicly, keep best feasible failed iterate in diagnostics
    feasible_failed = [
        rec
        for rec in start_records
        if rec.status == "ran" and rec.support_valid and rec.finite_canonical_score
    ]
    best_ff_xi = float("nan")
    best_ff_nu: tuple[float, ...] = ()
    best_ff_pnll = float("inf")
    if feasible_failed:
        best_ff = min(feasible_failed, key=lambda rec: (rec.canonical_pnll, rec.bank_index))
        best_ff_xi = best_ff.xi_term
        best_ff_nu = best_ff.sigma_term
        best_ff_pnll = best_ff.canonical_pnll

    agg_reasons: list[str] = ["all_starts_failed"]
    for rec in start_records:
        for reason in rec.failure_reasons:
            if reason not in agg_reasons:
                agg_reasons.append(reason)

    unidentified = tuple(
        int(k)
        for k in range(B)
        if lam_val == 0.0 and (np.bincount(a, minlength=B)[k] == 0)
    )
    diag = GPSolveDiagnostic(
        solver="lbfgsb_feasible",
        ok=False,
        s_ref=s_ref,
        lam=lam_val,
        n_bins=B,
        n_exc=int(r.size),
        winner_name=None,
        canonical_pnll=float("inf"),
        unidentified_bins=unidentified,
        failure_reasons=tuple(agg_reasons),
        warm_status=warm_status,
        warm_nfev=warm_nfev,
        warm_njev=warm_njev,
        warm_message=warm_msg,
        total_nfev=total_nfev,
        total_njev=total_njev,
        starts=tuple(start_records),
        effective_options=cfg.to_dict(),
        success_with_invalid_support_count=invalid_raw_succ_count,
        best_feasible_failed_xi=best_ff_xi,
        best_feasible_failed_nu=best_ff_nu,
        best_feasible_failed_pnll=best_ff_pnll,
    )
    return float("nan"), np.full(B, np.nan), False, diag


# ----------------------------------------------------------- Nelder-Mead driver


def _run_nelder_mead_minimize(
    p0: np.ndarray,
    rsd: np.ndarray,
    a_exc: np.ndarray,
    per_bin_max_above: np.ndarray,
    lam: float,
    n_bins: int,
    cfg: NelderMeadConfig,
):
    """Run SciPy Nelder-Mead on the legacy raw ``[xi, log(sigma)]`` objective."""
    from py_covx.marginal import _gp_pnll_packed_vectorised

    maxfev, maxiter = cfg.resolved_budget(n_bins)
    return minimize(
        _gp_pnll_packed_vectorised,
        p0,
        args=(rsd, a_exc, per_bin_max_above, lam, n_bins),
        method="Nelder-Mead",
        options={
            "xatol": cfg.xatol,
            "fatol": cfg.fatol,
            "maxfev": maxfev,
            "maxiter": maxiter,
            "adaptive": cfg.adaptive,
            "disp": False,
        },
    )


def solve_gp_nelder_mead(
    rsd: np.ndarray,
    a_exc: np.ndarray,
    per_bin_max_above: np.ndarray,
    lam: float,
    n_bins: int,
    config: NelderMeadConfig | None = None,
) -> tuple[float, np.ndarray, bool, GPSolveDiagnostic]:
    """Solve penalised GP MLE via budget-compatible SciPy Nelder-Mead.

    Trains on the legacy raw ``[xi, log(sigma)]`` objective
    (``_gp_pnll_packed_vectorised``), enforces ``maxfev = maxiter = 200*(B+1)``
    with zero silent fallback, and applies independent unclipped canonical
    rescoring enforcing all four acceptance predicates.
    """
    cfg = NelderMeadConfig() if config is None else config
    B = int(n_bins)
    r = np.asarray(rsd, dtype=float)
    a = np.asarray(a_exc, dtype=int)
    m_raw = np.asarray(per_bin_max_above, dtype=float)
    lam_val = validate_scalar_lambda(lam)

    if r.size == 0:
        diag = GPSolveDiagnostic(
            solver="nelder_mead",
            ok=False,
            s_ref=float("nan"),
            lam=lam_val,
            n_bins=B,
            n_exc=0,
            winner_name=None,
            canonical_pnll=float("inf"),
            unidentified_bins=tuple(range(B)) if lam_val == 0.0 else (),
            failure_reasons=("zero_exceedances",),
            warm_status="not_applicable",
            warm_nfev=0,
            warm_njev=0,
            warm_message="",
            total_nfev=0,
            total_njev=0,
            starts=(),
            effective_options=cfg.to_dict(B),
        )
        return float("nan"), np.full(B, np.nan), False, diag

    s_ref = compute_s_ref(r, m_raw)
    p0 = compute_nm_p0(r, B, ddof=cfg.p0_ddof)
    sigma_init = np.exp(p0[1:])

    res = _run_nelder_mead_minimize(p0, r, a, m_raw, lam_val, B, cfg)
    x_term = np.asarray(res.x, dtype=float)
    xi_term = float(x_term[0])
    log_sigma_term = x_term[1:]
    nfev = int(getattr(res, "nfev", 0) or 0)
    nit = int(getattr(res, "nit", 0) or 0)
    msg = str(getattr(res, "message", ""))

    rc = rescore_canonical(
        xi=xi_term,
        sigma_raw=None,
        log_sigma_raw=log_sigma_term,
        rsd=r,
        a_exc=a,
        per_bin_max_above=m_raw,
        lam=lam_val,
        n_bins=B,
        raw_success=bool(res.success),
        s_ref=s_ref,
        domain="raw",
        eps_slack=cfg.eps_slack,
        u_rel=cfg.u_rel,
        xi_max=cfg.xi_max,
    )

    rec = GPStartRecord(
        name="NM_mom",
        bank_index=0,
        domain="raw",
        status="ran",
        xi_init=float(p0[0]),
        sigma_init=tuple(float(v) for v in sigma_init),
        xi_term=rc.xi,
        sigma_term=tuple(float(v) for v in rc.sigma),
        raw_success=rc.raw_success,
        finite_canonical_score=rc.finite_canonical_score,
        support_valid=rc.support_valid,
        numerical_ok=rc.numerical_ok,
        passed=rc.passed,
        success_with_invalid_support=rc.success_with_invalid_support,
        canonical_pnll=rc.canonical_pnll,
        kkt_residual=rc.kkt_residual,
        at_seam=rc.at_seam,
        seam_d_neg=rc.seam_d_neg,
        seam_d_pos=rc.seam_d_pos,
        material_descent_alert=rc.material_descent_alert,
        nfev=nfev,
        njev=0,
        nit=nit,
        message=msg,
        failure_reasons=rc.failure_reasons,
        active_endpoint_contact_bins=rc.active_endpoint_contact_bins,
        seam_or_inactive_floor_contact_bins=rc.seam_or_inactive_floor_contact_bins,
        delta_ub_contact_bins=rc.delta_ub_contact_bins,
        sigma_ub_contact_bins=rc.sigma_ub_contact_bins,
        active_sigma_lb_contact_bins=rc.active_sigma_lb_contact_bins,
        below_configured_floor_bins=rc.below_configured_floor_bins,
        empty_bin_collapse_bins=rc.empty_bin_collapse_bins,
        xi_lb_contact=rc.xi_lb_contact,
        xi_ub_contact=rc.xi_ub_contact,
        artificial_cap_hit=rc.artificial_cap_hit,
    )

    if rc.passed:
        diag = GPSolveDiagnostic(
            solver="nelder_mead",
            ok=True,
            s_ref=s_ref,
            lam=lam_val,
            n_bins=B,
            n_exc=int(r.size),
            winner_name="NM_mom",
            canonical_pnll=rc.canonical_pnll,
            unidentified_bins=rc.unidentified_bins,
            failure_reasons=(),
            warm_status="not_applicable",
            warm_nfev=0,
            warm_njev=0,
            warm_message="",
            total_nfev=nfev,
            total_njev=0,
            starts=(rec,),
            effective_options=cfg.to_dict(B),
            kkt_residual=rc.kkt_residual,
            at_seam=rc.at_seam,
            seam_d_neg=rc.seam_d_neg,
            seam_d_pos=rc.seam_d_pos,
            material_descent_alert=rc.material_descent_alert,
            active_endpoint_contact_bins=rc.active_endpoint_contact_bins,
            seam_or_inactive_floor_contact_bins=rc.seam_or_inactive_floor_contact_bins,
            delta_ub_contact_bins=rc.delta_ub_contact_bins,
            sigma_ub_contact_bins=rc.sigma_ub_contact_bins,
            active_sigma_lb_contact_bins=rc.active_sigma_lb_contact_bins,
            below_configured_floor_bins=rc.below_configured_floor_bins,
            xi_lb_contact=rc.xi_lb_contact,
            xi_ub_contact=rc.xi_ub_contact,
            artificial_cap_hit=rc.artificial_cap_hit,
            success_with_invalid_support_count=0,
        )
        return float(rc.xi), rc.sigma.copy(), True, diag

    best_ff_xi = rc.xi if (rc.support_valid and rc.finite_canonical_score) else float("nan")
    best_ff_nu = (
        tuple(float(v) for v in rc.sigma)
        if (rc.support_valid and rc.finite_canonical_score)
        else ()
    )
    best_ff_pnll = rc.canonical_pnll if (rc.support_valid and rc.finite_canonical_score) else float("inf")

    diag = GPSolveDiagnostic(
        solver="nelder_mead",
        ok=False,
        s_ref=s_ref,
        lam=lam_val,
        n_bins=B,
        n_exc=int(r.size),
        winner_name=None,
        canonical_pnll=float("inf"),
        unidentified_bins=rc.unidentified_bins,
        failure_reasons=rc.failure_reasons,
        warm_status="not_applicable",
        warm_nfev=0,
        warm_njev=0,
        warm_message="",
        total_nfev=nfev,
        total_njev=0,
        starts=(rec,),
        effective_options=cfg.to_dict(B),
        kkt_residual=rc.kkt_residual,
        at_seam=rc.at_seam,
        seam_d_neg=rc.seam_d_neg,
        seam_d_pos=rc.seam_d_pos,
        material_descent_alert=rc.material_descent_alert,
        active_endpoint_contact_bins=rc.active_endpoint_contact_bins,
        seam_or_inactive_floor_contact_bins=rc.seam_or_inactive_floor_contact_bins,
        delta_ub_contact_bins=rc.delta_ub_contact_bins,
        sigma_ub_contact_bins=rc.sigma_ub_contact_bins,
        active_sigma_lb_contact_bins=rc.active_sigma_lb_contact_bins,
        below_configured_floor_bins=rc.below_configured_floor_bins,
        xi_lb_contact=rc.xi_lb_contact,
        xi_ub_contact=rc.xi_ub_contact,
        artificial_cap_hit=rc.artificial_cap_hit,
        success_with_invalid_support_count=1 if rc.success_with_invalid_support else 0,
        best_feasible_failed_xi=best_ff_xi,
        best_feasible_failed_nu=best_ff_nu,
        best_feasible_failed_pnll=best_ff_pnll,
    )
    return float("nan"), np.full(B, np.nan), False, diag


# ----------------------------------------------------------- consumer helpers


def is_nonlegacy_model(model: Any) -> bool:
    """True iff ``model`` was fitted with a non-legacy solver (not ``"powell"``).

    Pre-existing models lacking ``gp_solver`` return False (legacy semantics).
    """
    return getattr(model, "gp_solver", "powell") != "powell"


def canonicalize_replicate_index(n_boot: int, replicate: int) -> int:
    """Resolve valid negative replicate alias to ``[0, n_boot)`` or raise ``IndexError``."""
    if isinstance(replicate, bool) or not isinstance(replicate, (int, np.integer)):
        raise TypeError(f"replicate index must be an integer, got {type(replicate).__name__}")
    r = int(replicate)
    n = int(n_boot)
    if r < 0:
        r += n
    if not (0 <= r < n):
        raise IndexError(f"replicate index {replicate} out of range for n_boot={n}")
    return r


def canonicalize_bin_indices(n_bins: int, bins: Sequence[int] | np.ndarray) -> np.ndarray:
    """Resolve valid negative bin aliases to ``[0, n_bins)`` or raise ``IndexError``."""
    arr = np.asarray(list(bins), dtype=int)
    n = int(n_bins)
    canon = np.where(arr < 0, arr + n, arr)
    if (canon < 0).any() or (canon >= n).any():
        raise IndexError(f"bin index out of range for n_bins={n}: {arr.tolist()}")
    return canon


def replicate_unidentified_bins(model: Any, replicate: int) -> tuple[int, ...]:
    """Unidentified ``lambda == 0`` bin indices for ``replicate`` (canonicalizing negative aliases)."""
    unid = getattr(model, "unidentified_bins", None)
    if unid is None or len(unid) == 0:
        return ()
    n_boot = int(getattr(model, "n_boot", len(unid)))
    r = canonicalize_replicate_index(n_boot, replicate)
    if r >= len(unid):
        return ()
    return tuple(int(k) for k in unid[r])


def requested_unidentified_bins(
    model: Any, bins: Sequence[int], replicate: int
) -> tuple[int, ...]:
    """Sorted canonical requested bin indices that are unidentified in ``replicate``."""
    n_bins = int(getattr(model, "n_bins", 0))
    canon_bins = canonicalize_bin_indices(n_bins, bins) if n_bins > 0 else np.asarray(list(bins), dtype=int)
    unid = set(replicate_unidentified_bins(model, replicate))
    if not unid:
        return ()
    return tuple(sorted(unid.intersection(int(b) for b in canon_bins)))


def json_sanitize_strict(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats (NaN/±inf) to JSON-safe values.

    Intended for ``json.dump(..., allow_nan=False)`` on non-legacy paths.
    """
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [json_sanitize_strict(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): json_sanitize_strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize_strict(x) for x in obj]
    return obj


def summarize_model_solver_diagnostics(model: Any) -> dict[str, Any]:
    """Compact JSON-serialisable solver diagnostic summary."""
    solver = str(getattr(model, "gp_solver", DEFAULT_GP_SOLVER))
    defaulted = bool(getattr(model, "gp_solver_defaulted", False))
    opts = getattr(model, "gp_solver_options", None)
    n_bins = int(getattr(model, "n_bins", 0))
    if isinstance(opts, NelderMeadConfig):
        eff_opts: dict[str, Any] | None = opts.to_dict(n_bins)
    elif isinstance(opts, GPSolverConfig):
        eff_opts = opts.to_dict()
    else:
        eff_opts = None

    n_boot = int(getattr(model, "n_boot", 0))
    solve_ok = np.asarray(getattr(model, "solve_ok", np.ones(n_boot, dtype=bool)), bool)
    final_ok = np.asarray(getattr(model, "final_ok", np.ones(n_boot, dtype=bool)), bool)
    cv_failed = np.asarray(getattr(model, "cv_failed", np.zeros(n_boot, dtype=int)), int)
    cv_failed_other = np.asarray(
        getattr(model, "cv_failed_other", np.zeros(n_boot, dtype=int)), int
    )
    cv_uninf = np.asarray(
        getattr(model, "cv_uninformative", np.zeros(n_boot, dtype=bool)), bool
    )

    reason_counts: dict[str, int] = {}
    for reasons in getattr(model, "replicate_failure_reasons", ()):
        for r in reasons:
            reason_counts[r] = reason_counts.get(r, 0) + 1
    for cv_d in getattr(model, "cv_diagnostics", ()):
        if isinstance(cv_d, Mapping) and cv_d.get("reused_from_replicate") != 0:
            for r, cnt in (cv_d.get("solver_failure_reasons") or {}).items():
                key = f"cv:{r}"
                reason_counts[key] = reason_counts.get(key, 0) + int(cnt)

    no_solve_reason_counts: dict[str, int] = {}
    rep_no_solve = getattr(model, "replicate_no_solve_reasons", None)
    if rep_no_solve is not None:
        for reasons in rep_no_solve:
            for r in reasons:
                no_solve_reason_counts[r] = no_solve_reason_counts.get(r, 0) + 1
    else:
        for cv_d in getattr(model, "cv_diagnostics", ()):
            if isinstance(cv_d, Mapping):
                nsr = cv_d.get("no_solve_reason")
                if nsr:
                    no_solve_reason_counts[str(nsr)] = no_solve_reason_counts.get(str(nsr), 0) + 1

    final_diags = getattr(model, "final_diagnostics", ()) or ()
    n_attempted = sum(1 for d in final_diags if d is not None)
    n_skipped = max(0, n_boot - n_attempted)
    contacts = {
        "active_endpoint_contact_replicates": 0,
        "seam_or_inactive_floor_contact_replicates": 0,
        "delta_ub_contact_replicates": 0,
        "sigma_ub_contact_replicates": 0,
        "active_sigma_lb_contact_replicates": 0,
        "xi_lb_contact_replicates": 0,
        "xi_ub_contact_replicates": 0,
        "artificial_cap_hit_replicates": 0,
        "material_descent_alert_replicates": 0,
        "success_with_invalid_support_count": 0,
    }
    for d in final_diags:
        if d is None:
            continue
        if d.active_endpoint_contact_bins:
            contacts["active_endpoint_contact_replicates"] += 1
        if d.seam_or_inactive_floor_contact_bins:
            contacts["seam_or_inactive_floor_contact_replicates"] += 1
        if d.delta_ub_contact_bins:
            contacts["delta_ub_contact_replicates"] += 1
        if d.sigma_ub_contact_bins:
            contacts["sigma_ub_contact_replicates"] += 1
        if d.active_sigma_lb_contact_bins:
            contacts["active_sigma_lb_contact_replicates"] += 1
        if d.xi_lb_contact:
            contacts["xi_lb_contact_replicates"] += 1
        if d.xi_ub_contact:
            contacts["xi_ub_contact_replicates"] += 1
        if d.artificial_cap_hit:
            contacts["artificial_cap_hit_replicates"] += 1
        if d.material_descent_alert:
            contacts["material_descent_alert_replicates"] += 1
        contacts["success_with_invalid_support_count"] += int(
            d.success_with_invalid_support_count
        )

    unid_reps = sum(
        1 for u in (getattr(model, "unidentified_bins", ()) or ()) if u
    )

    return {
        "gp_solver": solver,
        "gp_solver_defaulted": defaulted,
        "effective_options": eff_opts,
        "n_replicates": n_boot,
        "n_replicates_attempted": int(n_attempted),
        "n_replicates_skipped": int(n_skipped),
        "n_replicates_failed": int((~solve_ok).sum()),
        "n_final_failed": int((~final_ok).sum()),
        "n_cv_impacted_replicates": int(((cv_failed > 0) | (cv_failed_other > 0)).sum()),
        "cv_actual_solves": int(getattr(model, "cv_actual_solves", 0)),
        "cv_actual_failed": int(getattr(model, "cv_actual_failed", 0)),
        "cv_actual_solves_other": int(getattr(model, "cv_actual_solves_other", 0)),
        "cv_actual_failed_other": int(getattr(model, "cv_actual_failed_other", 0)),
        "cv_uninformative": bool(cv_uninf.any()),
        "cv_uninformative_replicates": int(cv_uninf.sum()),
        "failure_reason_counts": reason_counts,
        "no_solve_reason_counts": no_solve_reason_counts,
        "active_contacts": contacts,
        "unidentified_bin_replicates": int(unid_reps),
    }
