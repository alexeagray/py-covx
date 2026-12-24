# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Options and diagnostic records for the Heffernan-Tawn conditional fit."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from py_covx._gp_solver import (
    _require_finite_float,
    _require_pos_int,
    validate_lambda_grid,
)

HTScaleConvention = Literal["single_power", "legacy_doubled"]
SCALE_CONVENTIONS = ("single_power", "legacy_doubled")
DEFAULT_SCALE_CONVENTION: HTScaleConvention = "single_power"

NR_MODES = ("robust", "legacy_damped")

# Default Nelder-Mead iteration limit: the 5000 of v0.1.1, and in robust mode at
# least 20 n**3 for n parameters. The count that one run needs grows about as
# n**2 to n**3, with a long tail when some bins hold few points.
NM_MIN_ITERATIONS = 5000
NM_ITERATIONS_PER_CUBE = 20


def validate_scale_convention(value: Any) -> HTScaleConvention:
    """Return ``value`` if it names a scale convention, else raise ``ValueError``."""
    if not isinstance(value, str) or value not in SCALE_CONVENTIONS:
        raise ValueError(
            f"scale_convention must be one of {SCALE_CONVENTIONS}, got {value!r}"
        )
    return value


def validate_ht_lambda_grid(lambda_grid: Any) -> np.ndarray:
    """Return a penalty grid as a 1-D float array, or raise ``ValueError``.

    The values must be finite and non-negative, and there must be at least one.
    Any order and shape is accepted, as in py-covx 0.1.1.
    """
    try:
        grid = np.asarray(lambda_grid, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"lambda_grid must be numeric, got {lambda_grid!r}") from exc
    validate_lambda_grid(np.sort(grid))
    return grid


def kkt_scale(n_exc: int, merit: float) -> float:
    """What the largest projected-gradient entry is divided by for ``gtol``.

    The merit is a sum over ``n_exc`` points whose terms can cancel, so its
    value can be near zero while its rounding error stays that of ``n_exc``
    terms. ``n_exc`` keeps the scale at the size of the sum. It also makes the
    test independent of the units of y, which add a constant per point.
    """
    return max(1.0, float(n_exc), abs(merit))


@dataclass(frozen=True)
class HTSolverConfig:
    """Immutable options for the Heffernan-Tawn solvers.

    Attributes
    ----------
    nr_mode
        ``"robust"`` (default) or ``"legacy_damped"``. Robust Newton-Raphson
        succeeds only at a point that meets ``gtol``. ``"legacy_damped"``
        repeats the v0.1.1 loop, which stops when the damped step is small.
        For either algorithm, the mode also decides whether failed replicates
        are withheld (robust) or published as in v0.1.1. For Nelder-Mead,
        robust means bounded and restarted, and legacy means the single
        unbounded run of v0.1.1.
    gtol
        Limit on the projected gradient divided by ``max(1, n_exc, |merit|)``.
    xtol, ftol
        Label a robust run that ends above ``gtol`` as ``"stalled"`` when its
        last sweep moved less than ``xtol`` and lowered the merit by less than
        the fraction ``ftol``. They never stop a run or accept a result.
    nr_maxiter, max_backtracks, armijo_c1, pd_tol
        Newton-Raphson sweep limit, step halvings per search, required
        decrease fraction, and the smallest eigenvalue taken as positive.
    nr_tol, dlt0_alphamu, dlt0_betasigma
        Step tolerance and damping of ``"legacy_damped"`` only.
    nm_maxiter
        Iteration limit of each Nelder-Mead run. None (default) gives
        ``max(5000, 20 * n**3)`` for ``n`` fitted parameters (one per bin if
        alpha varies by bin, plus three), or 5000 in ``"legacy_damped"`` mode.
        A number is used as given. Fits that need more fail with
        ``"maxiter_exceeded"``.
    nm_xatol, nm_fatol
        SciPy Nelder-Mead tolerances of each run. Robust mode restarts until
        fresh simplexes improve the objective by at most ``nm_fatol``.
    cv_require_success
        If True, a cross-validation fold is scored only when its fit
        succeeded, and any failed fold marks the replicate as failed. If
        False, every fold with a finite likelihood is scored, and failures are
        only counted. Final fits are checked in both cases.
    """

    nr_mode: Literal["robust", "legacy_damped"] = "robust"
    gtol: float = 1e-6
    xtol: float = 1e-8
    ftol: float = 1e-10
    nr_maxiter: int = 1000
    max_backtracks: int = 30
    armijo_c1: float = 1e-4
    pd_tol: float = 1e-10
    nr_tol: float = 1e-2
    dlt0_alphamu: float = 0.2
    dlt0_betasigma: float = 0.01
    nm_maxiter: int | None = None
    nm_xatol: float = 1e-4
    nm_fatol: float = 1e-5
    cv_require_success: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.nr_mode, str) or self.nr_mode not in NR_MODES:
            raise ValueError(f"nr_mode must be one of {NR_MODES}, got {self.nr_mode!r}")
        for name in ("gtol", "xtol", "ftol", "armijo_c1", "pd_tol", "nr_tol",
                     "dlt0_alphamu", "dlt0_betasigma", "nm_xatol", "nm_fatol"):
            value = _require_finite_float(name, getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"{name} must be > 0, got {value}")
            object.__setattr__(self, name, value)
        if self.armijo_c1 >= 1.0:
            raise ValueError(f"armijo_c1 must be < 1, got {self.armijo_c1}")
        for name in ("nr_maxiter", "max_backtracks", "nm_maxiter"):
            if name == "nm_maxiter" and self.nm_maxiter is None:
                continue
            object.__setattr__(self, name, _require_pos_int(name, getattr(self, name)))
        if not isinstance(self.cv_require_success, (bool, np.bool_)):
            raise ValueError(
                f"cv_require_success must be bool, got {self.cv_require_success!r}"
            )
        object.__setattr__(self, "cv_require_success", bool(self.cv_require_success))

    @classmethod
    def legacy_v011(cls) -> "HTSolverConfig":
        """The py-covx 0.1.1 stopping, cross-validation and publishing rules.

        Combine it with ``scale_convention="legacy_doubled"`` to repeat 0.1.1.
        """
        return cls(nr_mode="legacy_damped", nr_tol=1e-2, dlt0_alphamu=0.2,
                   dlt0_betasigma=0.01, nr_maxiter=1000, cv_require_success=False)


def nm_iteration_limit(options: HTSolverConfig, n_params: int) -> int:
    """The iteration limit of one Nelder-Mead run on ``n_params`` parameters."""
    if options.nm_maxiter is not None:
        return options.nm_maxiter
    if options.nr_mode != "robust":
        return NM_MIN_ITERATIONS
    return max(NM_MIN_ITERATIONS, NM_ITERATIONS_PER_CUBE * n_params ** 3)


def resolve_ht_solver_options(
    options: HTSolverConfig | Mapping[str, Any] | None,
) -> HTSolverConfig:
    """Validate ``ht_solver_options``: a config, a mapping of its fields or None."""
    if options is None:
        return HTSolverConfig()
    if isinstance(options, HTSolverConfig):
        return options
    if isinstance(options, Mapping):
        try:
            return HTSolverConfig(**dict(options))
        except TypeError as exc:
            raise ValueError(f"invalid ht_solver_options: {exc}") from exc
    raise ValueError(
        "ht_solver_options must be HTSolverConfig, a mapping or None; "
        f"got {type(options).__name__}"
    )


@dataclass(frozen=True)
class HTFitDiagnostic:
    """Outcome of one Heffernan-Tawn fit.

    ``nll`` and ``pnll`` use ``scale_convention``; ``pnll`` always adds the
    centred penalty. ``merit_obj`` is what the solver minimised: ``pnll`` for
    Nelder-Mead, and the single-power likelihood plus the ``penalty_form``
    penalty for Newton-Raphson. ``objective_gradient_consistent`` says whether
    the solver minimised ``pnll`` itself.

    ``grad_inf_norm`` is the largest projected gradient component in
    ``(alpha, beta, mu, log sigma)`` and ``kkt_residual`` is that value over
    ``max(1, n_exc, |merit_obj|)``. Both are NaN where the single-power gradient does
    not apply: Nelder-Mead with ``"legacy_doubled"``, ``delta <= 1``, or no fit.
    ``stationarity_ok`` compares ``kkt_residual`` with ``gtol``. It decides
    ``ok`` for robust Newton-Raphson and is information only otherwise.

    ``final_step_norm`` is the summed parameter change of the last
    Newton-Raphson sweep. ``nfev`` and ``ngev`` count merit and gradient-block
    evaluations. The ``*_term`` fields keep the terminal point of a fit whose
    published parameters were withheld.
    """

    algo: str
    scale_convention: HTScaleConvention
    penalty_form: str
    nr_mode: str
    lam: float
    delta: float
    n_exc: int
    tolerances: dict[str, Any] = field(default_factory=dict)
    ok: bool = False
    raw_success: bool = False
    stationarity_ok: bool = False
    domain_ok: bool = False
    objective_gradient_consistent: bool = False
    nll: float = float("inf")
    pnll: float = float("inf")
    merit_obj: float = float("inf")
    kkt_residual: float = float("nan")
    grad_inf_norm: float = float("nan")
    final_step_norm: float = float("nan")
    nit: int = 0
    nfev: int = 0
    ngev: int = 0
    backtrack_count: int = 0
    non_pd_count: int = 0
    at_bounds: tuple[str, ...] = ()
    failure_reasons: tuple[str, ...] = ()
    alpha_term: tuple[float, ...] = ()
    beta_term: float = float("nan")
    mu_term: float = float("nan")
    sigma_term: float = float("nan")


@dataclass(frozen=True)
class HTCVDiagnostic:
    """Outcome of one cross-validated penalty selection.

    ``status`` is ``"ok"``, ``"singleton_grid"``, ``"partial_fold_failures"``,
    ``"all_failed"`` (no penalty has a finite summed lack of fit),
    ``"no_usable_folds"``, ``"reused_from_replicate_0"`` or
    ``"no_reusable_cv_penalty"``. If no penalty was selected, all failures count
    as ``fold_failed_selected``.
    """

    lambda_grid: tuple[float, ...]
    selected_lambda: float
    lack_of_fit: tuple[float, ...]
    n_folds: int
    n_usable_folds: int
    fold_solves: int
    fold_failed_selected: int
    fold_failed_other: int
    scale_convention: HTScaleConvention
    status: str
    reused_from_replicate: int | None = None


def require_ht_solve_ok(ht_state: Mapping[str, Any], action: str) -> None:
    """Raise if a robust-mode fit state holds a failed replicate.

    Legacy-mode states, and states written before these records existed, pass.
    """
    options = ht_state.get("SolverConfig")
    if options is None or options.nr_mode != "robust":
        return
    failed = np.flatnonzero(~np.asarray(ht_state["SolveOk"], dtype=bool))
    if failed.size:
        reasons = ht_state["ReplicateFailureReasons"]
        detail = "; ".join(f"replicate {i}: {', '.join(reasons[i])}" for i in failed)
        raise ValueError(
            f"cannot {action}: the H&T fit failed on {failed.size} of "
            f"{len(reasons)} bootstrap replicates ({detail})"
        )
