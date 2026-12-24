# Design

## Context

See `proposal.md` (Why) for the empirical findings and root-cause evidence verified against `py-covx` v0.1.1 (`src/py_covx/ht/fit.py`, `src/py_covx/ht/conditional.py`, `src/py_covx/ht/simulate.py`, `src/py_covx/ht/contour.py`, and `src/py_covx/ht/plots.py`).

Three codebase constraints shape this design:

1. **Established `py-covx` solver architecture**: `PPCMarginal` and `src/py_covx/_gp_solver.py` already establish the library's conventions—immutable frozen config/diagnostic dataclasses (`GPSolverConfig`, `GPSolveDiagnostic`), explicit non-legacy defaults with explicit opt-in legacy reproduction (`gp_solver="powell"`), `solve_ok` per-replicate validity masks, replicate quarantine on failure, and fail-fast checks in downstream transforms (`src/py_covx/ht/margins.py`).
2. **Pure NumPy/SciPy runtime**: `pyproject.toml` restricts core dependencies to `numpy`, `scipy`, `pandas`, and `contourpy`. All H&T solver and diagnostic additions must stay within NumPy/SciPy (test dependencies such as `pytest` are CI/dev-only, never added to `[project.dependencies]`).
3. **Attribution and packaging integrity**: Ported files under `src/py_covx/ht/` carry Shell Global Solutions International B.V. copyright notices, Alex Gray SPDX headers, and covXtreme modified-work provenance matching `NOTICE.md` and `LICENSE`. `pyproject.toml` controls `sdist` inclusion (`only-include`) and `.github/check_release.py` / `.github/check_install.py` validate packaging and reference baselines.

## Goals / Non-Goals

**Goals:**
- Unify Nelder–Mead optimisation, Newton–Raphson NLL reporting, and both CV held-out scoring paths on the single-power H&T conditional scale $\sigma x^{\beta}$ (`scale_convention="single_power"`), matching NR gradients, standardised residuals, simulation, lock points, contours, and covXtreme User Guide eq. 2.
- Eliminate Newton–Raphson false convergence (single-step damped exits, damping-underflow exits, skipped non-PD Hessian zero-movement exits, and stale/unverified terminal status) via feasible starts, projected backtracking with negative projected slope and actual decrease, free-coordinate fallback, and unconditional final KKT recomputation.
- Provide structured, immutable configuration (`HTSolverConfig`) and diagnostic records (`HTFitDiagnostic`, `HTCVDiagnostic`) at both `fit_native` and `HTConditional` layers, paired `Rsd`/`RsdInd` quarantine, cached-contour invalidation on refit, and fail-fast guards before cache reuse.
- Keep `scale_convention`, `nr_mode`, and `penalty_form` strictly orthogonal and composable so v0.1.1 or MATLAB/Octave behaviors can be reproduced explicitly and audited transparently.
- Define an independent numerical verification strategy (Gaussian unpenalised box-constrained 1-D profile likelihood with Jacobian and explicit endpoints, `log_sigma`-consistent finite differences, five single-bin false-success regressions, CV/bootstrap/residual/tail regressions, and pre-edit frozen v0.1.1 legacy parity including NM CV) wired into CI via `pytest`.

**Non-Goals:**
- Implementing non-stationary $(\beta, \mu, \sigma)$ or Gumbel margins (remains out of scope for `py-covx`).
- Modifying `PPCMarginal` or `_gp_solver.py` marginal tail solvers.
- Adding new runtime dependencies or changing `pyproject.toml` version numbers, tags, or release workflows (version bump and release are explicitly deferred).
- Automatically transforming or doubling stored v0.1.1 $\beta$ estimates (mathematically invalid when $\mu \neq 0$ or near parameter bounds; migration requires refitting).
- Performing code edits, baseline regeneration, commits, merges, or releases in this planning-only change.

## Decisions

### Decision 1: Explicit `scale_convention` enum orthogonal to `penalty_form`, smoothness of $\delta$, and coordinate/diagnostic clarity

Introduce a typed string enum:
- `HTScaleConvention = Literal["single_power", "legacy_doubled"]`
- `SCALE_CONVENTIONS = ("single_power", "legacy_doubled")`
- `DEFAULT_SCALE_CONVENTION: HTScaleConvention = "single_power"`

For positive exceedances $x_i > 0$, finite residual shape $\delta > 0$, residual $r_i = y_i - \alpha_{a_i} x_i - \mu x_i^{\beta}$, and $\kappa = \sqrt{\Gamma(1/\delta)/\Gamma(3/\delta)}$, the scalar conditional scale is:
$$s_i = \sigma x_i^{q\beta}, \qquad q = \begin{cases} 1 & \text{if } \texttt{scale\_convention="single\_power"}, \\ 2 & \text{if } \texttt{scale\_convention="legacy\_doubled"}. \end{cases}$$

The scalar evaluator `_ht_pnll_packed(..., scale_convention=DEFAULT_SCALE_CONVENTION)` unpacks `p = [alpha_1, ..., alpha_{n_alpha}, beta, mu, log_sigma]` (`fit.py:142-144`, where $\sigma = \exp(\log\sigma)$), validates finite `delta > 0` and finite positive $x_i > 0$ / finite $y_i$, and computes:
$$\mathrm{NLL}_q = \sum_i \left[-\log\delta + \log 2 + \log\Gamma(1/\delta) + \log(\kappa s_i) + \left(\frac{|r_i|}{\kappa s_i}\right)^\delta\right],$$
plus the centred smoothness penalty $+\lambda\,\mathrm{mean}((\alpha_k - \bar{\alpha})^2)$ ONLY when `alpha_ns and n_alpha > 1 and lam > 0`.

**Smoothness of $\delta$ and `log_sigma` derivative scaling (`fit.py:142-144`, `392`):**
- Scalar `_ht_pnll_packed` requires finite $\delta > 0$ (raises `ValueError` otherwise).
- For $\delta > 1$, $|r|^\delta$ is $C^1$-smooth everywhere including $r = 0$, with $\frac{\partial}{\partial r}|r|^\delta = \delta\,\mathrm{sign}(r)|r|^{\delta - 1}$. In `_grad_hess_block` (`fit.py:392`), replace `res * np.where(abs_res > 0, abs_res ** (delta - 2.0), 0.0)` with `np.sign(res) * (abs_res ** (delta - 1.0))` (with the exact `res` fast path when `delta == 2.0`), preventing singular `abs_res ** (delta - 2.0)` overflow/underflow near $r_i = 0$ for $1 < \delta < 2$.
- For nonsmooth $\delta \le 1$, classical gradients and KKT stationarity are undefined at zero residuals; robust NR (`algo="newton-raphson"` with `nr_mode="robust"`) raises `ValueError` for `delta <= 1.0` (callers needing nonsmooth $\delta \le 1$ use `algo="nelder-mead"`, which reports `kkt_residual=NaN`).
- Because `_ht_pnll_packed` is parameterised in `log_sigma` (`p[-1]`) while `_grad_hess_block` returns $G_\sigma = \partial\mathrm{NLL}/\partial\sigma$, central finite differences of `_ht_pnll_packed` wrt `p[-1]` match $\sigma G_\sigma = \partial\mathrm{NLL}/\partial(\log\sigma)$ (equivalently, reparameterised finite differences wrt $\sigma$ via `p[-1] = np.log(sigma ± h)` match $G_\sigma$).

**Orthogonality, single-$\alpha$ ridge exclusion, centred `pnll` vs ridge `merit_obj`, and doubled NM KKT (`fit.py:320`, `417-425`):**
- `scale_convention` controls ONLY $q \in \{1, 2\}$ in `_ht_pnll_packed` (driving NM optimisation, NR reported `nll`/`pnll`, and both NM and NR held-out CV scoring with `lam=0.0`).
- `penalty_form` (`"centred"` | `"ridge"`) controls ONLY the $\alpha$-penalty term in NR's `_grad_hess_block` and NR's internal merit $\Phi_{\mathrm{NR}}$, and is active ONLY when `alpha_ns and n_alpha > 1 and lam > 0`. On single-bin (`n_alpha == 1`), stationary-$\alpha$ (`not alpha_ns`), or `lam == 0` problems, no $\alpha$ penalty is applied (`merit_obj == pnll == nll` under `single_power`). `penalty_form="ridge"` with `algo="nelder-mead"` continues to raise `ValueError`.
- Diagnostic field distinctions:
  - `nll`: unpenalised scalar NLL under `scale_convention` (`lam=0.0`).
  - `pnll`: reported penalised scalar NLL from `_ht_pnll_packed` under `scale_convention` (always using the centred penalty when active, preserving `HeffernanTawn.m:1147` semantics).
  - `merit_obj`: exact objective minimised by the solver—$\Phi_{\mathrm{NR}} = \mathrm{NLL}_{q=1} + P_{\text{form}}(\alpha; \lambda)$ for NR (where $P_{\text{ridge}} = \frac{1}{2}\lambda\sum_k \alpha_k^2$ when active), and `pnll` for NM.
  - `objective_gradient_consistent`: `True` for `algo="nelder-mead"` (NM directly minimises its reported scalar objective); for `algo="newton-raphson"`, `True` iff `scale_convention == "single_power"` AND (`penalty_form == "centred"` or `not alpha_ns` or `n_alpha <= 1` or `lam == 0.0`).
  - `kkt_residual` / `grad_inf_norm`: for `algo="nelder-mead"` with `scale_convention="single_power"` and $\delta > 1$, computed from the canonical $q=1$ analytic gradient; for `algo="nelder-mead"` with `scale_convention="legacy_doubled"` (or $\delta \le 1$ or `n_exc == 0`), set to `NaN` with `stationarity_ok=False` so a mismatched $q=1$ gradient residual is never misreported for a $q=2$ NM solve.
- **Fixed-$\lambda$ NR invariance vs. NM / CV refits**: At fixed scalar $\lambda$, NR uses the $q=1$ gradient and merit regardless of `scale_convention`, so fitted parameters, residuals, and tail predictions are invariant across `"single_power"` vs `"legacy_doubled"` (only reported `nll`/`pnll` and `objective_gradient_consistent` change). Under CV-enabled NR (`lam=None`, non-singleton grid, `n_alpha > 1`), held-out CV scores change (and may alter selected $\lambda$). Under Nelder–Mead, refitted parameters and upper-tail quantiles change directly.
- `_residuals_from_fit`, `simulate_is`, `_lock_points_native`, and `plot_standard_scatter` unconditionally use $q=1$ ($\sigma x^{\beta}$).

**Alternatives considered:**
- *Numeric `scale_power: int = 1`*: Rejected because arbitrary integers are not meaningful H&T conventions and obscure the legacy intent.
- *Coupling `scale_convention="legacy_doubled"` to `penalty_form="ridge"`*: Rejected because the two MATLAB inconsistencies are independent and the requirements keep penalty distinct.
- *Computing $q=1$ KKT for `nelder-mead` + `legacy_doubled`*: Rejected because evaluating a $q=1$ gradient at a $q=2$ NM optimum yields a spurious nonzero residual.

### Decision 2: Robust Newton–Raphson solver (`nr_mode="robust"`) with feasible start, projected backtracking, free-coordinate fallback, and final KKT recomputation

Replace v0.1.1's fixed-damping movement-only stopping rule in `_fit_one_newton_raphson` with two explicit modes controlled by `HTSolverConfig.nr_mode: Literal["robust", "legacy_damped"]`:

**Robust mode (`nr_mode="robust"`, default; requires smooth $\delta > 1$):**
1. **Strictly feasible starting point**:
   Starting from `_starting_solution_nr`, enforce feasibility before sweep 1: clamp initial $\beta_0$ into `[beta_range[0], beta_range[1]]` (so ranges excluding $0$ still start feasible), clip $\alpha_0$ into `[alpha_limit[0], alpha_limit[1]]`, enforce $\sigma_0 \ge \sigma_{\min}$ (`max(sigma_init, 1e-3)`), and verify finite $\Phi_{\mathrm{NR}}(p_0)$ and finite gradient $G(p_0)$. If no feasible finite start can be formed, terminate immediately with `success=False`, `ok=False`, and `"infeasible_start"` in `failure_reasons`.
2. **Exact NR merit objective $\Phi_{\mathrm{NR}}$**:
   $$\Phi_{\mathrm{NR}}(\alpha, \beta, \mu, \sigma) = \mathrm{NLL}_{q=1}(\alpha, \beta, \mu, \sigma) + P_{\text{form}}(\alpha; \lambda),$$
   where $P_{\text{centred}}(\alpha; \lambda) = \lambda\,\mathrm{mean}((\alpha_k - \bar{\alpha})^2)$ and $P_{\text{ridge}}(\alpha; \lambda) = \frac{1}{2}\lambda\sum_k \alpha_k^2$ when `alpha_ns and n_alpha > 1 and lam > 0`, and $0$ otherwise.
3. **Scale-invariant projected-gradient KKT residual**:
   Assemble the full gradient in $(\alpha_1, \dots, \alpha_{n_\alpha}, \beta, \mu, \log\sigma)$ coordinates using $g_{\log\sigma} = \sigma\,G_\sigma$ (eliminating $1/\sigma$ scaling sensitivity and keeping $\log\sigma$ unconstrained). Against box bounds `lb = [alpha_limit[0], ..., beta_range[0], -inf, -inf]` and `ub = [alpha_limit[1], ..., beta_range[1], +inf, +inf]` with active tolerance $\varepsilon_{\mathrm{act}} = 10^{-7}$:
   $$r_{\mathrm{proj},j} = \begin{cases} \min(0, g_j) & \text{if } x_j \le \mathrm{lb}_j + \varepsilon_{\mathrm{act}}, \\ \max(0, g_j) & \text{if } x_j \ge \mathrm{ub}_j - \varepsilon_{\mathrm{act}}, \\ g_j & \text{otherwise.} \end{cases}$$
   Define `grad_inf_norm = max_j |r_proj,j|` and normalized `kkt_residual = grad_inf_norm / max(1.0, n_exc, |Phi_NR|)`. See "Gradient scale" in the implementation notes for why `n_exc` is there.
4. **Per-block regularized Newton + projected backtracking + free-coordinate fallback**:
   - Before sweep 1, evaluate KKT at $p_0$; if already `kkt_residual <= gtol`, exit cleanly with `success=True, nit=0`.
   - On each outer sweep `1..nr_maxiter`, for each block $b \in \{1, 2\}$ (block 1: $(\alpha, \mu)$, block 2: $(\beta, \sigma)$):
     - Compute $(G_b, H_b)$ via `_grad_hess_block`.
     - Check symmetry/positive-definiteness via `eigvalsh(H_b)`. If `min_eig <= pd_tol` (default `1e-10`) or linear solve fails, increment `non_pd_count` and apply diagonal Levenberg–Marquardt regularization $H_{b,\mathrm{reg}} = H_b + \tau I$ (starting at $\tau = \max(10^{-6}, -1.1 \cdot \mathrm{min\_eig} + 10^{-6})$, scaling $\tau \leftarrow 10\tau$ up to a bounded retry count) until PD and $G_b^\top d_b < 0$.
     - **Projected backtracking line search**: starting at $\gamma = 1.0$, form $p_{\mathrm{cand}}(\gamma)$ by projecting $(\alpha, \beta)$ onto `[alpha_limit, beta_range]` and requiring $\sigma_{\mathrm{cand}} > \sigma_{\min} = 10^{-12}$ (halving $\gamma \leftarrow 0.5\gamma$ up to `max_backtracks = 30`, incrementing `backtrack_count`). Compute the actual projected displacement $\Delta p_b = p_{\mathrm{cand}}(\gamma) - p_b$ and accept ONLY if ALL of:
       1. `domain_ok` and finite $\Phi_{\mathrm{NR}}(p_{\mathrm{cand}})$,
       2. **strictly negative projected directional slope**: $\langle G_b, \Delta p_b \rangle < 0$,
       3. **strict actual decrease and projected Armijo decrease**: $\Phi_{\mathrm{NR}}(p_{\mathrm{cand}}) < \Phi_{\mathrm{NR}}(p)$ and $\Phi_{\mathrm{NR}}(p_{\mathrm{cand}}) \le \Phi_{\mathrm{NR}}(p) + c_1 \langle G_b, \Delta p_b \rangle$ ($c_1 = 10^{-4}$).
     - **Free-coordinate fallback**: if active bounds block the Newton/LM step ($\Delta p_b = 0$, $\langle G_b, \Delta p_b \rangle \ge 0$, or backtracking exhausted) while the block's projected gradient $r_{\mathrm{proj},b}$ is nonzero on free coordinates, form a reduced free-coordinate step—first solving the PD (or LM-regularized) principal submatrix of $H_b$ restricted to free coordinates $\{j \in b : r_{\mathrm{proj},j} \neq 0\}$, and if that fails backtracking, falling back to the projected steepest-descent direction $-r_{\mathrm{proj},b}$ (in $(\alpha, \beta, \mu, \log\sigma)$ scaling)—subject to the exact same projected backtracking acceptance test (strictly negative projected slope + actual & Armijo decrease).
   - After completing both blocks in sweep $k$, **recompute the exact full-vector projected KKT residual**; if `kkt_residual <= gtol`, break with `success=True`. If neither block accepted a step on sweep $k$ while `kkt_residual > gtol`, break immediately with `success=False` (`"line_search_failed"`, `"nonzero_gradient_at_stop"`, plus `"non_pd_hessian"` if encountered).
5. **Unconditional final KKT recomputation and termination**:
   - After exiting the sweep loop (whether by break or by completing sweep `nr_maxiter`), unconditionally recompute full-vector `Phi_NR`, `domain_ok`, `at_bounds`, `grad_inf_norm`, and `kkt_residual` on the terminal iterate.
   - Declare `success=True` (`stationarity_ok=True`) ONLY if `domain_ok`, finite `Phi_NR` & gradient, and final recomputed `kkt_residual <= gtol` (default `1e-6`). Thus converging on the final sweep `nr_maxiter` succeeds cleanly, while reaching `nr_maxiter` with `kkt_residual > gtol` fails with `"maxiter_exceeded"` + `"nonzero_gradient_at_stop"`.
   - Zero movement (`chg == 0`) NEVER declares `success=True` unless final `kkt_residual <= gtol`.
   - Note on $1 < \delta < 2$: Expected Fisher blocks use the Gaussian ($\delta=2$) Fisher formulas as PD preconditioners; because line search checks decrease directly on the exact general-$\delta$ $\Phi_{\mathrm{NR}}$ using the exact general-$\delta$ gradient $G_b$, accepted steps remain guaranteed descent directions.

**Legacy mode (`nr_mode="legacy_damped"` via `HTSolverConfig.legacy_v011()`):**
- Preserves the exact v0.1.1 damped-step loop (`dlt0_alphamu=0.2`, `dlt0_betasigma=0.01`, `nr_tol=1e-2`, `nr_maxiter=1000`, `dlt *= 0.1` backoff, `chg < tol` exit, `cv_require_success=False`, no replicate quarantine) while computing post-fit `HTFitDiagnostic` (`kkt_residual`, `nit`, `nfev`, `ngev`, `objective_gradient_consistent`, etc.) for audit visibility.

**Alternatives considered:**
- *Replacing NR entirely with SciPy `L-BFGS-B`*: Rejected because `HTConditional` has a documented `algo="newton-raphson"` contract and `penalty_form="ridge"` relies on NR's block-coordinate estimating equations.
- *Lowering `tol` alone while keeping `dlt0_betasigma = 0.01`*: Rejected because `dlt0_betasigma = 0.01` requires >5,500 sweeps even at `tol = 1e-7` and does not fix skipped non-PD blocks or boundary KKT checking.

**Implementation notes (added during apply, for review):**
- *Joint step.* Each sweep ends with a third step on all of $(\alpha, \mu, \beta, \sigma)$, using the exact Hessian of $\Phi_{\mathrm{NR}}$ under the same regularization and acceptance rules (no fallback of its own). $\beta$ and $\mu$ both move the mean, so the two blocks alone converge linearly, and slowly when $|\mu|/\sigma$ is large: about 11% of 1200 random problems failed, most of them at 1000 sweeps. With the joint step, 799 of 800 converged, at a median of 4 sweeps.
- *Bound-held coordinates.* A coordinate at a bound whose gradient points out of the box leaves the Newton system at once, rather than only after a full step fails. Projecting a full step instead can settle where the free component of the step, but not its gradient, is zero.
- *`xtol`/`ftol`* only add the reason `"stalled"` to a run that ends above `gtol`.
- *Gradient scale (changed after the Neon review).* The first version divided by $\max(1, |\Phi_{\mathrm{NR}}|)$. $\Phi_{\mathrm{NR}}$ is a sum over `n_exc` points whose terms cancel, so it can be near 0 while its rounding error stays that of `n_exc` terms. The last decreases then fell below floating-point resolution with the gradient a few times over the limit, and good fits ended with `"line_search_failed"`: 16 of 600 single-bin fits with $n = 3000$ and $\Phi_{\mathrm{NR}} \approx 0$, each within $10^{-14}$ of its minimum, and 14 of 60 four-bin CV models withheld. The scale is now $\max(1, n_{\mathrm{exc}}, |\Phi_{\mathrm{NR}}|)$, computed by one function (`kkt_scale`) for both stopping and diagnostics.
  - `n_exc` is the size of the sum, so the limit follows the rounding error. It also makes the test independent of the units of $y$, which add a constant per point to $\Phi_{\mathrm{NR}}$.
  - The limit stays tight. The curvature grows with `n_exc`, so a per-point gradient of $10^{-6}$ leaves a fall in $\Phi_{\mathrm{NR}}$ of the order of $10^{-12}\,n_{\mathrm{exc}}$. Over 16,000 random accepted fits, the exact Hessian puts the largest fall left at $2 \times 10^{-7}$, the same as with the old scale. Every such problem now converges.
  - $|\Phi_{\mathrm{NR}}|$ stays in the scale because a large penalty can exceed `n_exc`.
- *Curvature at a zero residual.* For $1 < \delta < 2$ the second derivative of $|u|^\delta$ is infinite at $u = 0$, which made the exact Hessian infinite and silently dropped the joint step. The Hessian now evaluates it at $|u| \ge 10^{-12}$ (`CURVATURE_MIN_U`). This changes only the step, since the line search uses the exact merit and gradient. Larger values are worse: near $\delta = 1$ the best fit itself has residuals very close to 0, and a value of $10^{-3}$ raised the median sweep count at $\delta = 1.2$ from 8 to about 20 and at $\delta = 1.05$ to the limit of 1000.
- *Non-finite gradient.* A run that reaches a finite merit with a non-finite gradient stops with `"nonfinite_gradient"`. It used to stop with no reason.
- *Unusable margins.* `fit_native` records `"invalid_exceedances"` for a replicate with non-finite or non-positive exceedances and continues; the single-fit functions raise `ValueError`.

### Decision 3: Immutable configuration and diagnostic data structures

Add three frozen dataclasses (in `src/py_covx/ht/_solver_config.py` or `src/py_covx/ht/fit.py`, re-exported from `py_covx.ht` and `py_covx`):

1. **`HTSolverConfig`** (frozen dataclass, analogous to `GPSolverConfig`):
   - `nr_mode: Literal["robust", "legacy_damped"] = "robust"`
   - `gtol: float = 1e-6`, `xtol: float = 1e-8`, `ftol: float = 1e-10` (`xtol`/`ftol` never override `gtol`)
   - `nr_maxiter: int = 1000`, `max_backtracks: int = 30`, `armijo_c1: float = 1e-4`, `pd_tol: float = 1e-10`
   - `nr_tol: float = 1e-2`, `dlt0_alphamu: float = 0.2`, `dlt0_betasigma: float = 0.01` (used only when `nr_mode="legacy_damped"`)
   - `nm_maxiter: int | None = None`, `nm_xatol: float = 1e-4`, `nm_fatol: float = 1e-5` (per SciPy run; robust mode restarts, see the Nelder–Mead note below). `None` means `max(5000, 20 * n**3)` for `n` parameters in robust mode and 5000 in legacy mode
   - `cv_require_success: bool = True`
   - Classmethod `HTSolverConfig.legacy_v011()` returning `HTSolverConfig(nr_mode="legacy_damped", nr_tol=1e-2, dlt0_alphamu=0.2, dlt0_betasigma=0.01, nr_maxiter=1000, cv_require_success=False)`.
   - Strict `__post_init__` validation (finite floats, positive ints/tolerances, no bools as ints/floats, known `nr_mode`, mapping validation rejecting unknown keys).

2. **`HTFitDiagnostic`** (frozen dataclass):
   - Provenance: `algo`, `scale_convention`, `penalty_form`, `nr_mode`, `lam`, `delta`, `n_exc`, `tolerances: dict[str, Any]`
   - Acceptance & consistency flags: `ok`, `raw_success`, `stationarity_ok`, `domain_ok`, `objective_gradient_consistent`
   - Numerical state: `nll`, `pnll`, `merit_obj`, `kkt_residual`, `grad_inf_norm`, `final_step_norm`
   - Effort & edge telemetry: `nit`, `nfev`, `ngev`, `backtrack_count`, `non_pd_count`, `at_bounds: tuple[str, ...]`, `failure_reasons: tuple[str, ...]`
   - Terminal parameters preserved even when quarantined: `alpha_term: tuple[float, ...]`, `beta_term: float`, `mu_term: float`, `sigma_term: float`

3. **`HTCVDiagnostic`** (frozen dataclass):
   - `lambda_grid: tuple[float, ...]`, `selected_lambda: float`, `lack_of_fit: tuple[float, ...]`
   - `n_folds: int`, `n_usable_folds: int`, `fold_solves: int`, `fold_failed_selected: int`, `fold_failed_other: int`
   - `scale_convention: HTScaleConvention`, `status: str` (`"ok"`, `"singleton_grid"`, `"partial_fold_failures"`, `"all_failed"`, `"no_usable_folds"`, `"reused_from_replicate_0"`, `"no_reusable_cv_penalty"`), `reused_from_replicate: int | None = None`

**`fit_native` dict additions & `HTConditional` properties:**
- Retain all existing v0.1.1 keys (`Alp`, `Bet`, `Mu`, `Sig`, `Rsd`, `RsdInd`, `Thr`, `NEP`, `A`, `X`, `Y`, `exc_mask`, `OptSmth`, `CVLackOfFit`, `LambdaGrid`, `Algo`).
- Add `ScaleConvention`, `PenaltyForm`, `SolverConfig`, `FinalOk`, `SolveOk`, `NLL`, `PNLL`, `KKTResidual`, `FitDiagnostics`, `CVDiagnostics`, `ReplicateFailureReasons`.
- Expose read-only properties on `HTConditional`: `solve_ok`, `final_ok`, `nll`, `pnll`, `fit_diagnostics`, `cv_diagnostics`, `replicate_failure_reasons` (plus constructor attributes `scale_convention` and `ht_solver_options`).

**Nelder–Mead at the bounds (added after the Neon review):**
- *Fault.* The likelihood is infinite outside the box, and SciPy did not know the bounds. A simplex next to a bound shrank against that wall and SciPy called it a success. In our checks 251 of 571 fits with $\alpha$ at its limit and 228 of 628 with $\beta$ at its limit were accepted without being at a minimum, by up to 1140 in the objective.
- *Remedy in robust mode* (`_nm_restarted`): pass the box to SciPy as `bounds`, then restart from the best point with new simplexes until two in a row lower the objective by at most `nm_fatol`. The first has a corner at the best point. The second lies 0.1 inside every bound. The start is clamped into the box, so a `beta_range` that excludes 0 works.
- *Alternatives measured* on the same problems: bounds alone still left gaps above $10^{-3}$ in 18 of 60 $\alpha$ cases; bounds plus a restart at the best point left 13 of 891, because a simplex with a corner on a face can shrink back onto it; adding the inside simplex left 1 of 891. A limit on `kkt_residual` was rejected: good fits that stop just short of a bound have large raw gradients there, so no value separates good from bad.
- *Iteration limit.* At $\beta = 1$ only $\alpha + \mu$ is identified and the simplex can drift along a flat line, so `nm_xatol` may never be met. A run that ends at `nm_maxiter` counts only if its simplex values agree within `nm_fatol`; otherwise the fit fails with `"maxiter_exceeded"`. More than 30 restarts fail with `"restarts_exceeded"`.
- *Legacy.* `nr_mode="legacy_damped"` keeps the single unbounded run, so the frozen Nelder–Mead results still match bit for bit. `nr_mode` already set the publishing rules for both algorithms, so no new option was added.
- *Cost.* About two to three times the likelihood evaluations.

**The flat line at $\beta = 1$ (added after the Fable review):**
- *Fault.* At $\beta = 1$ the mean is $(\alpha + \mu)x$. Adding $t$ to every $\alpha_k$ and subtracting it from $\mu$ changes neither the likelihood nor the centred penalty, so the best fits with $\beta = 1$ form a line. The slope $\partial\mathrm{NLL}/\partial\beta$ is linear in $\mu$ along it. One point can meet the projected-gradient test while another has descent into the box. Both algorithms stopped at such points and reported success. An earlier version of this design called them local minima. They are not: the profile likelihood falls away from them.
- *Remedy in robust mode* (`_beta_one_descent`, used by both algorithms). When a fit is about to be accepted with $\beta$ within $10^{-3}$ of 1, move along the line to each end, where an $\alpha$ meets `alpha_limit`, and try 21 steps in $\beta$ from 0.1 down to $10^{-7}$. The two ends are enough because the slope is linear. If a trial lowers the objective, the solver continues from there, under the same limits and acceptance tests. If none does, $\beta = 1$ is kept.
- *Why the objective and not the gradient.* Nelder–Mead also covers $\delta \le 1$ and the doubled scale, which have no gradient test here. One test serves every case.
- *Bins without data* do not limit the line, since their $\alpha$ is arbitrary without a penalty. It is clipped to the box.
- *Ridge penalty.* It changes along the line, so the search leaves it out, and the new solution is kept only if the full merit is lower.
- *Failure.* A solve that leaves $\beta = 1$ and then stops short fails with the usual reasons.
- *Evidence.* On the review's own problems, compared with an exact profile search: Newton–Raphson 14 of 1,500 above the optimum before and 0 after; Nelder–Mead 14 of 800 before and 0 after.

**Nelder–Mead iteration limit (added after the Fable review):**
- *Fault.* The limit was 5000 iterations for every size. One capped fold makes strict cross-validation withhold the model, and 15 of 60 random 4-, 8- and 12-bin models were withheld for this reason alone.
- *Remedy.* `nm_maxiter=None` gives $\max(5000, 20 n^3)$ in robust mode, where $n$ is the number of bins plus three. An explicit number is used as given. The limit that applied is recorded in `tolerances`.
- *Result and cost.* All 60 models were then accepted. The median time per model did not change (22 s against 23 s), the total rose by 26%, and the slowest rose from 80 s to 200 s. Newton–Raphson takes under a second.
- *Choice of rule.* With no limit, the longest run per fit had a 99th percentile of about $6n^3$ at 8 and 12 bins and $16n^3$ at 16. A limit costs time only in fits that need it.
- *Rejected.* Scoring capped folds would weaken the strict rule. SciPy's own default of $200n$ is below 5000 for these sizes.

**Penalty validation (added after the Neon review):** `lam` must be finite and non-negative, and `lambda_grid` must also have at least one value. This is checked by the likelihood, the single-fit functions, `_select_lambda_cv`, `fit_native`, `HTConditional`, `HTConditional.from_timeseries`, `HTConditional.fit_marginals` and `paired_marginals`, before any fitting. A grid may be in any order, as in v0.1.1. An unusable grid from the `cv` mapping, such as `nSmth=0`, is rejected too.

### Decision 4: Public vs low-level defaults and compatibility matrix

| Entry point | `algo` default | `lam` default | `penalty_form` default | `scale_convention` default | `ht_solver_options` / NR mode default |
| --- | --- | --- | --- | --- | --- |
| `HTConditional(...)` | `"newton-raphson"` | `None` (CV) | `"centred"` | `"single_power"` | `HTSolverConfig()` (`nr_mode="robust"`, `cv_require_success=True`) |
| `HTConditional.from_timeseries(...)` | `"newton-raphson"` | `None` (CV) | `"centred"` | `"single_power"` | `HTSolverConfig()` (`nr_mode="robust"`, `cv_require_success=True`) |
| `fit_native(...)` | `"nelder-mead"` | `0.0` (fixed) | `"centred"` | `"single_power"` | `HTSolverConfig()` (`nr_mode="robust"`, `cv_require_success=True`) |
| `_fit_one_bootstrap(...)` | `"nelder-mead"` | `0.0` | `"centred"` | `"single_power"` | `HTSolverConfig()` (`nr_mode="robust"`) |
| `_fit_one_newton_raphson(...)` | N/A | `0.0` | `"centred"` | `"single_power"` | `nr_mode="robust"` |
| `_fit_one_nelder_mead(...)` | N/A | `0.0` | N/A (centred) | `"single_power"` | `maxiter=max(5000, 20 n^3), xatol=1e-4, fatol=1e-5` |
| `_ht_pnll_packed(...)` | N/A | `0.0` | N/A (centred) | `"single_power"` | N/A |

**Explicit legacy reproduction recipes:**
- Exact v0.1.1 public `HTConditional` (centred NR + legacy $q=2$ CV/reporting + legacy NR stopping):
  ```python
  HTConditional(
      mrg_x, mrg_y,
      scale_convention="legacy_doubled",
      ht_solver_options=HTSolverConfig.legacy_v011(),
  )
  ```
- Exact MATLAB/Octave NR parity (ridge gradient + legacy $q=2$ CV/reporting + legacy NR stopping):
  ```python
  HTConditional(
      mrg_x, mrg_y,
      penalty_form="ridge",
      scale_convention="legacy_doubled",
      ht_solver_options=HTSolverConfig.legacy_v011(),
  )
  ```
- Exact v0.1.1 Nelder–Mead (fixed $\lambda$ or CV):
  ```python
  HTConditional(
      mrg_x, mrg_y,
      algo="nelder-mead",
      scale_convention="legacy_doubled",
      ht_solver_options=HTSolverConfig.legacy_v011(),
  )
  ```

### Decision 5: CV edge-case semantics, paired `RsdInd` quarantine, cache invalidation, and downstream fail-fast

Paralleling `PPCMarginal`'s non-legacy contract (`marginal.py:648-683`) and resolving `fit.py:788-841, 956-993` and `conditional.py:378-386, 772-780`:

- **Strict CV gating (`nr_mode="robust"`, `cv_require_success=True`, default)**:
  - Each fold fit must satisfy `fit["success"]`, finite `fit["nll"]`, and finite parameters; otherwise `lof[i_cv, il] = np.inf` and fold failure counters increment.
  - **Failed unselected candidates**: if a finite winner exists (`fold_failed_selected == 0`) while `fold_failed_other > 0`, `HTCVDiagnostic.status = "partial_fold_failures"`, `SolveOk[i_bt] = False`, and `"cv_failed_other"` is added to `ReplicateFailureReasons[i_bt]` (matching `PPCMarginal.solve_ok`: a failed candidate participated in `argmin`, so selection is not proven).
  - **All-failed grid**: if no candidate has finite summed LoF, `status = "all_failed"`, `selected_lambda = np.nan`, `SolveOk[i_bt] = False`, `"cv_failed_selected"` recorded.
  - **No usable folds (`any_scored == False`, `fit.py:830-835`)**: `n_usable_folds = 0`, `status = "no_usable_folds"`, `selected_lambda = np.nan` (no silent fallback to `lambda_grid.max()`), `SolveOk[i_bt] = False`, `"no_usable_folds"` recorded.
- **`cv_mode="once"` reuse (`fit.py:956-972`)**:
  - In robust mode, CV runs ONLY on replicate 0—never silently re-run on replicate `i_bt >= 1` when `not np.isfinite(opt_smth[0])`.
  - If `opt_smth[0]` is non-finite: replicates `i_bt >= 1` skip final fitting, set `OptSmth[i_bt] = np.nan`, `FinalOk[i_bt] = False`, `SolveOk[i_bt] = False`, `CVDiagnostics[i_bt]` with `status="no_reusable_cv_penalty", reused_from_replicate=0`, `ReplicateFailureReasons[i_bt] = ("no_reusable_cv_penalty",)`, and quarantine outputs.
  - If `opt_smth[0]` is finite with `fold_failed_other > 0` (under `cv_require_success=True`): replicates `i_bt >= 1` reuse `opt_smth[0]`, run the final fit for diagnostic visibility, copy replicate 0's CV failure counts with `status="reused_from_replicate_0", reused_from_replicate=0`, inherit `"cv_failed_other"`, and quarantine (`SolveOk[i_bt] = False`).
- **Relaxed CV gating (`nr_mode="robust"`, `cv_require_success=False`)**:
  - Relaxes ONLY CV fold gating: unconverged fold fits with finite `nll` and finite parameters are still scored on the held-out fold, and `fold_failed_selected` / `fold_failed_other` do NOT invalidate `SolveOk` as long as a finite `selected_lambda` is obtained (counts remain recorded in `HTCVDiagnostic` for audit).
  - Final per-replicate fits still enforce robust KKT convergence, quarantine on `not FinalOk[i_bt]` (or non-finite `selected_lambda` from `"all_failed"` / `"no_usable_folds"`), and fail-fast downstream checks.
- **Paired `Rsd` / `RsdInd` quarantine (`fit.py:992-993`)**:
  - When `not SolveOk[i_bt]` in robust mode, quarantine public outputs in lockstep: `Alp[:, 0, i_bt] = nan`, `Bet[0, 0, i_bt] = nan`, `Mu[0, 0, i_bt] = nan`, `Sig[0, 0, i_bt] = nan`, `Rsd[i_bt] = np.array([], dtype=float)`, AND `RsdInd[i_bt] = np.array([], dtype=int)` (preserving `Rsd[i_bt].shape == RsdInd[i_bt].shape == (0,)`), while retaining terminal coordinates inside `FitDiagnostics[i_bt]`.
  - In legacy mode (`nr_mode="legacy_damped"`): preserve v0.1.1's `fit.py:830-835, 960` fallback/reuse and non-quarantining behavior while still populating diagnostic fields.
- **Cached contour invalidation and pre-cache fail-fast (`conditional.py:378-386`, `772-780`, `plots.py:345-355`)**:
  - Initialize `self._last_contour: HTDnsContourResult | None = None` in `HTConditional.__init__` (not only in `from_timeseries`) and reset `self._last_contour = None` on every call to `.fit()` / `.fit_ht()` so a refit never exposes a stale contour from an earlier fit.
  - **Extended after the Neon review.** Clearing only the contour left the old parameters readable, and usable for new predictions, after a refit that raised or after new marginals. Now `.fit()`, `.fit_ht()` and `.fit_marginals()` first clear all conditional state (`_clear_fit`), before any validation or fitting. If one raises, the model is unfitted.
  - `.fit_marginals()` can fail between its two sides. With the same seed and `n_boot`, the half-new pair would pass every pairing check, so the model refuses `.fit()`, predictions and marginal return values until `.fit_marginals()` succeeds. Options it rejects before touching a marginal clear only the conditional fit.
  - The marginals are public and can be refitted directly. The model keeps references to the marginal arrays that the fit used (`PPCMarginal.fit` always makes new ones) and compares them before every result, cached or fresh. A change raises `RuntimeError`, and `last_contour` is `None`. `htdns_contour` applies the same check to the marginals passed to it. Editing those arrays in place is not detected.
  - `.fit()` now makes the pairing checks that only `.fit_ht()` made.
  - Add a shared robust-mode `SolveOk` guard invoked in `simulate_is`, `_lock_points_native`, `HTConditional.contour`, `HTConditional.design_conditions` (BEFORE checking or reusing `self.last_contour`), `HTConditional.associated_value`, and `plot_contours_with_peaks` (BEFORE reusing `ht.last_contour`), raising `ValueError` naming the failed replicate indices and `ReplicateFailureReasons`.

### Decision 6: Independent numerical verification architecture and CI wiring

1. **Gaussian ($\delta=2$) unpenalised ($\lambda=0$) box-constrained 1-D profile-likelihood oracle**:
   Restricted strictly to $\delta = 2$ and $\lambda = 0$. Dividing $Y_i = \alpha_{a_i} X_i + \mu X_i^\beta + \sigma X_i^\beta Z_i$ by $X_i^\beta$ gives $\tilde{y}_i(\beta) = Y_i X_i^{-\beta} = \alpha_{a_i} X_i^{1-\beta} + \mu + \sigma Z_i$. For each fixed $\beta \in [\beta_{\min}, \beta_{\max}]$:
   - Solve the **box-constrained linear least squares** problem (`scipy.optimize.lsq_linear` with bounds `alpha_limit` on $\alpha$ and $(-\infty, +\infty)$ on $\mu$) for $(\hat\alpha(\beta), \hat\mu(\beta))$ and $\hat\sigma^2(\beta) = \frac{1}{n}\mathrm{RSS}(\beta)$.
   - Evaluate the exact $Y$-scale 1-D profile NLL **including the Jacobian scale term $+\beta \sum_{i=1}^n \log x_i$**:
     $$\mathrm{NLL}_{\mathrm{prof}}(\beta) = \frac{n}{2}\bigl(\log(2\pi) + 1 + \log\hat\sigma^2(\beta)\bigr) + \beta \sum_{i=1}^n \log x_i.$$
   - Minimise $\mathrm{NLL}_{\mathrm{prof}}(\beta)$ over a dense grid plus bounded interior refinement (`scipy.optimize.minimize_scalar(..., method="bounded")`) **AND explicit endpoint evaluations at $\beta = \beta_{\min}$ and $\beta = \beta_{\max}$**, taking the minimum across interior and endpoints.
   - **Rank-deficiency at $\beta = 1$**: At $\beta = 1$, $x_i^{1-\beta} = 1$ makes the $\alpha$ columns and $\mu$ column collinear (only $\alpha_k + \mu$ is identified). Use a rank-safe constrained solver and assert identifiable quantities only: NLL, $\beta$, $\sigma$, combined slope $\alpha_k + \mu$, conditional mean/scale predictions $(\hat\alpha_k + \hat\mu)x$ and $\hat\sigma x$, and standardised residuals.
2. **Central finite-difference checks**: Differentiate `_ht_pnll_packed(..., scale_convention="single_power")` for smooth $\delta > 1$ (testing $\delta = 2.0$ and $1 < \delta < 2$) across $(\alpha, \beta, \mu, \log\sigma)$ at $\beta > 0$, $\beta < 0$, and $\beta = 0$ with nonzero $\mu$ ($\lambda = 0$ and $\lambda > 0$ centred), matching `p[-1] = log_sigma` differences to $\sigma G_\sigma$; separately verify the $q = 2$ $\beta$-derivative contrast at $\beta = 0$.
3. **Pre-edit frozen v0.1.1 baseline fixtures**: Before editing any file under `src/`, run the unmodified v0.1.1 checkout to capture and freeze deterministic reference outputs for `reference/inputs/paired.csv` covering centred NR+CV, ridge NR+CV, Nelder–Mead fixed $\lambda = 1.0$, **Nelder–Mead with CV (`algo="nelder-mead", lam=None`, absent from `reference/harness.py:378-382`)**, and the five single-bin false-success fixtures.
4. **End-to-end regressions and CI integration**: Test the five single-bin false-success cases, fixed-$\lambda$ NR scale invariance vs. NM/CV refit changes, all CV edge cases (`partial_fold_failures`, `all_failed`, `no_usable_folds`, `cv_mode="once"`, `cv_require_success=False`), paired `Rsd`/`RsdInd` quarantine, refit contour cache invalidation and pre-cache `design_conditions` guard, residual round-trips, tail quantiles (Gaussian/empirical p95), HTDns contours/lock points, and wire `pytest` execution over `tests/` into `.github/workflows/ci.yml` (lines 51–58, installing `pytest` only in the CI test step, never in `pyproject.toml` runtime dependencies).

### Decision 7: Licensing, notices, packaging preservation, and deferred versioning

- Keep `LICENSE`, `LICENSE-ColorBrewer.txt`, `NOTICE.md`, and `pyproject.toml` license metadata untouched.
- Any modified ported file in `src/py_covx/ht/` keeps its existing Shell Global Solutions International B.V. copyright header, Alex Gray SPDX lines, and covXtreme commit provenance, updating only the brief `# Changes:` summary line where appropriate.
- Any newly created purely original Python file carries `# SPDX-FileCopyrightText: 2026 Alex Gray` and `# SPDX-License-Identifier: Apache-2.0`.
- **Defer version changes**: Do not edit `project.version` in `pyproject.toml`, create tags, or publish releases as part of this change; version bumping and release cutting are handled in a separate release step after implementation review.

## Risks / Trade-offs

- **[Risk] Changing default scale convention and NR convergence changes numerical outputs relative to v0.1.1** → Mitigation: Document v0.1.1 behavior immediately, freeze pre-edit v0.1.1 legacy parity fixtures (including NM CV) before touching `src/`, provide explicit composable `scale_convention="legacy_doubled"` and `HTSolverConfig.legacy_v011()`, and defer version/release decisions until baselines are revalidated.
- **[Risk] Strict replicate quarantine and `fold_failed_other > 0` gating in robust mode may cause previously silent poor fits on very sparse bins to fail fast** → Mitigation: Surface clear `ReplicateFailureReasons`, `FitDiagnostics`, and `CVDiagnostics` (paralleling `PPCMarginal.solve_ok`), support explicit `cv_require_success=False` relaxed CV gating when appropriate, and keep explicit legacy mode available for archival reproduction.
- **[Risk] Nelder–Mead (`algo="nelder-mead"`) does not use gradients and may stop short of tight KKT tolerance on flat ridges (and has no $q=1$ KKT under `legacy_doubled`)** → Mitigation: Report `kkt_residual` informatively for single-power NM, set `kkt_residual=NaN` for `legacy_doubled` NM, gate NM `ok` on bounded runs whose restarts no longer improve (see Decision 3), `domain_ok`, and finite canonical NLL, and keep `algo="newton-raphson"` as the public default.
- **[Risk] `reference/harness.py` `case_api` and `case_paired_ht` serialize `py_covx.__all__`, `HTConditional` signatures, and `ht._raw` keys verbatim** → Mitigation: Plan explicit revalidation and baseline updates to `reference/harness.py`, `reference/expected.json`, `reference/manifest.json`, `examples/paired_example.py`, `examples/README.md`, and `.github/check_install.py` after verifying frozen v0.1.1 legacy parity.
- **[Risk] Non-Gaussian smooth $1 < \delta < 2$ low-level calls use Gaussian expected Fisher matrices as preconditioners** → Mitigation: Use numerically stable `sign(r) * |r|^(delta - 1)` gradient evaluation, verify projected Armijo decrease directly on exact general-$\delta$ $\Phi_{\mathrm{NR}}$, reject nonsmooth $\delta \le 1$ in robust NR with `ValueError`, and document the $\delta = 2$ Fisher scope clearly.

- **[Risk] A ridge penalty can give the merit two separate minima**, one at $\beta = 1$ and one inside, because it favours small $\alpha$ while the flat line does not → Mitigation: the check at $\beta = 1$ starts a second solve and keeps the better result. A fit that ends inside is not checked against $\beta = 1$: 3 of 1,028 random ridge fits stayed 0.002 to 0.21 above the better minimum. `penalty_form="centred"` is the default and showed none.
- **[Risk] The Nelder–Mead limit does not cover every size.** With very uneven data, about 2% of 16-bin and 4% of 24-bin fits needed more than $20 n^3$ iterations → Mitigation: they fail with `"maxiter_exceeded"`; the docs point to Newton–Raphson, or to a larger `nm_maxiter`.
- **[Risk] For $\delta \le 1$ the likelihood has a kink or cusp at every zero residual**, so Nelder–Mead can stop above the best fit (7 of 168 random fits with $\delta \in \{0.9, 1, 1.5\}$, all with $\delta \le 1$, by up to 0.13) → Mitigation: `HTConditional` always uses $\delta = 2$.
- **[Risk] Newton–Raphson fails often for $\delta \le 1.2$** (about 9% of random fits at 1.2 and 80% at 1.05) → Mitigation: these are reported as failures, never as success. Only the low-level functions take `delta`; use `algo="nelder-mead"` there.

## Migration Plan

1. **Pre-edit baseline capture**: Before editing any package source file, capture and freeze deterministic v0.1.1 outputs (centred NR+CV, ridge NR+CV, NM fixed $\lambda=1.0$, NM with CV, and five single-bin fits) into a legacy regression fixture.
2. **Immediate v0.1.1 disclosure (documentation)**: Document the two v0.1.1 H&T behaviors (doubled-exponent scalar likelihood in NM/NR-reporting/CV and fixed-damping NR early stopping) in `README.md` and `examples/README.md` ("Differences from MATLAB covXtreme" and "Defaults and assumptions").
3. **No parameter rescaling / no silent overwrites**: Do **not** convert stored v0.1.1 $\beta$ values by doubling them ($2\beta$ is mathematically incompatible when $\mu \neq 0$ or near bounds and leaves residuals inconsistent) and do **not** silently overwrite published v0.1.1 study results. Analysts migrating existing studies must refit from source data under the new defaults and compare against explicit legacy reproduction (`scale_convention="legacy_doubled"`, `ht_solver_options=HTSolverConfig.legacy_v011()`).
4. **Baseline revalidation and CI integration (version bump deferred)**:
   - Verify the frozen v0.1.1 legacy parity test passes under explicit legacy options before regenerating baselines.
   - Re-run and revalidate CV selection, bootstrap ensembles, tail quantiles, lock points, HTDns contours, `examples/paired_example.py`, and `.github/check_install.py` under the new defaults (`single_power` + `robust` NR).
   - Regenerate `reference/expected.json` and update `reference/manifest.json` hashes in the pinned baseline environment, and verify `python -I reference/harness.py compare` passes cleanly.
   - Wire `pytest` into `.github/workflows/ci.yml` and verify `LICENSE`, `LICENSE-ColorBrewer.txt`, `NOTICE.md`, `twine check --strict`, and `.github/check_release.py dist` pass. Defer `pyproject.toml` version bumping and release tagging to a separate release step.
