# Spec Delta

## Purpose

Defines robust Newton–Raphson step acceptance, projected-gradient KKT convergence criteria, elimination of damping-induced and skipped-block false success, cross-validation convergence gating, structured per-fit and per-replicate diagnostics, cache invalidation and downstream fail-fast guards, public and low-level solver defaults, and explicit legacy v0.1.1 stopping reproduction.

## ADDED Requirements

### Requirement: Stationarity-verified Newton-Raphson convergence
In default robust mode (`nr_mode="robust"`), Newton–Raphson MUST require smooth $\delta > 1$ and declare convergence (`success=True`) only when parameters are finite and in domain, the merit objective and gradient are finite, and the final recomputed normalized projected-gradient KKT residual is at or below `gtol`.

#### Scenario: One cancellation-safe gradient scale
- **WHEN** the projected-gradient KKT residual is computed, for stopping or for the recorded diagnostic
- **THEN** it MUST be the largest projected-gradient component divided by $\max(1, n_{\mathrm{exc}}, |\Phi_{\mathrm{NR}}|)$

#### Scenario: Summed loss near zero does not fail an accurate fit
- **WHEN** a well-conditioned dataset has a merit $\Phi_{\mathrm{NR}}$ near zero because its per-point terms cancel (such as $n = 3000$ in one bin, or CV folds of a four-bin $n = 1200$ dataset)
- **THEN** robust NR MUST report `success=True` at the point that matches the profile-likelihood oracle, and strict CV gating MUST NOT withhold the model
- **AND** accepted fits MUST remain within $10^{-5}$ of the merit reached with a much smaller `gtol`

#### Scenario: Non-finite gradient is an explicit failure
- **WHEN** the gradient is not finite at the start or after any sweep while the merit is finite
- **THEN** the fit MUST report `success=False` with `"nonfinite_gradient"` in `failure_reasons`

#### Scenario: Zero residual keeps the joint Newton step usable for 1 < delta < 2
- **WHEN** a residual is exactly zero and $1 < \delta < 2$, where the exact curvature is infinite
- **THEN** the Hessian used for the joint step MUST be finite, while step acceptance still uses the exact merit and gradient

#### Scenario: Small damped step with nonzero gradient does not trigger false success
- **WHEN** a single-bin or multi-bin H&T dataset (including datasets where v0.1.1 NR previously exited after one sweep near $\beta \approx 0$ despite a large $\beta$ gradient) is fitted with default robust NR
- **THEN** the solver MUST NOT terminate with `success=True` while the normalized projected-gradient KKT residual exceeds `gtol`
- **AND** it MUST continue iterating until reaching a KKT-stationary point matching the independent Gaussian unpenalised 1-D profile-likelihood oracle (for $\delta = 2, \lambda = 0$) within tolerance

#### Scenario: Boundary optimum satisfies projected KKT conditions
- **WHEN** the true or sample-constrained MLE lies on an active parameter bound (`alpha_limit` or `beta_range`, such as $\beta = -0.5$ or $\beta = 1.0$)
- **THEN** robust NR MUST evaluate projected KKT stationarity at active bounds rather than requiring an unconstrained zero gradient
- **AND** it MUST report `success=True`, `kkt_residual <= gtol`, and record the active bound identifier in `at_bounds`

#### Scenario: Descent from the flat line at beta = 1 is followed
- **WHEN** robust NR or robust Nelder–Mead is about to accept a point at $\beta = 1$, where shifting every $\alpha_k$ by $t$ and $\mu$ by $-t$ leaves the likelihood unchanged, and another feasible point on that line has descent into the box
- **THEN** the solver MUST continue from a feasible point with a lower objective, and MUST report failure with its usual reasons if it then stops short
- **AND** when no point on the line has descent, it MUST keep $\beta = 1$ and report success

#### Scenario: Final KKT recomputation at loop exit governs convergence status
- **WHEN** robust NR completes parameter updates on the final sweep `nr_maxiter` or breaks early from the sweep loop
- **THEN** the solver MUST recompute the full-vector projected KKT residual, `grad_inf_norm`, `merit_obj`, `domain_ok`, and `at_bounds` on the terminal iterate before deciding `success`
- **AND** reaching `kkt_residual <= gtol` on sweep `nr_maxiter` MUST report `success=True`, whereas exhausting `nr_maxiter` or stalling with `kkt_residual > gtol` MUST report `success=False` with `"maxiter_exceeded"`, `"line_search_failed"`, or `"nonzero_gradient_at_stop"`

#### Scenario: Nonsmooth delta <= 1 is rejected in robust Newton-Raphson
- **WHEN** a caller invokes `algo="newton-raphson"` under `nr_mode="robust"` with residual shape $\delta \le 1$
- **THEN** the fitter MUST raise `ValueError` because smooth gradient and KKT stationarity are undefined at zero residuals for $\delta \le 1$

### Requirement: Feasible start, monotonic projected backtracking, and non-PD Hessian safety
In robust mode, Newton–Raphson MUST construct a strictly feasible finite starting point, accept only projected steps with negative projected slope and actual merit decrease (with free-coordinate fallback when bounds block a Newton step), and MUST NEVER declare convergence from skipped non-PD Hessian blocks.

#### Scenario: Feasible starting point is enforced before iteration
- **WHEN** robust NR starts on a problem whose `beta_range` excludes $0$ or whose unconstrained LSQ start approaches domain bounds
- **THEN** the starting point MUST be clamped into `alpha_limit` and `beta_range` with finite $\sigma > 0$, finite merit $\Phi_{\mathrm{NR}}$, and finite gradient before sweep 1
- **AND** if no feasible finite start can be formed, the fit MUST fail immediately with `"infeasible_start"` in `failure_reasons`

#### Scenario: Projected backtracking requires negative projected slope, actual decrease, and free-coordinate fallback
- **WHEN** a block Newton step is projected onto box bounds during robust NR
- **THEN** a candidate step $\Delta p_b = p_{\mathrm{cand}} - p_b$ MUST be accepted only if $\langle G_b, \Delta p_b \rangle < 0$, $\Phi_{\mathrm{NR}}(p_{\mathrm{cand}}) < \Phi_{\mathrm{NR}}(p)$, and projected Armijo decrease holds
- **AND** if active bounds block the Newton step ($\Delta p_b = 0$ or $\langle G_b, \Delta p_b \rangle \ge 0$ or backtracking fails) while free coordinates remain non-stationary, the solver MUST fall back to a free-coordinate reduced-Newton or projected steepest-descent step with projected backtracking

#### Scenario: Skipped non-PD Hessian blocks cannot produce zero-movement false success
- **WHEN** one or both Newton blocks encounter a non-positive-definite or singular expected Fisher Hessian during an iteration
- **THEN** the solver MUST NOT treat zero parameter movement on that sweep as convergence
- **AND** it MUST apply positive-definite diagonal regularization to form a verified descent step or terminate with `success=False` and `"non_pd_hessian"` recorded in `failure_reasons`

#### Scenario: Merit objective matches active penalty form for both centred and ridge penalties
- **WHEN** robust NR runs with `penalty_form="centred"` or `penalty_form="ridge"` and $\lambda > 0$ on non-stationary $\alpha$ (`n_alpha > 1`)
- **THEN** internal step acceptance and KKT checks MUST use the exact $q=1$ gradient and merit objective corresponding to the selected `penalty_form`
- **AND** the converged parameters MUST satisfy `kkt_residual <= gtol` for that estimating equation

### Requirement: Bounded and restarted Nelder-Mead in robust mode
In robust mode, `algo="nelder-mead"` MUST give the parameter box to the optimiser and MUST NOT accept a point until restarts with new simplexes, including one placed inside every bound, no longer lower the objective by more than `nm_fatol`. In legacy mode it MUST keep the single unbounded v0.1.1 run.

#### Scenario: Optimum at a bound is reached
- **WHEN** the optimum lies at an `alpha_limit` or `beta_range` bound and a single unbounded run would shrink against the bound and report success above the minimum
- **THEN** robust Nelder–Mead MUST reach the same penalised objective as robust NR within optimisation tolerance on the regression cases

#### Scenario: Unsettled Nelder-Mead is not accepted
- **WHEN** a run ends at `nm_maxiter` with simplex values further apart than `nm_fatol`, or restarts still improve at the restart limit, or the box is empty
- **THEN** the fit MUST report `success=False` with `"maxiter_exceeded"`, `"restarts_exceeded"` or `"infeasible_start"`

#### Scenario: Iteration limit follows the number of parameters
- **WHEN** `nm_maxiter` is `None` in robust mode with $n$ fitted parameters
- **THEN** each run MUST be limited to $\max(5000, 20n^3)$ iterations, and the limit used MUST be recorded in `tolerances`
- **AND** an explicit `nm_maxiter` MUST be used unchanged, and legacy mode MUST default to 5000

#### Scenario: Legacy Nelder-Mead is unchanged
- **WHEN** `nr_mode="legacy_damped"` is selected with `algo="nelder-mead"`
- **THEN** exactly one SciPy run without bounds MUST be made and the frozen v0.1.1 results MUST be reproduced

### Requirement: Cross-validation fold convergence gating and edge-case semantics
When cross-validation selects $\lambda$ under robust mode, fold convergence gating (`cv_require_success=True` default), failed unselected candidates, zero usable folds, `cv_mode="once"` reuse, and explicit relaxed gating (`cv_require_success=False`) MUST follow deterministic, auditable rules.

#### Scenario: Unconverged CV fold is penalised with infinite lack-of-fit
- **WHEN** a training fold fit for candidate $\lambda$ returns `success=False` while `cv_require_success=True`
- **THEN** CV MUST assign `lack_of_fit = +inf` for that `(fold, lambda)` pair and increment the fold failure counter in `HTCVDiagnostic`
- **AND** CV MUST NOT score the unconverged fold parameters on the held-out subset

#### Scenario: Failed unselected CV candidate invalidates replicate proof under strict gating
- **WHEN** at least one unselected candidate $\lambda$ has a failed fold (`fold_failed_other > 0`) while another candidate has finite lack-of-fit (`fold_failed_selected == 0`) under robust mode with `cv_require_success=True`
- **THEN** `HTCVDiagnostic` MUST record `status="partial_fold_failures"` and `fold_failed_other > 0`
- **AND** `SolveOk` for that replicate MUST be `False` with `"cv_failed_other"` recorded in `ReplicateFailureReasons`

#### Scenario: All-failed or zero-usable-fold CV quarantines replicate in robust mode
- **WHEN** no candidate $\lambda$ has a finite summed lack-of-fit after the active fold gating is applied (`status="all_failed"`) or no fold has both non-empty training and prediction subsets (`n_usable_folds == 0`, `status="no_usable_folds"`) under robust mode
- **THEN** `HTCVDiagnostic.selected_lambda` MUST be `NaN` (no silent fallback to `lambda_grid.max()`)
- **AND** the replicate MUST be quarantined with `SolveOk=False` and `"cv_failed_selected"` or `"no_usable_folds"` recorded in `ReplicateFailureReasons`

#### Scenario: Once-mode CV reuse propagates replicate-0 failures without silent re-running
- **WHEN** `cv_mode="once"` runs in robust mode and replicate 0 CV fails to produce a finite reusable $\lambda$ (or, under strict gating with `cv_require_success=True`, produces a finite $\lambda$ with `fold_failed_other > 0`)
- **THEN** replicates `i_bt >= 1` MUST NOT silently re-run CV
- **AND** when `opt_smth[0]` is non-finite, replicates `i_bt >= 1` MUST be quarantined with `status="no_reusable_cv_penalty"` and `"no_reusable_cv_penalty"` in `ReplicateFailureReasons`; when `opt_smth[0]` is finite with `fold_failed_other > 0` and `cv_require_success=True`, replicates `i_bt >= 1` MUST reuse `opt_smth[0]` while inheriting `SolveOk=False` and `"cv_failed_other"`
- **AND** under relaxed gating (`cv_require_success=False`) a finite `opt_smth[0]` MUST be reused without the recorded fold failures invalidating `SolveOk` on any replicate

#### Scenario: Relaxed CV gating scores finite unconverged folds while keeping robust final-fit checks
- **WHEN** a caller explicitly configures `HTSolverConfig(nr_mode="robust", cv_require_success=False)`
- **THEN** CV MUST score any training fold with finite `nll` and finite parameters regardless of `fit["success"]` while still recording fold failure counts in `HTCVDiagnostic`
- **AND** final per-replicate fits MUST still be gated on `FinalOk`, with quarantine on `not FinalOk` and fail-fast downstream checks
- **AND** for `algo="newton-raphson"` `FinalOk` MUST require robust KKT stationarity, whereas for `algo="nelder-mead"` it MUST require optimiser success, `domain_ok`, and finite canonical NLL, with `kkt_residual` informative only under `"single_power"` and `NaN` under `"legacy_doubled"`

### Requirement: Structured per-fit and per-replicate convergence diagnostics
Every H&T fit (both `algo="newton-raphson"` and `algo="nelder-mead"`) MUST record and expose complete solver provenance, convergence flags, objective values (`nll`, centred `pnll`, exact `merit_obj`), KKT residuals, iteration/evaluation counts, and failure reasons.

#### Scenario: Public and low-level APIs expose full per-replicate diagnostic records
- **WHEN** `fit_native` or `HTConditional.fit` completes across `n_boot` bootstrap replicates
- **THEN** the `fit_native` result dict MUST include `ScaleConvention`, `PenaltyForm`, `SolverConfig`, `FinalOk`, `SolveOk`, `NLL`, `PNLL`, `KKTResidual`, `FitDiagnostics`, `CVDiagnostics`, and `ReplicateFailureReasons`
- **AND** `HTConditional` MUST expose read-only properties `solve_ok`, `final_ok`, `nll`, `pnll`, `fit_diagnostics`, `cv_diagnostics`, and `replicate_failure_reasons` matching those records

#### Scenario: Empty exceedance subset produces explicit failed diagnostic
- **WHEN** a bootstrap replicate has zero exceedances above the H&T threshold
- **THEN** the fit MUST record `ok=False`, `raw_success=False`, `n_exc=0`, `nll=+inf`, `kkt_residual=NaN`, and `"no_exceedances"` in `failure_reasons`

### Requirement: Replicate quarantine, cache invalidation, and fail-fast downstream protection
Under robust mode, failed replicates MUST quarantine parameters and paired residual indices, and downstream simulation, contour, and design-condition calls MUST fail fast before reusing any cache. In every mode, refitting the conditional model or its marginals MUST first invalidate all results of the earlier conditional fit, whether or not the refit succeeds.

#### Scenario: Failed replicate parameters and paired residual indices are quarantined
- **WHEN** replicate `i_bt` has `solve_ok[i_bt] == False` under robust mode
- **THEN** public parameter arrays (`alpha`, `beta`, `mu`, `sigma`) for replicate `i_bt` MUST be set to `NaN`, `Rsd[i_bt]` MUST be an empty float array, and `RsdInd[i_bt]` MUST be an empty int array (matching shape `(0,)`)
- **AND** `fit_diagnostics[i_bt]` and `replicate_failure_reasons[i_bt]` MUST preserve the terminal iterate and machine-readable failure reasons

#### Scenario: Downstream simulation and contour calls reject models with failed replicates
- **WHEN** `simulate_is`, `HTConditional.simulate`, `htdns_contour`, `HTConditional.contour`, `HTConditional.design_conditions`, `HTConditional.associated_value`, or `HTConditional.plot_contours_with_peaks` is called on a robust-mode fit where any `solve_ok[i_bt]` is `False`
- **THEN** the call MUST raise `ValueError` identifying the failed replicate indices and their failure reasons instead of substituting `-inf` into predictions

#### Scenario: Refit invalidates cached contours and design_conditions guards before cache reuse
- **WHEN** `HTConditional.fit` or `HTConditional.fit_ht` is called on an instance that previously computed and cached `last_contour`, or when `design_conditions` / `associated_value` / `plot_contours_with_peaks` is called on a model with a cached contour
- **THEN** `.fit()` / `.fit_ht()` MUST reset `last_contour` to `None` before returning
- **AND** `design_conditions`, `associated_value`, and `plot_contours_with_peaks` MUST verify `solve_ok` (under robust mode) BEFORE inspecting or reusing `last_contour`

#### Scenario: Refit that raises leaves an unfitted model
- **WHEN** `HTConditional.fit` or `HTConditional.fit_ht` raises for any reason, including validation, on a model that was fitted before
- **THEN** every parameter, diagnostic, cached contour and prediction of the earlier fit MUST be unavailable, with `RuntimeError` from the accessors and prediction methods, until a later fit succeeds

#### Scenario: New marginals invalidate the conditional fit
- **WHEN** `fit_marginals` is called on a fitted model, with the same or another `n_boot`
- **THEN** the conditional results MUST be unavailable until the conditional model is fitted again

#### Scenario: Failed marginal refit blocks the model
- **WHEN** `fit_marginals` raises after it started to fit either marginal
- **THEN** the conditional fit, predictions, marginal return values and plots of the model MUST raise `RuntimeError` until `fit_marginals` succeeds, even if both marginals have matching bootstrap indices

#### Scenario: Marginal refitted outside the model is detected
- **WHEN** `mrg_x` or `mrg_y` is refitted directly with different results, or `htdns_contour` receives marginals other than those of the fit
- **THEN** cached and fresh predictions MUST raise an error instead of combining the old conditional fit with other marginals

### Requirement: Explicit public and low-level defaults and solver configuration validation
Public and low-level entry points MUST document and enforce deterministic default solver configurations and reject invalid `HTSolverConfig` values at construction time.

#### Scenario: Public and low-level defaults are distinct and deterministic
- **WHEN** callers omit solver options on `HTConditional` / `HTConditional.from_timeseries`
- **THEN** defaults MUST resolve to `algo="newton-raphson"`, `lam=None`, `penalty_form="centred"`, `scale_convention="single_power"`, and `HTSolverConfig(nr_mode="robust")`
- **AND** when callers omit solver options on `fit_native`, defaults MUST resolve to `algo="nelder-mead"`, `lam=0.0`, `penalty_form="centred"`, `scale_convention="single_power"`, and `HTSolverConfig(nr_mode="robust")`

#### Scenario: Invalid penalties raise ValueError before fitting
- **WHEN** a caller passes a negative or non-finite `lam`, or a `lambda_grid` that is empty or holds a negative or non-finite value, to the likelihood, a single-fit function, the CV selector, `fit_native`, `HTConditional`, `HTConditional.from_timeseries`, `HTConditional.fit_marginals` or `paired_marginals` (or a `cv` mapping that yields such a grid)
- **THEN** validation MUST raise `ValueError` before any fitting work begins

#### Scenario: Invalid solver configuration options raise ValueError immediately
- **WHEN** a caller constructs `HTSolverConfig` (or passes a mapping to `ht_solver_options`) with unknown keys, invalid `nr_mode`, non-positive `gtol`/`maxiter`/`dlt0`, or non-boolean `cv_require_success`
- **THEN** validation MUST raise `ValueError` before any fitting work begins

### Requirement: Explicit legacy v0.1.1 Newton-Raphson stopping reproduction
The system SHALL provide an explicit opt-in legacy solver configuration (`HTSolverConfig.legacy_v011()`, setting `nr_mode="legacy_damped"`, `nr_tol=1e-2`, `dlt0_alphamu=0.2`, `dlt0_betasigma=0.01`, `nr_maxiter=1000`, `cv_require_success=False`) that reproduces v0.1.1 NR stopping, CV fallback/reuse, and non-quarantining behavior while still emitting audit diagnostics.

#### Scenario: Explicit legacy configuration reproduces frozen v0.1.1 outputs
- **WHEN** `HTConditional` or `fit_native` is invoked with `scale_convention="legacy_doubled"` and `ht_solver_options=HTSolverConfig.legacy_v011()` on the frozen pre-edit v0.1.1 fixtures (covering centred NR with CV, ridge NR with CV, Nelder–Mead with fixed $\lambda$, Nelder–Mead with CV, and five single-bin fits)
- **THEN** the fitted parameters (`Alp`, `Bet`, `Mu`, `Sig`), residuals (`Rsd`), selected penalties (`OptSmth`), CV lack-of-fit (`CVLackOfFit`), and lock points MUST match the frozen v0.1.1 reference values
- **AND** `FitDiagnostics` MUST still record `kkt_residual` (for NR), `nit`, and `objective_gradient_consistent` so reviewers can audit whether legacy stopping terminated with nonzero gradient
