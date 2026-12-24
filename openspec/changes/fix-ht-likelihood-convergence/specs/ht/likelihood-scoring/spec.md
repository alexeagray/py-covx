# Spec Delta

## Purpose

Defines the Heffernan–Tawn conditional negative log-likelihood scale-exponent convention, its alignment across optimisation, Newton–Raphson objective reporting, cross-validation scoring, and downstream residual/prediction equations, its separation from alpha-smoothness penalty selection, and explicit legacy v0.1.1 reproduction.

## ADDED Requirements

### Requirement: Single-power default conditional scale convention
The Heffernan–Tawn conditional likelihood evaluator MUST default to the single-power conditional scale $\sigma x^{\beta}$ (`scale_convention="single_power"`) across both public (`HTConditional`, `HTConditional.from_timeseries`) and low-level (`fit_native` and single-bootstrap fitters) entry points.

#### Scenario: Default single-power evaluation matches Heffernan-Tawn specification
- **WHEN** a caller evaluates or fits the conditional model without specifying `scale_convention` on positive exceedances $x_i > 0$ with $\beta \neq 0$, $\mu \neq 0$, and $\sigma > 0$
- **THEN** the negative log-likelihood MUST evaluate using conditional scale $s_i = \sigma x_i^{\beta}$ and residual $r_i = y_i - \alpha_{a_i} x_i - \mu x_i^{\beta}$
- **AND** the recorded fit metadata MUST report `scale_convention="single_power"`

#### Scenario: Analytic gradient matches central finite differences for smooth delta > 1 with log-sigma scaling
- **WHEN** the packed objective under `scale_convention="single_power"` with `penalty_form="centred"` and smooth $\delta > 1$ (default $\delta = 2$) is differentiated via central finite differences at interior points with positive $\beta$, negative $\beta$, and $\beta = 0$ (including nonzero $\mu$)
- **THEN** finite differences with respect to $(\alpha, \beta, \mu)$ MUST match the analytic gradient $(G_\alpha, G_\beta, G_\mu)$
- **AND** the finite difference with respect to the packed $\log\sigma$ coordinate MUST match $\sigma G_\sigma$ (equivalently, reparameterised finite differences in $\sigma$ MUST match $G_\sigma$) within numerical tolerance

#### Scenario: Zero-beta NLL values coincide while beta derivatives distinguish conventions
- **WHEN** the objective is evaluated at $\beta = 0$ with nonzero $\mu$ under both `"single_power"` and `"legacy_doubled"`
- **THEN** both conventions MUST yield equal scalar NLL values at $\beta = 0$
- **AND** their $\beta$-derivatives MUST differ whenever $1 - \delta t_i$ has nonzero weighted $\log(x_i)$ sum, matching their respective scale exponents $q = 1$ and $q = 2$

### Requirement: Aligned objective across Nelder-Mead, Newton-Raphson reporting, and both CV paths
Under any selected `scale_convention`, Nelder–Mead optimisation, Newton–Raphson post-fit NLL reporting, and held-out unpenalised cross-validation scoring for both `algo="nelder-mead"` and `algo="newton-raphson"` MUST all evaluate the same scalar likelihood convention.

#### Scenario: Nelder-Mead and Newton-Raphson match independent Gaussian unpenalised profile oracle
- **WHEN** a well-conditioned exceedance dataset with Gaussian residuals ($\delta = 2$) and no penalty ($\lambda = 0$) is fitted under `scale_convention="single_power"` with both `algo="nelder-mead"` and `algo="newton-raphson"`
- **THEN** both solvers MUST converge to the same single-power optimum and agree with an independent box-constrained 1-D profile-likelihood oracle (including the $+\beta \sum_i \log x_i$ Jacobian term and explicit $\beta_{\min}, \beta_{\max}$ endpoints) within tolerance
- **AND** when the optimum lies at rank-deficient $\beta = 1$ (where $\alpha_k$ and $\mu$ are collinear), agreement MUST be verified on identifiable quantities: NLL, $\beta$, $\sigma$, combined slope $\alpha_k + \mu$, conditional mean/scale predictions, and residuals

#### Scenario: Nelder-Mead and Newton-Raphson agree on penalised centred single-power fits
- **WHEN** a multi-bin exceedance dataset with $\lambda > 0$ and `penalty_form="centred"` is fitted under `scale_convention="single_power"` with both `algo="nelder-mead"` and `algo="newton-raphson"`
- **THEN** both algorithms MUST converge to matching parameters, unpenalised NLL, and centred penalised NLL within optimisation tolerance

#### Scenario: Cross-validation scores held-out folds with the active scale convention for both solvers
- **WHEN** k-fold cross-validation over `lambda_grid` runs with `algo="newton-raphson"` or `algo="nelder-mead"` under `scale_convention="single_power"`
- **THEN** every held-out fold lack-of-fit entry MUST equal the unpenalised (`lam=0`) single-power NLL evaluated at the training fold's fitted parameters
- **AND** no CV path MUST silently fall back to the doubled-exponent $\sigma x^{2\beta}$ loss

#### Scenario: Newton-Raphson reported NLL matches single-power objective
- **WHEN** a Newton–Raphson fit completes under `scale_convention="single_power"`
- **THEN** the reported unpenalised NLL MUST equal the single-power $\sigma x^{\beta}$ negative log-likelihood at the terminal parameters rather than the doubled-exponent value

### Requirement: Strict orthogonality between scale convention and alpha penalty form
The `scale_convention` option (`"single_power"` or `"legacy_doubled"`) and the `penalty_form` option (`"centred"` or `"ridge"`) MUST remain independent, composable controls; changing one MUST NOT implicitly alter the other.

#### Scenario: Multi-bin ridge penalty preserves single-power scale convention and distinguishes centred PNLL from ridge merit
- **WHEN** a caller runs `algo="newton-raphson"` with `penalty_form="ridge"`, non-stationary $\alpha$ (`n_alpha > 1`), and $\lambda > 0$ without specifying `scale_convention`
- **THEN** `scale_convention` MUST remain `"single_power"` and held-out CV scoring and reported `nll` MUST use $\sigma x^{\beta}$
- **AND** `pnll` MUST report the centred-penalty scalar NLL while `merit_obj` records the ridge-penalised single-power objective $\mathrm{NLL}_{q=1} + \frac{1}{2}\lambda\sum_k \alpha_k^2$ and `objective_gradient_consistent` MUST be `False`

#### Scenario: Single-alpha or stationary ridge fit has no active alpha penalty
- **WHEN** `algo="newton-raphson"` runs with `penalty_form="ridge"` and `scale_convention="single_power"` on a stationary-$\alpha$ or single-bin (`n_alpha == 1`) problem (or with $\lambda = 0$)
- **THEN** no $\alpha$ smoothness penalty MUST be applied to the gradient or merit
- **AND** `merit_obj` MUST equal `pnll` and `nll`, with `objective_gradient_consistent=True`

#### Scenario: Selecting legacy scale convention preserves centred penalty default
- **WHEN** a caller selects `scale_convention="legacy_doubled"` without specifying `penalty_form`
- **THEN** `penalty_form` MUST remain `"centred"`

#### Scenario: Invalid scale convention or incompatible penalty combination is rejected
- **WHEN** a caller supplies an unknown `scale_convention` value, or combines `penalty_form="ridge"` with `algo="nelder-mead"` under any `scale_convention`
- **THEN** the constructor or fitter MUST raise `ValueError`

### Requirement: Explicit legacy doubled-exponent reproduction
The system SHALL support explicit opt-in reproduction of the v0.1.1 / MATLAB `HeffernanTawn.likelihood` scalar evaluator via `scale_convention="legacy_doubled"` without silently modifying stored parameters or fixed-parameter downstream prediction equations.

#### Scenario: Legacy scale convention reproduces v0.1.1 doubled-exponent NLL and NM optimum
- **WHEN** a caller specifies `scale_convention="legacy_doubled"`
- **THEN** the scalar objective MUST evaluate with $s_i = \sigma x_i^{2\beta}$ for Nelder–Mead optimisation, Newton–Raphson NLL reporting, and both CV held-out scoring paths
- **AND** at fixed parameters with $\mu = 0$ and valid bounds, evaluating `"legacy_doubled"` at $\beta = b$ MUST match `"single_power"` at $\beta = 2b$ with equal $(\alpha, \sigma)$

#### Scenario: Legacy NR gradient mismatch is recorded explicitly
- **WHEN** `algo="newton-raphson"` is run with `scale_convention="legacy_doubled"`
- **THEN** the Newton–Raphson gradient MUST retain the MATLAB single-power derivative form
- **AND** the fit diagnostic record MUST set `objective_gradient_consistent=False` and `scale_convention="legacy_doubled"`

#### Scenario: Legacy doubled Nelder-Mead does not report mismatched single-power KKT residual
- **WHEN** `algo="nelder-mead"` is run with `scale_convention="legacy_doubled"`
- **THEN** `objective_gradient_consistent` MUST be `True` (Nelder–Mead directly minimises its reported scalar objective)
- **AND** `kkt_residual` and `grad_inf_norm` MUST be `NaN` with `stationarity_ok=False` rather than evaluating the mismatched $q=1$ analytic gradient at the $q=2$ terminal point

### Requirement: Likelihood domain, residual shape, and exceedance positivity validation
The conditional likelihood evaluator MUST reject out-of-domain parameters, invalid residual shape parameters $\delta \le 0$, and non-positive or non-finite conditioning exceedances rather than producing silent NaN or complex values.

#### Scenario: Out-of-bounds parameters or non-positive scale return infinite NLL
- **WHEN** the likelihood is evaluated with $\alpha$ outside `alpha_limit`, $\beta$ outside `beta_range`, or $\sigma \le 0$
- **THEN** the evaluator MUST return $+\infty$

#### Scenario: Non-positive residual shape delta or non-positive exceedances are rejected
- **WHEN** a low-level fitter or likelihood call receives $\delta \le 0$ (or non-finite $\delta$), any conditioning exceedance $x_i \le 0$, or non-finite $(x_i, y_i)$
- **THEN** the evaluator MUST reject the invalid input by raising `ValueError` or recording a failed fit diagnostic with an explicit invalid-data reason rather than computing complex powers or NaN residuals

### Requirement: Residual and downstream tail prediction consistency
Standardised residuals, empirical residual round-trips, importance-sampled simulation, lock points, contours, and diagnostic plot envelopes MUST consistently use the single-power conditional relation $y = \alpha x + x^{\beta}(\mu + \sigma z)$ regardless of which `scale_convention` was used during fitting.

#### Scenario: Exact residual round-trip at fitted parameters
- **WHEN** standardised residuals $z_i = (y_i - \alpha_{a_i} x_i - \mu x_i^{\beta}) / (\sigma x_i^{\beta})$ are extracted from any converged fit with finite positive $\sigma$ and substituted back into $y_i = \alpha_{a_i} x_i + x_i^{\beta}(\mu + \sigma z_i)$
- **THEN** the reconstructed $y_i$ values MUST match the input exceedances $y_i$ within floating-point precision across positive, negative, and zero $\beta$ and nonzero $\mu$

#### Scenario: Fixed-parameter predictions are invariant to likelihood convention
- **WHEN** identical fitted parameters $(\alpha, \beta, \mu, \sigma)$ and residuals are passed to simulation, lock-point, contour, and plot-envelope routines
- **THEN** downstream tail predictions MUST be identical regardless of the `scale_convention` setting

#### Scenario: Fixed-lambda NR parameters are invariant to scale convention while NM and CV refits change
- **WHEN** a dataset with nonzero true $\beta$ and $\mu$ is refitted under `"single_power"` versus `"legacy_doubled"`
- **THEN** fixed-$\lambda$ Newton–Raphson fits MUST produce identical fitted parameters, residuals, and tail predictions across both conventions (changing only reported `nll`/`pnll` and `objective_gradient_consistent`)
- **AND** Nelder–Mead fits MUST change refitted parameters and resulting upper-tail quantiles toward the consistent single-power MLE, while CV-enabled NR fits (`lam=None`, non-singleton grid, `n_alpha > 1`) MUST reflect single-power held-out CV scores
