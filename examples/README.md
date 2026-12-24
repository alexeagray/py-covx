# Worked examples

Three scripts, each complete in one file. They invent their own data from a fixed
seed, use only the public API, and describe no real place.

| Script | Question it answers |
| --- | --- |
| [directional_extremes.py](directional_extremes.py) | What is the 100-year Hs from each direction? |
| [seasonal_extremes.py](seasonal_extremes.py) | What is the 100-year Hs in each month, or in a May to August campaign? |
| [paired_example.py](paired_example.py) | Which Tp goes with the 100-year Hs, and what does the contour look like? |

[Install the package](../README.md#install) first. Run these commands from the
source folder, or give the full path to the script. The first argument is the
output folder:

```bash
python examples/directional_extremes.py directional_output --plots
python examples/seasonal_extremes.py seasonal_output --plots
python examples/paired_example.py paired_output --plots
```

`--plots` needs the `plots` extra. Leave it out for a core install. If you leave
out the folder, the first two scripts write to `directional_output` and
`seasonal_output`, while `paired_example.py` uses a temporary folder and deletes
it. All three overwrite earlier results in the output folder. On an Apple silicon
laptop they took about 25, 37 and 5 seconds of processor time.

The tables below came from Python 3.12, NumPy 2.5.5, SciPy 1.18.1 and pandas
3.1.2 on macOS. Other versions or processors can change the last digits.

## Conventions

- Hs is in metres and Tp in seconds. The package does not convert units: results
  keep the unit of the input.
- Directions are in degrees. The default eight sectors are 45 degrees wide and
  centred on N, NE, E and so on, so N covers 337.5 up to but not including 22.5.
  The package does not know whether a direction means "coming from" or "going to".
  Use one convention throughout and state it in your report. The examples mean
  "coming from".
- Months are calendar months, taken from the timestamps unless you pass a
  covariate.
- Record length is the time from the first to the last timestamp. Each bin's storm
  rate is its peak count divided by that length. Long gaps are not subtracted, so a
  gappy record gives rates that are too low.
- A `T`-year return value here is a quantile of the largest peak in `T` years,
  pooled over all bootstrap fits. `return_value_analytic` answers a different
  question: for one fit, which level is exceeded on average once in `T` years? With
  Poisson arrivals and a single fitted tail, the median maximum is the higher of the
  two, since it corresponds to log(2), or about 0.69, expected exceedances. That
  ordering need not hold between different fits.
- The 95% interval covers the scatter of the `T`-year maximum as well as the
  spread between bootstrap fits. It is not a confidence interval for a single
  fixed level.

## Directional extremes

The record has a triangular storm every five days for 20 years. Storm peaks follow
a generalised Pareto (GP) distribution above 1.5 m with shape -0.1. The scale and
the share of storms vary by sector and are largest in the SW. A sector's 100-year
value depends on both: how severe its storms are and how often they occur.

Because the script knows the distribution, it can print a reference value next to
each fitted median. The `true median` column is a Poisson approximation. It treats
storms as random arrivals at the long-run rate, while the generator places exactly
one every five days. In the directional and seasonal examples this changes no
reference value by more than 0.001 m. The barrier drops the smallest storms, which is why 1,401 of the
1,460 generated appear as peaks.

The record uses seed 11; the fit and the return values use seed 0.

```text
1401 storm peaks in 20.0 years
Usable bootstrap fits: 50 of 50
100-year maximum Hs (m)
        peaks  p2.5  median  p97.5  true median
sector
All      1401  6.78    7.89  10.05         9.20
N         115  4.34    5.24   6.77         5.42
NE         82  3.64    4.40   5.63         4.35
E          82  3.83    4.89   6.25         4.35
SE        121  4.42    5.50   6.95         5.18
S         242  5.38    6.27   7.88         6.74
SW        357  6.67    7.83   9.95         9.16
W         265  6.08    6.96   8.67         7.92
NW        137  4.79    5.79   7.48         6.26
```

![100-year maximum Hs by direction sector, fitted against reference values](figures/directional.png)

The fit finds the broad pattern, with the highest values in SW and W and the lowest
in NE and E. Those last two have the same true distribution, so the gap between
4.40 m and 4.89 m is sampling scatter.
Every reference median lies inside its interval, but the fitted SW median is 7.83 m
against a reference of 9.16 m, about 15% low.

Low all-direction estimates recurred across more synthetic records. We did not
isolate the cause. On 20 records (seeds 100 to 119) with 10 bootstrap fits and 4,000
draws per fit, the fitted all-direction median averaged 6% below the reference and
ranged from 17% below to 6% above. This loop, run from the `examples` folder,
repeats the check:

```python
from directional_extremes import invented_record, true_median_maximum
from py_covx import PPCMarginal

reference = true_median_maximum(100.0, list(range(8)))
errors = []
for seed in range(100, 120):
    record = invented_record(seed=seed)
    model = PPCMarginal.from_timeseries(
        record["hs"], "directions", covariate=record["direction"], n_boot=10, seed=0)
    median = model.return_value(100.0, n_mc=4000, seed=0).quantiles[0.5]
    errors.append(100 * (median / reference - 1))
print(f"mean {sum(errors) / len(errors):.1f}%, "
      f"range {min(errors):.1f}% to {max(errors):.1f}%")
```

It prints `mean -6.2%, range -17.0% to 5.6%`. The interval contained the reference
median in 18 of the 20 records. That is a small illustration at one setting. It does
not test whether the interval holds 95% of future 100-year maxima.

The "All" row is the largest of the eight sector maxima in each simulated century,
so it is at least as high as any sector. Designing each sector to its own 100-year
value does not give a structure a 100-year level overall, because every sector adds
its own chance of exceedance.

## Seasonal extremes

This record also has a storm every five days for 20 years. The GP scale follows a
cosine from 1.4 m in January to 0.6 m in July, and the shape is again -0.1. The
record uses seed 12; the fit and the return values use seed 0.

```text
1425 storm peaks in 20.0 years
Usable bootstrap fits: 50 of 50
100-year maximum Hs (m)
         peaks  p2.5  median  p97.5  true median
months
All       1425  7.11    8.50  10.95         9.01
Jan        122  6.49    7.97  10.57         8.40
Feb        113  5.93    7.31   9.50         8.08
Mar        121  5.86    7.03   9.08         7.42
Apr        117  5.49    6.63   8.62         6.42
May        122  4.48    5.44   7.13         5.45
Jun        117  4.21    5.10   6.64         4.71
Jul        117  4.09    5.01   6.46         4.46
Aug        122  3.82    4.64   6.00         4.72
Sep        118  4.53    5.48   7.18         5.43
Oct        120  5.16    6.27   8.34         6.43
Nov        116  5.91    7.12   9.19         7.40
Dec        120  5.66    7.17   9.54         8.14
May-Aug    478  4.91    5.76   7.35         5.51
```

![100-year maximum Hs by month, fitted against reference values](figures/seasonal.png)

The fitted medians fall from 7.97 m in January to 4.64 m in August. The reference
minimum is in July (4.46 m). With about 120 storms per month, the fit does not rank
the summer months correctly.

A monthly value means the largest peak in that calendar month over 100 years, or
100 Januaries. "May-Aug" is the largest peak over 100 four-month campaigns: 5.76 m,
higher than any of the four months alone. For a campaign, pass the months it covers:

```python
model.return_value(100.0, bins=["May", "Jun", "Jul", "Aug"], seed=0)
```

The `true median` column is again a Poisson approximation, with rates taken from the
average number of days in each month. Low estimates recurred here too, and again we
did not isolate the cause. On 12 more records (seeds 100 to 111, same reduced
settings as above) the fitted all-year median averaged 10% below the reference and
ranged from 26% below to 3% above. The interval contained the reference median in
11 of the 12.

## Paired Hs and Tp

The third script takes six years of 6-hourly Hs and Tp. Median Tp is
`4.5 * Hs**0.4` with about 6% random scatter. The direction is drawn independently
of Hs and Tp, so a storm is equally severe in every sector. Storm frequency is not
equal: most directions fall near 240 degrees, and the peak counts run from 17 to 174.
The record uses seed 7; the fits, return values and contour use seed 0.

```text
355 storm peaks
100-year height, median of the maximum: 8.50 m
Lock point: 8.50 m, 10.67 s. Contour: 82 vertices
100-year lock points by direction sector
sector  return_period  Hs (m)  Tp (s)  n_peaks
  0deg          100.0    8.31   10.63       37
 90deg          100.0    8.08   10.68       17
180deg          100.0    8.08   10.47      127
270deg          100.0    8.43   10.60      174
  Omni          100.0    8.50   10.67      355
```

The omnidirectional 100-year Hs is 8.50 m. The associated Tp is 10.67 s, the
median period in the storms that produce the 100-year maximum Hs. It is not the
100-year Tp. The formula that made the data gives a median of 10.59 s for Hs of
exactly 8.50 m. The two numbers measure different things and should not be used to
score the model: the simulated 10.67 s covers a range of maximum heights and
several bootstrap fits.

The sector Hs values run from 8.08 m to 8.43 m. With equal severity per storm, a
sector that has more storms still tends to have a larger 100-year maximum, because
it has more chances to produce one. Fit uncertainty also moves these values. The
180-degree sector, for example, has 127 peaks but a lower fitted value than the
0-degree sector with 37. So do not read the spread as a difference in storm
severity. The 90-degree sector has only 17 peaks, before the tail threshold removes
most of them, and its result leans on the GP shape it shares with the others.

![Paired peaks with 100-year HTDns contours for four sectors and all directions](figures/contour.png)

Dots are storm peaks, lines are 100-year contours and open circles are lock points.
A lock point is the median 100-year Hs with its associated Tp. The HTDns
contour joins points with the same smoothed probability density as the grid cell
that holds the lock point. It is not an exceedance contour: the chance of a sea
state falling outside it is not set to 1/100 per year.

The contours are rough because this script is built for speed. It uses 5 bootstrap
fits, 4,000 simulated points and a 30 by 30 grid, against defaults of 100,
1,000,000 and 50 by 50. In the 90-degree and 180-degree panels the lock point sits
outside the line, and several contours break into pieces. Both are signs to increase
the settings. With `ht` built as in the script:

```python
ht.fit_marginals(n_boot=100, seed=0).fit_ht(seed=0)
contour = ht.contour([100.0], n_sml=200_000, n_grd=50, seed=0)
```

This gave an omnidirectional lock point of 8.83 m and 10.84 s, against 8.50 m and
10.67 s from the quick settings. With the five-fit model, the larger contour
settings took about seven seconds and moved the largest Hs on the omnidirectional
contour from 8.61 m to 8.56 m. The lock points did not move. They come from a separate simulation of 10,000 draws per
sector whose seed is fixed, so changing `n_sml` or the contour `seed` tells you
nothing about their uncertainty. Refit with other seeds and more bootstrap fits to
judge that.

## Defaults and assumptions

| Setting | Default | In the examples |
| --- | --- | --- |
| Storm separation, `decluster` | 72 hours, converted to a whole number of samples | default |
| Peak barrier, `barrier_quantile` | 0.70 quantile of the whole series | default |
| Threshold non-exceedance probability, `nep_range` | 0.70 to 0.90, one value per bootstrap fit | default |
| Bootstrap fits, `n_boot` | 100 | 50, 50 and 5 |
| Cross-validation folds, `n_cv_folds` | 10 | 10, 10 and 4 |
| Simulated maxima per fit, `n_mc` | 10,000 | 10,000; 1,000 in the paired script |
| Conditional threshold range, `ht_nep` | 0.70 to 0.85 | default |
| Conditional likelihood scale, `scale_convention` | `"single_power"` | default |
| Conditional solver options, `ht_solver_options` | `HTSolverConfig()` | default |
| Fit seed, `seed` | 1 | 0 |
| Return value seed, `seed` | none, so results vary from run to run | 0 |

The separation in samples is 72 hours divided by the median time step, rounded down.
That is 24 samples at 3 hours and 12 at 6 hours. On an irregular record the actual
gap can be shorter than 72 hours.

Each bootstrap fit applies its `nep_range` value to the Gamma distribution fitted in
each bin, so the share of peaks below the threshold is only roughly that value. If
the Gamma fit fails, the threshold is the quantile of the peaks themselves. The first
fit uses the original peaks at the middle of the range. The others use resampled
peaks and thresholds drawn from the whole range.

The marginal model assumes that storm peaks are independent, that each bin has
constant behaviour, and that the climate does not change over the record. All bins
share one GP shape. Their scales are pulled towards a common value by a penalty
chosen by cross-validation. Of the conditional model parameters, only the slope
(alpha) can vary by bin. It does so by default. Beta, mu and sigma are always
constant across bins.

`PPCMarginal` uses the `lbfgsb_feasible` solver by default. The paired functions
`paired_marginals` and `HTConditional.fit_marginals` use `powell`. Pass
`gp_solver="powell"` to `PPCMarginal` to repeat an older marginal fit. With the
default solver, one failed bootstrap fit makes the return values NaN. Check
`model.solve_ok` if that happens. `powell` does not withhold results in this way.

### Conditional fit

`HTConditional` fits with Newton-Raphson and chooses the alpha penalty by
cross-validation. A fit counts as converged only if the gradient of its likelihood is
close to zero, allowing for parameters held at a limit. If any bootstrap fit fails,
or any cross-validation fit that took part in choosing the penalty, its parameters
are NaN, and `simulate`, `contour`, `design_conditions` and `associated_value` raise
`ValueError` with the reasons. To see what happened:

```python
print(ht.solve_ok)                   # one flag per bootstrap fit
print(ht.replicate_failure_reasons)  # such as ('cv_failed_other',)
print(ht.fit_diagnostics[0])         # likelihood, gradient, iterations, limits reached
```

With Newton-Raphson, failures usually mean too few peaks above the conditional threshold.
Try fewer bins or a lower `ht_nep` range first. With Nelder-Mead, a fit may instead have
run out of iterations; see `nm_maxiter` below.
`HTSolverConfig(cv_require_success=False)` accepts a penalty chosen from
cross-validation fits that did not converge. It still counts them in
`ht.cv_diagnostics`, and it still checks the final fits.

A result belongs to the marginal fits it was made from. If you call `fit_marginals`
again, refit a marginal model yourself, or a refit raises an error, the earlier
parameters, contour and tables are no longer available. Call `fit_ht` again.

`algo="nelder-mead"` minimises the same likelihood without gradients. It restarts until
new starts bring no improvement, so it takes much longer, above all with
cross-validation. Its `fit_diagnostics[i].kkt_residual` is for information only: it can
be large in a good fit that stops just short of a limit.

Each Nelder-Mead run may take `max(5000, 20 * n**3)` iterations, where `n` is the number
of bins plus three. That was enough for every fit we tried with up to 12 bins. A final fit
that runs out reports `maxiter_exceeded`. A cross-validation fit that runs out is only
counted, in `ht.cv_diagnostics`, and one is enough to withhold the result as
`cv_failed_other` or `cv_failed_selected`. Newton-Raphson needs far fewer steps, so use it
for many bins, or raise the limit:

```python
from py_covx import HTSolverConfig

options = HTSolverConfig(nm_maxiter=200_000)  # pass as ht_solver_options=options
```

Look at `fit_diagnostics[i].at_bounds`. When beta is 1, its upper limit, the data give
only the sum of alpha and mu, so do not interpret either on its own. The fitted curve and
the results computed from it do not depend on how the sum is split. Before either
algorithm accepts a fit there, it checks whether another split allows a better fit with
a lower beta. With `penalty_form="ridge"` there can still be two separate minima.

The function underneath, `py_covx.ht.fit.fit_native`, has the same
`scale_convention` and solver options but other defaults: Nelder-Mead with no
penalty (`lam=0.0`). It also takes `delta`, the shape of the residual distribution.
Newton-Raphson needs `delta` above 1, and `HTConditional` always uses 2 (Gaussian).

### Conditional results from 0.1.1

Version 0.1.1 has three faults in the conditional fit. They affect alpha, beta, mu,
sigma and everything computed from them: associated values, lock points and contours.
They do not affect the marginal model.

- The likelihood used the scale `sigma * x**(2*beta)`, while the residuals, the
  simulation and the contours used `sigma * x**beta`. This moved every Nelder-Mead
  fit. For Newton-Raphson it changed the reported likelihood and the
  cross-validation scores, and so possibly the chosen penalty.
- Newton-Raphson, the default, stopped when its step was small. The steps were
  damped, so it could report success next to its starting value of beta = 0. In one
  synthetic test it stopped at beta = 0.003 where the best fit has beta = 0.45.
- Nelder-Mead could also report success far from the best fit when alpha or beta was at
  its limit.

To update a study, fit it again from the source data and compare. Do not double a
stored beta: that is not the fit the new likelihood gives unless mu is zero and beta
is inside its limits. Do not replace published 0.1.1 values without saying so.

To repeat 0.1.1 results, ask for both old behaviours. With `mrg_x` and `mrg_y` from
`paired_marginals`:

```python
from py_covx import HTConditional, HTSolverConfig

old = HTConditional(
    mrg_x, mrg_y,
    scale_convention="legacy_doubled",
    ht_solver_options=HTSolverConfig.legacy_v011(),
).fit()
```

`HTConditional.from_timeseries` takes the same two options. Add
`algo="nelder-mead"` for the old Nelder-Mead fit, or `penalty_form="ridge"` for the
combination closest to the MATLAB Newton-Raphson code. `penalty_form` and
`scale_convention` are independent. In this mode failed fits are published, as they
were in 0.1.1. The diagnostics still show how far each one was from a minimum.

You may see NumPy or SciPy `RuntimeWarning` messages during a fit. Trial steps
outside the valid range cause them, and `paired_example.py` silences them.

## Differences from MATLAB covXtreme

- Storm peaks are local maxima above a barrier, separated by the `decluster` window.
  covXtreme uses runs above a threshold. For marginal fits,
  `picker="covxtreme"` selects peaks from runs instead.
- `lbfgsb_feasible` is a new marginal solver with its own failure checks.
- The conditional fit uses a `"centred"` penalty by default. Pass
  `penalty_form="ridge"` to follow the penalty in the MATLAB Newton-Raphson code.
- The conditional likelihood uses the scale `sigma * x**beta`, as in the covXtreme user
  guide. The MATLAB likelihood function uses `sigma * x**(2*beta)`, although its gradient
  does not. Pass `scale_convention="legacy_doubled"` to follow it.
- Newton-Raphson for the conditional fit checks each step and the final gradient. The
  MATLAB code stops on the size of a damped step.
  `ht_solver_options=HTSolverConfig.legacy_v011()` follows that.
- Only Laplace margins and the HTDns contour are ported, for one covariate and one
  associated variable.
- Random number streams differ, so the same seed does not give the same numbers.

This repository contains no MATLAB or Octave results, and the examples do not
test agreement with covXtreme. For a study that must match it, run both.

## Engineering use

These examples show how the calls work. They do not validate the package for
design. For a real site:

- Check the source data first: calibration, gaps, water depth limits and whether
  the record is long enough.
- Look at the number of peaks in each bin. Merge sectors if some hold very few.
- Refit with different `nep_range` and `decluster` values and compare. For
  directional models, vary `n_bins` too. Monthly models always have 12 bins.
- Report the interval with the median. The synthetic checks above came out low on
  average.
- Compare with a second method, and have someone qualified review the values
  before they are used.
- State the return value definition and direction convention in the report.
