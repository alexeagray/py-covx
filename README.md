# py-covx

This library comprises Penalised Piecewise-Constant (PPC) marginal extreme value models over one
covariate, the Heffernan-Tawn conditional model for one pair of variables, and
the HTDns environmental contour. This is a Python port of parts of
[covXtreme](https://github.com/covXtreme/covXtreme).

Use it to estimate, for example, the 100-year significant wave height by
direction sector or by month, and the associated wave period.

This is an alpha release. The distribution is named `py-covx` and the import name
is `py_covx`.

See [LICENSE](https://github.com/alexeagray/py-covx/blob/v0.1.1/LICENSE) for the Apache License, Version 2.0, and
[NOTICE.md](https://github.com/alexeagray/py-covx/blob/v0.1.1/NOTICE.md) for covXtreme attribution and the
[additional terms for the Set2 colours](https://github.com/alexeagray/py-covx/blob/v0.1.1/LICENSE-ColorBrewer.txt).

[Install](#install) | [Five-minute introduction](#five-minute-introduction) |
[Worked examples](https://github.com/alexeagray/py-covx/blob/v0.1.1/examples/README.md) | [Limits](#scope-and-limits) |
[Citation](#citation) | [Changelog](#changelog)

## Install

Python 3.11 or later is required, as well as NumPy, SciPy, pandas and contourpy. Matplotlib and cycler are optional and only used for figures.

To add it to a [uv](https://docs.astral.sh/uv/) project, call:

```bash
uv add py-covx            # core only
uv add "py-covx[plots]"   # core and figures
```

Or use pip in a virtual environment:

```bash
python -m pip install py-covx            # core only
python -m pip install "py-covx[plots]"   # core and figures
```

Without the `plots` optional dependencies, a plot call raises `ModuleNotFoundError`.

## Five-minute introduction

Save the code below as `quickstart.py` and run it with uv, which fetches py-covx
into a temporary environment:

```bash
uv run --with py-covx quickstart.py
```

If you have already installed the package with pip, run `python quickstart.py`
instead. The script needs only the core install, estimated wall time < 10s on Apple silicon.

```python
import numpy as np
import pandas as pd
from py_covx import PPCMarginal

# Invent 10 years of 3-hourly wave heights: one storm every five days.
rng = np.random.default_rng(42)
n_storms = 730
direction = rng.uniform(0, 360, n_storms)               # degrees
scale = 1.0 + 0.4 * np.cos(np.radians(direction - 270))  # roughest from the west
peak = 1.5 + rng.exponential(scale)                     # metres
shape = np.clip(1 - np.abs(np.arange(40) - 20) / 16, 0, 1)
index = pd.date_range("2000-01-01", periods=40 * n_storms, freq="3h")
hs = pd.Series(0.5 + np.outer(peak - 0.5, shape).ravel(), index=index)
direction = pd.Series(np.repeat(direction, 40), index=index)

# Pick storm peaks, then fit eight direction sectors with 20 bootstrap fits.
model = PPCMarginal.from_timeseries(
    hs, "directions", covariate=direction, n_boot=20, seed=0)
print(f"{model.peaks.size} peaks in {model.record_years:.1f} years")

for sector in (None, "W", "E"):
    q = model.return_value(100.0, bins=sector, seed=0).quantiles
    print(f"{sector or 'All'}: {q[0.5]:.1f} m (95% interval {q[0.025]:.1f} to {q[0.975]:.1f} m)")
```

Returning:

```text
699 peaks in 10.0 years
All: 11.0 m (95% interval 8.2 to 22.4 m)
W: 9.0 m (95% interval 7.0 to 15.3 m)
E: 7.8 m (95% interval 5.8 to 14.0 m)
```

This can be interpreted as the median of the largest peak in 100 years, with 95% predictive intervals, from all sectors (All), West (W) and East (E).

The West returns higher extremes than the East, as the example data contains bigger storms
from the West. The "All" value is highest, because the largest storm may come from any sector.

The intervals are 95% predictive intervals, not confidence intervals for the
median. They cover the variation in the largest peak from one period to another
and the variation in the fitted parameters across bootstrap samples. In this example, they are wide,
because ten years of data say little about a 100-year event.

To run an analysis on your own data, replace `hs` and `direction` with pandas Series that share
one `DatetimeIndex`. For a monthly model, pass `"months"` and omit `covariate`. To write the return values and fitted parameters to CSV and JSON, add:

```python
from py_covx import save_outputs

save_outputs(model, "results", bin_labels=model.bin_labels)
```

The worked examples in [examples/README.md](https://github.com/alexeagray/py-covx/blob/v0.1.1/examples/README.md) cover directional
and seasonal extremes, then Hs with associated Tp and a contour. That page also
sets out the units, conventions and defaults.

## Scope and limits

- The marginal model takes one covariate: direction sectors or calendar months.
The conditional model takes one conditioning variable and one associated
variable.
- The `Exc` and `Hus` contour methods, Gumbel margins and more than one
associated variable are not ported.
- There is no command line, run engine or design tool.
- Some defaults differ from covXtreme. See "Differences from MATLAB covXtreme" in
[examples/README.md](https://github.com/alexeagray/py-covx/blob/v0.1.1/examples/README.md#differences-from-matlab-covxtreme).
- Conditional fits from 0.1.1 have three known faults. Read "Conditional results from
0.1.1" in [examples/README.md](https://github.com/alexeagray/py-covx/blob/main/examples/README.md#conditional-results-from-011) before you
reuse them.
- Results depend on your data, thresholds and bins. Read "Engineering use" in
[examples/README.md](https://github.com/alexeagray/py-covx/blob/v0.1.1/examples/README.md#engineering-use) before you rely on one.

### Reference results

`reference/` holds the synthetic inputs, their generator, and the expected results.
The marginal results come from the source revision that this package was built from.
The conditional results come from the current defaults. The source repository also holds
the conditional results of 0.1.1, in `tests/data/v011_ht.json`; that file is not in the
PyPI packages. To repeat the comparison:

```bash
python -I reference/harness.py run --inputs reference/inputs --out result.json
python -I reference/harness.py compare reference/expected.json result.json
```

Expect a bit-for-bit match only with the dependency versions, processor type and
operating system in `expected.json`, and one arithmetic thread. A match
indicates only that the code and its environment changed nothing. It does not indicate agreement
with MATLAB, or whether a model is appropriate for a particular site.

## Citation

If you use the method, cite the covXtreme paper:

> Towe, R., Ross, E., Randell, D. and Jonathan, P. (2024). covXtreme: MATLAB
> software for non-stationary penalised piecewise constant marginal and
> conditional extreme value models. *Environmental Modelling & Software*, 177,
> 106035. [https://doi.org/10.1016/j.envsoft.2024.106035](https://doi.org/10.1016/j.envsoft.2024.106035)

For the conditional model, also cite Heffernan and Tawn (2004), listed in
[NOTICE.md](https://github.com/alexeagray/py-covx/blob/v0.1.1/NOTICE.md). Give the py-covx version as well. This port is not a
product of the covXtreme authors or of Shell, and they do not endorse it.

## Acknowledgment

This product includes color specifications and designs developed by Cynthia Brewer
([http://colorbrewer.org/](http://colorbrewer.org/)).

## Changelog

### Unreleased

- **Changed results:** the conditional likelihood now uses the scale
`sigma * x**beta` throughout, matching the residuals, simulation and contours. 0.1.1
used `sigma * x**(2*beta)` in Nelder-Mead fits, reported likelihoods and
cross-validation. New option: `scale_convention`.
- **Changed results:** Newton-Raphson for the conditional model now succeeds only at a
stationary point. 0.1.1 could stop near its starting value and report success. New
option: `ht_solver_options`, with `HTSolverConfig`.
- Conditional fits that fail are withheld, and later calls raise `ValueError`. New
properties on `HTConditional`: `solve_ok`, `final_ok`, `nll`, `pnll`, `fit_diagnostics`,
`cv_diagnostics` and `replicate_failure_reasons`.
- `fit`, `fit_ht` and `fit_marginals` now clear the earlier conditional results first, so
nothing old remains if one of them raises. Results also stop being available when a
marginal model is refitted directly.
- **Changed results:** Nelder-Mead for the conditional model now respects parameter
limits and restarts until it stops improving. 0.1.1 could stop far from the minimum
when a parameter was at a limit. Its iteration limit now grows with the number of bins;
set `nm_maxiter` in `HTSolverConfig` to change it.
- Neither algorithm now accepts a conditional fit with beta = 1 when a different split
between alpha and mu leads to a better fit.
- Empty penalty grids and negative or non-finite penalties raise `ValueError` in the
conditional fit and `paired_marginals`.
- To repeat 0.1.1, pass `scale_convention="legacy_doubled"` and
`ht_solver_options=HTSolverConfig.legacy_v011()`. Refit old studies; do not rescale
their parameters.

### 0.1.1

- First public PyPI release. The library and numerical reference are unchanged.

### 0.1.0 (unreleased)

- Marginal PPC models over direction sectors or months, with bootstrap return
values and CSV and JSON export.
- Heffernan-Tawn conditional model for one pair of variables, with HTDns contours.
- Optional figures through the `plots` extra.
- Worked examples for directional, seasonal and paired Hs-Tp extremes.
