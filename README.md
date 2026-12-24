# py-covx

Penalised piecewise-constant (PPC) marginal extreme value models over one
covariate, the Heffernan-Tawn conditional model for one pair of variables, and
the HTDns environmental contour. A Python port of parts of
[covXtreme](https://github.com/covXtreme/covXtreme).

**Alpha release.**

See [LICENSE](https://github.com/alexeagray/py-covx/blob/v0.1.1/LICENSE) for the Apache License, Version 2.0, and
[NOTICE.md](https://github.com/alexeagray/py-covx/blob/v0.1.1/NOTICE.md) for covXtreme attribution and the
[additional terms for the Set2 colours](https://github.com/alexeagray/py-covx/blob/v0.1.1/LICENSE-ColorBrewer.txt).

The distribution is named `py-covx`. The import name is `py_covx`.

Use it to estimate, for example, the 100-year significant wave height by
direction sector or by month, and the wave period that goes with it.

[Install](#install) | [Five-minute introduction](#five-minute-introduction) |
[Worked examples: examples/README.md](https://github.com/alexeagray/py-covx/blob/v0.1.1/examples/README.md) | [Limits](#scope-and-limits) |
[Citation](#citation) | [Changelog](#changelog)

Links to files are relative to the source folder. They work in a repository copy or
an unpacked source distribution. On a page that shows only this text, look up the
named file in the source distribution.

## Install

You need Python 3.11 or newer. NumPy, SciPy, pandas and contourpy are installed
with the package. Matplotlib and cycler are optional and only used for figures.

In a fresh virtual environment, choose one of these PyPI installs:

```bash
python -m pip install py-covx            # core only
python -m pip install "py-covx[plots]"   # core and figures
```

Without the `plots` extra, a plot call raises `ModuleNotFoundError` and names
the extra.

## Five-minute introduction

Save this as `quickstart.py` and run `python quickstart.py`. It needs only the
core install, and it ran in about four seconds on an Apple silicon laptop.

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

It prints:

```text
699 peaks in 10.0 years
All: 11.0 m (95% interval 8.2 to 22.4 m)
W: 9.0 m (95% interval 7.0 to 15.3 m)
E: 7.8 m (95% interval 5.8 to 14.0 m)
```

The first figure on each line is the median of the largest peak in 100 years.
The west comes out higher than the east, as the invented data intended. The "All"
value is higher than either because the largest storm can come from any sector.
The 95% predictive intervals reflect both how much the largest peak varies from
one century to another and how much the fitted parameters vary across bootstrap
samples. They are not confidence intervals for the median.
The intervals are wide because ten years of data say little about a 100-year event.

To use your own data, replace `hs` and `direction` with pandas Series that share
one `DatetimeIndex`. For a monthly model, pass `"months"` and leave out
`covariate`. To write the return values and fitted parameters to CSV and JSON, add:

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
- Results depend on your data, thresholds and bins. Read "Engineering use" in
  [examples/README.md](https://github.com/alexeagray/py-covx/blob/v0.1.1/examples/README.md#engineering-use) before you rely on one.

### Reference results

`reference/` holds the invented inputs, their generator, and the results of the
source revision that this package was taken from. To repeat the comparison:

```bash
python -I reference/harness.py run --inputs reference/inputs --out result.json
python -I reference/harness.py compare reference/expected.json result.json
```

Expect a bit-for-bit match only with the dependency versions, processor type and
operating system in `expected.json`, and one arithmetic thread. A match shows
that the packaging changed nothing. It is not a check against MATLAB, and it does not show
that a model suits a particular site.

## Citation

If you use the method, cite the covXtreme paper:

> Towe, R., Ross, E., Randell, D. and Jonathan, P. (2024). covXtreme: MATLAB
> software for non-stationary penalised piecewise constant marginal and
> conditional extreme value models. *Environmental Modelling & Software*, 177,
> 106035. <https://doi.org/10.1016/j.envsoft.2024.106035>

For the conditional model, also cite Heffernan and Tawn (2004), listed in
[NOTICE.md](https://github.com/alexeagray/py-covx/blob/v0.1.1/NOTICE.md). Give the py-covx version as well. This port is not a
product of the covXtreme authors or of Shell, and they do not endorse it.

## Acknowledgment

This product includes color specifications and designs developed by Cynthia Brewer
(http://colorbrewer.org/).

## Changelog

### 0.1.1

- First public PyPI release. The library and numerical reference are unchanged.

### 0.1.0 (unreleased)

- Marginal PPC models over direction sectors or months, with bootstrap return
  values and CSV and JSON export.
- Heffernan-Tawn conditional model for one pair of variables, with HTDns contours.
- Optional figures through the `plots` extra.
- Worked examples for directional, seasonal and paired Hs-Tp extremes.
