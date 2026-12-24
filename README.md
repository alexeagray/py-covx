# py-covx

Penalised piecewise-constant (PPC) marginal extreme value models over one
covariate, the Heffernan-Tawn conditional model for one pair of variables, and
the HTDns environmental contour. A Python port of parts of
[covXtreme](https://github.com/covXtreme/covXtreme).

**Private alpha for local review. Do not upload.**

See [LICENSE](LICENSE) for the Apache License, Version 2.0, and
[NOTICE.md](NOTICE.md) for covXtreme attribution and the
[additional terms for the Set2 colours](LICENSE-ColorBrewer.txt).

The distribution is named `py-covx`. The import name is `py_covx`.

## Install

Build the wheel in this folder, then install it in a new virtual environment. The
build needs no Git. It downloads the pinned build backend from the package index.

```bash
python -m pip wheel --no-deps --wheel-dir dist .
python -m pip install dist/py_covx-*.whl
python -m pip install "$(ls dist/py_covx-*.whl)[plots]"   # with figures
```

Python 3.11 or newer. NumPy, SciPy, pandas and contourpy are required.
Matplotlib and cycler are needed only for figures. Without them, a plot call
raises `ModuleNotFoundError` and names the `plots` extra.

Do not install this package in an environment that holds another build
of `py-covx`. Both have the import name `py_covx`, and one would replace the other.

## Use

`examples/paired_example.py` runs the whole workflow on an invented record:
peaks, marginal fit, return values, paired simulation, contour and text export.

```python
from py_covx import PPCMarginal, save_outputs

model = PPCMarginal.from_timeseries(
    hs, "directions", covariate=direction, n_boot=100, seed=0)
model.return_value(100.0)             # all sectors together
model.return_value(100.0, bins="SW")  # one sector
save_outputs(model, "results", bin_labels=model.bin_labels)
```

`hs` and `direction` are pandas Series on one `DatetimeIndex`. The record length
in years comes from the first and last timestamps. Values keep the unit of the
input. A return value is a quantile of the largest value in `T` years.

New marginal fits use the `lbfgsb_feasible` solver. `paired_marginals` and
`HTConditional.fit_marginals` keep `powell`. Pass `gp_solver="powell"` to repeat
an older marginal fit.

## What this package leaves out

- **A command line, a run engine and design tools.**

## Scope and evidence

One covariate, and one conditioning variable with one associated variable. The
`Exc` and `Hus` contour methods and more than one associated variable are not
ported.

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
