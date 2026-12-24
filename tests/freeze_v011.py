# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Freeze Heffernan-Tawn results of an installed, unmodified py-covx 0.1.1.

    python tests/freeze_v011.py OUTPUT.json

Run it only with the v0.1.1 tag installed. It refuses any other source, so the
committed ``data/v011_ht.json`` cannot be regenerated from changed code.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import warnings
from importlib import metadata
from pathlib import Path

import numpy as np

import ht_cases as cases

# git show v0.1.1:src/py_covx/ht/<name> | shasum -a 256
SOURCES = {
    "fit.py": "63ad8b10fdd66ec4835656deec72db12fadb589174dc085e26fd38eb95b497dc",
    "conditional.py": "670e1ab92fad04207d82412a3acb97dbec68c9e1f5883bd0bd7382f58e3e5782",
    "contour.py": "0d09d11a819d90f3a5aaf41d08c10bac2e9271ba421119e681f268cbbf7f1d13",
    "simulate.py": "67c11a783862b5eb85a3811425d9128c61c3f3cef4d6ba22b90eb2caf725cbfc",
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(value):
    value = np.asarray(value)
    return {"shape": list(value.shape), "dtype": value.dtype.str[1:],
            "data": [None if v != v else v for v in value.ravel().tolist()]}


def record(state, lock_points) -> dict:
    out = {k: encode(state[k]) for k in ("Alp", "Bet", "Mu", "Sig", "OptSmth",
                                         "CVLackOfFit", "LambdaGrid", "Thr", "NEP")}
    out["Rsd"] = [encode(r) for r in state["Rsd"]]
    out["RsdInd"] = [encode(r) for r in state["RsdInd"]]
    out["lock_points"] = encode(lock_points)
    return out


def main(path: Path) -> None:
    import py_covx
    from py_covx import HTConditional
    from py_covx.ht import contour, fit

    package = Path(py_covx.__file__).parent
    for name, expected in SOURCES.items():
        if sha((package / "ht" / name).read_bytes()) != expected:
            raise SystemExit(f"{name} is not the v0.1.1 file")

    out = {
        "provenance": {
            "tag": "v0.1.1", "source_sha256": SOURCES,
            "input_sha256": sha((cases.ROOT / "reference/inputs/paired.csv").read_bytes()),
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {n: metadata.version(n) for n in ("numpy", "scipy", "pandas")},
            "seeds": {"marginals": cases.FIT_SEED, "ht_fit": cases.HT_SEED,
                      "lock_points": cases.LOCK_SEED, "cv": 0},
            "return_periods": list(cases.PERIODS),
        },
        "paired": {}, "single_bin": {},
    }

    x, y = cases.paired_marginals_case()
    for name, options in cases.PAIRED.items():
        ht = HTConditional(x, y, **options).fit(seed=cases.HT_SEED)
        raw = ht._raw
        out["paired"][name] = record(raw, contour._lock_points_native(
            raw, x, y, np.array(cases.PERIODS), seed=cases.LOCK_SEED))
    out["paired_exceedances"] = {k: encode(raw[k]) for k in ("X", "Y", "A", "exc_mask")}

    # Zero exceedances: v0.1.1 falls back to the largest penalty and publishes NaN.
    empty = HTConditional(x, y, ht_nep=(1.0 - 1e-12, 1.0 - 1e-12)).fit(seed=cases.HT_SEED)._raw
    out["no_exceedances"] = {k: encode(empty[k]) for k in ("Alp", "Bet", "OptSmth", "CVLackOfFit")}

    mx, my = cases.single_bin_marginals()
    for name, spec in cases.SINGLE_BIN.items():
        xe, ye, a = cases.draw(*spec)
        with cases.frozen_exceedances(cases.prepared(xe, ye, a)):
            state = fit.fit_native(
                mx, my, ht_nep=(0.8, 0.8), non_stationary=(True, False, False, False),
                n_boot=1, algo="newton-raphson")
        single = fit._fit_one_newton_raphson(
            xe, ye, a, fit._ParamLayout(1, (True, False, False, False)))
        out["single_bin"][name] = {
            "spec": list(spec), "x_y_sha256": sha(xe.tobytes() + ye.tobytes()),
            "success": single["success"], "nll": single["nll"],
            **record(state, contour._lock_points_native(
                state, mx, my, np.array(cases.PERIODS), seed=cases.LOCK_SEED)),
        }
    path.write_text(json.dumps(out, sort_keys=True, allow_nan=False,
                               separators=(",", ":")) + "\n")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        main(Path(sys.argv[1]))
