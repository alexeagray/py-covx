"""Seeded replay harness for py-covx distributions (synthetic inputs only).

The same file writes the baseline and checks each installed artifact. It imports only the public root package, a few of its
allowlisted modules, NumPy and pandas.

    python -I harness.py generate --out inputs/
    python -I harness.py run --inputs inputs/ --out result.json
    python -I harness.py compare baseline.json candidate.json [--tolerances t.json]
    python -I harness.py time --inputs inputs/ --out timing.json

Every series here is drawn from NumPy's PCG64 generator with the seeds below.
No measured, hindcast or project data was used to choose or fit any constant.
Units: ``hs`` in metres, ``tp`` in seconds, ``direction`` in degrees clockwise.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import itertools
import json
import math
import platform
import re
import statistics
import sys
import tempfile
import time
import warnings
import weakref
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = {"single_bin": 101, "sparse": 202, "timeseries": 303}
FIT_SEED, MC_SEED, HT_SEED, SIM_SEED = 11, 22, 33, 44
SINGLE_YEARS = SPARSE_YEARS = 20.0
SPARSE_COUNTS = (120, 80, 4, 1, 0)
PERIODS = (10.0, 100.0)

# Wall-clock metadata written by save_outputs. The only normalised output field.
_TIMESTAMP = re.compile(r'("timestamp_utc": )"[^"]+"')
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
_NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


# ------------------------------------------------------------------ inputs


def make_inputs() -> dict[str, pd.DataFrame]:
    """Return the synthetic peak sets and the paired 12-hourly series."""
    rng = np.random.default_rng(SEEDS["single_bin"])
    single = pd.DataFrame({"case": "single_bin", "bin": 0,
                           "hs": 1.0 + 2.2 * rng.weibull(1.4, 240)})

    rng = np.random.default_rng(SEEDS["sparse"])
    bins = np.repeat(np.arange(len(SPARSE_COUNTS)), SPARSE_COUNTS)
    scale = np.array([2.5, 1.6, 1.2, 1.0, 1.0])[bins]
    sparse = pd.DataFrame({"case": "sparse", "bin": bins,
                           "hs": 0.8 + scale * rng.weibull(1.5, bins.size)})

    # Paired record: a seasonal log-AR(1) height, a direction that swings
    # between two sectors, and a period that follows height with noise.
    rng = np.random.default_rng(SEEDS["timeseries"])
    index = pd.date_range("2001-01-01", "2008-12-31 12:00", freq="12h")
    n = index.size
    state, swing = np.empty(n), np.empty(n)
    state[0] = swing[0] = 0.0
    shocks = rng.standard_normal((n, 2))
    for i in range(1, n):
        state[i] = 0.75 * state[i - 1] + 0.30 * shocks[i, 0]
        swing[i] = 0.85 * swing[i - 1] + 0.55 * shocks[i, 1]
    season = np.cos(2 * np.pi * (index.dayofyear.to_numpy() - 15) / 365.25)
    direction = np.mod(225.0 + 90.0 * swing, 360.0)
    exposure = 1.0 + 0.25 * np.cos(np.deg2rad(direction - 250.0))
    hs = 1.8 * exposure * np.exp(0.35 * season + state)
    tp = 4.2 * hs**0.42 * np.exp(0.07 * rng.standard_normal(n))
    paired = pd.DataFrame({"time": index.strftime("%Y-%m-%dT%H:%M:%S"),
                           "hs": hs, "tp": tp, "direction": np.minimum(direction, 359.99)})
    return {"peaks.csv": pd.concat([single, sparse], ignore_index=True), "paired.csv": paired}


def write_inputs(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in make_inputs().items():
        decimals = 2 if name == "paired.csv" else 4
        frame.round(decimals).to_csv(folder / name, index=False, lineterminator="\n")


def load_inputs(folder: Path, *, perturb: float = 0.0) -> dict:
    """Read committed inputs. ``perturb`` applies ``y * (1 + perturb * y / max)``,
    which keeps order and ties, so peak selection cannot move. It measures
    numerical sensitivity for the tolerances and is never used for replay."""
    peaks = pd.read_csv(folder / "peaks.csv")
    paired = pd.read_csv(folder / "paired.csv", parse_dates=["time"]).set_index("time")
    if perturb:
        for frame, columns in ((peaks, ["hs"]), (paired, ["hs", "tp"])):
            for column in columns:
                frame[column] *= 1.0 + perturb * frame[column] / frame[column].max()
    return {
        "single": peaks[peaks["case"] == "single_bin"],
        "sparse": peaks[peaks["case"] == "sparse"],
        "paired": paired,
    }


# ----------------------------------------------------------------- encoding


def encode(value):
    """JSON form that keeps every float bit, dtype and shape."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if math.isfinite(value):
            return value
        return {"nonfinite": repr(value)}
    if isinstance(value, np.ndarray):
        items = value.ravel()
        if value.dtype.kind == "M":  # the unit differs between pandas versions
            items = items.astype("datetime64[ns]").astype("int64")
        return {"dtype": value.dtype.str, "shape": list(value.shape),
                "data": [encode(v) for v in items.tolist()]}
    if isinstance(value, (pd.Series, pd.Index)):
        return encode(value.to_numpy())
    if isinstance(value, pd.DataFrame):
        return {"columns": [str(c) for c in value.columns],
                "values": {str(c): encode(value[c].tolist()) for c in value.columns}}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: encode(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    if isinstance(value, np.random.Generator):
        return encode(value.bit_generator.state)
    raise TypeError(f"cannot encode {type(value).__name__}")


def model_state(model) -> dict:
    """Every attribute of a fitted marginal except its inputs and back-references."""
    skip = {"source_timeseries", "source_covariate"}
    state = {k: encode(v) for k, v in sorted(vars(model).items())
             if k not in skip and not isinstance(v, weakref.ref)}
    state["solve_ok"] = encode(model.solve_ok)
    return state


# -------------------------------------------------------------------- cases


def case_api(_inputs) -> dict:
    import py_covx
    import py_covx.ht
    import py_covx.plots

    def describe(obj):
        try:
            return _ADDRESS.sub("", str(inspect.signature(obj)))
        except (TypeError, ValueError):
            return None

    out = {"default_gp_solver": py_covx.DEFAULT_GP_SOLVER}
    for module in (py_covx, py_covx.ht, py_covx.plots):
        names = {}
        for name in module.__all__:
            obj = getattr(module, name)
            entry = {"type": type(obj).__name__, "signature": describe(obj)}
            if inspect.isclass(obj):
                entry["members"] = {
                    k: describe(getattr(obj, k)) for k in sorted(vars(obj))
                    if not k.startswith("_")
                }
            names[name] = entry
        out[module.__name__] = {"all": list(module.__all__), "objects": names}
    return out


def _returns(model, subsets) -> dict:
    from py_covx import return_value, return_value_analytic

    out = {}
    for label, bins in subsets.items():
        for period in PERIODS:
            out[f"{label}@{period:g}"] = {
                "mc": encode(return_value(model, bins=bins, T=period, n_mc=60,
                                          seed=MC_SEED, return_samples=True)),
                "analytic": [encode(return_value_analytic(model, bins, period, replicate=r))
                             for r in range(model.n_boot)],
            }
    return out


def case_single_bin(inputs) -> dict:
    from py_covx import PPCMarginal
    from py_covx.marginal import _gp_nll_vectorised

    y = inputs["single"]["hs"].to_numpy()
    out = {}
    for name, options in (("default", {}), ("powell", {"gp_solver": "powell"}),
                          ("nelder_mead", {"gp_solver": "nelder_mead"})):
        model = PPCMarginal.from_peaks(
            y, np.zeros(y.size, dtype=int), n_bins=1, record_years=SINGLE_YEARS,
        ).fit(n_boot=6, n_cv_folds=4, seed=FIT_SEED, **options)
        likelihood = []
        for r in range(model.n_boot):
            excess = model.peaks[model.bs_ind[:, r]] - model.psi[0, r]
            excess = excess[excess > 0]
            likelihood.append(_gp_nll_vectorised(
                excess, np.zeros(excess.size, dtype=int), model.xi[r], model.nu[:, r]))
        out[name] = {
            "model": model_state(model), "tail_nll": encode(likelihood),
            "returns": _returns(model, {"omni": [0]}),
            "fixed_threshold": encode(model.fit_tail_at_threshold(
                [float(np.quantile(y, 0.8))], lam=0.0, return_ok=True, **options)),
        }
    return out


def case_directional(inputs) -> dict:
    from py_covx import Bins, PPCMarginal, covxtreme_peaks, decluster_peaks

    record = inputs["paired"]
    bins = Bins.directions(8)
    out = {
        "native_positions": encode(decluster_peaks(record["hs"])),
        "covxtreme_positions": encode(covxtreme_peaks(
            record["hs"], covariate=record["direction"], associated=record["tp"])),
        "bins": encode(bins),
        "bin_index": encode(bins.bin_index(np.array([0.0, 22.5, 180.0, 337.5, 359.99]))),
    }
    runs = {
        "default": {}, "powell": {"gp_solver": "powell"},
        "covxtreme_per_replicate": {"picker": "covxtreme", "cv_mode": "per_replicate",
                                    "n_boot": 2, "gp_solver": "lbfgsb_feasible"},
    }
    for name, options in runs.items():
        model = PPCMarginal.from_timeseries(
            record["hs"], "directions", covariate=record["direction"], n_bins=8,
            **{"n_boot": 4, "n_cv_folds": 4, "seed": FIT_SEED, **options})
        out[name] = {"model": model_state(model),
                     "returns": _returns(model, {"omni": list(range(8)), "SW": [5]}),
                     "method_by_label": encode(model.return_value(
                         100.0, bins="SW", n_mc=60, seed=MC_SEED))}
    return out


def case_monthly(inputs) -> dict:
    from py_covx import PPCMarginal

    model = PPCMarginal.from_timeseries(
        inputs["paired"]["hs"], "months", n_boot=3, n_cv_folds=4, seed=FIT_SEED)
    return {"model": model_state(model),
            "returns": _returns(model, {"omni": list(range(12)), "winter": [11, 0, 1]})}


def _sparse(inputs):
    from py_covx import PPCMarginal

    frame = inputs["sparse"]
    return PPCMarginal.from_peaks(
        frame["hs"].to_numpy(), frame["bin"].to_numpy(), n_bins=len(SPARSE_COUNTS),
        record_years=SPARSE_YEARS, bin_labels=["A", "B", "C", "D", "E"])


def _plaintext(model, labels) -> dict:
    from py_covx import save_outputs

    with tempfile.TemporaryDirectory() as tmp:
        save_outputs(model, tmp, bin_labels=labels, return_periods=PERIODS, n_mc=60,
                     seed=MC_SEED, name="synthetic")
        files = {p.name: p.read_text() for p in sorted(Path(tmp).iterdir())}
    files["summary.json"], count = _TIMESTAMP.subn(r'\1"<timestamp>"', files["summary.json"])
    assert count == 1
    return files


def case_sparse(inputs) -> dict:
    """Empty and near-empty bins: missing masks, withheld values and exports."""
    out = {}
    for name, options in (("default", {}), ("powell", {"gp_solver": "powell"})):
        model = _sparse(inputs).fit(n_boot=4, n_cv_folds=3, seed=FIT_SEED, **options)
        out[name] = {
            "model": model_state(model),
            "returns": _returns(model, {"omni": [0, 1, 2, 3, 4], "populated": [0, 1], "empty": [4]}),
            "plaintext": _plaintext(model, model.bin_labels),
        }
    return out


def case_failures(inputs) -> dict:
    """Exhausted solver budgets and rejected calls."""
    from py_covx import (Bins, GPSolverConfig, HTConditional, NelderMeadConfig, PPCMarginal,
                         covxtreme_peaks, decluster_peaks, paired_marginals, return_value,
                         save_outputs)

    out = {}
    exhausted = GPSolverConfig(warm_maxfun=1, warm_maxiter=1,
                               per_start_maxfun=1, per_start_maxiter=1)
    for name, solver, options in (
        ("lbfgsb_budget", "lbfgsb_feasible", exhausted),
        ("nelder_mead_budget", "nelder_mead", NelderMeadConfig(maxfev=5, maxiter=5)),
    ):
        model = _sparse(inputs).fit(n_boot=2, n_cv_folds=3, seed=FIT_SEED,
                                    gp_solver=solver, gp_solver_options=options)
        out[name] = {"model": model_state(model), "returns": _returns(model, {"A": [0]}),
                     "plaintext": _plaintext(model, model.bin_labels)}

    record = inputs["paired"]
    hs, tp = record["hs"], record["tp"]
    fitted = _sparse(inputs).fit(n_boot=1, n_cv_folds=2, gp_solver="powell")
    calls = {
        "no_direction": lambda: PPCMarginal(hs, "directions"),
        "bad_kind": lambda: PPCMarginal(hs, "tides"),
        "bad_month_bins": lambda: PPCMarginal(hs, "months", n_bins=6),
        "no_index": lambda: decluster_peaks(hs.reset_index(drop=True)),
        "bad_barrier": lambda: covxtreme_peaks(hs, barrier_quantile=1.5),
        "bad_picker": lambda: PPCMarginal(hs, "months", picker="other"),
        "bad_nep": lambda: _sparse(inputs).fit(nep_range=(0.9, 0.7)),
        "bad_boot": lambda: _sparse(inputs).fit(n_boot=0),
        "bad_solver": lambda: _sparse(inputs).fit(gp_solver="other"),
        "bad_slack": lambda: GPSolverConfig(eps_slack=0.0),
        "bad_label": lambda: fitted.return_value(100.0, bins="Z"),
        "bad_bin": lambda: fitted.return_value(100.0, bins=9),
        "bad_period": lambda: return_value(fitted, [0], 0.0),
        "no_bins": lambda: return_value(fitted, [], 10.0),
        "bad_labels": lambda: save_outputs(fitted, "unused", bin_labels=["A"]),
        "unpaired": lambda: HTConditional(fitted, _sparse(inputs)),
        "misaligned": lambda: paired_marginals(hs, tp.iloc[:-1], "months"),
        "unfitted_ht": lambda: HTConditional.from_timeseries(hs, tp, "months").fit_ht(),
        "bad_direction_bins": lambda: Bins.directions(0),
    }
    errors = {}
    for name, call in calls.items():
        try:
            call()
        except Exception as exc:  # noqa: BLE001 - the type and text are the result
            errors[name] = [type(exc).__name__, _ADDRESS.sub("", str(exc))]
        else:
            errors[name] = None
    return {**out, "errors": errors}


def case_paired_ht(inputs) -> dict:
    """Paired marginals, conditional fits, simulation, lock points and contours."""
    from py_covx import HTConditional, HTSolverConfig, htdns_contour, paired_marginals
    from py_covx.ht._mat_io import ppc_to_mm_struct

    record = inputs["paired"]
    marginal = {"n_boot": 3, "n_cv_folds": 4, "seed": FIT_SEED}
    out = {}
    for name, solver in (("powell", {}), ("lbfgsb", {"gp_solver": "lbfgsb_feasible"})):
        ht = HTConditional.from_timeseries(
            record["hs"], record["tp"], "directions", covariate=record["direction"],
            n_bins=4).fit_marginals(**marginal, **solver).fit_ht(seed=HT_SEED)
        contour = ht.contour(PERIODS, n_sml=800, n_grd=25, seed=SIM_SEED)
        out[name] = {
            "x": model_state(ht.mrg_x), "y": model_state(ht.mrg_y), "ht": encode(ht._raw),
            "contour": encode(contour), "design": encode(ht.design_conditions(PERIODS)),
            "conditioning": encode(ht.return_value_conditioning(100.0, n_mc=60)),
        }

    x, y = paired_marginals(record["hs"], record["tp"], "directions",
                            covariate=record["direction"], n_bins=4, **marginal)
    out["paired_marginals"] = {"x_xi": encode(x.xi), "y_xi": encode(y.xi),
                               "shared_rows": bool(np.array_equal(x.bs_ind, y.bs_ind))}
    out["mat_struct"] = encode(ppc_to_mm_struct(
        x, x._covariate_at_peaks, response_label="Hs", covariate_label="Direction"))
    legacy = {"scale_convention": "legacy_doubled",
              "ht_solver_options": HTSolverConfig.legacy_v011()}
    for name, options in (("ridge", {"penalty_form": "ridge"}),
                          ("nelder_mead", {"algo": "nelder-mead", "lam": 1.0}),
                          ("nelder_mead_cv", {"algo": "nelder-mead"}),
                          ("ridge_v011", {"penalty_form": "ridge", **legacy}),
                          ("nelder_mead_v011", {"algo": "nelder-mead", "lam": 1.0, **legacy})):
        ht = HTConditional(x, y, **options).fit(seed=HT_SEED)
        result = htdns_contour(ht, x, y, return_periods=[100.0], n_sml=400, n_grd=20, seed=SIM_SEED)
        out[name] = {"ht": encode(ht._raw), "lock_points": encode(result.lock_points)}
    return out


CASES = {name[5:]: fn for name, fn in list(globals().items()) if name.startswith("case_")}


def run_cases(inputs: dict, only: list[str] | None = None) -> dict:
    results = {}
    for name in only or CASES:
        case = CASES[name]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = case(inputs)
        # Order is kept; consecutive repeats are stored as a count.
        runs = itertools.groupby((w.category.__name__, str(w.message)) for w in caught)
        results[name] = {"value": value,
                         "warnings": [[*key, len(list(group))] for key, group in runs]}
    return results


def environment() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    def installed(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    names = ("numpy", "scipy", "pandas", "contourpy", "matplotlib", "cycler")
    return {"python": platform.python_version(), "machine": platform.machine(),
            "os": platform.platform(), "packages": {n: installed(n) for n in names},
            "blas": np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
            if "mode" in inspect.signature(np.show_config).parameters else None}


def dump(payload) -> str:
    return json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"


def digest(payload) -> str:
    return hashlib.sha256(dump(payload).encode()).hexdigest()


# --------------------------------------------------------------- comparison


def _leaves(value, path=""):
    if isinstance(value, dict):
        yield f"{path}/keys", sorted(value)
        for key in sorted(value):
            yield from _leaves(value[key], f"{path}/{key}")
    elif isinstance(value, list) and any(isinstance(v, (dict, list, float)) for v in value):
        yield f"{path}/length", len(value)
        for i, item in enumerate(value):
            yield from _leaves(item, f"{path}/{i}")
    else:
        yield path, value


def exact_mismatches(expected: dict, actual: dict) -> list[str]:
    """Paths whose value, type or presence differs. Any entry blocks parity."""
    missing = object()
    left, right = dict(_leaves(expected)), dict(_leaves(actual))
    return [path for path in sorted(left.keys() | right.keys())
            if dump(left[path] if path in left else ["<missing>"])
            != dump(right[path] if path in right else ["<missing>"])
            or left.get(path, missing) is missing or right.get(path, missing) is missing]


def _split_text(text: str):
    return _NUMBER.sub("#", text), [float(m) for m in _NUMBER.findall(text)]


def tolerance_report(expected: dict, actual: dict, rules: list[dict]) -> dict:
    """Compare a different dependency stack. Informational; never gates parity.

    The first rule whose ``pattern`` matches a path supplies ``atol``/``rtol``.
    A rule with ``"report_only": true`` lists the field without judging it.
    """
    left, right = dict(_leaves(expected)), dict(_leaves(actual))
    out = {"missing": sorted(left.keys() ^ right.keys()), "outside": [], "report_only": 0,
           "compared": 0, "identical": 0, "worst": {}}
    for path in sorted(left.keys() & right.keys()):
        a, b = left[path], right[path]
        out["compared"] += 1
        if type(a) is type(b) and a == b:
            out["identical"] += 1
            continue
        rule = next(r for r in rules if re.search(r["pattern"], path))
        if rule.get("report_only"):
            out["report_only"] += 1
            continue
        pairs = None
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            pairs = [(a, b)]
        elif isinstance(a, str) and isinstance(b, str):
            (ta, na), (tb, nb) = _split_text(a), _split_text(b)
            pairs = list(zip(na, nb)) if ta == tb and len(na) == len(nb) else None
        if pairs is None:
            out["outside"].append({"path": path, "reason": "structure or text"})
            continue
        excess = max(abs(x - y) - rule["atol"] - rule["rtol"] * abs(x) for x, y in pairs)
        relative = max(abs(x - y) / max(abs(x), 1e-300) if x != y else 0.0 for x, y in pairs)
        name = rule["name"]
        out["worst"][name] = max(out["worst"].get(name, 0.0), relative)
        if excess > 0:
            out["outside"].append({"path": path, "rule": name, "relative": relative})
    return out


# ------------------------------------------------------------------- timing


def time_cases(inputs: dict) -> dict:
    """Median of three repeats of one PPC fit and one HT simulation."""
    from py_covx import HTConditional, PPCMarginal

    record = inputs["paired"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ht = HTConditional.from_timeseries(
            record["hs"], record["tp"], "directions", covariate=record["direction"],
            n_bins=4).fit_marginals(n_boot=3, n_cv_folds=4, seed=FIT_SEED).fit_ht(seed=HT_SEED)

        def fit():
            y = inputs["single"]["hs"].to_numpy()
            PPCMarginal.from_peaks(y, np.zeros(y.size, dtype=int), n_bins=1,
                                   record_years=SINGLE_YEARS).fit(n_boot=20, seed=FIT_SEED)

        def simulate():
            ht.simulate(20_000, seed=SIM_SEED)

        out = {}
        for name, call in (("ppc_fit", fit), ("ht_simulation", simulate)):
            repeats = []
            for _ in range(3):
                start = time.perf_counter()
                call()
                repeats.append(time.perf_counter() - start)
            out[name] = {"seconds": repeats, "median_seconds": statistics.median(repeats)}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("generate").add_argument("--out", type=Path, required=True)
    for name in ("run", "time"):
        sub = commands.add_parser(name)
        sub.add_argument("--inputs", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        if name == "run":
            sub.add_argument("--perturb", type=float, default=0.0)
            sub.add_argument("--cases", nargs="+", choices=list(CASES),
                             help="a subset; 'api' needs the plots extra")
    sub = commands.add_parser("compare")
    sub.add_argument("expected", type=Path)
    sub.add_argument("actual", type=Path)
    sub.add_argument("--tolerances", type=Path)
    args = parser.parse_args(argv)

    if args.command == "generate":
        write_inputs(args.out)
        return 0
    if args.command == "compare":
        expected, actual = (json.loads(p.read_text())["cases"] for p in (args.expected, args.actual))
        if args.tolerances:
            rules = json.loads(args.tolerances.read_text())["rules"]
            print(json.dumps(tolerance_report(expected, actual, rules), indent=1))
            return 0
        mismatches = exact_mismatches(expected, actual)
        print(json.dumps({"mismatches": len(mismatches), "paths": mismatches[:50]}, indent=1))
        return 1 if mismatches else 0

    import py_covx

    result = {"environment": environment(), "origin": str(Path(py_covx.__file__).parent)}
    if args.command == "time":
        result["timing"] = time_cases(load_inputs(args.inputs))
    else:
        cases = run_cases(load_inputs(args.inputs, perturb=args.perturb), args.cases)
        result["cases"] = cases
        result["digests"] = {name: digest(case) for name, case in cases.items()}
    args.out.write_text(dump(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
