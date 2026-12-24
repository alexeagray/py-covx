# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Save fitted PPCMarginal outputs to a working folder for ad-hoc inspection.

``save_outputs`` writes plaintext into an arbitrary working folder:

* ``summary.json`` — nested headline (metadata + config + ensemble summary +
  per-subset return-value table). What designers and reviewers read.
* ``values.csv`` — long-format Layer A return values for spreadsheet use.
* ``parameters.csv`` — long-format Layer B per (bin, replicate) ensemble.

Use this for exploratory runs, sharing with colleagues, or piping to
downstream tools that prefer plaintext.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._gp_solver import is_nonlegacy_model, json_sanitize_strict
from .marginal import PPCMarginal
from .return_values import missing_bin_reason, return_value


_TARGET_FILES = ("summary.json", "values.csv", "parameters.csv")


def save_outputs(
    model: PPCMarginal,
    folder: str | Path,
    *,
    bin_labels: Sequence[str],
    bin_subsets: Mapping[str, Sequence[int]] | None = None,
    return_periods: Sequence[float] = (10.0, 25.0, 50.0, 100.0, 1000.0),
    n_mc: int = 10_000,
    quantile_levels: Sequence[float] = (0.025, 0.5, 0.975),
    seed: int = 0,
    name: str | None = None,
    notes: str | None = None,
    record_years: float | None = None,
    n_peaks_input: int | None = None,
    extra_config: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Write ``summary.json``, ``values.csv``, and ``parameters.csv`` to ``folder``.

    Parameters
    ----------
    model
        Fitted :class:`PPCMarginal`.
    folder
        Destination directory; created if it does not exist.
    bin_labels
        One label per bin (length must equal ``model.n_bins``).
    bin_subsets
        Optional mapping ``{subset_name: [bin indices]}``. Defaults to
        ``{"omni": all, <each label>: [bin]}``.
    return_periods, n_mc, quantile_levels, seed
        Forwarded to :func:`return_value` for each subset.
    name, notes, record_years, n_peaks_input
        Optional metadata; surface in ``summary.json``. ``record_years`` and
        ``n_peaks_input`` default to values inferred from the model.
    extra_config
        Optional JSON-serialisable extra metadata, persisted under
        ``config.extra`` in the summary.
    overwrite
        If False and any of the three target files already exist in
        ``folder``, raises :class:`FileExistsError`.

    Returns
    -------
    Path
        The folder that was written to.
    """
    if model.n_bins != len(bin_labels):
        raise ValueError(
            f"bin_labels length {len(bin_labels)} != model.n_bins {model.n_bins}"
        )

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        existing = [f for f in _TARGET_FILES if (folder / f).exists()]
        if existing:
            raise FileExistsError(
                f"target files already present in {folder}: {existing} "
                f"(pass overwrite=True)"
            )

    if bin_subsets is None:
        bin_subsets = {"omni": list(range(model.n_bins))}
        for k, label in enumerate(bin_labels):
            bin_subsets[label] = [k]

    quantile_levels = tuple(float(q) for q in quantile_levels)
    return_periods = tuple(float(t) for t in return_periods)

    # ----- Layer A: long-format values + nested cache for the JSON summary
    rv_cache: dict[str, dict[float, dict[float, float]]] = {}
    value_rows = []
    for subset_name, subset_bins in bin_subsets.items():
        subset_bins_list = [int(b) for b in subset_bins]
        if not subset_bins_list:
            continue
        rv_cache[subset_name] = {}
        for T in return_periods:
            rv = return_value(
                model,
                bins=subset_bins_list,
                T=T,
                n_mc=n_mc,
                quantiles=quantile_levels,
                seed=seed,
            )
            rv_cache[subset_name][T] = {
                q: float(rv.quantiles[q]) for q in quantile_levels
            }
            for q in quantile_levels:
                value_rows.append({
                    "subset_name": subset_name,
                    "subset_bins": ";".join(str(b) for b in subset_bins_list),
                    "subset_n_bins": len(subset_bins_list),
                    "return_period": T,
                    "quantile_level": q,
                    "value": float(rv.quantiles[q]),
                })
    pd.DataFrame(value_rows).to_csv(folder / "values.csv", index=False)

    # ----- Layer B: per (bin, replicate) ensemble
    n_bins = model.n_bins
    n_boot = model.n_boot
    bin_id = np.repeat(np.arange(n_bins), n_boot)
    replicate = np.tile(np.arange(n_boot), n_bins)
    bin_label_arr = np.array(list(bin_labels), dtype=object).repeat(n_boot)

    def _flat(M: np.ndarray) -> np.ndarray:
        return np.asarray(M).reshape(-1)

    params_df = pd.DataFrame({
        "bin_id": bin_id.astype(int),
        "bin_label": bin_label_arr,
        "replicate": replicate.astype(int),
        "nep": np.tile(model.nep, n_bins),
        "lam": np.tile(model.lam, n_bins),
        "xi": np.tile(model.xi, n_bins),
        "gamma_alpha": _flat(model.gamma_shape),
        "gamma_scale": _flat(model.gamma_scale),
        "gamma_kappa": _flat(model.gamma_shape * model.gamma_scale),
        "gamma_loc": np.repeat(model.gamma_loc, n_boot),
        "psi": _flat(model.psi),
        "rate": _flat(model.rate),
        "nu": _flat(model.nu),
    })
    params_df.to_csv(folder / "parameters.csv", index=False)

    # ----- Summary JSON
    xi_finite = model.xi[np.isfinite(model.xi)]
    lam_finite = model.lam[np.isfinite(model.lam)]

    def _q(arr: np.ndarray, q: float) -> float | None:
        return float(np.quantile(arr, q)) if arr.size else None

    extra = dict(extra_config or {})
    if hasattr(model, "gp_solver"):
        extra.update(gp_solver=model.gp_solver, gp_solver_defaulted=model.gp_solver_defaulted)
    summary = {
        "metadata": {
            "name": name,
            "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "record_years": (
                float(record_years) if record_years is not None
                else float(model.record_years)
            ),
            "n_peaks_input": (
                int(n_peaks_input) if n_peaks_input is not None
                else int(model.bs_ind.shape[0])
            ),
            "notes": notes,
        },
        "config": {
            "nep_range": [float(model.nep_range[0]), float(model.nep_range[1])],
            "n_boot": int(model.n_boot),
            "n_cv_folds": int(model.n_cv_folds),
            "cv_mode": str(model.cv_mode),
            "model_seed": int(model.seed),
            "rv_seed": int(seed),
            "lambda_grid": [float(x) for x in model.lambda_grid],
            "n_bins": int(model.n_bins),
            "bin_labels": list(bin_labels),
            "return_periods": [float(t) for t in return_periods],
            "quantile_levels": [float(q) for q in quantile_levels],
            "n_mc_used": int(n_mc),
            "bin_subsets": {
                k: [int(b) for b in v] for k, v in bin_subsets.items()
            },
            "extra": extra or None,
        },
        "ensemble_summary": {
            "xi": {
                "p2.5": _q(xi_finite, 0.025),
                "p50": _q(xi_finite, 0.5),
                "p97.5": _q(xi_finite, 0.975),
            },
            "lambda": {
                "p50": _q(lam_finite, 0.5),
                "min": float(lam_finite.min()) if lam_finite.size else None,
                "max": float(lam_finite.max()) if lam_finite.size else None,
            },
            "n_replicates": int(model.n_boot),
            "n_nan_gamma_cells": int(np.isnan(model.gamma_shape).sum()),
            "n_nan_nu_cells": int(np.isnan(model.nu).sum()),
            # Per-bin Gamma-GP review summary: bootstrap-quantile scale
            # (ν) at p5/p50/p95, the per-bin GP threshold (ψ median over
            # replicates), and the count of declustered peaks that
            # actually fall in the bin. One row per bin, upstream of
            # any user-configurable ``quantile_levels`` so the schema is
            # stable across configs.
            "per_bin": [
                {
                    "label": str(bin_labels[k]),
                    "n_exceedances": int(np.sum(model.peaks_bin == k)),
                    "scale": {
                        "p5": _q(model.nu[k, :][np.isfinite(model.nu[k, :])], 0.05),
                        "p50": _q(model.nu[k, :][np.isfinite(model.nu[k, :])], 0.5),
                        "p95": _q(model.nu[k, :][np.isfinite(model.nu[k, :])], 0.95),
                    },
                    "threshold": (
                        float(np.nanmedian(model.psi[k, :]))
                        if np.isfinite(model.psi[k, :]).any() else None
                    ),
                }
                for k in range(model.n_bins)
            ],
        },
        "return_values": {
            subset_name: {
                "bins": [int(b) for b in subset_bins],
                "n_bins": len(subset_bins),
                "values": {
                    f"{T:g}": {
                        f"p{q * 100:g}": rv_cache[subset_name][T][q]
                        for q in quantile_levels
                    }
                    for T in return_periods
                },
            }
            for subset_name, subset_bins in bin_subsets.items()
            if subset_name in rv_cache
        },
    }

    with (folder / "summary.json").open("w") as fh:
        if is_nonlegacy_model(model):
            for name, row in summary["return_values"].items():
                reason = missing_bin_reason(model, row["bins"])
                if reason:
                    row["withheld_reason"] = reason
            json.dump(json_sanitize_strict(summary), fh, indent=2, allow_nan=False)
        else:
            json.dump(summary, fh, indent=2, default=_json_safe)

    return folder


def _json_safe(obj: Any) -> Any:
    """Coerce numpy scalars / arrays to native Python types for json.dump."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"object of type {type(obj).__name__} is not JSON-serialisable")
