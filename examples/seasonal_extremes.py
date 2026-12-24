# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Monthly 100-year wave heights from an invented record with a known distribution.

    python seasonal_extremes.py [OUTPUT_FOLDER] [--plots]

Heights are in metres. The numbers describe no real place. Without --plots the
script needs only the core installation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from py_covx import PPCMarginal, save_outputs

SCALE = 1.0 + 0.4 * np.cos(2 * np.pi * np.arange(12) / 12)  # GP scale, m, Jan to Dec
DAYS = np.array([31, 28.2425, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
FLOOR, SHAPE = 1.5, -0.1  # lowest storm peak (m) and GP shape in every month


def invented_record(years: int = 20, seed: int = 12) -> pd.Series:
    """One triangular storm every five days, sampled every three hours."""
    rng = np.random.default_rng(seed)
    n = int(years * 365.2425 / 5)
    index = pd.date_range("2000-01-01", periods=40 * n, freq="3h")
    month = index[20::40].month.to_numpy() - 1  # each storm peaks at sample 20 of 40
    # Inverse of the generalised Pareto distribution above FLOOR.
    peak = FLOOR + SCALE[month] / SHAPE * (rng.uniform(size=n) ** -SHAPE - 1)
    profile = np.clip(1 - np.abs(np.arange(40) - 20) / 16, 0, 1)
    return pd.Series((0.5 + np.outer(peak - 0.5, profile)).ravel(), index=index, name="hs")


def true_median_maximum(years: float, bins) -> float:
    """Reference median of the largest peak in ``years``.

    A Poisson approximation: storms arrive at random at each month's long-run rate,
    so the median is the height with log(2) expected exceedances. The generator places
    exactly one storm every five days, which changes the result by under 0.001 m here.
    """
    def expected_storms_above(h):
        tail = np.maximum(1 + SHAPE * (h - FLOOR) / SCALE[bins], 0) ** (-1 / SHAPE)
        return years * np.sum(DAYS[bins] / 5 * tail)
    return brentq(lambda h: expected_storms_above(h) - np.log(2), FLOOR, 15.4)


def main(folder: Path, *, plots: bool = False) -> None:
    hs = invented_record()
    # The month of each timestamp is the default covariate for "months".
    model = PPCMarginal.from_timeseries(hs, "months", n_boot=50, seed=0)
    print(f"{model.peaks.size} storm peaks in {model.record_years:.1f} years")
    print(f"Usable bootstrap fits: {model.solve_ok.sum()} of {model.n_boot}")

    groups = [("All", list(range(12)))]
    groups += [(label, [k]) for k, label in enumerate(model.bin_labels)]
    groups += [("May-Aug", [4, 5, 6, 7])]
    rows = []
    for name, bins in groups:
        q = model.return_value(100.0, bins=bins, seed=0).quantiles
        rows.append({"months": name, "peaks": int(np.isin(model.peaks_bin, bins).sum()),
                     "p2.5": q[0.025], "median": q[0.5], "p97.5": q[0.975],
                     "true median": true_median_maximum(100.0, bins)})
    table = pd.DataFrame(rows).set_index("months")
    print("100-year maximum Hs (m)")
    print(table.round(2).to_string())
    save_outputs(model, folder, bin_labels=model.bin_labels, overwrite=True)

    if plots:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        ax.errorbar(table.index, table["median"],
                    yerr=[table["median"] - table["p2.5"], table["p97.5"] - table["median"]],
                    fmt="o", capsize=4, label="Fitted median and 95% interval")
        ax.plot(table.index, table["true median"], "x", label="True median")
        ax.set(xlabel="Months", ylabel="100-year maximum Hs (m)")
        ax.legend()
        fig.savefig(folder / "seasonal.png", dpi=120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seasonal extremes on invented data")
    parser.add_argument("folder", nargs="?", type=Path, default=Path("seasonal_output"))
    parser.add_argument("--plots", action="store_true", help="also write seasonal.png")
    args = parser.parse_args()
    main(args.folder, plots=args.plots)
