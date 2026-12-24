# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Directional 100-year wave heights from an invented record with a known distribution.

    python directional_extremes.py [OUTPUT_FOLDER] [--plots]

Heights are in metres and directions in degrees. The numbers describe no real
place. Without --plots the script needs only the core installation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from py_covx import PPCMarginal, save_outputs

SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
SHARE = np.array([0.08, 0.06, 0.06, 0.08, 0.16, 0.26, 0.20, 0.10])  # of all storms
SCALE = np.array([0.80, 0.60, 0.60, 0.75, 1.00, 1.40, 1.20, 0.95])  # GP scale, m
FLOOR, SHAPE = 1.5, -0.1  # lowest storm peak (m) and GP shape in every sector
STORMS_PER_YEAR = 365.2425 / 5


def invented_record(years: int = 20, seed: int = 11) -> pd.DataFrame:
    """One triangular storm every five days, sampled every three hours."""
    rng = np.random.default_rng(seed)
    n = int(years * STORMS_PER_YEAR)
    sector = rng.choice(8, size=n, p=SHARE)
    # Inverse of the generalised Pareto distribution above FLOOR.
    peak = FLOOR + SCALE[sector] / SHAPE * (rng.uniform(size=n) ** -SHAPE - 1)
    direction = (45.0 * sector + rng.uniform(-22.5, 22.5, size=n)) % 360.0
    profile = np.clip(1 - np.abs(np.arange(40) - 20) / 16, 0, 1)
    return pd.DataFrame({
        "hs": (0.5 + np.outer(peak - 0.5, profile)).ravel(),
        "direction": np.repeat(direction, 40),
    }, index=pd.date_range("2000-01-01", periods=40 * n, freq="3h"))


def true_median_maximum(years: float, bins) -> float:
    """Reference median of the largest peak in ``years``.

    A Poisson approximation: storms arrive at random at the long-run rate, so the
    median is the height with log(2) expected exceedances. The generator places
    exactly one storm every five days, which changes the result by under 0.001 m here.
    """
    def expected_storms_above(h):
        tail = np.maximum(1 + SHAPE * (h - FLOOR) / SCALE[bins], 0) ** (-1 / SHAPE)
        return STORMS_PER_YEAR * years * np.sum(SHARE[bins] * tail)
    return brentq(lambda h: expected_storms_above(h) - np.log(2), FLOOR, 15.4)


def main(folder: Path, *, plots: bool = False) -> None:
    record = invented_record()
    model = PPCMarginal.from_timeseries(
        record["hs"], "directions", covariate=record["direction"],
        n_boot=50, seed=0)
    print(f"{model.peaks.size} storm peaks in {model.record_years:.1f} years")
    print(f"Usable bootstrap fits: {model.solve_ok.sum()} of {model.n_boot}")

    rows = []
    for name, bins in [("All", list(range(8)))] + [(s, [k]) for k, s in enumerate(SECTORS)]:
        q = model.return_value(100.0, bins=bins, seed=0).quantiles
        rows.append({"sector": name, "peaks": int(np.isin(model.peaks_bin, bins).sum()),
                     "p2.5": q[0.025], "median": q[0.5], "p97.5": q[0.975],
                     "true median": true_median_maximum(100.0, bins)})
    table = pd.DataFrame(rows).set_index("sector")
    print("100-year maximum Hs (m)")
    print(table.round(2).to_string())
    save_outputs(model, folder, bin_labels=model.bin_labels, overwrite=True)

    if plots:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        ax.errorbar(table.index, table["median"],
                    yerr=[table["median"] - table["p2.5"], table["p97.5"] - table["median"]],
                    fmt="o", capsize=4, label="Fitted median and 95% interval")
        ax.plot(table.index, table["true median"], "x", label="True median")
        ax.set(xlabel="Direction sector", ylabel="100-year maximum Hs (m)")
        ax.legend()
        fig.savefig(folder / "directional.png", dpi=120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Directional extremes on invented data")
    parser.add_argument("folder", nargs="?", type=Path, default=Path("directional_output"))
    parser.add_argument("--plots", action="store_true", help="also write directional.png")
    args = parser.parse_args()
    main(args.folder, plots=args.plots)
