# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Run the standalone py-covx workflow on an invented record.

    python paired_example.py [OUTPUT_FOLDER] [--plots]

Heights are in metres, periods in seconds and directions in degrees. The numbers
describe no real place.
"""

from __future__ import annotations

import argparse
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from py_covx import HTConditional, PPCMarginal, decluster_peaks, save_outputs


def invented_record(years: int = 6, seed: int = 7) -> pd.DataFrame:
    """A 6-hourly paired record from an AR(1) log height."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2010-01-01", periods=years * 1461, freq="6h")
    noise = rng.standard_normal((3, index.size))
    state = np.zeros(index.size)
    for i in range(1, index.size):
        state[i] = 0.85 * state[i - 1] + 0.22 * noise[0, i]
    hs = 2.0 * np.exp(state)
    return pd.DataFrame({
        "hs": hs,
        "tp": 4.5 * hs**0.4 * np.exp(0.06 * noise[1]),
        "direction": np.mod(240.0 + 60.0 * noise[2], 360.0),
    }, index=index)


def main(folder: Path, *, plots: bool = False) -> None:
    record = invented_record()
    print(f"{decluster_peaks(record['hs']).size} storm peaks")

    marginal = PPCMarginal.from_timeseries(
        record["hs"], "directions", covariate=record["direction"], n_bins=4,
        n_boot=5, n_cv_folds=4, seed=0, gp_solver="powell")
    level = marginal.return_value(100.0, n_mc=1000, seed=0).quantiles[0.5]
    save_outputs(marginal, folder / "marginal", bin_labels=marginal.bin_labels, n_mc=1000,
                 overwrite=True)

    ht = HTConditional.from_timeseries(
        record["hs"], record["tp"], "directions", covariate=record["direction"], n_bins=4,
        conditioning_label="Hs (m)", associated_label="Tp (s)")
    ht.fit_marginals(n_boot=5, n_cv_folds=4, seed=0).fit_ht(seed=0)
    contour = ht.contour([100.0], n_sml=4000, n_grd=30, seed=0)
    height, period = contour.lock_points[-1, 0]
    vertices = contour.contours[-1][0].shape[1]
    print(f"100-year height, median of the maximum: {level:.2f} m")
    print(f"Lock point: {height:.2f} m, {period:.2f} s. Contour: {vertices} vertices")
    print("100-year lock points by direction sector")
    print(ht.design_conditions([100.0]).round(2).to_string(index=False))
    assert np.isfinite([level, height, period]).all()

    if plots:
        import matplotlib

        matplotlib.use("Agg")
        marginal.plot_return_values(n_mc=200, ylabel="Hs (m)")[0].savefig(folder / "marginal.png")
        ht.plot_contours_with_peaks().savefig(folder / "contour.png")
    print(f"Wrote {sorted(p.name for p in folder.rglob('*') if p.is_file())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Paired extremes on invented data", allow_abbrev=False)
    parser.add_argument("folder", nargs="?", type=Path,
                        help="output folder (default: a temporary folder removed on exit)")
    parser.add_argument("--plots", action="store_true",
                        help="also write marginal.png and contour.png")
    args = parser.parse_args()
    with warnings.catch_warnings():
        # Trial steps of the optimiser outside the support give NaN by design.
        warnings.simplefilter("ignore", RuntimeWarning)
        if args.folder is None:
            with tempfile.TemporaryDirectory() as scratch:
                main(Path(scratch), plots=args.plots)
        else:
            main(args.folder, plots=args.plots)
