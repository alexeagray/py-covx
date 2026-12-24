# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Return-value curves with bootstrap CI fans, per bin subset."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from py_covx.marginal import PPCMarginal
from py_covx.plots.style import set_album_mpl
from py_covx.return_values import return_value


def plot_return_values(
    model: PPCMarginal,
    bin_subsets: Mapping[str, Sequence[int]],
    return_periods: Sequence[float] | None = None,
    n_mc: int = 4_000,
    quantile_levels: tuple[float, float, float] = (0.025, 0.5, 0.975),
    ax: Axes | None = None,
    figsize: tuple[float, float] = (8.0, 6.0),
    xlabel: str = "Return period (years)",
    ylabel: str = "Return value",
    seed: int = 0,
) -> tuple[Figure, Axes]:
    """Plot per-subset return-value curves with shaded bootstrap CI fans.

    Parameters
    ----------
    model
        Fitted :class:`PPCMarginal`.
    bin_subsets
        Mapping ``{label: [bin indices]}`` — one line per entry.
    return_periods
        Return-period grid for the x-axis. Defaults to log-spaced 1..10 000 yr.
    n_mc, quantile_levels, seed
        Forwarded to :func:`py_covx.return_values.return_value`. The first
        and last quantiles bound the CI fan; the middle is the line.
    ax
        Optional existing Axes. When None, a new Figure+Axes is created with
        py-covx default styling applied (but without the album header — pair
        with :func:`album_header_plot` upstream for the full decoration).
    figsize
        Used only when ``ax`` is None.

    Returns
    -------
    (Figure, Axes)
    """
    if len(quantile_levels) != 3:
        raise ValueError("quantile_levels must be a (lo, mid, hi) triple")
    q_lo, q_mid, q_hi = (float(q) for q in quantile_levels)

    if return_periods is None:
        return_periods = np.geomspace(1.0, 1e4, 25)
    return_periods = np.asarray(return_periods, float)

    if ax is None:
        set_album_mpl()
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    for label, subset_bins in bin_subsets.items():
        subset_bins = [int(b) for b in subset_bins]
        if not subset_bins:
            continue
        lo, mid, hi = [], [], []
        for T in return_periods:
            rv = return_value(
                model,
                bins=subset_bins,
                T=float(T),
                n_mc=n_mc,
                quantiles=(q_lo, q_mid, q_hi),
                seed=seed,
            )
            lo.append(rv.quantiles[q_lo])
            mid.append(rv.quantiles[q_mid])
            hi.append(rv.quantiles[q_hi])
        lo = np.asarray(lo, float)
        mid = np.asarray(mid, float)
        hi = np.asarray(hi, float)

        line, = ax.plot(return_periods, mid, label=label, linewidth=2.0)
        ax.fill_between(
            return_periods, lo, hi,
            alpha=0.2, color=line.get_color(), linewidth=0,
        )

    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best", frameon=False)
    ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.5)
    return fig, ax
