# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Strip / sina plot of peaks by bin."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy import stats

from py_covx.plots.style import set_album_mpl


def _sina_jitter(
    values: np.ndarray, max_width: float = 0.30, seed: int = 0,
) -> np.ndarray:
    """Density-proportional jitter (sina-style) for a 1-D array."""
    rng = np.random.default_rng(seed)
    n = values.size
    if n < 2:
        return np.zeros(n)
    if np.allclose(values, values[0]):
        return rng.uniform(-1, 1, size=n) * max_width
    try:
        kde = stats.gaussian_kde(values)
        density = kde(values)
        density /= density.max()
    except np.linalg.LinAlgError:
        density = np.ones(n)
    return rng.uniform(-1, 1, size=n) * density * max_width


def plot_strip(
    peaks: np.ndarray,
    peaks_bin: np.ndarray,
    bin_labels: Sequence[str],
    psi_median: np.ndarray | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (8.0, 5.0),
    xlabel: str = "Bin",
    ylabel: str = "Peak value",
    marker_size: float = 14.0,
) -> tuple[Figure, Axes]:
    """Sina-style strip plot of peaks by bin index.

    Parameters
    ----------
    peaks
        1-D array of peak values.
    peaks_bin
        1-D integer array (same length) of bin indices.
    bin_labels
        Tick labels, one per bin. Length sets the displayed bin count.
    psi_median
        Optional per-bin threshold (e.g. ``model.psi`` median across boots);
        when given, drawn as horizontal tick marks per bin.
    ax
        Optional existing Axes. When None, a new Figure+Axes is created with
        py-covx default styling.
    figsize
        Used only when ``ax`` is None.

    Returns
    -------
    (Figure, Axes)
    """
    peaks = np.asarray(peaks, float)
    peaks_bin = np.asarray(peaks_bin, int)
    n_bins = len(bin_labels)

    if ax is None:
        set_album_mpl()
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    for k in range(n_bins):
        mask = peaks_bin == k
        yk = peaks[mask]
        if yk.size == 0:
            continue
        jx = _sina_jitter(yk, seed=k)
        ax.scatter(
            np.full(yk.size, k) + jx,
            yk,
            s=marker_size, alpha=0.5, edgecolor="none",
        )

    if psi_median is not None:
        psi_median = np.asarray(psi_median, float)
        for k in range(min(n_bins, psi_median.size)):
            if np.isfinite(psi_median[k]):
                ax.hlines(
                    psi_median[k], k - 0.35, k + 0.35,
                    color="#3A3A3A", linewidth=1.5,
                )

    ax.set_xticks(range(n_bins))
    ax.set_xticklabels(bin_labels, rotation=0 if n_bins <= 12 else 45)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.6, n_bins - 0.4)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    return fig, ax
