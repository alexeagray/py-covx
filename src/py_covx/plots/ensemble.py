# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Ensemble-health diagnostics: xi distribution + per-bin parameter boxes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from py_covx._gp_solver import is_nonlegacy_model
from py_covx.marginal import PPCMarginal
from py_covx.plots.style import set_album_mpl


def plot_ensemble(
    model: PPCMarginal,
    bin_labels: Sequence[str] | None = None,
    ax: tuple[Axes, Axes, Axes] | None = None,
    figsize: tuple[float, float] = (8.0, 8.0),
) -> tuple[Figure, tuple[Axes, Axes, Axes]]:
    """Three-panel bootstrap-ensemble overview.

    Panels (top → bottom):

    * **xi** — histogram of the shared GP shape across replicates.
    * **nu**  — per-bin box of the GP scale (one box per bin).
    * **psi** — per-bin box of the threshold (one box per bin).

    Parameters
    ----------
    model
        Fitted :class:`PPCMarginal`.
    bin_labels
        Optional per-bin labels. Defaults to integer indices.
    ax
        Optional triple of existing Axes. When None, a new Figure with three
        stacked axes is created.
    figsize
        Used only when ``ax`` is None.

    Returns
    -------
    (Figure, (xi_ax, nu_ax, psi_ax))
    """
    n_bins = model.n_bins
    if bin_labels is None:
        bin_labels = [str(k) for k in range(n_bins)]
    if len(bin_labels) != n_bins:
        raise ValueError(
            f"bin_labels length {len(bin_labels)} != model.n_bins {n_bins}"
        )

    if ax is None:
        set_album_mpl()
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(3, 1, figsize=figsize,
                                  gridspec_kw={"height_ratios": [1, 1.5, 1.5]})
        ax_xi, ax_nu, ax_psi = axes
        fig.subplots_adjust(hspace=0.45)
    else:
        ax_xi, ax_nu, ax_psi = ax
        fig = ax_xi.figure

    nonlegacy = is_nonlegacy_model(model)
    if nonlegacy:
        ok_mask = np.asarray(model.solve_ok, bool)
        n_failed = int((~ok_mask).sum())
    else:
        ok_mask = np.ones(model.n_boot, dtype=bool)
        n_failed = 0

    # ---- panel 1: xi histogram
    xi_valid = model.xi[ok_mask]
    xi = xi_valid[np.isfinite(xi_valid)]
    if xi.size:
        ax_xi.hist(xi, bins=min(20, max(5, xi.size // 5)), edgecolor="#3A3A3A",
                   linewidth=0.6)
        for q, ls in [(0.025, ":"), (0.5, "-"), (0.975, ":")]:
            ax_xi.axvline(np.quantile(xi, q), color="#3A3A3A",
                          linewidth=1.0, linestyle=ls)
    if nonlegacy and n_failed > 0:
        ax_xi.text(
            0.99, 0.94,
            f"Excluded {n_failed}/{model.n_boot} failed replicates",
            transform=ax_xi.transAxes, ha="right", va="top", fontsize=8,
        )
    ax_xi.set_xlabel("xi (shared GP shape)")
    ax_xi.set_ylabel("Replicate count")

    # ---- panel 2: per-bin nu boxes
    nu_data = [
        model.nu[k, ok_mask][np.isfinite(model.nu[k, ok_mask])]
        for k in range(n_bins)
    ]
    _draw_boxes(ax_nu, nu_data, bin_labels, ylabel="nu (per-bin GP scale)")

    # ---- panel 3: per-bin psi boxes
    psi_data = [
        model.psi[k, ok_mask][np.isfinite(model.psi[k, ok_mask])]
        for k in range(n_bins)
    ]
    _draw_boxes(ax_psi, psi_data, bin_labels, ylabel="psi (per-bin threshold)")

    return fig, (ax_xi, ax_nu, ax_psi)


def _draw_boxes(ax: Axes, data: list[np.ndarray],
                bin_labels: Sequence[str], ylabel: str) -> None:
    """Box plot helper with the album style applied."""
    positions = np.arange(len(data))
    # Filter empty bins (matplotlib boxplot fails on them) — use NaN placeholder
    safe_data = [d if d.size else np.array([np.nan]) for d in data]
    bp = ax.boxplot(
        safe_data,
        positions=positions,
        widths=0.6,
        patch_artist=False,
        showfliers=False,
        whis=(2.5, 97.5),
    )
    for line in bp["medians"]:
        line.set_color("#1A1A1A")
        line.set_linewidth(1.5)
    for key in ("boxes", "whiskers", "caps"):
        for line in bp[key]:
            line.set_color("#3A3A3A")
            line.set_linewidth(0.8)

    ax.set_xticks(positions)
    ax.set_xticklabels(bin_labels, rotation=0 if len(bin_labels) <= 12 else 45)
    ax.set_xlim(-0.6, len(bin_labels) - 0.4)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
