# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic plots for :class:`~py_covx.HTConditional`.

Five plot functions accepting an ``HTConditional`` instance plus an
optional ``ax`` (or grid of axes). Used by ``HTConditional.plot_*``
methods. No hardcoded colours — matplotlib's default cycle is left
intact so a Plotly/mpl template can be applied later.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

# Same rule as py_covx.plots: translate only an absent package.
try:
    import cycler  # noqa: F401
    import matplotlib  # noqa: F401
except ModuleNotFoundError as exc:
    if exc.name not in ("cycler", "matplotlib"):
        raise
    raise ModuleNotFoundError(
        f"py_covx plotting needs {exc.name}, which is not installed. "
        "Install py-covx with its 'plots' extra (Matplotlib and cycler).",
        name=exc.name,
    ) from exc

import matplotlib.pyplot as plt

if TYPE_CHECKING:
    import pandas as pd

    from py_covx.ht.conditional import HTConditional
    from py_covx.ht.contour import HTDnsContourResult


def _require_fit_ht(ht: "HTConditional") -> None:
    if not getattr(ht, "_fitted", False):
        raise RuntimeError(
            "HTConditional must be fitted (call .fit_ht()) before plotting"
        )
    ht._require_fitted()    # also rejects marginals changed since the fit


def _require_marginals_fitted(ht: "HTConditional") -> None:
    if not hasattr(ht.mrg_x, "xi"):
        raise RuntimeError(
            "marginals must be fitted (call .fit_marginals()) before plotting"
        )
    ht._require_marginals()


# --------------------------------------------------------------------- Plot 1

def plot_peaks_overview(
    ht: "HTConditional",
    *,
    timeseries: "pd.Series | None" = None,
    fig=None, figsize=(12, 9),
):
    """Top: full conditioning timeseries with picked peaks. Bottom-left:
    paired-peak scatter coloured by covariate. Bottom-right: polar
    histogram of peak counts per sector (directional only) or per month.
    """
    import pandas as pd

    _require_marginals_fitted(ht)
    mrg_x, mrg_y = ht.mrg_x, ht.mrg_y
    is_directional = mrg_x.covariate_kind == "directions"

    if fig is None:
        fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.2])
    ax_ts = fig.add_subplot(gs[0, :])
    ax_sc = fig.add_subplot(gs[1, 0])
    ax_polar = fig.add_subplot(gs[1, 1], projection="polar" if is_directional else None)

    # Top: timeseries + peaks
    ts = timeseries if timeseries is not None else getattr(ht, "_source_conditioning", None)
    if ts is not None:
        ax_ts.plot(ts.index, ts.values, lw=0.4, alpha=0.6,
                   label=f"{ht.conditioning_label} (raw)")
    peak_times = getattr(mrg_x, "_peak_times", None)
    if peak_times is not None:
        ax_ts.plot(peak_times, mrg_x.peaks, ".", markersize=4,
                   label=f"Picked peaks ({mrg_x.peaks.size})")
    else:
        ax_ts.plot(np.arange(mrg_x.peaks.size), mrg_x.peaks, ".",
                   label=f"Picked peaks ({mrg_x.peaks.size})")
        ax_ts.set_xlabel("Peak index")
    ax_ts.set_ylabel(f"{ht.conditioning_label}")
    ax_ts.set_title("Conditioning timeseries with picked peaks")
    ax_ts.legend(loc="upper right")
    ax_ts.grid(alpha=0.3)

    # Bottom-left: paired scatter
    cov_at_peaks = getattr(mrg_x, "_covariate_at_peaks", None)
    if cov_at_peaks is not None:
        sc = ax_sc.scatter(mrg_x.peaks, mrg_y.peaks,
                           c=cov_at_peaks, cmap="hsv", s=8, alpha=0.6)
        cb = fig.colorbar(sc, ax=ax_sc, shrink=0.85)
        cb.set_label("Direction [°]" if is_directional else "Covariate")
    else:
        ax_sc.scatter(mrg_x.peaks, mrg_y.peaks, s=8, alpha=0.6)
    ax_sc.set_xlabel(f"{ht.conditioning_label} at peak")
    ax_sc.set_ylabel(f"{ht.associated_label} at peak")
    ax_sc.set_title(f"Paired peaks: {ht.conditioning_label} vs {ht.associated_label}")
    ax_sc.grid(alpha=0.3)

    # Bottom-right: per-sector / per-month histogram
    counts = np.bincount(mrg_x.peaks_bin, minlength=mrg_x.n_bins)
    if is_directional:
        centres_deg = np.arange(mrg_x.n_bins) * (360.0 / mrg_x.n_bins)
        theta = np.deg2rad((90.0 - centres_deg) % 360.0)
        width = 2 * np.pi / mrg_x.n_bins
        ax_polar.bar(theta, counts, width=width, bottom=0.0,
                     alpha=0.7, edgecolor="k", linewidth=0.5)
        ax_polar.set_theta_zero_location("N")
        ax_polar.set_theta_direction(-1)
        ax_polar.set_xticks(theta)
        ax_polar.set_xticklabels(mrg_x.bin_labels)
    else:
        ax_polar.bar(range(mrg_x.n_bins), counts, alpha=0.7,
                     edgecolor="k", linewidth=0.5)
        ax_polar.set_xticks(range(mrg_x.n_bins))
        ax_polar.set_xticklabels(mrg_x.bin_labels)
        ax_polar.set_xlabel("Sector")
        ax_polar.set_ylabel("count")
    ax_polar.set_title(f"Peaks per sector ({mrg_x.peaks.size} total)")

    fig.tight_layout()
    return fig


# --------------------------------------------------------------------- Plot 2

def plot_return_values(
    ht: "HTConditional",
    *,
    variable: str = "conditioning",   # "conditioning" or "associated"
    return_periods=None,
    n_mc: int = 4000,
    quantile_levels=(0.025, 0.5, 0.975),
    fig=None, figsize=None,
):
    """Per-sector + omni return-value curves with bootstrap CI fans for
    the marginal model of either the conditioning or associated variable.
    """
    _require_marginals_fitted(ht)
    if variable == "conditioning":
        mrg, label = ht.mrg_x, ht.conditioning_label
    elif variable == "associated":
        mrg, label = ht.mrg_y, ht.associated_label
    else:
        raise ValueError("variable must be 'conditioning' or 'associated'")

    if return_periods is None:
        return_periods = np.array([1, 2, 5, 10, 25, 50, 100, 250, 500],
                                  dtype=float)
    rps = np.asarray(return_periods, dtype=float)

    n_cols = 3
    n_rows = math.ceil((mrg.n_bins + 1) / n_cols)
    if figsize is None:
        figsize = (13, 3.0 * n_rows)
    if fig is None:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize,
                                 squeeze=False, sharex=True)
    else:
        axes = np.asarray(fig.axes).reshape(n_rows, n_cols)

    cells = [(lab, [k]) for k, lab in enumerate(mrg.bin_labels)] + [("Omni", None)]
    for ci, (cell_label, bins) in enumerate(cells):
        ax = axes[ci // n_cols, ci % n_cols]
        try:
            qs = {q: [] for q in quantile_levels}
            for T in rps:
                rv = mrg.return_value(
                    T=float(T), bins=bins, n_mc=n_mc,
                    quantiles=quantile_levels, seed=ci,
                )
                for q in quantile_levels:
                    qs[q].append(rv.quantiles[q])
            p_lo = np.asarray(qs[quantile_levels[0]])
            p_med = np.asarray(qs[quantile_levels[len(quantile_levels) // 2]])
            p_hi = np.asarray(qs[quantile_levels[-1]])
            ax.fill_between(rps, p_lo, p_hi, alpha=0.25,
                            label=f"{int(quantile_levels[0]*100)}-{int(quantile_levels[-1]*100)}%"
                            if ci == 0 else None)
            ax.plot(rps, p_med, "-",
                    label="median" if ci == 0 else None)
        except Exception as exc:
            ax.text(0.5, 0.5, f"(skipped: {exc.__class__.__name__})",
                    ha="center", va="center", transform=ax.transAxes)
        ax.set_xscale("log")
        ax.set_title(cell_label)
        ax.grid(alpha=0.3, which="both")
        if ci // n_cols == n_rows - 1:
            ax.set_xlabel("Return period [years]")
        if ci % n_cols == 0:
            ax.set_ylabel(label)
        if ci == 0:
            ax.legend(loc="upper left", fontsize=8)

    for k in range(len(cells), n_rows * n_cols):
        axes[k // n_cols, k % n_cols].axis("off")
    fig.suptitle(f"{label} return values by sector + omni "
                 f"(n_boot={mrg.n_boot})", y=1.0)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------- Plot 3

def plot_parameter_distributions(ht: "HTConditional", *, fig=None, figsize=(12, 9)):
    """Bootstrap histograms of α (per-bin overlay), β, μ, σ."""
    _require_fit_ht(ht)
    mrg_x = ht.mrg_x
    if fig is None:
        fig, axes = plt.subplots(2, 2, figsize=figsize)
    else:
        axes = np.asarray(fig.axes).reshape(2, 2)

    # α per bin
    ax = axes[0, 0]
    alpha = np.asarray(ht.alpha, float).reshape(-1, ht.n_boot)
    for k in range(alpha.shape[0]):
        finite = np.isfinite(alpha[k])
        if not finite.any():
            continue
        label = (mrg_x.bin_labels[k]
                 if alpha.shape[0] == mrg_x.n_bins else "α (stationary)")
        ax.hist(alpha[k, finite], bins=12, alpha=0.5,
                histtype="stepfilled", label=label)
    ax.axvline(0, ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel("α")
    ax.set_ylabel("count")
    ax.set_title("α bootstrap distribution per sector")
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    for ax, name, attr in [
        (axes[0, 1], "β", ht.beta),
        (axes[1, 0], "μ", ht.mu),
        (axes[1, 1], "σ", ht.sigma),
    ]:
        v = np.asarray(attr, float).ravel()
        v = v[np.isfinite(v)]
        ax.hist(v, bins=15, alpha=0.7, edgecolor="k", linewidth=0.5)
        ax.axvline(np.median(v), ls="--", lw=1.0,
                   label=f"median={np.median(v):+.3f}")
        ax.set_xlabel(name)
        ax.set_ylabel("count")
        ax.set_title(f"{name} bootstrap distribution (stationary)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(f"H&T parameter ensembles (n_boot={ht.n_boot}, "
                 f"non_stationary=(α={ht.non_stationary[0]}, "
                 f"β={ht.non_stationary[1]}, μ={ht.non_stationary[2]}, "
                 f"σ={ht.non_stationary[3]}))", y=1.0)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------- Plot 4

def plot_standard_scatter(ht: "HTConditional", *, i_bt: int = 0,
                           fig=None, figsize=None):
    """Paired peaks on Laplace margins with H&T mean ±σ envelope per sector."""
    from py_covx.ht.margins import mrg_to_laplace

    _require_fit_ht(ht)
    mrg_x = ht.mrg_x
    n_bins = mrg_x.n_bins

    _, x_lap = mrg_to_laplace(mrg_x, i_bt)
    _, y_lap = mrg_to_laplace(ht.mrg_y, i_bt)
    a = mrg_x.peaks_bin[mrg_x.bs_ind[:, i_bt]]
    thr = float(ht.threshold[i_bt])

    alpha_arr = np.asarray(ht.alpha)[..., i_bt]
    beta = float(np.asarray(ht.beta)[0, 0, i_bt])
    mu = float(np.asarray(ht.mu)[0, 0, i_bt])
    sigma = float(np.asarray(ht.sigma)[0, 0, i_bt])
    n_alpha = alpha_arr.shape[0]

    x_line = np.linspace(thr, max(np.nanmax(x_lap), thr + 5.0), 50)

    n_cols = 3
    n_rows = math.ceil((n_bins + 1) / n_cols)
    if figsize is None:
        figsize = (13, 3.0 * n_rows)
    if fig is None:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    else:
        axes = np.asarray(fig.axes).reshape(n_rows, n_cols)

    cells = [(lab, k) for k, lab in enumerate(mrg_x.bin_labels)] + [("Omni", None)]
    for ci, (label, k) in enumerate(cells):
        ax = axes[ci // n_cols, ci % n_cols]
        mask = np.ones_like(x_lap, bool) if k is None else (a == k)
        ax.scatter(x_lap[mask], y_lap[mask], s=8, alpha=0.5)
        ax.axvline(thr, ls="--", lw=0.8, alpha=0.6,
                   label=f"HT thr ({thr:.2f})" if ci == 0 else None)

        alpha_idx = k if (k is not None and n_alpha > 1) else 0
        if k is not None and np.isfinite(alpha_arr[alpha_idx, 0]):
            alpha_k = float(alpha_arr[alpha_idx, 0])
            mean_y = alpha_k * x_line + (x_line ** beta) * mu
            std_y = (x_line ** beta) * sigma
            ax.plot(x_line, mean_y, "-",
                    label=f"H&T (α={alpha_k:+.2f}, β={beta:+.2f})"
                    if ci == 0 else None)
            ax.fill_between(x_line, mean_y - std_y, mean_y + std_y,
                            alpha=0.15,
                            label="±σ" if ci == 0 else None)
        ax.set_title(label)
        ax.grid(alpha=0.3)
        if ci // n_cols == n_rows - 1:
            ax.set_xlabel(f"{ht.conditioning_label} on Laplace scale")
        if ci % n_cols == 0:
            ax.set_ylabel(f"{ht.associated_label} on Laplace scale")
        if ci == 0:
            ax.legend(loc="upper left", fontsize=7)

    for ci in range(len(cells), n_rows * n_cols):
        axes[ci // n_cols, ci % n_cols].axis("off")
    fig.suptitle(f"Paired peaks on Laplace margins, bootstrap rep {i_bt}", y=1.0)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------- Plot 5

def plot_contours_with_peaks(
    ht: "HTConditional",
    *,
    return_periods=None,
    contour_result: "HTDnsContourResult | None" = None,
    n_sml: int = 400_000,
    n_grd: int = 100,
    fig=None, figsize=None,
):
    """HTDns contours overlaid on the actual paired peaks per sector."""
    _require_fit_ht(ht)
    ht._require_solve_ok("plot contours")
    mrg_x, mrg_y = ht.mrg_x, ht.mrg_y

    if contour_result is None:
        cached = ht.last_contour
        if (cached is not None
                and (return_periods is None
                     or list(cached.return_periods) == list(return_periods))):
            contour_result = cached
        else:
            if return_periods is None:
                return_periods = [10.0, 100.0]
            contour_result = ht.contour(
                return_periods=return_periods,
                n_sml=n_sml, n_grd=n_grd,
            )
    rps = contour_result.return_periods

    n_cols = 3
    n_rows = math.ceil((mrg_x.n_bins + 1) / n_cols)
    if figsize is None:
        figsize = (13, 3.0 * n_rows)
    if fig is None:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    else:
        axes = np.asarray(fig.axes).reshape(n_rows, n_cols)

    cells = [(lab, k) for k, lab in enumerate(mrg_x.bin_labels)] + [("Omni", None)]
    for ci, (label, k) in enumerate(cells):
        ax = axes[ci // n_cols, ci % n_cols]
        mask = (np.ones_like(mrg_x.peaks, bool) if k is None
                else (mrg_x.peaks_bin == k))
        ax.scatter(mrg_x.peaks[mask], mrg_y.peaks[mask], s=6, alpha=0.4)
        for il, T in enumerate(rps):
            c = contour_result.contours[ci][il]
            if c is None or c.size == 0:
                continue
            ax.plot(c[0, :], c[1, :], "-", lw=1.1,
                    label=f"{int(T)}yr" if ci == 0 else None)
        for il in range(len(rps)):
            lp = contour_result.lock_points[ci, il, :]
            if np.isfinite(lp).all():
                ax.plot(lp[0], lp[1], "o", markersize=6, fillstyle="none")
        ax.set_title(f"{label} ({int(mask.sum())} peaks)")
        ax.grid(alpha=0.3)
        if ci // n_cols == n_rows - 1:
            ax.set_xlabel(ht.conditioning_label)
        if ci % n_cols == 0:
            ax.set_ylabel(ht.associated_label)
        if ci == 0:
            ax.legend(fontsize=8, loc="lower right")

    for ci in range(len(cells), n_rows * n_cols):
        axes[ci // n_cols, ci % n_cols].axis("off")
    fig.suptitle("HTDns contours overlaid on paired peaks", y=1.0)
    fig.tight_layout()
    return fig
