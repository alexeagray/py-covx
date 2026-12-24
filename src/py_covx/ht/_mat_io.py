# Copyright © [2023] Shell Global Solutions International B.V. All Rights Reserved.
# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
#
# Modified work: a Python port of parts of covXtreme (MarginalModel.m, CovariateBinning.m),
# https://github.com/covXtreme/covXtreme, commit 016a69aefaf8aa92307a8a9ff7a014d0c357e464.
# Changes: new Python code that writes the upstream property names and layout.
# See NOTICE.md.
"""Pure conversions: PPCMarginal ensemble state -> covXtreme MM struct dicts.

These helpers do not depend on ``scipy.io`` — they only build plain Python
dicts shaped exactly like the MATLAB ``MarginalModel`` and
``CovariateBinning`` classdef property layouts. This is the offline export
format for handing py-covx marginals to covXtreme run directly in an
Octave session: save the dicts with :func:`scipy.io.savemat`, then assign
them field by field onto empty class instances in Octave. The Octave driver
is not included.

Field names follow MATLAB convention (``Y``, ``BSInd``, etc.) so that the
.mat file produced by :func:`scipy.io.savemat` lands as a struct whose
fieldnames match the classdef. covXtreme stores Gamma parameters in the
orthogonal Cox-Reid parameterisation (``Omg`` = shape α, ``Kpp`` = α·β);
the conversion from py-covx's conventional (shape, scale) happens here.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from py_covx.bins import Bins
    from py_covx.marginal import PPCMarginal


def _bins_edges(bins: "Bins") -> tuple[np.ndarray, bool]:
    """Materialise the bin-edge array covXtreme expects, plus the periodic flag.

    ``py_covx.Bins`` derives bin allocation inline from ``_kind`` and never
    stores an explicit edge array; covXtreme's ``CovariateBinning`` *needs*
    one. Reverse-engineer it from the Bins fields:

    - **directions** (periodic, n bins, equal width = 360/n, offset = width/2):
      edges live at ``offset, offset + width, ..., offset + (n-1)*width`` on
      [0, 360). Length-n array; covXtreme treats this as one edge per bin and
      wraps the last back to the first.
    - **months** (non-periodic, 12 bins on integer months 1..12): edges at
      ``0.5, 1.5, ..., 12.5``. Length-13 array.
    """
    kind = bins._kind
    if kind == "directions":
        width = float(bins._bin_width_deg)
        offset = float(bins._offset_deg)
        edges = (np.arange(bins.n_bins) * width + offset) % 360.0
        return edges.astype(float), True
    if kind == "months":
        edges = np.arange(bins.n_bins + 1, dtype=float) + 0.5
        return edges, False
    raise ValueError(f"Unknown Bins kind: {kind!r}")


def bn_substruct(mrg: "PPCMarginal", x_at_peaks: np.ndarray) -> dict:
    """Build the ``CovariateBinning`` (``Bn``) substruct.

    ``HeffernanTawn.Fit`` reads ``Mrg(1).Bn.A`` (bin allocation, 1-based)
    and ``Mrg(1).Bn.nBin``. ``Margins`` reads ``Bn.A``. ``Contour`` reads
    edges/labels for plotting. We populate the union, plus the hidden
    fields (``LeftEdge``, ``Length``, ``IsPrd``) so the wrapped instance
    behaves correctly when later code touches them.

    Parameters
    ----------
    mrg
        Fitted PPCMarginal carrying ``peaks_bin``, ``n_bins``, ``bin_labels``,
        ``bins`` (the :class:`py_covx.Bins` instance giving edges + ``is_periodic``).
    x_at_peaks
        Per-peak covariate value (degrees for directions, integer 1..12 for
        months). Used for the ``X`` column and for the ``Bn.A`` lookup.

    Returns
    -------
    dict
        Plain-dict mirror of the MATLAB ``CovariateBinning`` properties,
        ready to be `scipy.io.savemat`-encoded under the field name ``Bn``.
    """
    n_dat = int(mrg.peaks_bin.size)
    n_bins = int(mrg.n_bins)
    if x_at_peaks.shape != (n_dat,):
        raise ValueError(
            f"x_at_peaks shape {x_at_peaks.shape} does not match "
            f"peaks_bin length ({n_dat},)"
        )

    bins = getattr(mrg, "bins", None)
    if bins is None:
        raise ValueError(
            "PPCMarginal must carry `bins` (a `py_covx.Bins`); from_peaks() "
            "instances need `mrg.bins = Bins.directions(...)` (or .months()) "
            "set before MM-struct emission"
        )
    edges, is_periodic = _bins_edges(bins)

    if is_periodic:
        # Periodic: edges has n_bins entries. LeftEdge = the edges themselves;
        # Length = circular distance to the next edge.
        left_edge = edges.reshape(-1, 1)
        nxt = np.roll(edges, -1)
        length = np.mod(nxt - edges, 360.0).reshape(-1, 1)
    else:
        # Non-periodic: edges has n_bins+1 entries.
        left_edge = edges[:-1].reshape(-1, 1)
        length = np.diff(edges).reshape(-1, 1)

    cnt = np.bincount(mrg.peaks_bin, minlength=n_bins).astype(float).reshape(-1, 1)

    return {
        "n": float(n_dat),
        "nCvr": 1.0,
        "nBin": float(n_bins),
        "nBinCvr": np.array([[float(n_bins)]]),
        "Edg": np.array([edges], dtype=object),  # cell array {nCvr x 1}
        "A": (mrg.peaks_bin + 1).astype(float).reshape(-1, 1),  # 1-based
        "Cnt": cnt,
        "BinLbl": np.array(list(mrg.bin_labels), dtype=object).reshape(-1, 1),
        # Hidden properties
        "LeftEdge": left_edge,
        "Length": length,
        "IsPrd": np.array([[1.0 if is_periodic else 0.0]]),
        "RspLbl": np.array(["Y"], dtype=object).reshape(-1, 1),
        "CvrLbl": np.array(["X"], dtype=object).reshape(-1, 1),
    }


def _ppc_is_periodic(mrg: "PPCMarginal") -> bool:
    """Periodicity flag for the marginal's covariate (defers to ``Bins``)."""
    return bool(_bins_edges(mrg.bins)[1])


def ppc_to_mm_struct(
    mrg: "PPCMarginal",
    x_at_peaks: np.ndarray,
    *,
    response_label: str,
    covariate_label: str,
    return_periods: np.ndarray | None = None,
) -> dict:
    """Emit a MATLAB-compatible ``MarginalModel`` property dict for one variable.

    The fields populated cover everything ``HeffernanTawn.Fit`` and
    ``MarginalModel.Margins`` read off the object, plus the constructor-set
    metadata (CV/smoothness slots) that the wrapper expects to find on a
    well-formed instance even when HT does not actively consume them.

    Parameters
    ----------
    mrg
        Fitted PPCMarginal carrying the ensemble arrays. Must have run
        :meth:`PPCMarginal.fit` (raises otherwise).
    x_at_peaks
        Per-peak covariate value aligned with ``mrg.peaks`` / ``mrg.peaks_bin``.
        Same array the caller passed into the Bins.bin_index() that yielded
        ``peaks_bin``. Degrees for directional, integer 1..12 for monthly.
    response_label
        Label for the response variable (e.g. ``"Hs"``, ``"Tp"``).
    covariate_label
        Label for the covariate (e.g. ``"Direction"``, ``"Month"``).
    return_periods
        Optional override for ``RtrPrd``; defaults to ``[100.0]`` to satisfy
        the MarginalModel default. Not used by HT itself.

    Returns
    -------
    dict
        Plain-dict mirror of the MATLAB ``MarginalModel`` properties, including
        the nested ``Bn`` substruct. Ready to be passed to
        :func:`scipy.io.savemat` as a value under the variable name ``MM``.
    """
    if not hasattr(mrg, "xi"):
        raise RuntimeError(
            "PPCMarginal has not been fitted; call .fit(...) before "
            "emitting an MM struct"
        )

    n_dat = int(mrg.peaks.size)
    n_boot = int(mrg.n_boot)
    n_bins = int(mrg.n_bins)
    if x_at_peaks.shape != (n_dat,):
        raise ValueError(
            f"x_at_peaks shape {x_at_peaks.shape} != ({n_dat},)"
        )

    bn = bn_substruct(mrg, x_at_peaks)
    bn["RspLbl"] = np.array([response_label], dtype=object).reshape(-1, 1)
    bn["CvrLbl"] = np.array([covariate_label], dtype=object).reshape(-1, 1)

    rtr = (
        np.array([100.0])
        if return_periods is None
        else np.asarray(return_periods, dtype=float).ravel()
    )

    # covXtreme's orthogonal Gamma parameterisation: Kpp = ω·κ where κ here
    # is the conventional Gamma scale. py-covx stores conventional shape and
    # scale; convert at emission only.
    gamma_shape = np.asarray(mrg.gamma_shape, dtype=float)
    gamma_scale = np.asarray(mrg.gamma_scale, dtype=float)
    omg = gamma_shape
    kpp = gamma_shape * gamma_scale

    # ξ on covXtreme side is [nBoot x 1] (stationary shape).
    shp = np.asarray(mrg.xi, dtype=float).reshape(-1, 1)
    # NEP same shape.
    nep = np.asarray(mrg.nep, dtype=float).reshape(-1, 1)
    # GmmLct on the MATLAB side is [nBin x 1] (constant across bootstraps);
    # py-covx stores it the same way.
    gmm_lct = np.asarray(mrg.gamma_loc, dtype=float).reshape(-1, 1)
    # BnMax: [nBin x 1].
    bn_max = np.asarray(mrg.bn_max, dtype=float).reshape(-1, 1)
    # OptSmth: CV-picked λ per replicate, [nBoot x 1].
    opt_smth = np.asarray(mrg.lam, dtype=float).reshape(-1, 1)
    # BSInd: MATLAB is 1-based.
    bs_ind = (np.asarray(mrg.bs_ind, dtype=int) + 1).astype(float)

    cv_grid = np.asarray(getattr(mrg, "lambda_grid", np.logspace(-4, 4, 10)), dtype=float)
    smth_lb = float(np.log10(cv_grid.min())) if cv_grid.size else -4.0
    smth_ub = float(np.log10(cv_grid.max())) if cv_grid.size else 4.0

    mm: dict = {
        "X": np.asarray(x_at_peaks, dtype=float).reshape(-1, 1),
        "Y": np.asarray(mrg.peaks, dtype=float).reshape(-1, 1),
        "Yrs": float(mrg.record_years),
        "RspLbl": np.array([response_label], dtype=object).reshape(-1, 1),
        "RspSavLbl": np.array([response_label], dtype=object).reshape(-1, 1),
        "CvrLbl": np.array([covariate_label], dtype=object).reshape(-1, 1),
        "nBoot": float(n_boot),
        "RtrPrd": rtr.reshape(-1, 1),
        "Bn": bn,
        "Scl": np.asarray(mrg.nu, dtype=float),
        "Shp": shp,
        "Omg": omg,
        "Kpp": kpp,
        "GmmLct": gmm_lct,
        "NEP": nep,
        "Thr": np.asarray(mrg.psi, dtype=float),
        "Rat": np.asarray(mrg.rate, dtype=float),
        "BSInd": bs_ind,
        "nCvr": 1.0,
        "nDat": float(n_dat),
        "RVSml": np.array([]),  # populated by MATLAB-side after wrap if needed
        "MarginType": "Laplace",
        "FigureFolder": "Figures",
        "BnMax": bn_max,
        # Protected CV slots — set so the wrapped instance is well-formed.
        "IsPrd": np.array([[1.0 if _ppc_is_periodic(mrg) else 0.0]]),
        "CVMth": 0.0,
        "nCV": float(getattr(mrg, "n_cv_folds", 10)),
        "nSmth": float(cv_grid.size if cv_grid.size else 10),
        "SmthLB": smth_lb,
        "SmthUB": smth_ub,
        "SmthSet": cv_grid.reshape(1, -1),
        "OptSmth": opt_smth,
        "CVLackOfFit": np.full((max(cv_grid.size, 1), n_boot), np.nan),
    }
    return mm
