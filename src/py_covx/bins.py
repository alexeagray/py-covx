# Copyright © [2023] Shell Global Solutions International B.V. All Rights Reserved.
# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
#
# Modified work: a Python port of parts of covXtreme (CovariateBinning.m),
# https://github.com/covXtreme/covXtreme, commit 016a69aefaf8aa92307a8a9ff7a014d0c357e464.
# Changes: translated. Bins come from fixed sectors or months, not from an edge array.
# See NOTICE.md.
"""Covariate bin definitions for the PPC marginal model.

MATLAB counterpart: ``CovariateBinning.m`` (bin edges, periodic flag,
allocation). py-covx derives allocation from the bin *kind* (cardinal
directions / months) instead of storing an explicit edge array; the
edge array covXtreme needs is materialised on export by
``py_covx.ht._mat_io._bins_edges``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


CARDINAL_8 = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@dataclass
class Bins:
    """Discretisation of a 1-D covariate into integer bin indices [0, n_bins).

    Constructed via the factory methods :meth:`months` or :meth:`directions`.
    """

    n_bins: int
    labels: list[str]
    periodic: bool
    _kind: str  # "months" | "directions"
    _bin_width_deg: float | None = None  # directions only
    _offset_deg: float | None = None     # directions only

    @classmethod
    def months(cls) -> "Bins":
        return cls(
            n_bins=12,
            labels=MONTH_ABBR[:],
            periodic=True,
            _kind="months",
        )

    @classmethod
    def directions(cls, n: int = 8, offset_deg: float | None = None) -> "Bins":
        """Circular bins on [0, 360), N equal-width sectors.

        Default 8 cardinal sectors centred on 0, 45, 90, ..., 315.
        Offset is the half-width that pulls
        the bin *edges* off the cardinal points so the centres land on them.
        """
        width = 360.0 / n
        if offset_deg is None:
            offset_deg = width / 2.0
        if n == 8:
            labels = CARDINAL_8[:]
        else:
            centres = (np.arange(n) * width) % 360.0
            labels = [f"{c:.0f}deg" for c in centres]
        return cls(
            n_bins=n,
            labels=labels,
            periodic=True,
            _kind="directions",
            _bin_width_deg=width,
            _offset_deg=offset_deg,
        )

    def bin_index(self, covariate_values) -> np.ndarray:
        """Return the integer bin allocation [0, n_bins) for each value."""
        arr = np.asarray(covariate_values)

        if self._kind == "months":
            # pandas DatetimeIndex / Series.dt — accept either months 1..12
            # or pandas-typed timestamps via .month attribute on the array.
            if np.issubdtype(arr.dtype, np.datetime64):
                months_1_12 = arr.astype("datetime64[M]").astype(int) % 12 + 1
            else:
                months_1_12 = arr.astype(int)
            return (months_1_12 - 1).astype(int)

        if self._kind == "directions":
            width = self._bin_width_deg
            offset = self._offset_deg
            # shift so that bin 0 spans [-offset, +offset) about 0 degrees
            shifted = (arr + offset) % 360.0
            return (shifted // width).astype(int)

        raise ValueError(f"Unknown bins kind: {self._kind}")
