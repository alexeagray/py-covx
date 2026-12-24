# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""py-covx plot module — matplotlib outputs in the album-header style.

Plots all return ``(Figure, Axes)`` tuples and accept an optional ``ax``
argument; when called without ``ax`` they create a figure with the py-covx
default styling applied. For the full album-header decoration (title /
subtitle / right-label / separator) use :func:`album_header_plot` to make
the figure and pass an Axes carved out of it to the plot function.
"""

# Checked first: every module below, and each lazy plot method of PPCMarginal,
# passes through this package. Only an absent package is translated, so an error
# from inside an installed Matplotlib or its backend reaches the caller unchanged.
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

from py_covx.plots.ensemble import plot_ensemble
from py_covx.plots.return_values import plot_return_values
from py_covx.plots.strip import plot_strip
from py_covx.plots.style import album_header_plot, set_album_mpl

__all__ = [
    "album_header_plot",
    "set_album_mpl",
    "plot_return_values",
    "plot_strip",
    "plot_ensemble",
]
