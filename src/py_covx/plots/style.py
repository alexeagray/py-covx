# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
#
# The Set2 colour values are from ColorBrewer. Copyright (c) 2002 Cynthia Brewer,
# Mark Harrower, and The Pennsylvania State University. See LICENSE-ColorBrewer.txt
# for the conditions and the disclaimer.
"""Matplotlib style and album-header figure factory for py-covx.

The style is defined inline, so this module needs no style file.

Typical use::

    from py_covx.plots.style import set_album_mpl, album_header_plot
    set_album_mpl()
    fig, ax = album_header_plot(title="Return values", subtitle="grid_001",
                                number="omni", figsize=(8, 6))
    ax.plot(...)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.figure import Figure


# Set2 8-class (ColorBrewer)
_SET2 = ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3",
         "#a6d854", "#ffd92f", "#e5c494", "#b3b3b3"]


# rcParams updates, as a dict so that this module needs no asset file.
_STYLE: dict = {
    # Figure
    "figure.figsize": (8.0, 6.0),
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",

    # Colour cycle
    "axes.prop_cycle": cycler("color", _SET2),

    # Spines & axes
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#3A3A3A",
    "axes.linewidth": 0.8,
    "axes.grid": False,

    # Fonts & text
    "font.size": 11,
    "font.family": "sans-serif",
    "font.sans-serif": ["IBM Plex Sans", "Helvetica", "Arial", "sans-serif"],
    "text.color": "#1A1A1A",

    "axes.labelsize": 11,
    "axes.labelcolor": "#1A1A1A",

    # Titles (bold, left-aligned)
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.titlecolor": "#1A1A1A",
    "axes.titlepad": 10.0,
    "axes.titlelocation": "left",

    # Ticks
    "xtick.color": "#1A1A1A",
    "ytick.color": "#1A1A1A",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
}


def set_album_mpl() -> None:
    """Apply the py-covx album style as session-wide Matplotlib defaults.

    Idempotent. Call once at the start of a plotting session or once per
    figure (also fine — only changes rcParams).
    """
    plt.rcParams.update(_STYLE)


def album_header_plot(
    title: str,
    subtitle: str = "",
    number: str = "",
    figsize: tuple[float, float] = (8.0, 6.0),
) -> tuple[Figure, Axes]:
    """Create a figure with the album-art-style header.

    Layout (figure coordinates):

    * bold title, top-left
    * lighter subtitle just beneath title
    * italic ``number`` (sector label, etc.), top-right
    * thin separator line under the header
    * single Axes positioned below the header

    Parameters
    ----------
    title
        Bold left-aligned heading.
    subtitle
        Lighter weight text directly under the title (e.g. grid id).
    number
        Italic right-aligned label (e.g. sector or subset name).
    figsize
        Figure size in inches.

    Returns
    -------
    (Figure, Axes)
    """
    set_album_mpl()
    text_color = "#1A1A1A"
    line_color = "#3A3A3A"
    fig, ax = plt.subplots(figsize=figsize)

    # Title
    fig.text(
        0.06, 0.93, title,
        fontsize=14, fontweight="bold", color=text_color,
        fontfamily="sans-serif", va="bottom", ha="left",
    )
    # Subtitle (drawn just below the title baseline)
    if subtitle:
        fig.text(
            0.06, 0.93, subtitle,
            fontsize=10, fontweight="normal", color=text_color,
            fontfamily="sans-serif", va="top", ha="left",
        )
    # Right-side number / sector label
    if number:
        fig.text(
            0.95, 0.90, str(number),
            fontsize=18, fontweight="light", color=text_color,
            fontfamily="sans-serif", va="bottom", ha="right",
            style="italic",
        )

    # Separator line
    line_y = 0.90
    fig.add_artist(
        plt.Line2D(
            [0.05, 0.95], [line_y, line_y],
            transform=fig.transFigure,
            color=line_color, linewidth=0.8,
        )
    )

    # Push axes below the header
    ax.set_position([0.10, 0.08, 0.82, 0.76])
    return fig, ax
