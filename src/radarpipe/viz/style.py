"""Shared chart style: reference palette of the dataviz guidelines (light mode).

Categorical slots 1-2 (blue, orange) were validated together: CVD dE 24.7, normal dE 33.6.
Heatmaps use the single-hue blue sequential ramp; signed quantities (velocity) use the
blue <-> red diverging pair with a neutral grey midpoint.

matplotlib is imported when the first figure is drawn, not when this module is: the processing
stages refer to their plot functions, and the live view must not pay for (or depend on) a
plotting library it never uses.
"""
from __future__ import annotations

from functools import lru_cache

SURFACE = "#fcfcfb"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]      # categorical slots 1-4, fixed order

RAMPS = {"sequential": ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
                        "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"],
         "diverging": ["#184f95", "#2a78d6", "#f0efec", "#e34948", "#a8322f"]}


@lru_cache(maxsize=None)
def colormap(name: str):
    """'sequential' (magnitude) or 'diverging' (signed) colour map."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, RAMPS[name])


def figure(nrows: int = 1, ncols: int = 1, width: float = 12.0, height: float = 4.5):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK_2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": BASELINE})
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), facecolor=SURFACE, squeeze=False)
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    return fig, axes


def style_axes(ax, title: str, xlabel: str, ylabel: str, grid: bool = True) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if grid:
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def heatmap(ax, data, extent, label: str, cmap=None, vmin=None, vmax=None, fig=None):
    image = ax.imshow(data, origin="lower", aspect="auto", cmap=cmap or colormap("sequential"), extent=extent,
                      vmin=vmin, vmax=vmax)
    if fig is not None:
        bar = fig.colorbar(image, ax=ax, pad=0.02)
        bar.set_label(label, color=INK_2)
        bar.outline.set_edgecolor(BASELINE)
    return image


def mark_point(ax, x, y, text: str, color: str = SERIES[0]) -> None:
    """Emphasised marker with a surface ring and a direct label in ink colour."""
    ax.plot(x, y, "o", markersize=8, color=color, markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
    ax.annotate(text, (x, y), xytext=(8, 6), textcoords="offset points", color=INK)


def finish(fig, title: str):
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig
