"""Report charts (matplotlib) with a fixed, colour-blind-safe palette."""

from __future__ import annotations

import numpy as np
import pandas as pd

# validated categorical palette (dataviz reference instance, fixed slot order)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def grouped_hbar(ax, data: pd.DataFrame, series, title, xlabel):
    """data: index = categories (top->bottom), columns = series."""
    cats = list(data.index)
    n = len(series)
    hgt = 0.8 / n
    ypos = np.arange(len(cats))
    xmax = data.to_numpy().max()
    for k, s in enumerate(series):
        vals = data[s].to_numpy()
        ys = ypos + (k - (n - 1) / 2) * hgt
        ax.barh(ys, vals, height=hgt, color=SERIES[k], edgecolor=SURFACE, linewidth=2, label=s)
        for yv, v in zip(ys, vals):
            ax.text(v + xmax * 0.01, yv, f"{int(v):,}", va="center", ha="left", fontsize=7.5, color=INK2)
    ax.set_yticks(ypos, cats)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.15)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    style_axes(ax)


def stacked_hbar(ax, data: pd.DataFrame, series, title, xlabel):
    cats = list(data.index)
    left = np.zeros(len(cats))
    tot = data[series].sum(1).to_numpy()
    for k, s in enumerate(series):
        vals = data[s].to_numpy()
        ax.barh(cats, vals, left=left, color=SERIES[k], edgecolor=SURFACE, linewidth=2, label=s, height=0.6)
        left += vals
    for i, t in enumerate(tot):
        ax.text(t + tot.max() * 0.01, i, f"{int(t):,}", va="center", fontsize=8, color=INK2)
    ax.invert_yaxis()
    ax.set_xlim(0, tot.max() * 1.12)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    style_axes(ax)
