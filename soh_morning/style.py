"""Shared chart colors and axis helpers."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# Shared colors — one meaning per series across all charts.
COLORS = {
    "Exited MEG": "#1f4e79",
    "Entered MEG": "#5b8c5a",
    "crude": "#8b4513",
    "likely_crude": "#c47a2c",
    "products": "#2a6f7f",
    "ballast": "#8a8a8a",
    "unknown": "#b0b0b0",
    "other": "#6b6b6b",
    "Dark/Unknown Route": "#6b6b6b",  # route only — not "dark fleet"
    "Iranian Route": "#c47a2c",
    "Omani Route": "#2a6f7f",
    "IMO Route": "#5b8c5a",
    "dark fleet": "#a03c3c",
    "clean fleet": "#1f4e79",
}


def style_date_axis(ax, *, step: int = 7) -> None:
    """Thin crowded daily labels to roughly weekly; always keep the last day."""
    ticks = np.asarray(ax.get_xticks(), dtype=float)
    labels = [t.get_text() for t in ax.get_xticklabels()]
    if len(ticks) > step + 1 and len(labels) == len(ticks):
        keep = list(range(0, len(ticks), step))
        if keep[-1] != len(ticks) - 1:
            keep.append(len(ticks) - 1)
        ax.set_xticks(ticks[keep])
        ax.set_xticklabels([labels[i] for i in keep])
    ax.tick_params(axis="x", rotation=45)
    for label in ax.get_xticklabels():
        label.set_ha("right")


def add_mav_callout(ax, daily_ma: pd.Series) -> None:
    """Lower-left chip: date | latest MAV print | MAV DoD (green/red)."""
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea

    ma = daily_ma.dropna()
    if len(ma) < 2:
        return
    latest = float(ma.iloc[-1])
    dod = latest - float(ma.iloc[-2])
    date_str = pd.Timestamp(ma.index[-1]).strftime("%d %b")
    dod_color = "#2d6a2d" if dod >= 0 else "#a03c3c"
    pack = HPacker(
        children=[
            TextArea(date_str, textprops=dict(size=9, weight="bold", color="black")),
            TextArea(f"  {latest:,.2f}  ", textprops=dict(size=9, color="black")),
            TextArea(f"{dod:+.2f}", textprops=dict(size=9, color=dod_color)),
        ],
        align="center",
        pad=0,
        sep=0,
    )
    box = AnchoredOffsetbox(
        loc="lower left",
        child=pack,
        pad=0.4,
        borderpad=0.5,
        frameon=True,
        prop=dict(size=9),
    )
    box.patch.set_boxstyle("round,pad=0.35")
    box.patch.set_facecolor("white")
    box.patch.set_edgecolor("#c8c8c8")
    box.patch.set_alpha(0.95)
    ax.add_artist(box)


def style_mbbl_yaxis(ax) -> None:
    """Fixed 1 mbbl major ticks; mirror scale on the right."""
    ax.yaxis.set_major_locator(mticker.MultipleLocator(1))
    ax_r = ax.twinx()
    ax_r.set_ylim(ax.get_ylim())
    ax_r.yaxis.set_major_locator(mticker.MultipleLocator(1))
    ax_r.spines["right"].set_visible(True)
    left_color = ax.spines["left"].get_edgecolor()
    if isinstance(left_color, tuple) and len(left_color) == 4 and left_color[3] == 0:
        left_color = "black"
    ax_r.spines["right"].set_color(left_color)
    ax_r.spines["right"].set_linewidth(ax.spines["left"].get_linewidth() or 1.0)
    ax.callbacks.connect("ylim_changed", lambda a: ax_r.set_ylim(a.get_ylim()))


# Back-compat aliases used by extracted notebook code.
_style_date_axis = style_date_axis
_add_mav_callout = add_mav_callout
_style_mbbl_yaxis = style_mbbl_yaxis

__all__ = [
    "COLORS",
    "style_date_axis",
    "add_mav_callout",
    "style_mbbl_yaxis",
    "_style_date_axis",
    "_add_mav_callout",
    "_style_mbbl_yaxis",
]
