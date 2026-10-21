"""§10d capacity pulse (unladen entry volumes)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from soh_morning.crossings import PeriodContext
from soh_morning.style import _add_mav_callout, _style_date_axis, _style_mbbl_yaxis

CLASS_CAPACITY_KB = {
    "VLCC": 2000,
    "Aframax/LR2": 900,
    "Suezmax/LR3": 1400,
    "ULCC": 2000,
    "AFRA": 800,
    "LR2": 1000,
}


def plot_capacity_pulse(
    ctx: PeriodContext,
    df: pd.DataFrame | None = None,
    *,
    direction: str = "Entered MEG",
    sanctioned: bool | None = False,
    loading_state: str | None = "Ballast",
    afra_classes: list[str] | None = None,
    class_capacity_kb: dict[str, float] | None = None,
    ma_window: int = 7,
    title: str | None = None,
    show: bool = True,
) -> pd.DataFrame:
    """Daily capacity (mbbl) bars + moving average. Input lookup stays in kb."""
    base = ctx.period if df is None else df
    capacity_map = CLASS_CAPACITY_KB if class_capacity_kb is None else class_capacity_kb
    classes = (
        ["VLCC", "Aframax/LR2", "Suezmax/LR3", "ULCC", "AFRA", "LR2"]
        if afra_classes is None
        else list(afra_classes)
    )

    filtered = base.loc[base["Direction"].eq(direction)].copy()
    if sanctioned is not None:
        filtered = filtered.loc[filtered["sanctioned_any"].eq(sanctioned)]
    if loading_state is not None:
        filtered = filtered.loc[filtered["Loading State"].eq(loading_state)]
    filtered = filtered.loc[filtered["afra_class"].isin(classes)]

    filtered["capacity_kb"] = filtered["afra_class"].map(capacity_map)
    filtered = filtered.dropna(subset=["capacity_kb"])

    day_index = pd.date_range(
        pd.Timestamp(ctx.start_date), pd.Timestamp(ctx.end), freq="D"
    )
    daily = (
        filtered.assign(day=filtered["Crossing Date"].dt.normalize())
        .groupby("day")["capacity_kb"]
        .sum()
        .reindex(day_index, fill_value=0.0)
        .sort_index()
    )
    daily_ma = daily.rolling(ma_window, min_periods=ma_window).mean()
    daily_mbbl = daily / 1_000
    daily_ma_mbbl = daily_ma / 1_000

    if title is None:
        title = "Unladen entry volumes - VLCC + Aframax/LR2 + Suezmax/LR3"

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(daily_mbbl))
    ax.bar(x, daily_mbbl.to_numpy(), color="#1f4e79", width=0.7, label="Capacity/d")
    ax.plot(
        x,
        daily_ma_mbbl.to_numpy(),
        color="#c47a2c",
        linewidth=2,
        marker="o",
        markersize=4,
        label=f"MAV-{ma_window}D",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%d %b") for d in daily_mbbl.index])
    _style_date_axis(ax)
    _style_mbbl_yaxis(ax)
    _add_mav_callout(ax, daily_ma_mbbl)
    ax.set_ylabel("Entry volume (mbbl)")
    ax.set_title(f"{title} — {ctx.period_label}")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    if show:
        plt.show()

    out = pd.DataFrame(
        {"capacity_mbbl": daily_mbbl, f"mav_{ma_window}d_mbbl": daily_ma_mbbl}
    )
    out.index.name = "day"
    return out
