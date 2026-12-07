"""Orchestrate the morning Word-report Summary pack."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import HTML, display

from desk_daily import (
    HORMUZ_TOTALS,
    build_desk_artifacts,
    plot_blockade_vs_soh_east,
    render_combined_html,
)
from paths import OUTPUT
from soh_morning.capacity import plot_capacity_pulse
from soh_morning.crossings import PeriodContext, load_enriched_crossings
from soh_morning.loadings import LoadingsResult, run_loadings_vs_exits
from soh_morning.mtd import manual_adjustments_monthly, show_mtd_tables
from soh_morning.snapshots import show_retro_adds


@dataclass
class MorningSummary:
    ctx: PeriodContext
    loadings: LoadingsResult


def apply_mpl_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )


def run_morning_summary(
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    refresh_kpler: bool = False,
    ensure_combined_desk: bool = True,
    include_jask_in_east_ma: bool = False,
    mtd_as_of: date | None = None,
) -> MorningSummary:
    """
    Produce the auto Summary block from report_morning_soh.docx:

    1. Retroactively added table
    2. SoH exits by cargo origin (+ STS) + Hormuz loadings + load vs exit charts
    3. Unladen entry volumes
    4. MTD loadings tables
    5. Manual adjustments monthly pivots
    6. Combined blockade + Hormuz daily panel
    """
    apply_mpl_style()
    ctx = load_enriched_crossings(start_date=start_date, end_date=end_date)

    print("\n=== Retroactively added ===")
    show_retro_adds(ctx)

    print("\n=== Loadings / exits charts (§10e) ===")
    loadings = run_loadings_vs_exits(
        ctx,
        refresh_kpler=refresh_kpler,
        include_jask_in_east_ma=include_jask_in_east_ma,
        morning_only=True,
    )

    print("\n=== Unladen entry volumes (§10d) ===")
    plot_capacity_pulse(ctx)

    print("\n=== MTD loadings (§10f) ===")
    show_mtd_tables(
        ctx,
        load_kpler_hz=loadings.load_kpler_hz,
        load_manual_hz=loadings.load_manual_hz,
        realized_loads=loadings.realized_loads,
        include_jask=include_jask_in_east_ma,
        as_of=mtd_as_of,
    )

    print("\n=== Manual adjustments ===")
    manual_adjustments_monthly(loadings.manual_adj)

    # Keep Hormuz daily totals CSV fresh for desk_daily join.
    soh = loadings.load_kpler_hz.add(loadings.load_manual_hz, fill_value=0.0).sum(axis=1)
    yanbu = loadings.yanbu_daily.reindex(soh.index, fill_value=0.0)
    east = loadings.east_daily.reindex(soh.index, fill_value=0.0)
    daily = pd.DataFrame(
        {
            "SoH": soh,
            "SoH+Yanbu": soh + yanbu,
            # Blockade compare series: Hormuz-side + east coast, no Red Sea/Yanbu.
            "SoH+East": soh + east,
            "SoH+Yanbu+East": soh + yanbu + east,
        }
    )
    daily.index = pd.to_datetime(daily.index).date
    daily.index.name = "date"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    daily.round(2).to_csv(HORMUZ_TOTALS)
    print(f"Wrote {HORMUZ_TOTALS}")

    if ensure_combined_desk:
        print("\n=== Combined blockade + Hormuz desk ===")
        combined = build_desk_artifacts(refresh_outbound=True)
        display(combined.tail(14))
        display(HTML(render_combined_html(combined)))
        print("\n=== Blockade vs SoH+East (daily mbbl) ===")
        plot_blockade_vs_soh_east(combined)

    return MorningSummary(ctx=ctx, loadings=loadings)
