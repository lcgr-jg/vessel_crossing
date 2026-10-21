"""§10e loadings vs exits charts (extracted from soh_crossing_analysis)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.patches import Patch

from kpler_vs_soh.config import EXPECTED_LAG_DAYS, Settings
from kpler_vs_soh.kpler_pull import _clean_port_calls, fetch_port_calls, kpler_window
from paths import BASE, OUTPUT
from soh_morning.crossings import PeriodContext
from soh_morning.style import (
    COLORS,
    _add_mav_callout,
    _style_date_axis,
    _style_mbbl_yaxis,
)

import re

# Module defaults — overwritten inside run_loadings_vs_exits.
GOO_STS_UNACCOUNTED_TS = OUTPUT / "goo_sts_unaccounted_hormuz_ts.csv"
_UNACCOUNTED_COMP_COLORS = {
    "named_sts_giver_not_soh": "#7b3294",
    "unknown_partner_not_soh": "#525252",
}
_UNACCOUNTED_COMP_HATCH = {
    "named_sts_giver_not_soh": "///",
    "unknown_partner_not_soh": "xxx",
}
_UNACCOUNTED_COMP_LABELS = {
    "named_sts_giver_not_soh": "Named STS (giver not in SoH exits)",
    "unknown_partner_not_soh": "Unknown-partner STS (PortCalls)",
}
START_DATE = date(2026, 6, 17)
end = START_DATE
period_label = ""
ORIGIN_TOP_N = 8
INCLUDE_JASK_IN_EAST_MA = False
REFRESH_KPLER_LOADS = False
AUTO_PULL_RESIDUALS = False
AUTO_PULL_MIN_ABS_MBBl = 0.20
AUTO_PULL_MAX_KPLER_MBBl = 0.10
LOAD_EXIT_LAG_DAYS = EXPECTED_LAG_DAYS
MANUAL_ADJ_PATH = BASE / "manual_loading_adjustments.xlsx"
AUTO_PULL_PANEL_PATH = BASE / "inventory_soh_residual" / "output" / "terminal_panels.csv"
AUTO_PULL_TERMINALS: list[dict] = []
crude_exits = pd.DataFrame()


def _stack_unaccounted_sts_bars(ax, x, bottom, unacc_ts, unacc_cols, *, width=0.7):
    """Hatched STS overlay — never reuse solid country fill colors."""
    for col in unacc_cols:
        vals = unacc_ts[col].to_numpy()
        ax.bar(
            x,
            vals,
            bottom=bottom,
            label=_UNACCOUNTED_COMP_LABELS[col],
            color=_UNACCOUNTED_COMP_COLORS[col],
            hatch=_UNACCOUNTED_COMP_HATCH[col],
            width=width,
            edgecolor="black",
            linewidth=0.5,
        )
        bottom = bottom + vals
    return bottom


def _load_unaccounted_daily(day_index: pd.DatetimeIndex | None = None):
    if not GOO_STS_UNACCOUNTED_TS.is_file():
        print(
            f"Skipping unaccounted overlay — run goo_sts_vs_soh.ipynb §8c first "
            f"(expected {GOO_STS_UNACCOUNTED_TS.name})."
        )
        return None, []
    ts = pd.read_csv(GOO_STS_UNACCOUNTED_TS, parse_dates=[0], index_col=0)
    if not isinstance(ts.index, pd.DatetimeIndex):
        ts.index = pd.to_datetime(ts.index)
    comp_cols = [c for c in _UNACCOUNTED_COMP_LABELS if c in ts.columns]
    if day_index is not None:
        ts = ts.reindex(day_index, fill_value=0.0)
    return ts, comp_cols

def _plot_soh_plus_unaccounted_total(
    exit_vol_daily: pd.DataFrame,
    *,
    title_suffix: str = "crude (tagged + inferred)",
    ma_window: int = 7,
) -> None:
    unacc_ts, unacc_cols = _load_unaccounted_daily(exit_vol_daily.index)
    if unacc_ts is None or not unacc_cols:
        return
    soh_total = exit_vol_daily.sum(axis=1)
    unacc_total = unacc_ts[unacc_cols].sum(axis=1)
    combined = soh_total + unacc_total
    daily_ma = combined.rolling(ma_window, min_periods=ma_window).mean()
    window_soh = float(soh_total.sum())
    window_unacc = float(unacc_total.sum())
    share_txt = (
        f" | unaccounted {window_unacc:.1f} mbbl = {window_unacc / window_soh:.0%} of SoH {window_soh:.0f} mbbl"
        if window_soh
        else ""
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(soh_total))
    bottom = np.zeros(len(soh_total))
    ax.bar(
        x,
        soh_total.to_numpy(),
        label="SoH exits (reported)",
        color=COLORS["Exited MEG"],
        width=0.7,
    )
    bottom = soh_total.to_numpy()
    if "_stack_unaccounted_sts_bars" in globals():
        bottom = _stack_unaccounted_sts_bars(ax, x, bottom, unacc_ts, unacc_cols)
    else:
        for col in unacc_cols:
            vals = unacc_ts[col].to_numpy()
            ax.bar(
                x,
                vals,
                bottom=bottom,
                label=_UNACCOUNTED_COMP_LABELS[col],
                color=_UNACCOUNTED_COMP_COLORS[col],
                hatch=_UNACCOUNTED_COMP_HATCH[col],
                width=0.7,
                edgecolor="black",
                linewidth=0.5,
            )
            bottom = bottom + vals
    ax.plot(
        x,
        daily_ma.to_numpy(),
        color="#c47a2c",
        linewidth=2,
        marker="o",
        markersize=4,
        label=f"Combined MAV-{ma_window}D",
        zorder=5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%d %b") for d in soh_total.index])
    _style_date_axis(ax)
    _style_mbbl_yaxis(ax)
    _add_mav_callout(ax, daily_ma)
    ax.set_ylabel("Volume (mbbl)")
    ax.set_title(
        f"SoH exits + unaccounted STS — {title_suffix} — {period_label}{share_txt}"
    )
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    plt.show()


def _prep_realized_loads(*, refresh: bool = False) -> pd.DataFrame:
    """Kpler PortCalls loadings with route + country tags for chart bucketing."""
    settings = Settings(
        start_date=START_DATE,
        end_date=end,
        env_path=BASE / ".env",
    )
    kpler_start, kpler_end = kpler_window(settings, pd.Timestamp(end).date())
    raw = fetch_port_calls(settings, start=kpler_start, end=kpler_end, refresh=refresh)
    if raw.empty:
        return pd.DataFrame()

    loads = _clean_port_calls(raw)
    if loads.empty:
        return loads

    loads = loads.copy()
    # origin_bucket from _clean_port_calls = Hormuz relevance (inside_gulf / bypass_*).
    if "origin_bucket" in loads.columns:
        loads = loads.rename(columns={"origin_bucket": "route_bucket"})
    else:
        loads["route_bucket"] = "unknown"

    if "is_sts" in loads.columns:
        # STS is cargo transfer, not a fresh terminal load.
        loads = loads.loc[~loads["is_sts"].fillna(False).astype(bool)]

    if "country_name" in loads.columns:
        origin = loads["country_name"]
    elif "_from_zone" in loads.columns:
        origin = loads["_from_zone"]
    elif "zone_name" in loads.columns:
        origin = loads["zone_name"]
    else:
        origin = pd.Series("Unknown", index=loads.index)
    loads["origin_country"] = (
        origin.astype("string").fillna("Unknown").replace("", "Unknown")
    )
    loads["load_day"] = pd.to_datetime(loads["load_ts"]).dt.normalize()

    in_window = (loads["load_day"] >= pd.Timestamp(START_DATE)) & (
        loads["load_day"] <= pd.Timestamp(end)
    )
    return loads.loc[in_window].copy()


def _ensure_manual_adjustment_template(path: Path) -> None:
    """Create a starter Excel file so one-off overrides are explicit and auditable."""
    if path.exists():
        return
    starter = pd.DataFrame(
        [
            {
                "load_day": "2026-08-10",
                "origin_country": "United Arab Emirates",
                "volume_mbbl": 2.0,
                "route_bucket": "inside_gulf",
                "enabled": True,
                "terminal_id": "zirku",
                "source": "manual",
                "note": "Starter example: suspected missing Zirku loading",
            },
            {
                "load_day": "2026-08-01",
                "origin_country": "Saudi Arabia",
                "volume_mbbl": 0.0,
                "route_bucket": "inside_gulf",
                "enabled": False,
                "terminal_id": "ras_tanura",
                "source": "manual",
                "note": "Starter placeholder for Ras Tanura overrides",
            },
        ]
    )
    starter.to_excel(path, index=False)
    print(f"Created starter manual-adjustments file: {path}")


def _load_manual_adjustments(path: Path) -> pd.DataFrame:
    """Read analyst-entered daily mbbl overrides from Excel."""
    _ensure_manual_adjustment_template(path)
    try:
        adj = pd.read_excel(path)
    except Exception as exc:
        print(f"Could not read manual adjustment file {path}: {exc}")
        return pd.DataFrame()

    if adj.empty:
        return pd.DataFrame()

    required = {"load_day", "origin_country", "volume_mbbl"}
    missing = required - set(adj.columns)
    if missing:
        print(f"Manual adjustment file missing required columns: {sorted(missing)}")
        return pd.DataFrame()

    out = adj.copy()
    out["enabled"] = out.get("enabled", True).fillna(True).astype(bool)
    out = out.loc[out["enabled"]].copy()
    if out.empty:
        return pd.DataFrame()

    out["load_day"] = pd.to_datetime(out["load_day"], errors="coerce").dt.normalize()
    out["origin_country"] = (
        out["origin_country"].astype("string").fillna("Unknown").replace("", "Unknown")
    )
    out["volume_mbbl"] = pd.to_numeric(out["volume_mbbl"], errors="coerce").fillna(0.0)
    out["route_bucket"] = out.get("route_bucket", "inside_gulf").fillna("inside_gulf")
    out["terminal_id"] = out.get("terminal_id", "manual").fillna("manual")
    out["note"] = out.get("note", "").fillna("")
    out["source"] = out.get("source", "manual").fillna("manual")
    out = out.dropna(subset=["load_day"]).copy()

    out["volume_bbl"] = out["volume_mbbl"] * 1_000_000
    keep = [
        "load_day",
        "origin_country",
        "route_bucket",
        "terminal_id",
        "source",
        "note",
        "volume_mbbl",
        "volume_bbl",
    ]
    return out[keep].reset_index(drop=True)


def _auto_pull_terminal_adjustments(
    panel_path: Path,
    terminal_rules: list[dict],
    *,
    min_abs_mbbl: float = AUTO_PULL_MIN_ABS_MBBl,
    max_kpler_mbbl: float = AUTO_PULL_MAX_KPLER_MBBl,
) -> pd.DataFrame:
    """Optional candidate overrides from residual panel (easy to disable/edit)."""
    if not panel_path.exists() or not terminal_rules:
        return pd.DataFrame()

    panel = pd.read_csv(panel_path)
    # terminal_panels.csv stores dates in the first unnamed column.
    if "Unnamed: 0" in panel.columns:
        panel = panel.rename(columns={"Unnamed: 0": "load_day"})
    elif "date" in panel.columns:
        panel = panel.rename(columns={"date": "load_day"})

    needed = {"load_day", "terminal_id", "kpler_mbbl", "residual"}
    if not needed.issubset(panel.columns):
        print(f"Auto-pull skipped: missing columns in {panel_path.name}: {sorted(needed - set(panel.columns))}")
        return pd.DataFrame()

    panel["load_day"] = pd.to_datetime(panel["load_day"], errors="coerce").dt.normalize()
    panel["kpler_mbbl"] = pd.to_numeric(panel["kpler_mbbl"], errors="coerce").fillna(0.0)
    panel["residual"] = pd.to_numeric(panel["residual"], errors="coerce").fillna(0.0)

    window = panel.loc[
        (panel["load_day"] >= pd.Timestamp(START_DATE))
        & (panel["load_day"] <= pd.Timestamp(end))
    ].copy()
    if window.empty:
        return pd.DataFrame()

    rows = []
    for rule in terminal_rules:
        tid = str(rule.get("terminal_id", "")).strip()
        if not tid:
            continue
        mode = str(rule.get("mode", "add")).strip().lower()
        country = str(rule.get("origin_country") or "Unknown")
        scale = float(rule.get("scale", 1.0))

        sub = window.loc[window["terminal_id"].eq(tid)].copy()
        if sub.empty:
            continue

        if mode == "subtract":
            # Negative residual means Kpler > implied offtake -> candidate downward adjustment.
            sub = sub.loc[sub["residual"] <= -min_abs_mbbl].copy()
            sub["volume_mbbl"] = sub["residual"] * scale  # keep negative sign
        else:
            # Add only where residual says implied offtake > Kpler and Kpler is near zero.
            sub = sub.loc[
                (sub["residual"] >= min_abs_mbbl)
                & (sub["kpler_mbbl"] <= max_kpler_mbbl)
            ].copy()
            sub["volume_mbbl"] = sub["residual"] * scale

        if sub.empty:
            continue

        sub["origin_country"] = country
        sub["route_bucket"] = "inside_gulf"
        sub["terminal_id"] = tid
        sub["source"] = "auto_residual"
        sub["note"] = (
            "Auto from terminal_panels residual "
            + mode
            + " (review before relying)"
        )
        sub["volume_bbl"] = sub["volume_mbbl"] * 1_000_000
        rows.append(
            sub[
                [
                    "load_day",
                    "origin_country",
                    "route_bucket",
                    "terminal_id",
                    "source",
                    "note",
                    "volume_mbbl",
                    "volume_bbl",
                ]
            ]
        )

    if not rows:
        return pd.DataFrame()

    out = pd.concat(rows, ignore_index=True)
    out = (
        out.groupby(
            ["load_day", "origin_country", "route_bucket", "terminal_id", "source", "note"],
            as_index=False,
            dropna=False,
        )
        .agg(volume_mbbl=("volume_mbbl", "sum"), volume_bbl=("volume_bbl", "sum"))
        .sort_values(["load_day", "origin_country", "terminal_id"])
    )
    return out


def _daily_vol_by_origin(
    df: pd.DataFrame,
    *,
    day_col: str,
    country_col: str = "origin_country",
    top_n: int = ORIGIN_TOP_N,
    fill_missing_days: bool = True,
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """Daily mbbl stacked by top origin countries (generic helper for exits)."""
    plot_df = df.copy()
    plot_df["origin_country"] = (
        plot_df[country_col].astype("string").fillna("Unknown").replace("", "Unknown")
    )

    country_totals = (
        plot_df.groupby("origin_country")["volume_bbl"].sum().sort_values(ascending=False)
    )
    top_countries = country_totals.head(top_n).index.tolist()
    plot_df["country_bucket"] = np.where(
        plot_df["origin_country"].isin(top_countries),
        plot_df["origin_country"],
        "Other",
    )

    bucket_order = top_countries.copy()
    if (plot_df["country_bucket"] == "Other").any():
        bucket_order.append("Other")

    vol_daily = (
        plot_df.assign(day=pd.to_datetime(plot_df[day_col]).dt.normalize())
        .groupby(["day", "country_bucket"])["volume_bbl"]
        .sum()
        .unstack("country_bucket", fill_value=0)
        .sort_index()
        / 1_000_000
    )
    if fill_missing_days:
        day_index = pd.date_range(pd.Timestamp(START_DATE), pd.Timestamp(end), freq="D")
        vol_daily = vol_daily.reindex(day_index, fill_value=0.0)
    for col in bucket_order:
        if col not in vol_daily.columns:
            vol_daily[col] = 0.0
    vol_daily = vol_daily[bucket_order]

    palette = list(plt.cm.tab20.colors)
    origin_colors = {
        country: palette[i % len(palette)] for i, country in enumerate(bucket_order)
    }
    origin_colors["Other"] = COLORS["other"]
    origin_colors["Unknown"] = COLORS["unknown"]
    return vol_daily, bucket_order, origin_colors


def _daily_vol_by_origin_with_adjustments(
    base_df: pd.DataFrame,
    manual_df: pd.DataFrame,
    *,
    day_col: str = "load_day",
    country_col: str = "origin_country",
    top_n: int = ORIGIN_TOP_N,
    fill_missing_days: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, str]]:
    """Return kpler and adjustment daily stacks so manual barrels are visibly distinct."""
    base = base_df.copy()
    base["day"] = pd.to_datetime(base[day_col]).dt.normalize()
    base["origin_country"] = (
        base[country_col].astype("string").fillna("Unknown").replace("", "Unknown")
    )
    base["adj_source"] = "kpler"

    if manual_df is None or manual_df.empty:
        manual = pd.DataFrame(columns=["day", "origin_country", "volume_bbl", "adj_source"])
    else:
        manual = manual_df.copy()
        manual["day"] = pd.to_datetime(manual["load_day"]).dt.normalize()
        manual["origin_country"] = (
            manual["origin_country"].astype("string").fillna("Unknown").replace("", "Unknown")
        )
        manual["adj_source"] = "manual"

    combined = pd.concat(
        [
            base[["day", "origin_country", "volume_bbl", "adj_source"]],
            manual[["day", "origin_country", "volume_bbl", "adj_source"]],
        ],
        ignore_index=True,
    )

    country_totals = (
        combined.groupby("origin_country")["volume_bbl"].sum().sort_values(ascending=False)
    )
    top_countries = country_totals.head(top_n).index.tolist()
    combined["country_bucket"] = np.where(
        combined["origin_country"].isin(top_countries),
        combined["origin_country"],
        "Other",
    )

    bucket_order = top_countries.copy()
    if (combined["country_bucket"] == "Other").any():
        bucket_order.append("Other")

    grouped = (
        combined.groupby(["day", "country_bucket", "adj_source"])["volume_bbl"]
        .sum()
        .unstack("adj_source", fill_value=0)
        .sort_index()
    )

    if "kpler" in grouped.columns:
        kpler_daily = grouped["kpler"].unstack("country_bucket", fill_value=0)
    else:
        kpler_daily = pd.DataFrame()
    if "manual" in grouped.columns:
        manual_daily = grouped["manual"].unstack("country_bucket", fill_value=0)
    else:
        manual_daily = pd.DataFrame()

    for col in bucket_order:
        if col not in kpler_daily.columns:
            kpler_daily[col] = 0.0
        if col not in manual_daily.columns:
            manual_daily[col] = 0.0
    kpler_daily = kpler_daily[bucket_order] / 1_000_000
    manual_daily = manual_daily[bucket_order] / 1_000_000

    if fill_missing_days:
        day_index = pd.date_range(pd.Timestamp(START_DATE), pd.Timestamp(end), freq="D")
        kpler_daily = kpler_daily.reindex(day_index, fill_value=0.0)
        manual_daily = manual_daily.reindex(day_index, fill_value=0.0)

    palette = list(plt.cm.tab20.colors)
    origin_colors = {
        country: palette[i % len(palette)] for i, country in enumerate(bucket_order)
    }
    origin_colors["Other"] = COLORS["other"]
    origin_colors["Unknown"] = COLORS["unknown"]
    return kpler_daily, manual_daily, bucket_order, origin_colors


def _plot_daily_origin_stack(
    vol_daily: pd.DataFrame,
    bucket_order: list[str],
    origin_colors: dict[str, str],
    *,
    ylabel: str,
    title: str,
    ma_window: int = 7,
    overlay_unaccounted: bool = False,
) -> None:
    unacc_ts, unacc_cols = (None, [])
    if overlay_unaccounted:
        unacc_ts, unacc_cols = _load_unaccounted_daily(vol_daily.index)

    soh_total = vol_daily.sum(axis=1)
    unacc_total = (
        unacc_ts[unacc_cols].sum(axis=1)
        if unacc_ts is not None and unacc_cols
        else pd.Series(0.0, index=vol_daily.index)
    )
    combined_total = soh_total + unacc_total
    daily_ma = combined_total.rolling(ma_window, min_periods=ma_window).mean()

    fig, ax = plt.subplots(figsize=(10, 4))
    bottom = np.zeros(len(vol_daily))
    x = np.arange(len(vol_daily))
    for col in bucket_order:
        ax.bar(
            x,
            vol_daily[col],
            bottom=bottom,
            label=col,
            color=origin_colors.get(col, "#666"),
            width=0.7,
        )
        bottom = bottom + vol_daily[col].to_numpy()
    if unacc_ts is not None and unacc_cols:
        if "_stack_unaccounted_sts_bars" in globals():
            bottom = _stack_unaccounted_sts_bars(ax, x, bottom, unacc_ts, unacc_cols)
        else:
            hatch_map = globals().get(
                "_UNACCOUNTED_COMP_HATCH",
                {"named_sts_giver_not_soh": "///", "unknown_partner_not_soh": "xxx"},
            )
            for col in unacc_cols:
                vals = unacc_ts[col].to_numpy()
                ax.bar(
                    x,
                    vals,
                    bottom=bottom,
                    label=_UNACCOUNTED_COMP_LABELS[col],
                    color=_UNACCOUNTED_COMP_COLORS[col],
                    hatch=hatch_map[col],
                    width=0.7,
                    edgecolor="black",
                    linewidth=0.5,
                )
                bottom = bottom + vals
    ax.plot(
        x,
        daily_ma.to_numpy(),
        color="#c47a2c",
        linewidth=2,
        marker="o",
        markersize=4,
        label=f"MAV-{ma_window}D",
        zorder=5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%d %b") for d in vol_daily.index])
    _style_date_axis(ax)
    _style_mbbl_yaxis(ax)
    _add_mav_callout(ax, daily_ma)
    ax.set_ylabel(ylabel)
    chart_title = title
    if overlay_unaccounted and unacc_cols:
        window_soh = float(soh_total.sum())
        window_unacc = float(unacc_total.sum())
        if window_soh:
            chart_title += (
                f"\n(+ unaccounted {window_unacc:.1f} mbbl = "
                f"{window_unacc / window_soh:.0%} of SoH {window_soh:.0f} mbbl)"
            )
    ax.set_title(chart_title)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    plt.show()


def _yanbu_zone_daily_mbbl(loads: pd.DataFrame, day_index: pd.DatetimeIndex) -> pd.Series:
    """Daily Yanbu-zone loading volume (mbbl). Informative overlay only - not stacked on Hormuz bars.

    Matches Kpler zone 'Yanbu' (covers Yanbu Crude / Muajjiz berths). Falls back to
    installation/location names if zone_name is missing. Excludes Jeddah/Rabigh/etc.
    """
    empty = pd.Series(0.0, index=day_index, dtype=float)
    if loads is None or loads.empty:
        return empty

    # Prefer zone_name so we stay on Yanbu zone, not the full Red Sea bypass bucket.
    name_cols = [
        c
        for c in ("zone_name", "installation_name", "location_name", "origin_location_name")
        if c in loads.columns
    ]
    if not name_cols:
        return empty

    def _hit_yanbu_zone(row) -> bool:
        zone = str(row.get("zone_name", "") or "").strip().lower()
        if zone and re.search(r"(?<![a-z])yanbu(?![a-z])", zone):
            return True
        # Muajjiz is part of Yanbu (zone) in terminals.yaml; include if Kpler zones it alone.
        if zone and re.search(r"(?<![a-z])muajjiz(?![a-z])", zone):
            return True
        # Fallback when zone_name is blank: installation/location still names the Yanbu complex.
        if not zone:
            blob = " ".join(str(row.get(c, "") or "") for c in name_cols).lower()
            return bool(
                re.search(r"(?<![a-z])yanbu(?![a-z])", blob)
                or re.search(r"(?<![a-z])muajjiz(?![a-z])", blob)
            )
        return False

    mask = loads.apply(_hit_yanbu_zone, axis=1)
    yanbu = loads.loc[mask]
    if yanbu.empty:
        return empty
    daily = (
        yanbu.groupby("load_day")["volume_bbl"].sum() / 1_000_000
    ).reindex(day_index, fill_value=0.0)
    return daily.astype(float)


def _east_coast_daily_mbbl(
    loads: pd.DataFrame,
    day_index: pd.DatetimeIndex,
    *,
    include_jask: bool = INCLUDE_JASK_IN_EAST_MA,
) -> pd.Series:
    """Daily Oman + UAE east-coast loadings (bypass_east), mbbl. Overlay only.

    Defaults to excluding Jask; flip INCLUDE_JASK_IN_EAST_MA (or pass include_jask=True)
    to bring Jask back into the east-coast MA add-on.
    """
    empty = pd.Series(0.0, index=day_index, dtype=float)
    if loads is None or loads.empty or "route_bucket" not in loads.columns:
        return empty

    east = loads.loc[loads["route_bucket"].astype(str).eq("bypass_east")].copy()
    if east.empty:
        return empty

    if not include_jask:
        name_cols = [
            c
            for c in ("zone_name", "installation_name", "location_name", "origin_location_name")
            if c in east.columns
        ]
        if name_cols:
            blob = east[name_cols].astype("string").fillna("").agg(" ".join, axis=1).str.lower()
            east = east.loc[~blob.str.contains(r"(?<![a-z])jask(?![a-z])", regex=True, na=False)]

    if east.empty:
        return empty
    daily = (
        east.groupby("load_day")["volume_bbl"].sum() / 1_000_000
    ).reindex(day_index, fill_value=0.0)
    return daily.astype(float)


# Style cycle for informative MA overlays (never drawn as bar stacks).
_EXTRA_MA_STYLES = (
    {"color": "#0d7377", "linestyle": "--", "marker": "s", "markersize": 3.5},
    {"color": "#5c4d7a", "linestyle": ":", "marker": "D", "markersize": 3.5},
    {"color": "#2f5d50", "linestyle": "-.", "marker": "^", "markersize": 3.5},
)


def _plot_daily_origin_stack_with_adjustments(
    kpler_daily: pd.DataFrame,
    manual_daily: pd.DataFrame,
    bucket_order: list[str],
    origin_colors: dict[str, str],
    *,
    ylabel: str,
    title: str,
    ma_window: int = 7,
    extra_mas: list[tuple[pd.Series, str]] | None = None,
) -> None:
    """Overlay manual bars with hatch while preserving country color identity.

    extra_mas: list of (daily_mbbl_to_add_on_top_of_hormuz, legend_label).
    Each series is informative only - never stacked into the country bars.
    """
    total_daily = kpler_daily.add(manual_daily, fill_value=0.0)
    hormuz_total = total_daily.sum(axis=1)
    daily_ma = hormuz_total.rolling(ma_window, min_periods=ma_window).mean()

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(kpler_daily))
    bottom_pos = np.zeros(len(kpler_daily))
    bottom_neg = np.zeros(len(kpler_daily))

    for col in bucket_order:
        color = origin_colors.get(col, "#666")
        k = kpler_daily[col].to_numpy()
        m = manual_daily[col].to_numpy()

        ax.bar(
            x,
            k,
            bottom=bottom_pos,
            label=col,
            color=color,
            width=0.7,
        )
        top_after_kpler = bottom_pos + k

        m_pos = np.where(m > 0, m, 0.0)
        m_neg = np.where(m < 0, m, 0.0)
        if np.any(m_pos):
            ax.bar(
                x,
                m_pos,
                bottom=top_after_kpler,
                color=color,
                edgecolor="black",
                linewidth=0.7,
                hatch="///",
                width=0.7,
            )
        if np.any(m_neg):
            ax.bar(
                x,
                m_neg,
                bottom=bottom_neg,
                color=color,
                edgecolor="black",
                linewidth=0.7,
                hatch="///",
                width=0.7,
            )

        bottom_pos = top_after_kpler + m_pos
        bottom_neg = bottom_neg + m_neg

    ax.plot(
        x,
        daily_ma.to_numpy(),
        color="#c47a2c",
        linewidth=2,
        marker="o",
        markersize=4,
        label=f"MAV-{ma_window}D",
        zorder=6,
    )
    for i, (series, label) in enumerate(extra_mas or []):
        style = _EXTRA_MA_STYLES[i % len(_EXTRA_MA_STYLES)]
        add_on = series.reindex(hormuz_total.index, fill_value=0.0).astype(float)
        ma_plus = (hormuz_total + add_on).rolling(ma_window, min_periods=ma_window).mean()
        ax.plot(
            x,
            ma_plus.to_numpy(),
            linewidth=2,
            label=label,
            zorder=7 + i,
            **style,
        )

    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="white", edgecolor="black", hatch="///", label="Manual/auto adj."))
    labels.append("Manual/auto adj.")

    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%d %b") for d in kpler_daily.index])
    _style_date_axis(ax)
    _style_mbbl_yaxis(ax)
    _add_mav_callout(ax, daily_ma)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(handles, labels, frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    plt.show()


def _plot_load_vs_exit_totals(
    load_daily_mbbl: pd.Series,
    exit_daily_mbbl: pd.Series,
    *,
    title: str,
    load_label: str = "Realized loadings",
    lag_days: int = 0,
    ma_window: int = 7,
) -> None:
    """Compare loading vs exit pace; optional lag shifts loadings forward (berth -> strait)."""
    day_index = pd.date_range(pd.Timestamp(START_DATE), pd.Timestamp(end), freq="D")
    loads = load_daily_mbbl.reindex(day_index, fill_value=0.0)
    exits = exit_daily_mbbl.reindex(day_index, fill_value=0.0)
    if lag_days:
        loads = loads.shift(lag_days, fill_value=0.0)
    load_ma = loads.rolling(ma_window, min_periods=ma_window).mean()
    exit_ma = exits.rolling(ma_window, min_periods=ma_window).mean()

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(day_index))
    width = 0.38
    ax.bar(
        x - width / 2,
        loads.to_numpy(),
        width,
        label=load_label,
        color="#5b8c5a",
        alpha=0.85,
    )
    ax.bar(
        x + width / 2,
        exits.to_numpy(),
        width,
        label="SoH exits (crude)",
        color=COLORS["Exited MEG"],
        alpha=0.85,
    )
    ax.plot(
        x,
        load_ma.to_numpy(),
        color="#2d6a2d",
        linewidth=2,
        marker="o",
        markersize=3,
        label=f"Loadings MAV-{ma_window}D",
        zorder=5,
    )
    ax.plot(
        x,
        exit_ma.to_numpy(),
        color="#c47a2c",
        linewidth=2,
        marker="o",
        markersize=3,
        label=f"Exits MAV-{ma_window}D",
        zorder=5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%d %b") for d in day_index])
    _style_date_axis(ax)
    _style_mbbl_yaxis(ax)
    ax.set_ylabel("Volume (mbbl)")
    ax.set_title(title)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    plt.show()

    lag_note = f" (loadings +{lag_days}d)" if lag_days else ""
    print(
        f"Period totals{lag_note} - loadings: {loads.sum():.2f} mbbl | "
        f"SoH exits (crude): {exits.sum():.2f} mbbl | "
        f"gap (load - exit): {loads.sum() - exits.sum():+.2f} mbbl"
    )


def _plot_load_vs_exit_plus_sts_totals(
    load_daily_mbbl: pd.Series,
    exit_daily_mbbl: pd.Series,
    *,
    title: str,
    load_label: str = "Realized loadings",
    lag_days: int = 0,
    ma_window: int = 7,
) -> None:
    """Loadings vs SoH exits with unaccounted STS stacked on the exit bar."""
    day_index = pd.date_range(pd.Timestamp(START_DATE), pd.Timestamp(end), freq="D")
    loads = load_daily_mbbl.reindex(day_index, fill_value=0.0)
    exits = exit_daily_mbbl.reindex(day_index, fill_value=0.0)
    if lag_days:
        loads = loads.shift(lag_days, fill_value=0.0)

    unacc_ts, unacc_cols = _load_unaccounted_daily(day_index)
    if unacc_ts is None or not unacc_cols:
        unacc_total = pd.Series(0.0, index=day_index)
    else:
        unacc_total = unacc_ts[unacc_cols].sum(axis=1)

    exit_combined = exits + unacc_total
    load_ma = loads.rolling(ma_window, min_periods=ma_window).mean()
    exit_ma = exit_combined.rolling(ma_window, min_periods=ma_window).mean()

    window_soh = float(exits.sum())
    window_unacc = float(unacc_total.sum())
    share_txt = (
        f"\n(+ unaccounted STS {window_unacc:.1f} mbbl = "
        f"{window_unacc / window_soh:.0%} of SoH {window_soh:.0f} mbbl)"
        if window_soh and window_unacc
        else ""
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(day_index))
    width = 0.38
    x_load = x - width / 2
    x_exit = x + width / 2

    ax.bar(
        x_load,
        loads.to_numpy(),
        width,
        label=load_label,
        color="#5b8c5a",
        alpha=0.85,
    )
    ax.bar(
        x_exit,
        exits.to_numpy(),
        width,
        label="SoH exits (reported)",
        color=COLORS["Exited MEG"],
        alpha=0.85,
    )
    bottom = exits.to_numpy()
    hatch_map = globals().get(
        "_UNACCOUNTED_COMP_HATCH",
        {"named_sts_giver_not_soh": "///", "unknown_partner_not_soh": "xxx"},
    )
    for col in unacc_cols:
        vals = unacc_ts[col].to_numpy()
        ax.bar(
            x_exit,
            vals,
            width,
            bottom=bottom,
            label=_UNACCOUNTED_COMP_LABELS[col],
            color=_UNACCOUNTED_COMP_COLORS[col],
            hatch=hatch_map[col],
            edgecolor="black",
            linewidth=0.5,
        )
        bottom = bottom + vals

    ax.plot(
        x,
        load_ma.to_numpy(),
        color="#2d6a2d",
        linewidth=2,
        marker="o",
        markersize=3,
        label=f"Loadings MAV-{ma_window}D",
        zorder=5,
    )
    ax.plot(
        x,
        exit_ma.to_numpy(),
        color="#c47a2c",
        linewidth=2,
        marker="o",
        markersize=3,
        label=f"Exits (+STS) MAV-{ma_window}D",
        zorder=5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%d %b") for d in day_index])
    _style_date_axis(ax)
    _style_mbbl_yaxis(ax)
    ax.set_ylabel("Volume (mbbl)")
    ax.set_title(f"{title}{share_txt}")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    plt.show()

    lag_note = f" (loadings +{lag_days}d)" if lag_days else ""
    print(
        f"Period totals{lag_note} - loadings: {loads.sum():.2f} mbbl | "
        f"SoH exits (reported): {exits.sum():.2f} mbbl | "
        f"SoH exits (+ STS): {exit_combined.sum():.2f} mbbl | "
        f"gap (load - exit+STS): {loads.sum() - exit_combined.sum():+.2f} mbbl"
    )




@dataclass
class LoadingsResult:
    realized_loads: pd.DataFrame
    hormuz_loads: pd.DataFrame
    manual_adj: pd.DataFrame
    load_kpler_hz: pd.DataFrame
    load_manual_hz: pd.DataFrame
    yanbu_daily: pd.Series
    east_daily: pd.Series
    exit_vol_daily: pd.DataFrame
    hormuz_total_with_adj: pd.Series


def run_loadings_vs_exits(
    ctx: PeriodContext,
    *,
    refresh_kpler: bool = False,
    include_jask_in_east_ma: bool = False,
    auto_pull_residuals: bool = False,
    origin_top_n: int = 8,
    morning_only: bool = True,
) -> LoadingsResult:
    """Build loadings/exits charts for the morning Word Summary pack."""
    global START_DATE, end, period_label, REFRESH_KPLER_LOADS
    global INCLUDE_JASK_IN_EAST_MA, ORIGIN_TOP_N, AUTO_PULL_RESIDUALS
    global GOO_STS_UNACCOUNTED_TS, crude_exits, MANUAL_ADJ_PATH
    global LOAD_EXIT_LAG_DAYS, AUTO_PULL_PANEL_PATH, AUTO_PULL_TERMINALS
    global AUTO_PULL_MIN_ABS_MBBl, AUTO_PULL_MAX_KPLER_MBBl

    START_DATE = ctx.start_date
    end = ctx.end
    period_label = ctx.period_label
    REFRESH_KPLER_LOADS = refresh_kpler
    INCLUDE_JASK_IN_EAST_MA = include_jask_in_east_ma
    ORIGIN_TOP_N = origin_top_n
    AUTO_PULL_RESIDUALS = auto_pull_residuals
    LOAD_EXIT_LAG_DAYS = EXPECTED_LAG_DAYS
    MANUAL_ADJ_PATH = BASE / "manual_loading_adjustments.xlsx"
    AUTO_PULL_PANEL_PATH = BASE / "inventory_soh_residual" / "output" / "terminal_panels.csv"
    AUTO_PULL_MIN_ABS_MBBl = 0.20
    AUTO_PULL_MAX_KPLER_MBBl = 0.10
    AUTO_PULL_TERMINALS = [
        {"terminal_id": "ras_tanura", "origin_country": "Saudi Arabia", "mode": "add", "scale": 1.0},
        {"terminal_id": "zirku", "origin_country": "United Arab Emirates", "mode": "add", "scale": 1.0},
    ]
    GOO_STS_UNACCOUNTED_TS = OUTPUT / "goo_sts_unaccounted_hormuz_ts.csv"
    crude_exits = ctx.crude_exits

    realized_loads = _prep_realized_loads(refresh=REFRESH_KPLER_LOADS)
    print(
        f"Realized PortCalls in chart window: {len(realized_loads):,} events | "
        f"{realized_loads['volume_bbl'].sum() / 1e6:.2f} mbbl (excl. STS)"
    )
    print("\nLoadings by route bucket (mbbl):")
    display(
        (realized_loads.groupby("route_bucket")["volume_bbl"].sum() / 1_000_000)
        .sort_values(ascending=False)
        .rename("volume_mbbl")
        .to_frame()
    )

    hormuz_loads = realized_loads.loc[realized_loads["route_bucket"].eq("inside_gulf")].copy()
    print(
        f"\nHormuz-side loadings (inside_gulf): {len(hormuz_loads):,} events | "
        f"{hormuz_loads['volume_bbl'].sum() / 1e6:.2f} mbbl"
    )

    manual_user = _load_manual_adjustments(MANUAL_ADJ_PATH)
    manual_auto = (
        _auto_pull_terminal_adjustments(
            AUTO_PULL_PANEL_PATH,
            AUTO_PULL_TERMINALS,
            min_abs_mbbl=AUTO_PULL_MIN_ABS_MBBl,
            max_kpler_mbbl=AUTO_PULL_MAX_KPLER_MBBl,
        )
        if AUTO_PULL_RESIDUALS
        else pd.DataFrame()
    )
    manual_adj = pd.concat([manual_user, manual_auto], ignore_index=True)
    if not manual_adj.empty:
        manual_adj = (
            manual_adj.groupby(
                ["load_day", "origin_country", "route_bucket", "terminal_id", "source", "note"],
                as_index=False,
                dropna=False,
            )
            .agg(volume_mbbl=("volume_mbbl", "sum"), volume_bbl=("volume_bbl", "sum"))
        )

    if manual_adj.empty:
        print("\nNo manual/auto adjustments enabled.")
    else:
        print("\nManual/auto adjustments applied (mbbl):")
        display(
            manual_adj.sort_values(["load_day", "origin_country", "terminal_id"])[
                [
                    "load_day",
                    "origin_country",
                    "volume_mbbl",
                    "route_bucket",
                    "terminal_id",
                    "source",
                    "note",
                ]
            ]
        )

    # Keep only adjustments intended for Hormuz-side comparison.
    manual_hormuz = manual_adj.loc[manual_adj["route_bucket"].eq("inside_gulf")].copy() if not manual_adj.empty else pd.DataFrame()

    exit_vol_daily, exit_buckets, exit_colors = _daily_vol_by_origin(
        crude_exits,
        day_col="Crossing Date",
        country_col="Last Cargo Country",
    )

    if not morning_only:
        # --- All Gulf zones (wide definition — incl. bypass routes) ---
        load_vol_all, load_buckets_all, load_colors_all = _daily_vol_by_origin(
            realized_loads,
            day_col="load_day",
        )
        shared_colors = load_colors_all.copy()
        for country, color in exit_colors.items():
            shared_colors.setdefault(country, color)

        print("\n=== All Gulf zones (not apples-to-apples with SoH exits) ===")
        _plot_daily_origin_stack(
            load_vol_all,
            load_buckets_all,
            shared_colors,
            ylabel="Loading volume (mbbl)",
            title=f"Realized loadings by origin (all zones) - {period_label}",
        )
        _plot_load_vs_exit_totals(
            load_vol_all.sum(axis=1),
            exit_vol_daily.sum(axis=1),
            title=f"All-zone loadings vs SoH exits (crude) - {period_label}",
            load_label="All-zone loadings",
        )

    # --- Hormuz-side only (apples-to-apples) with manual/auto overlays ---
    load_kpler_hz, load_manual_hz, load_buckets_hz, load_colors_hz = _daily_vol_by_origin_with_adjustments(
        hormuz_loads,
        manual_hormuz,
        day_col="load_day",
    )
    shared_colors = dict(load_colors_hz)
    for country, color in exit_colors.items():
        shared_colors.setdefault(country, color)

    print("\n=== Hormuz-side loadings only (inside_gulf) ===")
    # Informative MAs only: Yanbu / east-coast volumes are not added to the bar stack.
    yanbu_daily = _yanbu_zone_daily_mbbl(realized_loads, load_kpler_hz.index)
    east_daily = _east_coast_daily_mbbl(
        realized_loads,
        load_kpler_hz.index,
        include_jask=INCLUDE_JASK_IN_EAST_MA,
    )
    jask_note = "incl. Jask" if INCLUDE_JASK_IN_EAST_MA else "excl. Jask"
    print(
        f"Yanbu zone loadings in window: {float(yanbu_daily.sum()):.2f} mbbl "
        f"(MA overlay only)"
    )
    print(
        f"Oman/UAE east loadings in window: {float(east_daily.sum()):.2f} mbbl "
        f"({jask_note}; MA overlay only)"
    )
    _plot_daily_origin_stack_with_adjustments(
        load_kpler_hz,
        load_manual_hz,
        load_buckets_hz,
        shared_colors,
        ylabel="Loading volume (mbbl)",
        title=f"Hormuz-side loadings by origin (hatched = manual/auto) - {period_label}",
        extra_mas=[
            (yanbu_daily, "MAV-7D + Yanbu"),
            (yanbu_daily + east_daily, "MAV-7D + Yanbu + East"),
        ],
    )
    _plot_daily_origin_stack(
        exit_vol_daily,
        exit_buckets,
        shared_colors,
        ylabel="Exit volume (mbbl)",
        title=f"SoH exits by cargo origin (+ STS) - crude (tagged + inferred) - {period_label}",
        overlay_unaccounted=True,
    )
    _plot_soh_plus_unaccounted_total(
        exit_vol_daily, title_suffix="crude (tagged + inferred)"
    )

    hormuz_total_with_adj = load_kpler_hz.add(load_manual_hz, fill_value=0.0).sum(axis=1)
    _plot_load_vs_exit_totals(
        hormuz_total_with_adj,
        exit_vol_daily.sum(axis=1),
        title=f"Hormuz-side loadings (+ manual/auto) vs SoH exits (crude) - {period_label}",
        load_label="Hormuz loadings (+ adj)",
    )
    _plot_load_vs_exit_plus_sts_totals(
        hormuz_total_with_adj,
        exit_vol_daily.sum(axis=1),
        title=f"Hormuz-side loadings (+ manual/auto) vs SoH exits (+ STS) - {period_label}",
        load_label="Hormuz loadings (+ adj)",
    )
    _plot_load_vs_exit_totals(
        hormuz_total_with_adj,
        exit_vol_daily.sum(axis=1),
        title=(
            f"Hormuz-side loadings (+ manual/auto) vs SoH exits (+{LOAD_EXIT_LAG_DAYS}d load lag) - {period_label}"
        ),
        load_label=f"Hormuz loadings (+adj, +{LOAD_EXIT_LAG_DAYS}d)",
        lag_days=LOAD_EXIT_LAG_DAYS,
    )

    return LoadingsResult(
        realized_loads=realized_loads,
        hormuz_loads=hormuz_loads,
        manual_adj=manual_adj,
        load_kpler_hz=load_kpler_hz,
        load_manual_hz=load_manual_hz,
        yanbu_daily=yanbu_daily,
        east_daily=east_daily,
        exit_vol_daily=exit_vol_daily,
        hormuz_total_with_adj=hormuz_total_with_adj,
    )
