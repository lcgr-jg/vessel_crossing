"""
Optional check: Hormuz-side loadings from PortCalls vs Trades vs Flows.

Not part of the daily morning pack — run from soh_desk when you want to
sanity-check the PortCall stack against other Kpler surfaces.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from kpler_vs_soh.config import (
    EAST_COAST_LOAD_KEYWORDS,
    MEG_ORIGIN_ZONES,
    RED_SEA_ORIGIN_KEYWORDS,
    Settings,
    TRADE_COLUMNS,
)
from kpler_vs_soh.kpler_pull import (
    _clean_port_calls,
    _clean_trades,
    _clients,
    _read_cache,
    _sdk_config,
    _write_cache,
    _available_columns,
    fetch_port_calls,
    kpler_window,
)
from soh_morning.crossings import PeriodContext, load_enriched_crossings
from soh_morning.style import COLORS, _style_date_axis, _style_mbbl_yaxis

# Country zones that should need an SoH exit (exclude Oman = east bypass).
FLOW_INSIDE_GULF_ZONES = [
    z
    for z in MEG_ORIGIN_ZONES
    if z.lower() not in {"oman"}
]


def _installation_bucket(name: str) -> str:
    """Mirror origin_bucket geography using installation labels from Flows splits."""
    n = str(name).strip().lower()
    if not n or n in {"date", "period end date", "total"}:
        return "skip"
    if any(k in n for k in EAST_COAST_LOAD_KEYWORDS):
        return "bypass_east"
    if any(k in n for k in RED_SEA_ORIGIN_KEYWORDS):
        return "bypass_red_sea"
    return "inside_gulf"


@dataclass
class SourceCompareResult:
    daily_mbbl: pd.DataFrame
    period_totals: pd.DataFrame
    mtd_totals: pd.DataFrame


def _daily_mbbl_from_events(df: pd.DataFrame, *, day_col: str = "load_ts") -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=float)
    out = df.copy()
    out["_day"] = pd.to_datetime(out[day_col]).dt.normalize()
    vol = pd.to_numeric(out["volume_bbl"], errors="coerce").fillna(0.0)
    return (out.assign(volume_bbl=vol).groupby("_day")["volume_bbl"].sum() / 1e6).sort_index()


def _fetch_trades_realized(
    settings: Settings,
    *,
    start: date,
    end: date,
    refresh: bool = False,
) -> pd.DataFrame:
    """Same zone loop as fetch_trades, but with_forecast=False and a separate cache."""
    cache_path = settings.cache_dir / f"trades_realized_{start}_{end}.parquet"
    if not refresh:
        cached = _read_cache(cache_path)
        if cached is not None:
            return cached

    import warnings

    from kpler.sdk import TradesStatus

    trades_client, _ = _clients(settings)
    columns = _available_columns(trades_client, TRADE_COLUMNS)
    frames = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for zone in settings.meg_origin_zones:
            chunk = trades_client.get(
                products=[settings.product],
                from_zones=[zone],
                start_date=start,
                end_date=end,
                with_forecast=False,
                with_intra_country=True,
                with_intra_region=True,
                trade_status=[
                    TradesStatus.Scheduled,
                    TradesStatus.Loading,
                    TradesStatus.InTransit,
                    TradesStatus.Delivered,
                ],
                columns=columns,
                size=10000,
            )
            if chunk is None or chunk.empty:
                continue
            chunk = chunk.copy()
            chunk["_from_zone"] = zone
            frames.append(chunk)

    if not frames:
        empty = pd.DataFrame(columns=columns)
        _write_cache(empty, cache_path)
        return empty

    df = pd.concat(frames, ignore_index=True)
    _write_cache(df, cache_path)
    return df


def _flows_recon_table(bucket_daily: pd.DataFrame) -> pd.DataFrame:
    """Period totals for the geography split (desk-window slice)."""
    if bucket_daily is None or bucket_daily.empty:
        return pd.DataFrame(columns=["mbbl"])
    totals = bucket_daily[
        ["mbbl_country", "mbbl_east", "mbbl_redsea", "mbbl_inside"]
    ].sum()
    return (
        pd.Series(
            {
                "country_total": totals["mbbl_country"],
                "excluded_east": totals["mbbl_east"],
                "excluded_redsea": totals["mbbl_redsea"],
                "inside_gulf": totals["mbbl_inside"],
            },
            name="mbbl",
        )
        .to_frame()
    )


def _fetch_flows_inside_gulf(
    settings: Settings,
    *,
    start: date,
    end: date,
    refresh: bool = False,
) -> pd.DataFrame:
    """
    Daily Export flows (kb → mbbl) split by Hormuz geography.

    Country-zone Totals include east-of-Hormuz and Red Sea loads. Split by
    OriginInstallations and bucket those using the same keyword lists as
    origin_bucket. Chart series uses mbbl_inside only.
    """
    # New key: old flows_inside_gulf_* caches were unfiltered country totals.
    cache_path = settings.cache_dir / f"flows_inside_gulf_inst_{start}_{end}.parquet"
    cols = ["mbbl_country", "mbbl_east", "mbbl_redsea", "mbbl_inside"]
    if not refresh:
        cached = _read_cache(cache_path)
        if cached is not None and not cached.empty:
            out = cached.set_index("Date")[cols]
            out.index = pd.to_datetime(out.index).normalize()
            return out.sort_index()

    from kpler.sdk import FlowsDirection, FlowsMeasurementUnit, FlowsPeriod, FlowsSplit
    from kpler.sdk.resources.flows import Flows

    client = Flows(_sdk_config(settings))
    daily_parts: list[pd.DataFrame] = []
    for zone in FLOW_INSIDE_GULF_ZONES:
        df = client.get(
            flow_direction=[FlowsDirection.Export],
            split=[FlowsSplit.OriginInstallations],
            granularity=[FlowsPeriod.Daily],
            unit=[FlowsMeasurementUnit.KB],
            products=[settings.product],
            from_zones=[zone],
            start_date=start,
            end_date=end,
            with_forecast=False,
            only_realized=True,
        )
        if df is None or df.empty:
            continue
        chunk = df.copy()
        chunk["Date"] = pd.to_datetime(chunk["Date"]).dt.normalize()
        # Why: keep geography buckets separate so we can reconcile vs PortCalls.
        east_cols: list[str] = []
        red_cols: list[str] = []
        inside_cols: list[str] = []
        for col in chunk.columns:
            bucket = _installation_bucket(col)
            if bucket == "bypass_east":
                east_cols.append(col)
            elif bucket == "bypass_red_sea":
                red_cols.append(col)
            elif bucket == "inside_gulf":
                inside_cols.append(col)
        num = chunk.select_dtypes(include="number")
        keep = set(east_cols + red_cols + inside_cols)
        num = num[[c for c in num.columns if c in keep]]
        part = pd.DataFrame({"Date": chunk["Date"]})
        part["mbbl_east"] = num[east_cols].sum(axis=1) / 1_000.0 if east_cols else 0.0
        part["mbbl_redsea"] = num[red_cols].sum(axis=1) / 1_000.0 if red_cols else 0.0
        part["mbbl_inside"] = (
            num[inside_cols].sum(axis=1) / 1_000.0 if inside_cols else 0.0
        )
        part["mbbl_country"] = (
            part["mbbl_east"] + part["mbbl_redsea"] + part["mbbl_inside"]
        )
        daily_parts.append(part)

    if not daily_parts:
        empty = pd.DataFrame(columns=["Date", *cols])
        _write_cache(empty, cache_path)
        return pd.DataFrame(columns=cols)

    daily = (
        pd.concat(daily_parts, ignore_index=True)
        .groupby("Date")[cols]
        .sum()
        .sort_index()
    )
    _write_cache(daily.reset_index(), cache_path)
    return daily


def build_source_daily(
    ctx: PeriodContext,
    *,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return daily mbbl columns: portcalls / trades / flows (inside_gulf)."""
    settings = Settings(
        start_date=ctx.start_date,
        end_date=ctx.end,
        env_path=ctx.base / ".env",
    )
    kpler_start, kpler_end = kpler_window(settings, pd.Timestamp(ctx.end).date())

    pc_raw = fetch_port_calls(
        settings, start=kpler_start, end=kpler_end, refresh=refresh
    )
    pc = _clean_port_calls(pc_raw)
    if not pc.empty and "is_sts" in pc.columns:
        pc = pc.loc[~pc["is_sts"].fillna(False).astype(bool)]
    if not pc.empty:
        pc = pc.loc[pc["origin_bucket"].eq("inside_gulf")].copy()
        # Align with morning charts: berth end day (_clean already sets load_ts ≈ end).
        pc["load_ts"] = pd.to_datetime(pc["end"].fillna(pc["start"]))
    pc_daily = _daily_mbbl_from_events(pc)

    tr_raw = _fetch_trades_realized(
        settings, start=kpler_start, end=kpler_end, refresh=refresh
    )
    tr = _clean_trades(tr_raw)
    tr = tr.loc[tr["origin_bucket"].eq("inside_gulf")] if not tr.empty else tr
    # Positive volumes only (discharges can appear as negatives).
    if not tr.empty:
        tr = tr.loc[pd.to_numeric(tr["volume_bbl"], errors="coerce").fillna(0) > 0]
    tr_daily = _daily_mbbl_from_events(tr)

    fl_buckets = _fetch_flows_inside_gulf(
        settings, start=kpler_start, end=kpler_end, refresh=refresh
    )

    day_index = pd.date_range(
        pd.Timestamp(ctx.start_date), pd.Timestamp(ctx.end), freq="D"
    )
    daily = pd.DataFrame(index=day_index)
    daily["portcalls"] = pc_daily.reindex(day_index, fill_value=0.0)
    daily["trades"] = tr_daily.reindex(day_index, fill_value=0.0)
    fl_desk = fl_buckets.reindex(day_index, fill_value=0.0)
    daily["flows"] = fl_desk["mbbl_inside"] if not fl_desk.empty else 0.0
    daily.index.name = "date"
    # Recon over the desk window (not the longer Kpler lookback).
    daily.attrs["flows_recon"] = _flows_recon_table(fl_desk)
    return daily


def _period_and_mtd(daily: pd.DataFrame, *, as_of: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    period = daily.sum().rename("mbbl").to_frame()
    period["mbpd"] = period["mbbl"] / max(len(daily), 1)

    as_of_ts = pd.Timestamp(as_of).normalize()
    mtd_start = as_of_ts.replace(day=1)
    mtd = daily.loc[mtd_start:as_of_ts]
    mtd_days = max(len(mtd), 1)
    mtd_tot = mtd.sum().rename("mbbl").to_frame()
    mtd_tot["mbpd"] = mtd_tot["mbbl"] / mtd_days
    mtd_tot.attrs["mtd_start"] = mtd_start
    mtd_tot.attrs["mtd_end"] = as_of_ts
    mtd_tot.attrs["mtd_days"] = mtd_days
    return period, mtd_tot


def plot_source_compare(daily: pd.DataFrame, *, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(daily))
    series_style = {
        "portcalls": (COLORS["Exited MEG"], "PortCalls (berth end)"),
        "trades": (COLORS["Entered MEG"], "Trades (realized)"),
        "flows": ("#c47a2c", "Flows (inside gulf)"),
    }
    for col, (color, label) in series_style.items():
        if col not in daily.columns:
            continue
        ax.plot(
            x,
            daily[col].to_numpy(),
            color=color,
            linewidth=1.8,
            marker="o",
            markersize=2.5,
            label=label,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%d %b") for d in daily.index])
    _style_date_axis(ax)
    _style_mbbl_yaxis(ax)
    ax.set_ylabel("Volume (mbbl)")
    ax.set_title(title)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    plt.show()


def run_loadings_source_compare(
    ctx: PeriodContext | None = None,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    refresh: bool = False,
    last_n_days: int | None = 60,
) -> SourceCompareResult:
    """
    Build / plot PortCalls vs Trades vs Flows for inside-gulf crude loadings.

    Parameters
    ----------
    last_n_days:
        If set, chart zooms to the last N calendar days (tables still use full window).
    """
    if ctx is None:
        ctx = load_enriched_crossings(start_date=start_date, end_date=end_date, quiet=True)

    daily = build_source_daily(ctx, refresh=refresh)
    period, mtd = _period_and_mtd(daily, as_of=ctx.end)

    print(
        "Hormuz-side loadings source check "
        f"(inside_gulf · product={Settings().product} · "
        f"{ctx.start_date} → {ctx.end})"
    )
    flows_recon = daily.attrs.get("flows_recon")
    if flows_recon is not None and not flows_recon.empty:
        print(
            "\nFlows geography recon (country Export → drop east/Red Sea "
            "installations → inside_gulf series)"
        )
        display(flows_recon.round(2))

    print("\nPeriod totals")
    display(period.round(2))
    print(
        f"\nMTD totals ({mtd.attrs['mtd_start'].date()} → {mtd.attrs['mtd_end'].date()}, "
        f"{mtd.attrs['mtd_days']} days)"
    )
    display(mtd.round(2))

    # Deltas vs PortCalls (morning default).
    if "portcalls" in period.index:
        deltas = (period["mbbl"] - period.loc["portcalls", "mbbl"]).rename(
            "vs_portcalls_mbbl"
        )
        print("\nPeriod delta vs PortCalls (mbbl)")
        display(deltas.round(2).to_frame())

    chart = daily
    if last_n_days is not None and last_n_days > 0:
        chart = daily.iloc[-last_n_days:]
    plot_source_compare(
        chart,
        title=(
            f"Inside-gulf loadings by Kpler source — "
            f"{chart.index.min().date()} → {chart.index.max().date()}"
        ),
    )
    return SourceCompareResult(daily_mbbl=daily, period_totals=period, mtd_totals=mtd)


def _inside_gulf_portcalls(
    settings: Settings, *, start: date, end: date, refresh: bool
) -> pd.DataFrame:
    pc = _clean_port_calls(fetch_port_calls(settings, start=start, end=end, refresh=refresh))
    if pc.empty:
        return pc
    if "is_sts" in pc.columns:
        pc = pc.loc[~pc["is_sts"].fillna(False).astype(bool)]
    pc = pc.loc[pc["origin_bucket"].eq("inside_gulf")].copy()
    pc["load_day"] = pd.to_datetime(pc["end"].fillna(pc["start"])).dt.normalize()
    pc["vol_mbbl"] = pd.to_numeric(pc["volume_bbl"], errors="coerce").fillna(0.0) / 1e6
    pc["imo"] = pd.to_numeric(pc.get("vessel_imo"), errors="coerce")
    return pc.loc[pc["vol_mbbl"] > 0]


def _inside_gulf_trades(
    settings: Settings, *, start: date, end: date, refresh: bool
) -> pd.DataFrame:
    tr = _clean_trades(
        _fetch_trades_realized(settings, start=start, end=end, refresh=refresh)
    )
    if tr.empty:
        return tr
    tr = tr.loc[tr["origin_bucket"].eq("inside_gulf")].copy()
    tr["load_day"] = pd.to_datetime(tr["load_ts"]).dt.normalize()
    tr["vol_mbbl"] = pd.to_numeric(tr["volume_bbl"], errors="coerce").fillna(0.0) / 1e6
    tr["imo"] = pd.to_numeric(tr.get("vessel_imo"), errors="coerce")
    return tr.loc[tr["vol_mbbl"] > 0]


def _flows_installations_on_day(
    settings: Settings, *, day: date
) -> pd.DataFrame:
    """Live Flows split for one calendar day (not cached — day drills are ad hoc)."""
    from kpler.sdk import FlowsDirection, FlowsMeasurementUnit, FlowsPeriod, FlowsSplit
    from kpler.sdk.resources.flows import Flows

    client = Flows(_sdk_config(settings))
    rows: list[dict] = []
    for zone in FLOW_INSIDE_GULF_ZONES:
        df = client.get(
            flow_direction=[FlowsDirection.Export],
            split=[FlowsSplit.OriginInstallations],
            granularity=[FlowsPeriod.Daily],
            unit=[FlowsMeasurementUnit.KB],
            products=[settings.product],
            from_zones=[zone],
            start_date=day,
            end_date=day,
            with_forecast=False,
            only_realized=True,
        )
        if df is None or df.empty:
            continue
        num = df.select_dtypes(include="number")
        for col in num.columns:
            bucket = _installation_bucket(col)
            if bucket == "skip":
                continue
            mbbl = float(num[col].sum()) / 1_000.0
            if abs(mbbl) < 1e-9:
                continue
            rows.append(
                {
                    "zone": zone,
                    "installation": col,
                    "bucket": bucket,
                    "mbbl": mbbl,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["zone", "installation", "bucket", "mbbl"])
    return pd.DataFrame(rows).sort_values("mbbl", ascending=False)


def trace_source_day(
    day: date | str | pd.Timestamp,
    *,
    ctx: PeriodContext | None = None,
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Day-level reconcile of PortCalls vs Trades vs Flows (inside_gulf).

    Prints vessel lists, IMO overlap, volume mismatches, and Flows installations
    so gaps like PC-only vessels or Saudi ``Unknown`` are obvious.
    """
    day_ts = pd.Timestamp(day).normalize()
    day_d = day_ts.date()
    if ctx is None:
        ctx = load_enriched_crossings(quiet=True)

    settings = Settings(
        start_date=ctx.start_date,
        end_date=ctx.end,
        env_path=ctx.base / ".env",
    )
    kpler_start, kpler_end = kpler_window(settings, pd.Timestamp(ctx.end).date())

    daily = build_source_daily(ctx, refresh=refresh)
    if day_ts not in daily.index:
        raise ValueError(
            f"{day_d} is outside the desk window "
            f"({daily.index.min().date()} → {daily.index.max().date()})"
        )

    totals = daily.loc[day_ts, ["portcalls", "trades", "flows"]].astype(float)
    print(f"Source trace — {day_d} (inside_gulf · product={settings.product})")
    print(
        f"  PortCalls {totals['portcalls']:.2f}  |  Trades {totals['trades']:.2f}  |  "
        f"Flows {totals['flows']:.2f}  mbbl"
    )
    print(
        f"  PC−TR {totals['portcalls'] - totals['trades']:+.2f}  |  "
        f"FL−PC {totals['flows'] - totals['portcalls']:+.2f}  |  "
        f"FL−TR {totals['flows'] - totals['trades']:+.2f}"
    )

    pc = _inside_gulf_portcalls(
        settings, start=kpler_start, end=kpler_end, refresh=refresh
    )
    tr = _inside_gulf_trades(
        settings, start=kpler_start, end=kpler_end, refresh=refresh
    )
    pc_day = pc.loc[pc["load_day"].eq(day_ts)].copy()
    tr_day = tr.loc[tr["load_day"].eq(day_ts)].copy()

    loc_tr = (
        "origin_location_name"
        if "origin_location_name" in tr_day.columns
        else ("origin_country_name" if "origin_country_name" in tr_day.columns else None)
    )
    pc_view = (
        pc_day[
            [
                c
                for c in [
                    "vessel_name",
                    "imo",
                    "location_name",
                    "vol_mbbl",
                    "closest_ancestor_grade",
                    "port_call_id",
                ]
                if c in pc_day.columns
            ]
        ]
        .rename(columns={"location_name": "location", "vol_mbbl": "mbbl", "closest_ancestor_grade": "grade"})
        .sort_values("mbbl", ascending=False)
    )
    tr_cols = ["vessel_name", "imo", "vol_mbbl", "closest_ancestor_grade"]
    if loc_tr:
        tr_cols.insert(2, loc_tr)
    tr_rename = {"vol_mbbl": "mbbl", "closest_ancestor_grade": "grade"}
    if loc_tr:
        tr_rename[loc_tr] = "location"
    tr_view = (
        tr_day[[c for c in tr_cols if c in tr_day.columns]]
        .rename(columns=tr_rename)
        .sort_values("mbbl", ascending=False)
    )

    print(f"\nPortCalls ({len(pc_view)} loads · {pc_view['mbbl'].sum():.2f} mbbl)")
    display(pc_view.round(2) if not pc_view.empty else pc_view)
    print(f"\nTrades ({len(tr_view)} loads · {tr_view['mbbl'].sum():.2f} mbbl)")
    display(tr_view.round(2) if not tr_view.empty else tr_view)

    pc_imos = set(pc_day["imo"].dropna())
    tr_imos = set(tr_day["imo"].dropna())
    only_pc = pc_imos - tr_imos
    only_tr = tr_imos - pc_imos
    shared = pc_imos & tr_imos
    print(
        f"\nIMO overlap: shared={len(shared)}  PC-only={len(only_pc)}  TR-only={len(only_tr)}"
    )
    if only_pc:
        print("PC-only vessels (in PortCalls, no Trade that day)")
        display(pc_view.loc[pc_view["imo"].isin(only_pc)].round(2))
    if only_tr:
        print("TR-only vessels (in Trades, no PortCall that day)")
        display(tr_view.loc[tr_view["imo"].isin(only_tr)].round(2))

    mismatch_rows = []
    for imo in sorted(shared):
        pv = float(pc_day.loc[pc_day["imo"].eq(imo), "vol_mbbl"].sum())
        tv = float(tr_day.loc[tr_day["imo"].eq(imo), "vol_mbbl"].sum())
        if abs(pv - tv) > 0.05:
            name = pc_day.loc[pc_day["imo"].eq(imo), "vessel_name"].iloc[0]
            loc = (
                pc_day.loc[pc_day["imo"].eq(imo), "location_name"].iloc[0]
                if "location_name" in pc_day.columns
                else ""
            )
            mismatch_rows.append(
                {
                    "vessel_name": name,
                    "imo": int(imo),
                    "location": loc,
                    "pc_mbbl": pv,
                    "tr_mbbl": tv,
                    "pc_minus_tr": pv - tv,
                }
            )
    mismatches = pd.DataFrame(mismatch_rows)
    if not mismatches.empty:
        print("\nShared IMO volume mismatches (|PC−TR| > 0.05 mbbl)")
        display(mismatches.round(2))
    else:
        print("\nShared IMO volumes: no material mismatches")

    flows_inst = _flows_installations_on_day(settings, day=day_d)
    print("\nFlows by installation (this day)")
    display(flows_inst.round(2) if not flows_inst.empty else flows_inst)
    if not flows_inst.empty:
        by_bucket = flows_inst.groupby("bucket", as_index=False)["mbbl"].sum()
        print("Flows by geography bucket")
        display(by_bucket.round(2))

    return {
        "totals": totals.to_frame("mbbl"),
        "portcalls": pc_view,
        "trades": tr_view,
        "mismatches": mismatches,
        "flows_installations": flows_inst,
    }
