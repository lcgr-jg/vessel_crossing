"""
Morning GoO STS refresh: ShipToShips + GoO PortCalls → unaccounted Hormuz CSVs.

Replaces headless execution of goo_sts_vs_soh.ipynb for soh_desk ENSURE_GOO.
Deep-dive Sankey / examples stay in the notebook.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from goo_sts import config as cfg
from kpler_vs_soh.config import EAST_COAST_LOAD_KEYWORDS, Settings
from kpler_vs_soh.kpler_pull import (
    _clean_trades,
    fetch_goo_port_calls,
    fetch_ship_to_ships,
    fetch_trades,
)
from kpler_vs_soh.util import normalize_sts_zone, to_number
from soh_morning.crossings import PeriodContext, load_enriched_crossings


def _vessel_key(s: pd.Series | str) -> pd.Series | str:
    if isinstance(s, str):
        return s.strip().upper()
    return s.astype(str).str.strip().str.upper()


@dataclass
class GooRefreshResult:
    unaccounted: pd.DataFrame
    unaccounted_ts: pd.DataFrame
    unknown_partner: pd.DataFrame
    unmatched_sts: pd.DataFrame
    sts: pd.DataFrame
    soh_crude_mbbl: float
    unaccounted_mbbl: float
    verdict: str
    paths: dict[str, str]


def _mbbl(df: pd.DataFrame, col: str = "sts_volume_bbl") -> float:
    if df is None or df.empty or col not in df.columns:
        return 0.0
    return float(pd.to_numeric(df[col], errors="coerce").fillna(0).sum() / 1e6)


def _classify_load_origin(origin_name) -> str:
    """Notebook classify_load_origin — east-coast loads never need SoH."""
    if origin_name is None or (isinstance(origin_name, float) and pd.isna(origin_name)):
        return "unknown"
    if pd.isna(origin_name) or str(origin_name).strip() == "":
        return "unknown"
    o = str(origin_name).lower()
    if any(k in o for k in EAST_COAST_LOAD_KEYWORDS):
        return "east_coast_load"
    return "hormuz_side_load"


def _clean_sts(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    sts = raw.copy()
    sts["start"] = pd.to_datetime(sts["start"], errors="coerce")
    sts["end"] = pd.to_datetime(sts.get("end"), errors="coerce")
    sts["load_vessel_imo"] = pd.to_numeric(sts["load_vessel_imo"], errors="coerce").astype(
        "Int64"
    )
    sts["discharge_vessel_imo"] = pd.to_numeric(
        sts["discharge_vessel_imo"], errors="coerce"
    ).astype("Int64")
    if "load_vessel_name" in sts.columns:
        sts["load_vessel_key"] = _vessel_key(sts["load_vessel_name"])
    if "discharge_vessel_name" in sts.columns:
        sts["discharge_vessel_key"] = _vessel_key(sts["discharge_vessel_name"])

    zone_col = "zone_name" if "zone_name" in sts.columns else "_query_zone"
    if zone_col not in sts.columns:
        zone_col = "query_zone" if "query_zone" in sts.columns else None
    if zone_col:
        sts["zone_label"] = sts[zone_col]
        if "_query_zone" in sts.columns:
            sts["zone_label"] = sts["zone_label"].fillna(sts["_query_zone"])
    else:
        sts["zone_label"] = "Unknown"
    sts["sts_zone"] = sts["zone_label"].map(normalize_sts_zone)

    if "cargo_origin_barrels_split_by_product" in sts.columns:
        sts["sts_volume_bbl"] = to_number(sts["cargo_origin_barrels_split_by_product"])
    else:
        sts["sts_volume_bbl"] = np.nan

    dedupe_keys = [
        c
        for c in [
            "ship_to_ship_id",
            "load_vessel_imo",
            "discharge_vessel_imo",
            "start",
            "end",
            "zone_label",
            "sts_volume_bbl",
            "closest_ancestor_grade",
        ]
        if c in sts.columns
    ]
    if dedupe_keys:
        sts = sts.drop_duplicates(subset=dedupe_keys)
    return sts


def _crude_exit_imo_sets(ctx: PeriodContext) -> tuple[set[int], set[int]]:
    exit_imos = set(ctx.crude_exits["IMO"].dropna().astype(int))
    hist = set(
        ctx.crossings.loc[
            (ctx.crossings["Direction"] == "Exited MEG")
            & (ctx.crossings["cargo_group"].isin({"crude", "likely_crude"})),
            "IMO",
        ]
        .dropna()
        .astype(int)
    )
    return exit_imos, hist


def _match_unmatched_sts(
    sts: pd.DataFrame,
    crude_exits: pd.DataFrame,
    exit_imos: set[int],
    hist_imos: set[int],
    *,
    lag_days: int,
) -> pd.DataFrame:
    """STS whose giver (discharge_vessel) is not an in-window SoH crude exit."""
    if sts.empty:
        return sts.copy()
    unmatched = sts.loc[~sts["discharge_vessel_imo"].isin(exit_imos)].copy()
    unmatched["receiver_in_soh_exits"] = unmatched["load_vessel_imo"].isin(hist_imos)
    unmatched["giver_in_soh_hist"] = unmatched["discharge_vessel_imo"].isin(hist_imos)
    unmatched["unaccounted_status"] = "candidate_giver_not_in_window"
    unmatched.loc[
        unmatched["receiver_in_soh_exits"], "unaccounted_status"
    ] = "exclude_receiver_already_soh_exit"
    # lag_days unused here but kept for API symmetry with notebook match cell
    _ = lag_days
    _ = crude_exits
    return unmatched


def _unknown_partner_sts(
    goo_pc: pd.DataFrame,
    sts: pd.DataFrame,
    hist_imos: set[int],
    *,
    pair_match_days: int,
) -> pd.DataFrame:
    if goo_pc is None or goo_pc.empty:
        return pd.DataFrame()
    pc = goo_pc.copy()
    pc["start"] = pd.to_datetime(pc["start"], errors="coerce")
    pc["end"] = pd.to_datetime(pc.get("end"), errors="coerce")
    pc["vessel_imo"] = pd.to_numeric(pc["vessel_imo"], errors="coerce").astype("Int64")
    if "vessel_name" in pc.columns:
        pc["vessel_key"] = _vessel_key(pc["vessel_name"])
    vol_col = "cargo_origin_barrels_split_by_product"
    pc["pc_volume_bbl"] = to_number(pc[vol_col]) if vol_col in pc.columns else np.nan
    if "is_sts" in pc.columns:
        pc["is_sts"] = pc["is_sts"].fillna(False).astype(bool)
    else:
        pc["is_sts"] = False
    zone_src = pc["zone_name"] if "zone_name" in pc.columns else pd.Series(pd.NA, index=pc.index)
    if "location_name" in pc.columns:
        zone_src = zone_src.fillna(pc["location_name"])
    pc["sts_zone"] = zone_src.map(normalize_sts_zone)
    pc_sts = pc.loc[pc["is_sts"]].copy()
    if pc_sts.empty:
        return pc_sts

    sides = []
    for imo_col, name_col in [
        ("load_vessel_imo", "load_vessel_name"),
        ("discharge_vessel_imo", "discharge_vessel_name"),
    ]:
        if imo_col not in sts.columns:
            continue
        sub = sts[["start", imo_col]].copy()
        sub = sub.rename(columns={imo_col: "vessel_imo"})
        sides.append(sub)
    sts_sides = (
        pd.concat(sides, ignore_index=True)
        if sides
        else pd.DataFrame(columns=["start", "vessel_imo"])
    )
    if not sts_sides.empty:
        sts_sides["vessel_imo"] = pd.to_numeric(sts_sides["vessel_imo"], errors="coerce").astype(
            "Int64"
        )
        sts_sides["start"] = pd.to_datetime(sts_sides["start"], errors="coerce")

    def _has_pair(imo, ts) -> bool:
        if pd.isna(imo) or pd.isna(ts) or sts_sides.empty:
            return False
        lo = ts - pd.Timedelta(days=pair_match_days)
        hi = ts + pd.Timedelta(days=pair_match_days)
        hit = sts_sides.loc[
            (sts_sides["vessel_imo"] == int(imo))
            & (sts_sides["start"] >= lo)
            & (sts_sides["start"] <= hi)
        ]
        return len(hit) > 0

    pc_sts["matched_named_pair"] = [
        _has_pair(imo, ts) for imo, ts in zip(pc_sts["vessel_imo"], pc_sts["start"])
    ]
    unknown = pc_sts.loc[~pc_sts["matched_named_pair"]].copy()
    unknown["receiver_in_soh_exits"] = unknown["vessel_imo"].isin(hist_imos)
    return unknown


def _best_trade_around(
    trades: pd.DataFrame,
    imo,
    around_ts: pd.Timestamp,
    *,
    window_days: int,
) -> pd.Series | None:
    if trades is None or trades.empty or pd.isna(imo) or pd.isna(around_ts):
        return None
    sub = trades.loc[trades["vessel_imo"] == int(imo)].copy()
    if sub.empty or "load_ts" not in sub.columns:
        return None
    lo = around_ts - pd.Timedelta(days=window_days)
    hi = around_ts + pd.Timedelta(days=window_days)
    near = sub.loc[sub["load_ts"].between(lo, hi)]
    use = near if not near.empty else sub
    use = use.assign(_dist=(use["load_ts"] - around_ts).abs())
    return use.sort_values("_dist").iloc[0]


def _tag_unmatched_origins(
    unmatched: pd.DataFrame, trades: pd.DataFrame, *, window_days: int
) -> pd.DataFrame:
    """Attach giver load-origin bucket (excludes east-coast from primary unaccounted)."""
    if unmatched.empty:
        out = unmatched.copy()
        out["origin"] = None
        out["origin_bucket"] = "unknown"
        return out
    origins = []
    buckets = []
    for _, st in unmatched.iterrows():
        tr = _best_trade_around(
            trades, st.get("discharge_vessel_imo"), st.get("start"), window_days=window_days
        )
        origin = tr.get("origin_location_name") if tr is not None else None
        origins.append(origin)
        buckets.append(_classify_load_origin(origin))
    out = unmatched.copy()
    out["origin"] = origins
    out["origin_bucket"] = buckets
    return out


def build_unaccounted(
    *,
    unknown_partner: pd.DataFrame,
    unmatched_sts: pd.DataFrame,
    crude_exits: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, float, str]:
    rows: list[dict] = []

    if unknown_partner is not None and not unknown_partner.empty:
        up = unknown_partner.copy()
        up["vol_bbl"] = pd.to_numeric(up["pc_volume_bbl"], errors="coerce").fillna(0).abs()
        up_a = up.loc[~up["receiver_in_soh_exits"].fillna(False)]
        for _, r in up_a.iterrows():
            rows.append(
                {
                    "event_date": (
                        pd.Timestamp(r["start"]).normalize() if pd.notna(r["start"]) else pd.NaT
                    ),
                    "event_ts": r["start"],
                    "component": "unknown_partner_not_soh",
                    "vessel": r.get("vessel_name"),
                    "vessel_imo": r.get("vessel_imo"),
                    "counterparty": None,
                    "counterparty_imo": None,
                    "sts_zone": r.get("sts_zone"),
                    "grade": r.get("closest_ancestor_grade"),
                    "origin_bucket": "unknown_mother",
                    "volume_bbl": r["vol_bbl"],
                    "notes": "PortCall is_sts with no ShipToShips pair; receiver not in SoH exits",
                }
            )

    if unmatched_sts is not None and not unmatched_sts.empty:
        um = unmatched_sts.copy()
        if "origin_bucket" not in um.columns:
            um["origin_bucket"] = "unknown"
        if "receiver_in_soh_exits" not in um.columns:
            um["receiver_in_soh_exits"] = False
        um_base = um.loc[um["origin_bucket"] != "east_coast_load"].copy()
        um_base["vol_bbl"] = (
            pd.to_numeric(um_base["sts_volume_bbl"], errors="coerce").fillna(0).abs()
        )
        um_b = um_base.loc[~um_base["receiver_in_soh_exits"].fillna(False)]
        for _, r in um_b.iterrows():
            rows.append(
                {
                    "event_date": (
                        pd.Timestamp(r["start"]).normalize() if pd.notna(r["start"]) else pd.NaT
                    ),
                    "event_ts": r["start"],
                    "component": "named_sts_giver_not_soh",
                    "vessel": r.get("discharge_vessel_name"),
                    "vessel_imo": r.get("discharge_vessel_imo"),
                    "counterparty": r.get("load_vessel_name"),
                    "counterparty_imo": r.get("load_vessel_imo"),
                    "sts_zone": r.get("sts_zone"),
                    "grade": r.get("closest_ancestor_grade", r.get("grade")),
                    "origin_bucket": r.get("origin_bucket"),
                    "volume_bbl": r["vol_bbl"],
                    "notes": (
                        "Giver not in SoH exits; receiver also not a known SoH exit; "
                        "excl. east-coast load"
                    ),
                }
            )

    cols = [
        "event_date",
        "event_ts",
        "component",
        "vessel",
        "vessel_imo",
        "counterparty",
        "counterparty_imo",
        "sts_zone",
        "grade",
        "origin_bucket",
        "volume_bbl",
        "notes",
    ]
    unaccounted = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    soh_crude_mbbl = float(
        pd.to_numeric(crude_exits["volume_bbl"], errors="coerce").fillna(0).sum() / 1e6
    )
    unaccounted_mbbl = (
        float(pd.to_numeric(unaccounted["volume_bbl"], errors="coerce").fillna(0).sum() / 1e6)
        if len(unaccounted)
        else 0.0
    )
    share = (unaccounted_mbbl / soh_crude_mbbl) if soh_crude_mbbl else float("nan")

    if len(unaccounted):
        ts = (
            unaccounted.dropna(subset=["event_date"])
            .groupby(["event_date", "component"], as_index=False)["volume_bbl"]
            .sum()
        )
        ts["mbbl"] = ts["volume_bbl"] / 1e6
        ts_pivot = (
            ts.pivot(index="event_date", columns="component", values="mbbl")
            .fillna(0)
            .sort_index()
        )
        ts_pivot["unaccounted_total_mbbl"] = ts_pivot.sum(axis=1)
        soh_daily = (
            crude_exits.assign(day=crude_exits["Crossing Date"].dt.normalize())
            .groupby("day")["volume_bbl"]
            .sum()
            .div(1e6)
            .rename("soh_exit_mbbl")
        )
        unaccounted_ts = ts_pivot.join(soh_daily, how="outer").fillna(0).sort_index()
    else:
        unaccounted_ts = pd.DataFrame(columns=["unaccounted_total_mbbl", "soh_exit_mbbl"])

    if pd.isna(share):
        verdict = "n/a"
    elif share < cfg.SOFT_SHARE:
        verdict = (
            f"COUNT LOOKS OK — unaccounted is only {share:.1%} of reported SoH exits "
            f"(<{cfg.SOFT_SHARE:.0%} soft threshold)."
        )
    elif share < cfg.HARD_SHARE:
        verdict = (
            f"WATCH — unaccounted is {share:.1%} of SoH exits "
            f"(between {cfg.SOFT_SHARE:.0%} and {cfg.HARD_SHARE:.0%}); "
            "review event list before calling."
        )
    else:
        verdict = (
            f"BEARISH CUE — unaccounted is {share:.1%} of SoH exits "
            f"(>{cfg.HARD_SHARE:.0%}); possible missed dark exits / undercount vs crossings."
        )
    return unaccounted, unaccounted_ts, unaccounted_mbbl, verdict


def run_goo_refresh(
    *,
    ctx: PeriodContext | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    refresh_kpler: bool = False,
    quiet: bool = False,
) -> GooRefreshResult:
    """
    Pull STS + GoO PortCalls (+ trades for east-coast filter) and write desk CSVs.

    Uses kpler_vs_soh parquet caches so morning PortCalls/Trades/STS are not
    re-hit when the date window matches an existing cache.
    """
    if ctx is None:
        ctx = load_enriched_crossings(
            start_date=start_date or cfg.DEFAULT_START,
            end_date=end_date,
            quiet=quiet,
        )

    settings = Settings(
        start_date=ctx.start_date,
        end_date=ctx.end,
        env_path=ctx.base / ".env",
        sts_lag_days=cfg.STS_LAG_DAYS,
        sts_lookahead_days=cfg.STS_LOOKAHEAD_DAYS,
        sts_pair_match_days=cfg.STS_PAIR_MATCH_DAYS,
        product=cfg.PRODUCT,
    )
    sts_start = ctx.start_date
    sts_end = ctx.end + timedelta(days=cfg.STS_LOOKAHEAD_DAYS)
    trade_start = ctx.start_date - timedelta(days=cfg.TRADE_ORIGIN_LOOKBACK_DAYS)

    if not quiet:
        print(
            f"goo_sts: window {ctx.start_date} → {ctx.end} | "
            f"STS/PC {sts_start} → {sts_end} | refresh_kpler={refresh_kpler}"
        )

    sts_raw = fetch_ship_to_ships(
        settings, start=sts_start, end=sts_end, refresh=refresh_kpler
    )
    sts = _clean_sts(sts_raw)
    if not quiet:
        print(f"goo_sts: ShipToShips {len(sts):,} events ({_mbbl(sts):.2f} mbbl)")

    goo_pc = fetch_goo_port_calls(
        settings, start=sts_start, end=sts_end, refresh=refresh_kpler
    )
    exit_imos, hist_imos = _crude_exit_imo_sets(ctx)
    unmatched = _match_unmatched_sts(
        sts,
        ctx.crude_exits,
        exit_imos,
        hist_imos,
        lag_days=cfg.STS_LAG_DAYS,
    )
    unknown = _unknown_partner_sts(
        goo_pc, sts, hist_imos, pair_match_days=cfg.STS_PAIR_MATCH_DAYS
    )

    # Why: east-coast loaders STS in Fujairah must not inflate the Hormuz gap.
    trades_raw = fetch_trades(
        settings, start=trade_start, end=sts_end, refresh=refresh_kpler
    )
    trades = _clean_trades(trades_raw)
    unmatched = _tag_unmatched_origins(
        unmatched, trades, window_days=cfg.TRADE_ORIGIN_WINDOW_DAYS
    )

    if not quiet:
        print(
            f"goo_sts: unmatched named STS {len(unmatched):,} | "
            f"unknown-partner PortCalls {len(unknown):,}"
        )

    unaccounted, unaccounted_ts, unaccounted_mbbl, verdict = build_unaccounted(
        unknown_partner=unknown,
        unmatched_sts=unmatched,
        crude_exits=ctx.crude_exits,
    )
    soh_crude_mbbl = float(
        pd.to_numeric(ctx.crude_exits["volume_bbl"], errors="coerce").fillna(0).sum() / 1e6
    )

    from paths import OUTPUT

    OUTPUT.mkdir(parents=True, exist_ok=True)
    sts.to_csv(cfg.OUT_STS, index=False)
    unknown.to_csv(cfg.OUT_UNKNOWN_STS, index=False)
    unaccounted.to_csv(cfg.OUT_UNACCOUNTED, index=False)
    unaccounted_ts.to_csv(cfg.OUT_UNACCOUNTED_TS)
    named_giver = unaccounted.loc[
        unaccounted["component"].eq("named_sts_giver_not_soh")
    ].copy()
    named_giver.to_csv(cfg.OUT_NAMED_GIVER_NOT_SOH, index=False)

    if not quiet:
        print(
            f"goo_sts: SoH crude exits {soh_crude_mbbl:.2f} mbbl | "
            f"unaccounted {unaccounted_mbbl:.2f} mbbl"
        )
        print(f"goo_sts: {verdict}")
        print(
            f"goo_sts: wrote {cfg.OUT_UNACCOUNTED_TS.name} "
            f"({len(unaccounted):,} events)"
        )

    return GooRefreshResult(
        unaccounted=unaccounted,
        unaccounted_ts=unaccounted_ts,
        unknown_partner=unknown,
        unmatched_sts=unmatched,
        sts=sts,
        soh_crude_mbbl=soh_crude_mbbl,
        unaccounted_mbbl=unaccounted_mbbl,
        verdict=verdict,
        paths={
            "sts": str(cfg.OUT_STS),
            "unknown_partner": str(cfg.OUT_UNKNOWN_STS),
            "unaccounted": str(cfg.OUT_UNACCOUNTED),
            "unaccounted_ts": str(cfg.OUT_UNACCOUNTED_TS),
            "named_giver_not_soh": str(cfg.OUT_NAMED_GIVER_NOT_SOH),
        },
    )
