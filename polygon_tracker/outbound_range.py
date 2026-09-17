"""
Date-range panels for blockade / Strait of Hormuz flows from zone_events history.

Flows (Option A — zone transitions, no dedicated SoH polygon):
  outbound         — LEAVE blockade and/or DARK_TRANSIT (toggle)
  enter_blockade   — ENTER usa_blockade
  enter_soh        — LEAVE blockade → persian_gulf (inbound through Hormuz)
  exit_soh         — ENTER blockade from persian_gulf, or DARK_TRANSIT

Laden rows use cargo volume_bbl. Ballast rows use estimated capacity from DWT
(exportable space inbound) so the desk can track spare lift into the Gulf.

STS (ShipToShips): fill missing volume from named transfers; on outbound, attribute
barrels to the **receiver** (load_vessel) and keep the giver row for audit with
metric zeroed when both cross (avoids double-count).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

import pandas as pd

from polygon_tracker.config import (
    Settings,
    ZONE_PERSIAN_GULF,
)
from polygon_tracker.enrich import (
    fetch_port_calls_for_imos,
    fetch_sts_for_imos,
    fetch_trades_for_imos,
)
from polygon_tracker.store import load_events

# Desk approximation: tonnes DWT → barrels of light crude carrying capacity.
# Not a survey figure — labelled in the UI whenever capacity is used.
BBL_PER_DWT_TONNE = 7.0

# Match STS window to event: allow lag after transfer ends (receiver still outbound).
STS_MATCH_PAD_BEFORE_DAYS = 7
STS_MATCH_PAD_AFTER_DAYS = 21

FlowId = Literal["outbound", "enter_blockade", "enter_soh", "exit_soh"]
OutboundMode = Literal["both", "leave", "dark"]
Preset = Literal["7d", "14d", "21d", "28d", "range"]

FLOW_TITLES: dict[FlowId, str] = {
    "outbound": "USN BLOCKADE — OUTBOUND",
    "enter_blockade": "USN BLOCKADE — INBOUND ENTER",
    "enter_soh": "STRAIT OF HORMUZ — ENTER (to Gulf)",
    "exit_soh": "STRAIT OF HORMUZ — EXIT (from Gulf)",
}

_LADEN_GROUPS = frozenset({"crude", "products", "other", "likely_crude"})

_STS_AUDIT_COLS = [
    "ship_to_ship_id",
    "sts_role",
    "sts_partner_imo",
    "sts_partner_name",
    "sts_volume_bbl",
    "sts_zone",
    "sts_start",
    "sts_end",
    "sts_product",
    "sts_grade",
    "volume_source",
    "counts_volume",
    "sts_deduped",
]

_LOAD_COLS = [
    "load_start",
    "load_end",
    "load_zone",
    "load_location",
    "load_product",
    "load_grade",
    "load_is_sts",
    "load_is_forecasted",
    "load_origin_class",
    "sts_partner_known",
]

# Desk buckets for "where did this crossing's cargo load?"
# STS light AOIs vs east-coast terminal loads (goo_sts_vs_soh convention).
_STS_ZONE_TOKENS = ("fujairah light", "sohar light", "gulf of oman")
_GOO_TERMINAL_TOKENS = (
    "adcop",
    "fott",
    "fujairah",
    "sohar",
    "khawr fakkan",
    "khor fakkan",
    "muscat",
    "mina al fahal",
)
_INSIDE_HORMUZ_TOKENS = (
    "basrah",
    "basra",
    "ras tanura",
    "juaymah",
    "jubail",
    "mina al ahmadi",
    "mina al-ahmadi",
    "mina al bakr",
    "shuaiba",
    "khafji",
    "jebel dhanna",
    "das island",
    "upper zakum",
    "zirkuh",
    "sirri",
    "kharg",
    "bahrgan",
    "mesaieed",
    "halul",
    "persian gulf",
    "arabian gulf",
    "iraq",
    "kuwait",
    "qatar",
)


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc))


def resolve_window(
    *,
    preset: Preset = "14d",
    from_utc: str | pd.Timestamp | None = None,
    to_utc: str | pd.Timestamp | None = None,
    as_of: pd.Timestamp | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return inclusive [start, end] UTC timestamps for the panel."""
    end = pd.Timestamp(to_utc) if to_utc is not None else (as_of or _utc_now())
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    else:
        end = end.tz_convert("UTC")

    if preset != "range":
        days = int(str(preset).rstrip("d"))
        start = (end.normalize() - pd.Timedelta(days=days - 1)).tz_localize(None)
        start = pd.Timestamp(start, tz="UTC")
        return start, end

    if from_utc is None:
        raise ValueError("preset='range' requires from_utc")
    start = pd.Timestamp(from_utc)
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    else:
        start = start.tz_convert("UTC")
    return start, end


def is_ballast_row(row: pd.Series) -> bool:
    cg = _as_str(row.get("cargo_group")).strip().lower()
    ls = _as_str(row.get("loading_state")).strip().lower()
    return cg == "ballast" or ls == "ballast"


def _as_str(val, default: str = "") -> str:
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
    except (TypeError, ValueError):
        pass
    return str(val)


def _as_bool(val, default: bool = False) -> bool:
    """Safe bool for pandas NA / None (``bool(pd.NA)`` raises)."""
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
    except (TypeError, ValueError):
        pass
    return bool(val)


def capacity_bbl_from_dwt(dwt: object) -> float:
    try:
        v = float(dwt)
    except (TypeError, ValueError):
        return 0.0
    if pd.isna(v) or v <= 0:
        return 0.0
    return v * BBL_PER_DWT_TONNE


def metric_bbl(row: pd.Series) -> float:
    """Laden → cargo volume; ballast → DWT capacity; STS-deduped giver → 0."""
    if row.get("counts_volume") is False:
        return 0.0
    if is_ballast_row(row):
        dwt = row.get("deadweight")
        if dwt is None or (isinstance(dwt, float) and pd.isna(dwt)):
            dwt = row.get("dwt")
        return capacity_bbl_from_dwt(dwt)
    vol = row.get("volume_bbl")
    try:
        v = float(vol)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if pd.isna(v) else max(v, 0.0)


def load_imo_deadweight(settings: Settings) -> pd.Series:
    """IMO → DWT from newest enriched dump (backfill for older zone_events)."""
    paths = sorted(
        p
        for p in settings.output_dir.glob("enriched_*.csv")
        if "demo" not in p.name
    )
    if not paths:
        return pd.Series(dtype="float64")

    df = pd.read_csv(paths[-1], usecols=lambda c: c in {"imo", "dwt", "deadweight"})
    if df.empty or "imo" not in df.columns:
        return pd.Series(dtype="float64")

    df["imo"] = pd.to_numeric(df["imo"], errors="coerce")
    df = df.dropna(subset=["imo"])
    dwt_col = "deadweight" if "deadweight" in df.columns else "dwt"
    if dwt_col not in df.columns:
        return pd.Series(dtype="float64")
    df[dwt_col] = pd.to_numeric(df[dwt_col], errors="coerce")
    df = df.dropna(subset=[dwt_col]).drop_duplicates("imo", keep="last")
    return df.set_index(df["imo"].astype("int64"))[dwt_col]


def attach_deadweight(events: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Fill missing deadweight from enriched CSV lookup."""
    if events is None or events.empty:
        return events
    out = events.copy()
    if "deadweight" not in out.columns:
        out["deadweight"] = pd.NA
    out["deadweight"] = pd.to_numeric(out["deadweight"], errors="coerce")
    need = out["deadweight"].isna()
    if not need.any():
        return out
    lookup = load_imo_deadweight(settings)
    if lookup.empty:
        return out
    imos = pd.to_numeric(out.loc[need, "imo"], errors="coerce")
    out.loc[need, "deadweight"] = imos.map(lookup)
    return out


def _match_sts_for_event(as_of: pd.Timestamp, imo: int, sts: pd.DataFrame) -> pd.Series | None:
    """Best STS row for IMO near event time (receiver or giver side)."""
    if sts is None or sts.empty or pd.isna(imo):
        return None
    load_imo = pd.to_numeric(sts["load_vessel_imo"], errors="coerce")
    disc_imo = pd.to_numeric(sts["discharge_vessel_imo"], errors="coerce")
    hit = sts.loc[(load_imo == imo) | (disc_imo == imo)].copy()
    if hit.empty:
        return None

    hit["_start"] = pd.to_datetime(hit["start"], errors="coerce", utc=True)
    hit["_end"] = pd.to_datetime(hit["end"], errors="coerce", utc=True)
    hit.loc[hit["_end"].isna(), "_end"] = hit.loc[hit["_end"].isna(), "_start"] + pd.Timedelta(
        days=3
    )
    pad_lo = hit["_start"] - pd.Timedelta(days=STS_MATCH_PAD_BEFORE_DAYS)
    pad_hi = hit["_end"] + pd.Timedelta(days=STS_MATCH_PAD_AFTER_DAYS)
    in_win = (as_of >= pad_lo) & (as_of <= pad_hi)
    if not in_win.any():
        return None
    cand = hit.loc[in_win]
    mid = cand["_start"] + (cand["_end"] - cand["_start"]) / 2
    cand = cand.assign(_dist=(mid - as_of).abs())
    return cand.sort_values("_dist").iloc[0]


def apply_sts_attribution(
    events: pd.DataFrame,
    settings: Settings,
    *,
    dedupe_outbound: bool = False,
    refresh_sts: bool = False,
) -> pd.DataFrame:
    """
    Attach STS audit fields; fill missing volume on the **receiver** (load_vessel).

    When ``dedupe_outbound`` and both receiver + giver appear in this event set for
    the same ``ship_to_ship_id``, giver keeps the row (history) but ``counts_volume``
    is False so metric_bbl is 0.
    """
    if events is None or events.empty:
        return events

    out = events.copy()
    for col in _STS_AUDIT_COLS:
        if col not in out.columns:
            out[col] = pd.NA
    out["counts_volume"] = True
    out["sts_deduped"] = False

    has_vol = pd.to_numeric(out.get("volume_bbl"), errors="coerce").fillna(0) > 0
    out["volume_source"] = "event"
    out.loc[~has_vol, "volume_source"] = "missing"

    imos = pd.to_numeric(out["imo"], errors="coerce").dropna().astype(int).unique().tolist()
    if not imos:
        return out

    try:
        sts = fetch_sts_for_imos(settings, imos, refresh=refresh_sts)
    except Exception:
        return out
    if sts is None or sts.empty:
        return out

    for idx, row in out.iterrows():
        imo = pd.to_numeric(row.get("imo"), errors="coerce")
        if pd.isna(imo):
            continue
        as_of = pd.to_datetime(row.get("as_of"), utc=True, errors="coerce")
        if pd.isna(as_of):
            continue
        match = _match_sts_for_event(as_of, int(imo), sts)
        if match is None:
            continue

        load_imo = pd.to_numeric(match["load_vessel_imo"], errors="coerce")
        disc_imo = pd.to_numeric(match["discharge_vessel_imo"], errors="coerce")
        if pd.isna(load_imo) or pd.isna(disc_imo):
            continue
        load_imo, disc_imo = int(load_imo), int(disc_imo)
        role = "receiver" if int(imo) == load_imo else "giver"
        partner_imo = disc_imo if role == "receiver" else load_imo
        partner_name = (
            match.get("discharge_vessel_name")
            if role == "receiver"
            else match.get("load_vessel_name")
        )
        sts_vol = pd.to_numeric(
            match.get("cargo_origin_barrels_split_by_product"), errors="coerce"
        )

        out.at[idx, "ship_to_ship_id"] = match.get("ship_to_ship_id")
        out.at[idx, "sts_role"] = role
        out.at[idx, "sts_partner_imo"] = partner_imo
        out.at[idx, "sts_partner_name"] = partner_name
        out.at[idx, "sts_volume_bbl"] = sts_vol
        out.at[idx, "sts_zone"] = match.get("zone_name")
        out.at[idx, "sts_start"] = match.get("start")
        out.at[idx, "sts_end"] = match.get("end")
        out.at[idx, "sts_product"] = match.get("closest_ancestor_product")
        out.at[idx, "sts_grade"] = match.get("closest_ancestor_grade")

        cur_vol = pd.to_numeric(out.at[idx, "volume_bbl"], errors="coerce")
        if (
            role == "receiver"
            and (pd.isna(cur_vol) or cur_vol <= 0)
            and pd.notna(sts_vol)
            and sts_vol > 0
        ):
            out.at[idx, "volume_bbl"] = float(sts_vol)
            out.at[idx, "volume_source"] = "sts_receiver"
            cg = _as_str(out.at[idx, "cargo_group"]).strip().lower()
            if cg in {"", "unknown", "nan", "none"}:
                prod = _as_str(match.get("closest_ancestor_product")).lower()
                out.at[idx, "cargo_group"] = (
                    "crude" if "crude" in prod else ("products" if prod else "unknown")
                )
            ls = _as_str(out.at[idx, "loading_state"]).strip().lower()
            if ls in {"", "unknown", "nan", "none"}:
                out.at[idx, "loading_state"] = "Laden"

    if dedupe_outbound:
        sid = out["ship_to_ship_id"]
        for _, g in out.loc[sid.notna()].groupby(sid, dropna=True):
            roles = g["sts_role"].astype(str)
            if not ((roles == "receiver").any() and (roles == "giver").any()):
                continue
            giver_idx = g.loc[roles.eq("giver")].index
            out.loc[giver_idx, "counts_volume"] = False
            out.loc[giver_idx, "sts_deduped"] = True

    return out


def classify_load_origin(
    *,
    is_sts: bool = False,
    zone: object = None,
    location: object = None,
) -> str:
    """
    Bucket cargo origin for a crossing:

      inside_hormuz  — loaded west of Hormuz (MEG terminals / Gulf)
      sts            — ship-to-ship (named or unknown partner)
      goo_ex_sts     — Gulf of Oman / UAE-east / Oman terminal load, not STS
      other          — everything else
    """
    if is_sts:
        return "sts"
    text = f"{zone or ''} {location or ''}".strip().lower()
    if not text:
        return "other"
    # Kpler STS AOIs (transfer location, not ADCOP/FOTT terminal names).
    if any(t in text for t in ("fujairah light", "sohar light", "gulf of oman")):
        return "sts"
    if any(t in text for t in _INSIDE_HORMUZ_TOKENS):
        return "inside_hormuz"
    if any(t in text for t in _GOO_TERMINAL_TOKENS):
        return "goo_ex_sts"
    return "other"


def _match_trade_for_event(
    as_of: pd.Timestamp, imo: int, trades: pd.DataFrame
) -> pd.Series | None:
    """Time-matched trade for IMO (ignore API rows for other IMOs)."""
    if trades is None or trades.empty:
        return None
    df = trades.copy()
    if "imo" not in df.columns:
        if "vessel_imo" in df.columns:
            df["imo"] = pd.to_numeric(df["vessel_imo"], errors="coerce")
        else:
            return None
    df["imo"] = pd.to_numeric(df["imo"], errors="coerce")
    hit = df.loc[df["imo"] == imo].copy()
    if hit.empty:
        return None
    hit["volume"] = pd.to_numeric(
        hit.get("cargo_origin_barrels_split_by_product"), errors="coerce"
    )
    hit = hit.loc[hit["volume"].fillna(0) > 0]
    if hit.empty:
        return None
    for c in ("origin_end", "origin_start", "start", "end"):
        if c in hit.columns:
            hit[c] = pd.to_datetime(hit[c], errors="coerce", utc=True)
    end = hit["origin_end"] if "origin_end" in hit.columns else pd.Series(pd.NaT, index=hit.index)
    start = hit["origin_start"] if "origin_start" in hit.columns else pd.Series(pd.NaT, index=hit.index)
    if "start" in hit.columns:
        start = start.fillna(hit["start"])
    hit["_end"] = end.fillna(start)
    hit["_start"] = start.fillna(end)
    # Prefer loads that finished before / near the crossing.
    pad_lo = as_of - pd.Timedelta(days=45)
    pad_hi = as_of + pd.Timedelta(days=5)
    in_win = hit["_end"].between(pad_lo, pad_hi, inclusive="both") | hit["_start"].between(
        pad_lo, pad_hi, inclusive="both"
    )
    if not in_win.any():
        return None
    cand = hit.loc[in_win]
    cand = cand.assign(_dist=(cand["_end"].fillna(cand["_start"]) - as_of).abs())
    return cand.sort_values("_dist").iloc[0]


def _match_portcall_load_for_event(
    as_of: pd.Timestamp, imo: int, port_calls: pd.DataFrame
) -> pd.Series | None:
    """Best positive-volume PortCall load near the crossing (non-forecast)."""
    if port_calls is None or port_calls.empty:
        return None
    df = port_calls.copy()
    if "imo" not in df.columns:
        return None
    hit = df.loc[pd.to_numeric(df["imo"], errors="coerce") == imo].copy()
    if hit.empty:
        return None
    if "is_forecasted" in hit.columns:
        hit = hit.loc[~hit["is_forecasted"].fillna(False).astype(bool)]
    hit["volume"] = pd.to_numeric(
        hit.get("cargo_origin_barrels_split_by_product"), errors="coerce"
    )
    # Loads are positive; discharges negative.
    hit = hit.loc[hit["volume"].fillna(0) > 0]
    if hit.empty:
        return None
    hit["_start"] = pd.to_datetime(hit.get("start"), errors="coerce", utc=True)
    hit["_end"] = pd.to_datetime(hit.get("end"), errors="coerce", utc=True)
    hit["_end"] = hit["_end"].fillna(hit["_start"])
    pad_lo = as_of - pd.Timedelta(days=45)
    pad_hi = as_of + pd.Timedelta(days=5)
    in_win = hit["_end"].between(pad_lo, pad_hi) | hit["_start"].between(pad_lo, pad_hi)
    if not in_win.any():
        return None
    cand = hit.loc[in_win]
    # Prefer the load that ends closest to the crossing (not merely any STS).
    cand = cand.assign(_dist=(cand["_end"] - as_of).abs())
    if "is_sts" in cand.columns:
        cand = cand.assign(_sts_rank=cand["is_sts"].fillna(False).astype(int))
    else:
        cand = cand.assign(_sts_rank=0)
    return cand.sort_values(["_dist", "_sts_rank"], ascending=[True, False]).iloc[0]


def _discharged_after_load(
    *,
    imo: int,
    load_end: pd.Timestamp | None,
    as_of: pd.Timestamp,
    port_calls: pd.DataFrame,
) -> bool:
    """
    True if a PortCall discharge (negative volume) sits after the load and
    before/at the crossing — cargo is gone; crossing should not count barrels.
    """
    if port_calls is None or port_calls.empty or load_end is None or pd.isna(load_end):
        return False
    df = port_calls.copy()
    hit = df.loc[pd.to_numeric(df.get("imo"), errors="coerce") == imo].copy()
    if hit.empty:
        return False
    if "is_forecasted" in hit.columns:
        hit = hit.loc[~hit["is_forecasted"].fillna(False).astype(bool)]
    hit["volume"] = pd.to_numeric(
        hit.get("cargo_origin_barrels_split_by_product"), errors="coerce"
    )
    hit["_start"] = pd.to_datetime(hit.get("start"), errors="coerce", utc=True)
    hit["_end"] = pd.to_datetime(hit.get("end"), errors="coerce", utc=True)
    hit["_ts"] = hit["_end"].fillna(hit["_start"])
    disc = hit.loc[hit["volume"].fillna(0) < 0]
    if disc.empty:
        return False
    after_load = disc["_ts"] >= pd.Timestamp(load_end)
    before_cross = disc["_ts"] <= as_of
    return bool((after_load & before_cross).any())


def _latest_load_before(
    imo: int, as_of: pd.Timestamp, port_calls: pd.DataFrame
) -> pd.Series | None:
    """Most recent positive PortCall load ending at or before the crossing."""
    if port_calls is None or port_calls.empty:
        return None
    hit = port_calls.loc[
        pd.to_numeric(port_calls.get("imo"), errors="coerce") == imo
    ].copy()
    if hit.empty:
        return None
    if "is_forecasted" in hit.columns:
        hit = hit.loc[~hit["is_forecasted"].fillna(False).astype(bool)]
    hit["volume"] = pd.to_numeric(
        hit.get("cargo_origin_barrels_split_by_product"), errors="coerce"
    )
    hit = hit.loc[hit["volume"].fillna(0) > 0]
    if hit.empty:
        return None
    hit["_start"] = pd.to_datetime(hit.get("start"), errors="coerce", utc=True)
    hit["_end"] = pd.to_datetime(hit.get("end"), errors="coerce", utc=True)
    hit["_end"] = hit["_end"].fillna(hit["_start"])
    hit = hit.loc[hit["_end"].notna() & (hit["_end"] <= as_of)]
    if hit.empty:
        return None
    return hit.sort_values("_end").iloc[-1]


def attach_load_context(
    events: pd.DataFrame,
    settings: Settings,
    *,
    refresh: bool = False,
) -> pd.DataFrame:
    """
    Backfill missing volume from time-matched Trades / PortCalls and attach load
    timing + origin class (inside_hormuz / sts / goo_ex_sts / other).

    PortCalls use ``with_forecast=False``. Forecast rows are never used for
    headline volume.
    """
    if events is None or events.empty:
        return events

    out = events.copy()
    for col in _LOAD_COLS:
        if col not in out.columns:
            out[col] = pd.NA

    imos = pd.to_numeric(out["imo"], errors="coerce").dropna().astype(int).unique().tolist()
    if not imos:
        return out

    try:
        trades = fetch_trades_for_imos(settings, imos, refresh=refresh)
    except Exception:
        trades = pd.DataFrame()
    try:
        port_calls = fetch_port_calls_for_imos(
            settings, imos, refresh=refresh, with_forecast=False
        )
    except Exception:
        port_calls = pd.DataFrame()

    # Drop spurious trade rows for other IMOs (API vessels= quirk).
    if trades is not None and not trades.empty:
        if "imo" not in trades.columns and "vessel_imo" in trades.columns:
            trades = trades.copy()
            trades["imo"] = pd.to_numeric(trades["vessel_imo"], errors="coerce")
        trades = trades.loc[
            pd.to_numeric(trades.get("imo"), errors="coerce").isin(imos)
        ].copy()

    for idx, row in out.iterrows():
        imo = pd.to_numeric(row.get("imo"), errors="coerce")
        if pd.isna(imo):
            continue
        as_of = pd.to_datetime(row.get("as_of"), utc=True, errors="coerce")
        if pd.isna(as_of):
            continue

        pc = _match_portcall_load_for_event(as_of, int(imo), port_calls)
        tr = _match_trade_for_event(as_of, int(imo), trades)

        is_sts = False
        zone = location = product = grade = None
        load_start = load_end = None
        partner_known: bool | None = None

        if pc is not None:
            is_sts = bool(pc.get("is_sts") or False)
            zone = pc.get("zone_name")
            location = pc.get("location_name")
            product = pc.get("closest_ancestor_product")
            grade = pc.get("closest_ancestor_grade")
            load_start = pc.get("_start", pc.get("start"))
            load_end = pc.get("_end", pc.get("end"))
            if is_sts:
                partner_known = bool(
                    _as_str(row.get("sts_role")) in {"receiver", "giver"}
                    or pd.notna(row.get("ship_to_ship_id"))
                )
                if not partner_known:
                    out.at[idx, "sts_role"] = "receiver"
                    out.at[idx, "sts_partner_name"] = "unknown"
                    out.at[idx, "sts_partner_known"] = False
                    out.at[idx, "sts_volume_bbl"] = pc.get("volume")
                    out.at[idx, "sts_zone"] = zone
                    out.at[idx, "sts_start"] = load_start
                    out.at[idx, "sts_end"] = load_end

        if tr is not None and (pc is None or zone is None or (isinstance(zone, float) and pd.isna(zone))):
            zone = zone or tr.get("origin_location_name") or tr.get("origin_country_name")
            location = location or tr.get("origin_location_name")
            product = product or tr.get("closest_ancestor_product")
            grade = grade or tr.get("closest_ancestor_grade")
            load_start = load_start or tr.get("_start", tr.get("origin_start", tr.get("start")))
            load_end = load_end or tr.get("_end", tr.get("origin_end", tr.get("start")))

        if _as_str(row.get("sts_role")) == "receiver" and pd.notna(row.get("sts_volume_bbl")):
            is_sts = True
            partner_known = True if partner_known is None else partner_known
            zone = zone or row.get("sts_zone")
            load_start = load_start or row.get("sts_start")
            load_end = load_end or row.get("sts_end")

        # If no in-window load, still recover the last prior load for discharge checks.
        prior = None
        if load_end is None or (isinstance(load_end, float) and pd.isna(load_end)):
            prior = _latest_load_before(int(imo), as_of, port_calls)
            if prior is not None:
                load_start = prior.get("_start", prior.get("start"))
                load_end = prior.get("_end", prior.get("end"))
                zone = zone or prior.get("zone_name")
                location = location or prior.get("location_name")
                product = product or prior.get("closest_ancestor_product")
                grade = grade or prior.get("closest_ancestor_grade")
                is_sts = bool(prior.get("is_sts") or False)

        origin = classify_load_origin(is_sts=is_sts, zone=zone, location=location)
        out.at[idx, "sts_partner_known"] = partner_known
        out.at[idx, "load_start"] = load_start
        out.at[idx, "load_end"] = load_end
        out.at[idx, "load_zone"] = zone
        out.at[idx, "load_location"] = location
        out.at[idx, "load_product"] = product
        out.at[idx, "load_grade"] = grade
        out.at[idx, "load_is_sts"] = is_sts
        out.at[idx, "load_is_forecasted"] = False
        out.at[idx, "load_origin_class"] = origin

        # Stale cargo: discharged after this load and before the blockade crossing.
        if _discharged_after_load(
            imo=int(imo),
            load_end=pd.to_datetime(load_end, utc=True, errors="coerce"),
            as_of=as_of,
            port_calls=port_calls,
        ):
            out.at[idx, "counts_volume"] = False
            out.at[idx, "sts_deduped"] = False
            out.at[idx, "volume_source"] = "discharged_before_crossing"
            out.at[idx, "loading_state"] = "Ballast"
            out.at[idx, "cargo_group"] = "ballast"
            out.at[idx, "load_origin_class"] = "other"
            continue

        # Giver on a named STS: still allow a *later* terminal/STS load to fill
        # volume (e.g. Hili gave at Sohar then loaded FOTT before leaving).
        cur = pd.to_numeric(out.at[idx, "volume_bbl"], errors="coerce")
        if pd.notna(cur) and cur > 0:
            continue
        if (
            _as_str(row.get("sts_role")) == "giver"
            and _as_bool(row.get("sts_deduped"))
            and not (pc is not None and float(pc.get("volume") or 0) > 0)
        ):
            continue

        filled = False
        if pc is not None and float(pc.get("volume") or 0) > 0:
            out.at[idx, "volume_bbl"] = float(pc["volume"])
            if is_sts and partner_known is False:
                out.at[idx, "volume_source"] = "portcall_sts_unknown"
            elif is_sts:
                out.at[idx, "volume_source"] = "portcall_sts"
            else:
                out.at[idx, "volume_source"] = "portcall_load"
            filled = True
        if not filled and tr is not None and float(tr.get("volume") or 0) > 0:
            out.at[idx, "volume_bbl"] = float(tr["volume"])
            out.at[idx, "volume_source"] = "trade_backfill"
            filled = True

        if filled:
            # Terminal / trade backfill is a distinct cargo from an earlier STS give.
            if out.at[idx, "volume_source"] in {"portcall_load", "trade_backfill"}:
                out.at[idx, "counts_volume"] = True
                out.at[idx, "sts_deduped"] = False
            cg = _as_str(out.at[idx, "cargo_group"]).strip().lower()
            if cg in {"", "unknown", "nan", "none"}:
                prod = _as_str(product).lower()
                out.at[idx, "cargo_group"] = (
                    "crude"
                    if "crude" in prod or "condensat" in prod
                    else ("products" if prod else "unknown")
                )
            ls = _as_str(out.at[idx, "loading_state"]).strip().lower()
            if ls in {"", "unknown", "nan", "none"}:
                out.at[idx, "loading_state"] = "Laden"

    return out


def _select_flow(
    events: pd.DataFrame,
    flow: FlowId,
    *,
    outbound_mode: OutboundMode = "both",
) -> pd.DataFrame:
    if events is None or events.empty:
        return events

    ev = events.copy()
    ev["event"] = ev["event"].astype(str)
    ev["from_zone"] = ev["from_zone"].astype(str)
    ev["to_zone"] = ev["to_zone"].astype(str)

    if flow == "outbound":
        if outbound_mode == "leave":
            mask = ev["event"].eq("LEAVE")
        elif outbound_mode == "dark":
            mask = ev["event"].eq("DARK_TRANSIT")
        else:
            mask = ev["event"].isin(["LEAVE", "DARK_TRANSIT"])
        return ev.loc[mask].copy()

    if flow == "enter_blockade":
        return ev.loc[ev["event"].eq("ENTER")].copy()

    if flow == "enter_soh":
        # Left blockade into the Gulf = crossed Hormuz inbound.
        return ev.loc[
            ev["event"].eq("LEAVE") & ev["to_zone"].eq(ZONE_PERSIAN_GULF)
        ].copy()

    if flow == "exit_soh":
        # Gulf → blockade ENTER, or Gulf → east with no blockade AIS.
        from_gulf_enter = ev["event"].eq("ENTER") & ev["from_zone"].eq(
            ZONE_PERSIAN_GULF
        )
        dark = ev["event"].eq("DARK_TRANSIT")
        return ev.loc[from_gulf_enter | dark].copy()

    raise ValueError(f"Unknown flow: {flow}")


def filter_cargo(
    events: pd.DataFrame,
    *,
    include_ballast: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split into kept rows vs omitted ballast (for the footer callout).

    Default keeps laden/unknown cargo; ballast only when include_ballast=True.
    """
    if events is None or events.empty:
        empty = events if events is not None else pd.DataFrame()
        return empty, empty

    ballast_mask = events.apply(is_ballast_row, axis=1)
    ballast = events.loc[ballast_mask].copy()
    if include_ballast:
        return events.copy(), ballast.iloc[0:0].copy()

    # Laden default: drop explicit ballast; keep unknown (may still have volume).
    kept = events.loc[~ballast_mask].copy()
    return kept, ballast


def build_flow_events(
    settings: Settings,
    *,
    flow: FlowId,
    start: pd.Timestamp,
    end: pd.Timestamp,
    outbound_mode: OutboundMode = "both",
    include_ballast: bool = False,
    refresh_sts: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (selected events with metric_bbl + STS audit, omitted ballast)."""
    raw = load_events(settings, since=start, until=end)
    raw = attach_deadweight(raw, settings)
    selected = _select_flow(raw, flow, outbound_mode=outbound_mode)
    kept, omitted = filter_cargo(selected, include_ballast=include_ballast)
    if kept is not None and not kept.empty:
        kept = apply_sts_attribution(
            kept,
            settings,
            dedupe_outbound=(flow == "outbound"),
            refresh_sts=refresh_sts,
        )
        kept = attach_load_context(kept, settings, refresh=refresh_sts)
        kept = kept.copy()
        kept["metric_bbl"] = kept.apply(metric_bbl, axis=1)
        kept["is_ballast"] = kept.apply(is_ballast_row, axis=1)
        kept["day"] = pd.to_datetime(kept["as_of"], utc=True).dt.floor("D")
    if omitted is not None and not omitted.empty:
        omitted = omitted.copy()
        omitted["metric_bbl"] = omitted.apply(metric_bbl, axis=1)
    return kept, omitted


def daily_summary(events: pd.DataFrame) -> pd.DataFrame:
    """One row per UTC day: volume/capacity, tanker count, vessel list."""
    cols = ["day", "metric_bbl", "n_tankers", "vessels"]
    if events is None or events.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    for day, g in events.groupby("day", sort=True):
        names = []
        for _, r in g.sort_values(["metric_bbl", "vessel_name"], ascending=[False, True]).iterrows():
            tag = "cap" if _as_bool(r.get("is_ballast")) else "bbl"
            vol = float(r.get("metric_bbl") or 0)
            names.append(
                {
                    "imo": int(r["imo"]) if pd.notna(r.get("imo")) else None,
                    "vessel_name": str(r.get("vessel_name") or ""),
                    "event": str(r.get("event") or ""),
                    "cargo_group": str(r.get("cargo_group") or ""),
                    "metric_bbl": vol,
                    "metric_tag": tag,
                    "from_zone": str(r.get("from_zone") or ""),
                    "to_zone": str(r.get("to_zone") or ""),
                    "sts_role": str(r.get("sts_role") or "")
                    if pd.notna(r.get("sts_role"))
                    else "",
                    "sts_deduped": _as_bool(r.get("sts_deduped")),
                    "volume_source": str(r.get("volume_source") or "")
                    if pd.notna(r.get("volume_source"))
                    else "",
                    "load_origin_class": str(r.get("load_origin_class") or "")
                    if pd.notna(r.get("load_origin_class"))
                    else "",
                    "load_start": str(r.get("load_start") or "")
                    if pd.notna(r.get("load_start"))
                    else "",
                }
            )
        rows.append(
            {
                "day": day,
                "metric_bbl": float(g["metric_bbl"].sum()),
                "n_tankers": int(g["imo"].nunique()),
                "n_events": len(g),
                "n_ballast": int(g["is_ballast"].sum()) if "is_ballast" in g else 0,
                "vessels": names,
            }
        )
    return pd.DataFrame(rows)


def period_stats(
    daily: pd.DataFrame,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict:
    """Average Mbpd / tankers-day over calendar span (inclusive days)."""
    n_days = max(int((end.normalize() - start.normalize()).days) + 1, 1)
    total_bbl = float(daily["metric_bbl"].sum()) if not daily.empty else 0.0
    total_tankers = float(daily["n_tankers"].sum()) if not daily.empty else 0.0
    return {
        "n_days": n_days,
        "total_bbl": total_bbl,
        "mbpd": total_bbl / n_days / 1_000_000.0,
        "tankers_per_day": total_tankers / n_days,
        "n_event_days": int(len(daily)),
    }


def summary_all_flows(
    settings: Settings,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    include_ballast: bool = False,
    outbound_mode: OutboundMode = "both",
) -> pd.DataFrame:
    """Compact counter table for the four flows over the same window."""
    rows = []
    for flow in ("outbound", "enter_blockade", "enter_soh", "exit_soh"):
        kept, omitted = build_flow_events(
            settings,
            flow=flow,  # type: ignore[arg-type]
            start=start,
            end=end,
            outbound_mode=outbound_mode,
            include_ballast=include_ballast,
        )
        daily = daily_summary(kept)
        stats = period_stats(daily, start=start, end=end)
        omit_cap = (
            float(omitted["metric_bbl"].sum())
            if omitted is not None and not omitted.empty
            else 0.0
        )
        rows.append(
            {
                "flow": flow,
                "title": FLOW_TITLES[flow],  # type: ignore[index]
                "events": 0 if kept is None or kept.empty else len(kept),
                "tankers": 0 if kept is None or kept.empty else int(kept["imo"].nunique()),
                "total_bbl": stats["total_bbl"],
                "mbpd": stats["mbpd"],
                "tankers_per_day": stats["tankers_per_day"],
                "ballast_omitted": 0 if omitted is None or omitted.empty else len(omitted),
                "ballast_omitted_cap_bbl": omit_cap,
            }
        )
    return pd.DataFrame(rows)


def _fmt_bbl(n: float) -> str:
    return f"{n:,.0f} bbl"


def _fmt_mbpd(n: float) -> str:
    return f"{n:.2f} Mbpd"


def _day_dot_color(i: int, n: int) -> str:
    """Purple → teal → orange gradient across the listed days."""
    if n <= 1:
        return "#9b59b6"
    t = i / (n - 1)
    # simple HSV-ish blend via three stops
    stops = [
        (0.0, (155, 89, 182)),
        (0.45, (26, 188, 156)),
        (1.0, (230, 126, 34)),
    ]
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            r = int(c0[0] + (c1[0] - c0[0]) * u)
            g = int(c0[1] + (c1[1] - c0[1]) * u)
            b = int(c0[2] + (c1[2] - c0[2]) * u)
            return f"#{r:02x}{g:02x}{b:02x}"
    return "#e67e22"


def render_range_html(
    *,
    flow: FlowId,
    daily: pd.DataFrame,
    stats: dict,
    start: pd.Timestamp,
    end: pd.Timestamp,
    show_names: bool = False,
    include_ballast: bool = False,
    outbound_mode: OutboundMode = "both",
    omitted_ballast: pd.DataFrame | None = None,
    reconstructed_at: pd.Timestamp | None = None,
) -> str:
    """Dark panel HTML matching the desk mockup."""
    title = FLOW_TITLES[flow]
    if flow == "outbound":
        mode_label = {
            "both": "LEAVE + DARK",
            "leave": "LEAVE only",
            "dark": "DARK_TRANSIT only",
        }[outbound_mode]
        subtitle = f"{mode_label} · {'laden + ballast cap' if include_ballast else 'laden only'}"
    else:
        subtitle = (
            "laden + ballast capacity (DWT×"
            f"{BBL_PER_DWT_TONNE:g})"
            if include_ballast
            else "laden only"
        )

    n = len(daily)
    rows_html = []
    if daily.empty:
        rows_html.append(
            '<div style="opacity:0.55;padding:18px 8px;">No crossings in this window.</div>'
        )
    else:
        for i, r in enumerate(daily.itertuples(index=False)):
            day = pd.Timestamp(r.day).strftime("%Y-%m-%d")
            color = _day_dot_color(i, n)
            tankers = int(r.n_tankers)
            line = (
                f'<div style="display:flex;align-items:baseline;gap:10px;'
                f'padding:7px 4px;border-bottom:1px solid rgba(255,255,255,0.06);">'
                f'<span style="width:8px;height:8px;border-radius:50%;'
                f'background:{color};flex:0 0 auto;margin-top:5px;"></span>'
                f'<span style="width:108px;color:#c5cdd8;font-variant-numeric:tabular-nums;">'
                f"{day}</span>"
                f'<span style="flex:1;color:#f2f5f8;font-variant-numeric:tabular-nums;">'
                f"{_fmt_bbl(float(r.metric_bbl))}</span>"
                f'<span style="color:#8b95a5;">({tankers} tanker'
                f'{"s" if tankers != 1 else ""})</span>'
                f"</div>"
            )
            rows_html.append(line)
            if show_names and getattr(r, "vessels", None):
                for v in r.vessels:
                    tag = v.get("metric_tag", "bbl")
                    nm = v.get("vessel_name") or "—"
                    imo = v.get("imo") or "—"
                    mb = _fmt_bbl(float(v.get("metric_bbl") or 0)).replace(" bbl", f" {tag}")
                    ev = v.get("event") or ""
                    extra = ""
                    sts_role = v.get("sts_role") or ""
                    if sts_role:
                        extra = f" · STS {sts_role}"
                        if _as_bool(v.get("sts_deduped")):
                            extra += " (deduped)"
                    rows_html.append(
                        f'<div style="padding:2px 4px 2px 28px;color:#8b95a5;'
                        f'font-size:12px;font-variant-numeric:tabular-nums;">'
                        f"{nm} <span style='opacity:0.7'>(IMO {imo})</span>"
                        f" · {ev} · {mb}{extra}</div>"
                    )

    omit_note = ""
    if omitted_ballast is not None and not omitted_ballast.empty:
        cap = float(omitted_ballast["metric_bbl"].sum())
        omit_note = (
            f'<div style="margin-top:10px;color:#c9a227;font-size:12px;">'
            f"{len(omitted_ballast)} ballast crossing"
            f'{"s" if len(omitted_ballast) != 1 else ""} omitted · '
            f"est. capacity {_fmt_bbl(cap)} "
            f"(DWT×{BBL_PER_DWT_TONNE:g}) — toggle INCLUDE_BALLAST to add"
            f"</div>"
        )

    avg_line = (
        f'{stats["n_days"]} day average: {_fmt_mbpd(stats["mbpd"])} '
        f'({stats["tankers_per_day"]:.1f} tankers/day)'
    )
    stamp = (reconstructed_at or _utc_now()).strftime("%Y-%m-%d %H:%M UTC")
    window = (
        f"{pd.Timestamp(start).strftime('%Y-%m-%d')} -> "
        f"{pd.Timestamp(end).strftime('%Y-%m-%d')} UTC"
    )

    return f"""
<div style="
  font-family: 'Segoe UI', system-ui, sans-serif;
  background: linear-gradient(180deg, #0b1220 0%, #121a2b 100%);
  color: #e8eef7;
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 10px;
  padding: 18px 20px 14px;
  max-width: 720px;
">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;">
    <div>
      <div style="font-size:15px;letter-spacing:0.04em;font-weight:600;">{title}</div>
      <div style="margin-top:4px;color:#8b95a5;font-size:12px;">{subtitle} · {window}</div>
    </div>
    <div style="color:#5dade2;font-size:11px;white-space:nowrap;">
      {"NAMES · " if show_names else ""}{"BALLAST" if include_ballast else "LADEN"}
    </div>
  </div>
  <div style="margin-top:14px;max-height:420px;overflow:auto;padding-right:4px;">
    {"".join(rows_html)}
  </div>
  <div style="margin-top:14px;padding-top:10px;border-top:1px solid rgba(255,255,255,0.08);">
    <div style="font-size:13px;color:#d5dde8;">{avg_line}</div>
    {omit_note}
    <div style="margin-top:8px;font-size:11px;color:#6b7585;">Reconstructed {stamp}</div>
  </div>
</div>
"""


def render_counters_html(summary: pd.DataFrame) -> str:
    """Four-flow counter strip above the detail panel."""
    if summary is None or summary.empty:
        return ""
    cards = []
    for r in summary.itertuples(index=False):
        cards.append(
            f"""
            <div style="
              flex:1;min-width:140px;
              background:rgba(255,255,255,0.04);
              border:1px solid rgba(255,255,255,0.08);
              border-radius:8px;padding:10px 12px;
            ">
              <div style="font-size:10px;letter-spacing:0.06em;color:#8b95a5;text-transform:uppercase;">
                {r.flow.replace('_', ' ')}
              </div>
              <div style="margin-top:6px;font-size:18px;font-variant-numeric:tabular-nums;">
                {_fmt_mbpd(float(r.mbpd))}
              </div>
              <div style="margin-top:2px;font-size:12px;color:#a7b0bd;">
                {int(r.tankers)} tankers · {int(r.events)} events
              </div>
            </div>
            """
        )
    return (
        '<div style="display:flex;flex-wrap:wrap;gap:10px;max-width:720px;'
        'margin-bottom:14px;">'
        + "".join(cards)
        + "</div>"
    )


__all__ = [
    "BBL_PER_DWT_TONNE",
    "FLOW_TITLES",
    "apply_sts_attribution",
    "attach_deadweight",
    "attach_load_context",
    "build_flow_events",
    "capacity_bbl_from_dwt",
    "classify_load_origin",
    "daily_summary",
    "filter_cargo",
    "is_ballast_row",
    "load_imo_deadweight",
    "metric_bbl",
    "period_stats",
    "render_counters_html",
    "render_range_html",
    "resolve_window",
    "summary_all_flows",
]
