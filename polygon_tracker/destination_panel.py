"""
Destination panel for counted blockade / SoH crossings.

- Refresh discharge country/location from PortCalls / Trades / AIS
- Priority: realized discharge → forecast discharge → trade → AIS
- Label sources + firm vs provisional for EC charts
- Append-only revision log for change tracking
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from polygon_tracker.config import Settings
from polygon_tracker.enrich import fetch_port_calls_for_imos, fetch_trades_for_imos

REVISION_COLUMNS = [
    "observed_at",
    "crossing_as_of",
    "imo",
    "vessel_name",
    "event",
    "metric_bbl",
    "dest_at_event",
    "dest_country",
    "dest_location",
    "dest_source",
    "dest_confidence",  # firm | provisional | unknown
    "dest_status",  # unknown | unchanged | newly_filled | revised
    "load_origin_class",
    "load_grade",
    "load_start",
]

# Realized / booked cargo path vs provisional voyage signals
FIRM_SOURCES = frozenset({"portcall_discharge", "trade", "event"})
PROVISIONAL_SOURCES = frozenset({"portcall_forecast", "ais"})

# UN/LOCODE-style country prefixes seen on AIS dest strings (MY SLT, VN THO, CNDJK…)
_ISO2_COUNTRY = {
    "AE": "United Arab Emirates",
    "AU": "Australia",
    "BD": "Bangladesh",
    "BH": "Bahrain",
    "CN": "China",
    "EG": "Egypt",
    "GB": "United Kingdom",
    "ID": "Indonesia",
    "IN": "India",
    "IQ": "Iraq",
    "JP": "Japan",
    "KR": "South Korea",
    "KW": "Kuwait",
    "LK": "Sri Lanka",
    "MM": "Myanmar",
    "MY": "Malaysia",
    "NL": "Netherlands",
    "NZ": "New Zealand",
    "OM": "Oman",
    "PH": "Philippines",
    "PK": "Pakistan",
    "QA": "Qatar",
    "SA": "Saudi Arabia",
    "SG": "Singapore",
    "TH": "Thailand",
    "TW": "Taiwan",
    "US": "United States",
    "VN": "Vietnam",
    "ZA": "South Africa",
}

# Plain AIS / port names → country (generic; not IMO-specific)
_AIS_DEST_COUNTRY = {
    "vn tho": "Vietnam",
    "untho": "Vietnam",
    "nsrp": "Vietnam",
    "thanh hoa": "Vietnam",
    "cnggz": "China",
    "guangzhou": "China",
    "ningbo": "China",
    "qingdao": "China",
    "dalian": "China",
    "zhoushan": "China",
    "zhanjiang": "China",
    "huizhou": "China",
    "ulsan": "South Korea",
    "onsan": "South Korea",
    "geoje": "South Korea",
    "yeosu": "South Korea",
    "yosu": "South Korea",
    "daesan": "South Korea",
    "singapore": "Singapore",
    "jurong": "Singapore",
    "jamnagar": "India",
    "vadinar": "India",
    "paradip": "India",
    "sikka": "India",
    "chiba": "Japan",
    "kashima": "Japan",
    "kiire": "Japan",
    "taoyuan": "Taiwan",
    "kaohsiung": "Taiwan",
    "mailiao": "Taiwan",
    "fujairah": "United Arab Emirates",
    "galle": "Sri Lanka",
    "kyaukpyu": "Myanmar",
    "kyauk phy": "Myanmar",
    "thsri": "Thailand",
    "thi sri": "Thailand",
    "sri racha": "Thailand",
    "sungai linggi": "Malaysia",
    "sungai udang": "Malaysia",
    "my slt": "Malaysia",
    "mylgi": "Malaysia",
}


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc))


def _norm_dest(val) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "<na>"}:
        return None
    # Strip BBG junk suffixes like Zhanjiang_deleted_1
    if "_deleted" in s.lower():
        s = s.split("_deleted", 1)[0].rstrip("_ ").strip()
        if not s:
            return None
    low = s.lower()
    if low in {"for orders", "for order"} or "for order" in low:
        return None
    if s == "Singapore Republic":
        return "Singapore"
    return s


def _confidence_for_source(source: str | None) -> str:
    if source in FIRM_SOURCES:
        return "firm"
    if source in PROVISIONAL_SOURCES:
        return "provisional"
    return "unknown"


def counted_crossings(kept: pd.DataFrame) -> pd.DataFrame:
    """Rows that feed headline volume (same rule as §6 Mbpd)."""
    if kept is None or kept.empty:
        return pd.DataFrame()
    out = kept.copy()
    counts = out["counts_volume"] if "counts_volume" in out.columns else True
    if not isinstance(counts, pd.Series):
        mask = out["metric_bbl"].fillna(0) > 0
    else:
        mask = counts.fillna(True) & (out["metric_bbl"].fillna(0) > 0)
    return out.loc[mask].reset_index(drop=True)


def _match_trade_dest(
    row: pd.Series, trades: pd.DataFrame
) -> tuple[str | None, str | None, str]:
    """Destination from time-matched trade (same cargo window as load)."""
    if trades is None or trades.empty:
        return None, None, "none"
    imo = pd.to_numeric(row.get("imo"), errors="coerce")
    if pd.isna(imo):
        return None, None, "none"
    hit = trades.loc[pd.to_numeric(trades.get("imo"), errors="coerce") == int(imo)].copy()
    if hit.empty:
        return None, None, "none"

    for c in ("origin_end", "origin_start", "start", "end"):
        if c in hit.columns:
            hit[c] = _as_utc_series(hit[c])

    load_end = _as_utc_ts(row.get("load_end"))
    load_start = _as_utc_ts(row.get("load_start"))
    as_of = _as_utc_ts(row.get("as_of"))
    anchor = load_end if pd.notna(load_end) else (load_start if pd.notna(load_start) else as_of)
    if pd.isna(anchor):
        return None, None, "none"

    end = hit["origin_end"] if "origin_end" in hit.columns else pd.Series(pd.NaT, index=hit.index)
    start = hit["origin_start"] if "origin_start" in hit.columns else pd.Series(pd.NaT, index=hit.index)
    if "start" in hit.columns:
        start = start.fillna(hit["start"])
    hit["_end"] = end.fillna(start)
    hit["_start"] = start.fillna(end)
    pad_lo = anchor - pd.Timedelta(days=20)
    pad_hi = anchor + pd.Timedelta(days=20)
    in_win = hit["_end"].between(pad_lo, pad_hi) | hit["_start"].between(pad_lo, pad_hi)
    cand = hit.loc[in_win] if in_win.any() else hit
    cand = cand.assign(_dist=(cand["_end"].fillna(cand["_start"]) - anchor).abs())
    best = cand.sort_values("_dist").iloc[0]
    country = _norm_dest(best.get("destination_country_name") or best.get("destination_country"))
    loc = _norm_dest(best.get("destination_location_name") or best.get("destination"))
    if not country and not loc:
        return None, None, "none"
    return country, loc, "trade"


def _as_utc_ts(val) -> pd.Timestamp:
    return pd.to_datetime(val, utc=True, errors="coerce", format="mixed")


def _as_utc_series(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce", format="mixed")


def _imo_port_calls(port_calls: pd.DataFrame, imo: int) -> pd.DataFrame:
    hit = port_calls.loc[
        pd.to_numeric(port_calls.get("imo"), errors="coerce") == int(imo)
    ].copy()
    if hit.empty:
        return hit
    hit["volume"] = pd.to_numeric(
        hit.get("cargo_origin_barrels_split_by_product"), errors="coerce"
    )
    # format=mixed: date-only forecast rows + full timestamps in same column
    hit["_start"] = _as_utc_series(hit["start"]) if "start" in hit.columns else pd.NaT
    hit["_end"] = _as_utc_series(hit["end"]) if "end" in hit.columns else pd.NaT
    hit["_ts"] = hit["_start"].fillna(hit["_end"])
    if "is_forecasted" in hit.columns:
        hit["_forecast"] = hit["is_forecasted"].fillna(False).astype(bool)
    else:
        hit["_forecast"] = False
    if "is_sts" in hit.columns:
        hit["_sts"] = hit["is_sts"].fillna(False).astype(bool)
    else:
        hit["_sts"] = False
    return hit


def _after_load_anchor(row: pd.Series) -> pd.Timestamp | pd.NaT:
    load_end = _as_utc_ts(row.get("load_end"))
    as_of = _as_utc_ts(row.get("as_of"))
    return load_end if pd.notna(load_end) else as_of


def _pick_discharge_row(
    hit: pd.DataFrame, after: pd.Timestamp, *, forecasted: bool
) -> pd.Series | None:
    """Next discharge-like PortCall after load; realized or forecast."""
    if hit.empty or pd.isna(after):
        return None
    pool = hit.loc[hit["_forecast"] == forecasted].copy()
    if pool.empty:
        return None
    # Prefer explicit discharge volume; forecasts sometimes omit volume.
    with_vol = pool.loc[pool["volume"].fillna(0) < 0]
    if not with_vol.empty:
        cand = with_vol
    elif forecasted:
        # Planned call after load that is not an STS load leg
        cand = pool.loc[~pool["_sts"] & (pool["volume"].fillna(0) <= 0)]
    else:
        return None
    future = cand.loc[cand["_ts"] >= after].sort_values("_ts")
    if future.empty:
        return None
    return future.iloc[0]


def _next_discharge_dest(
    row: pd.Series, port_calls: pd.DataFrame, *, allow_forecast: bool = False
) -> tuple[str | None, str | None, str]:
    """
    Next PortCall discharge after load.

    Realized first (``portcall_discharge``); optional forecast
    (``portcall_forecast``) when ``allow_forecast=True``.
    """
    if port_calls is None or port_calls.empty:
        return None, None, "none"
    imo = pd.to_numeric(row.get("imo"), errors="coerce")
    if pd.isna(imo):
        return None, None, "none"
    hit = _imo_port_calls(port_calls, int(imo))
    if hit.empty:
        return None, None, "none"
    after = _after_load_anchor(row)
    if pd.isna(after):
        return None, None, "none"

    best = _pick_discharge_row(hit, after, forecasted=False)
    source = "portcall_discharge"
    if best is None and allow_forecast:
        best = _pick_discharge_row(hit, after, forecasted=True)
        source = "portcall_forecast"
    if best is None:
        return None, None, "none"
    country = _norm_dest(best.get("country_name"))
    loc = _norm_dest(best.get("location_name") or best.get("zone_name"))
    if not country and not loc:
        return None, None, "none"
    return country, loc, source


def _iso2_country_from_token(s: str) -> str | None:
    """
    Parse one UN/LOCODE-style token: 'MY SLT', 'VN THO', 'CNDJK', 'SGPUB', 'THSRI', 'AEFJR'.

    Requires XX + non-lowercase continuation so plain words are not matched.
    """
    t = s.strip()
    if len(t) < 2 or not t[:2].isalpha():
        return None
    code = t[:2].upper()
    if code not in _ISO2_COUNTRY:
        return None
    if len(t) == 2:
        return _ISO2_COUNTRY[code]
    third = t[2]
    # MY SLT / MY_SLT / CNGGZ / CN NBG / AEFJR
    if third in " -_" or third.isupper() or third.isdigit():
        return _ISO2_COUNTRY[code]
    return None


def _iso2_country_from_text(s: str) -> str | None:
    """
    ISO-2 from AIS dest text.

    Multi-leg routing codes (``AEFJR_MYDKY``, ``MYPKG_AEFJR``, ``OMSHI>ZNZOS``) use the
    *last* leg — earlier legs are often the load / bunker port.
    """
    import re

    t = s.strip()
    if not t:
        return None
    parts = [p for p in re.split(r"[_\->/]+", t) if p.strip()]
    if len(parts) >= 2:
        legs = [c for p in parts if (c := _iso2_country_from_token(p))]
        if legs:
            return legs[-1]
    return _iso2_country_from_token(t)


def _place_country_from_text(s: str) -> str | None:
    key = s.lower().strip()
    if key in _AIS_DEST_COUNTRY:
        return _AIS_DEST_COUNTRY[key]
    for token, country in sorted(_AIS_DEST_COUNTRY.items(), key=lambda kv: -len(kv[0])):
        if token in key:
            return country
    return None


def _country_from_region_field(raw: object) -> str | None:
    """'South Korea, Asia' → South Korea; skip Unknown/Status."""
    s = _norm_dest(raw)
    if not s:
        return None
    head = s.split(",", 1)[0].strip() if "," in s else s
    if head.lower() in {"unknown", "status", "other"}:
        return None
    return head


def _load_origin_countries(row: pd.Series) -> set[str]:
    """Countries associated with the load (reject as AIS 'destination')."""
    found: set[str] = set()
    for col in (
        "origin_country",
        "origin_country_name",
        "load_country",
        "load_origin_country",
    ):
        if col in row.index:
            c = _norm_dest(row.get(col))
            if c:
                found.add(c)
    for col in ("load_location", "load_zone", "load_location_name", "zone_name"):
        if col not in row.index:
            continue
        raw = row.get(col)
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            continue
        c = _place_country_from_text(str(raw))
        if c:
            found.add(c)
    return found


def _country_from_ais_text(
    *parts: object, reject_countries: set[str] | None = None
) -> tuple[str | None, str | None]:
    """
    Map AIS dest / region strings to (country, location).

    Order (generic, not vessel-specific):
    1. known port / place name on dest text
    2. usable normalized country/region
    3. ISO-2 style destination codes (last leg if multi-leg)

    ``reject_countries`` drops matches equal to the load/origin (e.g. Fujairah
    AIS while still outbound after a UAE load).
    """
    reject = {c for c in (reject_countries or set()) if c}

    def _ok(c: str | None) -> bool:
        return bool(c) and c not in reject

    texts: list[str] = []
    regions: list[str] = []
    for raw in parts:
        if raw is None:
            continue
        s_raw = str(raw).strip()
        if not s_raw or s_raw.lower() in {"nan", "none", "<na>"}:
            continue
        if "," in s_raw and any(
            x in s_raw.lower()
            for x in ("asia", "africa", "europe", "america", "other", "east", "west")
        ):
            regions.append(s_raw)
        s = _norm_dest(raw)
        if s:
            texts.append(s)

    loc = texts[0] if texts else None

    for s in texts:
        c = _place_country_from_text(s)
        if _ok(c):
            return c, s

    for r in regions:
        c = _country_from_region_field(r)
        if _ok(c):
            return c, loc

    for s in texts:
        c = _iso2_country_from_text(s)
        if _ok(c):
            return c, s

    return None, loc


def _ais_dest(
    row: pd.Series, *, allow_hubs: bool = False
) -> tuple[str | None, str | None, str]:
    """Bloomberg / event AIS destination fallback (live snap fields preferred)."""
    reject = _load_origin_countries(row)
    country, loc = _country_from_ais_text(
        row.get("ais_country_region") if "ais_country_region" in row.index else None,
        row.get("destination_country__region_normalized")
        if "destination_country__region_normalized" in row.index
        else None,
        row.get("normalized_country_region")
        if "normalized_country_region" in row.index
        else None,
        row.get("NORMALIZED_COUNTRY_REGION")
        if "NORMALIZED_COUNTRY_REGION" in row.index
        else None,
        row.get("ais_destination") if "ais_destination" in row.index else None,
        row.get("ais_dest_norm") if "ais_dest_norm" in row.index else None,
        row.get("destination_normalized")
        if "destination_normalized" in row.index
        else None,
        row.get("normalized_destination")
        if "normalized_destination" in row.index
        else None,
        row.get("destination"),
        row.get("dest_loc_at_event"),
        row.get("destination_country"),
        reject_countries=reject,
    )
    loc_final = loc or _norm_dest(row.get("ais_destination") or row.get("destination"))
    # Gulf STS / bunker hubs are waypoints, not consuming destinations
    if not allow_hubs and _is_ais_hub_text(
        loc_final,
        row.get("ais_destination"),
        row.get("destination"),
        row.get("ais_dest_norm"),
    ):
        return None, loc_final, "ais_hub_blocked"
    if country:
        return country, loc_final, "ais"
    return None, None, "none"


# STS / bunker / waiting hubs — AIS "destination" here ≠ end-market demand
_AIS_HUB_TOKENS = frozenset(
    {
        "fujairah",
        "fujairah light",
        "fujairah light.",
        "adcop fujairah",
        "khor fakkan",
        "khawr fakkan",
        "sohar light",
        "sohar light.",
        "gulf of oman",
        "mideast gulf",
        "pelepas light",
        "pelepas light.",
        "linggi light",
        "linggi light.",
    }
)


def _is_ais_hub_text(*parts: object) -> bool:
    """
    True if AIS text is a known Gulf/STS waypoint hub (not a discharge market).

    Multi-leg codes (``AEFJR_MYDKY``): only treat as hub if the *last* leg is a
    hub code — earlier legs are often the load/bunker stop.
    """
    import re

    for raw in parts:
        s = _norm_dest(raw)
        if not s:
            continue
        key = s.lower().strip()
        if key in _AIS_HUB_TOKENS:
            return True
        legs = [p.strip() for p in re.split(r"[_\->/]+", key) if p.strip()]
        if len(legs) >= 2:
            last = legs[-1]
            if last in _AIS_HUB_TOKENS or last.startswith("aefjr"):
                return True
            # last leg is a market code (mydky, mylgi, …) → not a hub-only dest
            continue
        for tok in _AIS_HUB_TOKENS:
            if tok in key:
                return True
        # bare Fujairah UN/LOCODE
        if key.startswith("aefjr"):
            return True
    return False


def _resolve_live_dest(
    row: pd.Series,
    port_calls: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    allow_ais_hubs: bool = False,
) -> tuple[str | None, str | None, str]:
    """Priority: realized PC → forecast PC → trade → AIS."""
    c, loc, src = _next_discharge_dest(row, port_calls, allow_forecast=False)
    if c or loc:
        return c, loc, src
    c, loc, src = _next_discharge_dest(row, port_calls, allow_forecast=True)
    if c or loc:
        return c, loc, src
    c, loc, src = _match_trade_dest(row, trades)
    if c or loc:
        return c, loc, src
    return _ais_dest(row, allow_hubs=allow_ais_hubs)


def _latest_bbg_snap_path(settings: Settings):
    files = sorted(settings.cache_dir.glob("bbg_snap_*.csv"))
    return files[-1] if files else None


def _load_latest_bbg_ais(settings: Settings) -> pd.DataFrame:
    """Latest Bloomberg snap AIS dest fields keyed by IMO."""
    path = _latest_bbg_snap_path(settings)
    if path is None:
        return pd.DataFrame(
            columns=["imo", "ais_destination", "ais_dest_norm", "ais_country_region"]
        )
    try:
        raw = pd.read_csv(path)
    except Exception:
        return pd.DataFrame(
            columns=["imo", "ais_destination", "ais_dest_norm", "ais_country_region"]
        )
    if raw.empty or "imo" not in raw.columns:
        return pd.DataFrame(
            columns=["imo", "ais_destination", "ais_dest_norm", "ais_country_region"]
        )
    out = pd.DataFrame(
        {
            "imo": pd.to_numeric(raw["imo"], errors="coerce"),
            "ais_destination": raw["destination"] if "destination" in raw.columns else pd.NA,
            "ais_dest_norm": (
                raw["destination_normalized"]
                if "destination_normalized" in raw.columns
                else pd.NA
            ),
            "ais_country_region": (
                raw["destination_country__region_normalized"]
                if "destination_country__region_normalized" in raw.columns
                else pd.NA
            ),
        }
    )
    return out.dropna(subset=["imo"]).drop_duplicates("imo", keep="last")


def _attach_live_bbg_ais(df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Left-join latest BBG AIS dest onto crossings (overrides stale event FOR ORDERS)."""
    out = df.copy()
    for c in ("ais_destination", "ais_dest_norm", "ais_country_region"):
        if c not in out.columns:
            out[c] = pd.NA
    ais = _load_latest_bbg_ais(settings)
    if ais.empty:
        return out
    out["_imo_join"] = pd.to_numeric(out["imo"], errors="coerce")
    ais = ais.rename(
        columns={
            "imo": "_imo_join",
            "ais_destination": "_bbg_dest",
            "ais_dest_norm": "_bbg_norm",
            "ais_country_region": "_bbg_region",
        }
    )
    out = out.merge(ais, on="_imo_join", how="left")
    out["ais_destination"] = out["_bbg_dest"].combine_first(out["ais_destination"])
    out["ais_dest_norm"] = out["_bbg_norm"].combine_first(out["ais_dest_norm"])
    out["ais_country_region"] = out["_bbg_region"].combine_first(out["ais_country_region"])
    return out.drop(
        columns=["_imo_join", "_bbg_dest", "_bbg_norm", "_bbg_region"],
        errors="ignore",
    )


def refresh_destinations(
    counted: pd.DataFrame,
    settings: Settings,
    *,
    refresh_kpler: bool = False,
    allow_ais_hubs: bool = False,
) -> pd.DataFrame:
    """
    Attach live destination fields next to event-frozen ones.

    Adds: dest_at_event, dest_country, dest_location, dest_source,
    dest_confidence, dest_status, ais_hub_blocked (for on-demand review).

    ``allow_ais_hubs=False`` (default): AIS text that is only a Gulf STS/bunker
    hub (Fujairah, Sohar Light, …) is treated as unknown. Set True to keep
    those provisional UAE/hub destinations when manually amending.
    """
    if counted is None or counted.empty:
        return counted

    out = counted.copy()
    # Event-frozen country; if missing, try AIS codes already on the event row
    event_country = out.get("destination_country", pd.Series(index=out.index)).map(_norm_dest)
    if "destination" in out.columns:
        out["dest_loc_at_event"] = out["destination"].map(_norm_dest)
    else:
        out["dest_loc_at_event"] = pd.NA

    # Live BBG snap so FOR ORDERS / stale event AIS can catch up
    out = _attach_live_bbg_ais(out, settings)

    filled_event = []
    for i, row in out.iterrows():
        reject = _load_origin_countries(row)
        c = _norm_dest(event_country.loc[i] if i in event_country.index else None)
        if c and c in reject:
            c = None  # event destination_country was really the load/origin
        if not c:
            # Event-time AIS only (no live BBG); reject load-origin echoes
            c, loc_e = _country_from_ais_text(
                row.get("destination"),
                row.get("dest_loc_at_event"),
                row.get("destination_country"),
                reject_countries=reject,
            )
            if (
                not allow_ais_hubs
                and c
                and _is_ais_hub_text(loc_e, row.get("destination"), row.get("dest_loc_at_event"))
            ):
                c = None
        filled_event.append(c)
    out["dest_at_event"] = filled_event

    imos = pd.to_numeric(out["imo"], errors="coerce").dropna().astype(int).unique().tolist()
    try:
        trades = fetch_trades_for_imos(settings, imos, refresh=refresh_kpler)
    except Exception:
        trades = pd.DataFrame()
    if trades is not None and not trades.empty:
        if "imo" not in trades.columns and "vessel_imo" in trades.columns:
            trades = trades.copy()
            trades["imo"] = pd.to_numeric(trades["vessel_imo"], errors="coerce")
        trades = trades.loc[
            pd.to_numeric(trades.get("imo"), errors="coerce").isin(imos)
        ].copy()

    try:
        # Include forecasts + forward window so planned Asian discharges appear.
        port_calls = fetch_port_calls_for_imos(
            settings,
            imos,
            lookback_days=max(settings.trade_lookback_days, 120),
            lookahead_days=90,
            refresh=refresh_kpler,
            with_forecast=True,
        )
    except Exception:
        port_calls = pd.DataFrame()

    countries, locs, sources, statuses, confidences = [], [], [], [], []
    hub_blocked, hub_texts = [], []
    for _, row in out.iterrows():
        live_c, live_l, live_src = _resolve_live_dest(
            row, port_calls, trades, allow_ais_hubs=allow_ais_hubs
        )
        event_c = _norm_dest(row.get("dest_at_event"))
        reject = _load_origin_countries(row)
        # Never keep load/origin country as a firm event destination
        if event_c and event_c in reject:
            event_c = None

        blocked = live_src == "ais_hub_blocked"
        hub_blocked.append(blocked)
        hub_texts.append(live_l if blocked else pd.NA)
        if blocked:
            live_c, live_l, live_src = None, None, "none"

        if live_c and event_c and live_c != event_c:
            status = "revised"
            final_c, final_l, final_src = live_c, live_l, live_src
        elif live_c and not event_c:
            status = "newly_filled"
            final_c, final_l, final_src = live_c, live_l, live_src
        elif event_c and not live_c:
            status = "unchanged"
            final_c, final_l, final_src = (
                event_c,
                _norm_dest(row.get("dest_loc_at_event")),
                "event",
            )
        elif event_c and live_c and live_c == event_c:
            status = "unchanged"
            final_c = live_c
            final_l = live_l or _norm_dest(row.get("dest_loc_at_event"))
            final_src = live_src
        else:
            status = "unknown"
            final_c, final_l, final_src = None, None, "none"

        countries.append(final_c)
        locs.append(final_l)
        sources.append(final_src)
        statuses.append(status)
        confidences.append(_confidence_for_source(final_src))

    out["dest_country"] = countries
    out["dest_location"] = locs
    out["dest_source"] = sources
    out["dest_status"] = statuses
    out["dest_confidence"] = confidences
    out["ais_hub_blocked"] = hub_blocked
    out["ais_hub_text"] = hub_texts
    grade = out.get("load_grade")
    if grade is None:
        out["load_grade"] = pd.NA
    else:
        out["load_grade"] = grade
    out["grade_for_matrix"] = (
        out["load_grade"]
        .fillna(out["cargo_product"] if "cargo_product" in out.columns else pd.NA)
        .fillna(out["sts_grade"] if "sts_grade" in out.columns else pd.NA)
        .map(lambda x: _norm_dest(x) or "(unknown grade)")
    )
    out["dest_for_matrix"] = out["dest_country"].map(lambda x: x or "(unknown)")
    return out


def append_destination_revisions(
    settings: Settings,
    refreshed: pd.DataFrame,
    *,
    observed_at: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Append today's destination read to the revision log (dedupe same-day snapshot)."""
    settings.ensure_dirs()
    observed_at = observed_at or _utc_now()
    if refreshed is None or refreshed.empty:
        return pd.DataFrame(columns=REVISION_COLUMNS)

    rows = pd.DataFrame(
        {
            "observed_at": observed_at,
            "crossing_as_of": refreshed.get("as_of"),
            "imo": refreshed.get("imo"),
            "vessel_name": refreshed.get("vessel_name"),
            "event": refreshed.get("event"),
            "metric_bbl": refreshed.get("metric_bbl"),
            "dest_at_event": refreshed.get("dest_at_event"),
            "dest_country": refreshed.get("dest_country"),
            "dest_location": refreshed.get("dest_location"),
            "dest_source": refreshed.get("dest_source"),
            "dest_confidence": refreshed.get("dest_confidence"),
            "dest_status": refreshed.get("dest_status"),
            "load_origin_class": refreshed.get("load_origin_class"),
            "load_grade": refreshed.get("grade_for_matrix"),
            "load_start": refreshed.get("load_start"),
        }
    )
    for c in REVISION_COLUMNS:
        if c not in rows.columns:
            rows[c] = pd.NA
    rows = rows[REVISION_COLUMNS]

    path = settings.dest_revisions_path
    if path.exists():
        try:
            prev = pd.read_parquet(path)
        except Exception:
            prev = pd.DataFrame(columns=REVISION_COLUMNS)
        if not prev.empty:
            for c in REVISION_COLUMNS:
                if c not in prev.columns:
                    prev[c] = pd.NA
            prev["_day"] = pd.to_datetime(prev["observed_at"], utc=True).dt.floor("D")
            rows["_day"] = pd.to_datetime(rows["observed_at"], utc=True).dt.floor("D")
            prev["_k"] = (
                prev["imo"].astype(str)
                + "|"
                + prev["crossing_as_of"].astype(str)
                + "|"
                + prev["_day"].astype(str)
            )
            new_k = (
                rows["imo"].astype(str)
                + "|"
                + rows["crossing_as_of"].astype(str)
                + "|"
                + rows["_day"].astype(str)
            )
            prev = prev.loc[~prev["_k"].isin(set(new_k))].drop(
                columns=["_day", "_k"], errors="ignore"
            )
            rows = rows.drop(columns=["_day"], errors="ignore")
            combined = pd.concat([prev[REVISION_COLUMNS], rows], ignore_index=True)
        else:
            combined = rows
    else:
        combined = rows

    try:
        combined.to_parquet(path, index=False)
    except ImportError:
        combined.to_csv(path.with_suffix(".csv"), index=False)
    return combined


def destination_country_table(refreshed: pd.DataFrame) -> pd.DataFrame:
    """mbbl / tankers / share by destination, split firm vs provisional."""
    if refreshed is None or refreshed.empty:
        return pd.DataFrame()
    df = refreshed.copy()
    df["dest_for_matrix"] = df["dest_country"].map(lambda x: x or "(unknown)")
    if "dest_confidence" not in df.columns:
        df["dest_confidence"] = df.get("dest_source", pd.Series(index=df.index)).map(
            _confidence_for_source
        )
    total = float(df["metric_bbl"].sum()) or 1.0
    df["_firm_bbl"] = df["metric_bbl"].where(df["dest_confidence"] == "firm", 0.0)
    df["_prov_bbl"] = df["metric_bbl"].where(df["dest_confidence"] == "provisional", 0.0)
    # Still-unknown destinations: show on the amber (provisional) stack
    unk_mask = df["dest_for_matrix"].eq("(unknown)") | df["dest_confidence"].eq("unknown")
    df.loc[unk_mask, "_prov_bbl"] = df.loc[unk_mask, "metric_bbl"]
    df.loc[unk_mask, "_firm_bbl"] = 0.0
    g = (
        df.groupby("dest_for_matrix", dropna=False)
        .agg(
            events=("imo", "size"),
            tankers=("imo", "nunique"),
            bbl=("metric_bbl", "sum"),
            firm_bbl=("_firm_bbl", "sum"),
            provisional_bbl=("_prov_bbl", "sum"),
        )
        .assign(
            mbbl=lambda d: d["bbl"] / 1e6,
            firm_mbbl=lambda d: d["firm_bbl"] / 1e6,
            provisional_mbbl=lambda d: d["provisional_bbl"] / 1e6,
            share_pct=lambda d: 100 * d["bbl"] / total,
        )
        .sort_values("bbl", ascending=False)
    )
    return g


def destination_status_summary(refreshed: pd.DataFrame) -> pd.DataFrame:
    """Unknown / unchanged / newly_filled / revised barrel split."""
    if refreshed is None or refreshed.empty:
        return pd.DataFrame()
    total = float(refreshed["metric_bbl"].sum()) or 1.0
    g = (
        refreshed.groupby("dest_status", dropna=False)
        .agg(events=("imo", "size"), bbl=("metric_bbl", "sum"))
        .assign(mbbl=lambda d: d["bbl"] / 1e6, share_pct=lambda d: 100 * d["bbl"] / total)
        .sort_values("bbl", ascending=False)
    )
    return g


def destination_source_summary(refreshed: pd.DataFrame) -> pd.DataFrame:
    """Barrels by dest_source × confidence (quality of the fill)."""
    if refreshed is None or refreshed.empty:
        return pd.DataFrame()
    df = refreshed.copy()
    if "dest_confidence" not in df.columns:
        df["dest_confidence"] = df.get("dest_source", pd.Series(index=df.index)).map(
            _confidence_for_source
        )
    total = float(df["metric_bbl"].sum()) or 1.0
    return (
        df.groupby(["dest_confidence", "dest_source"], dropna=False)
        .agg(events=("imo", "size"), bbl=("metric_bbl", "sum"))
        .assign(mbbl=lambda d: d["bbl"] / 1e6, share_pct=lambda d: 100 * d["bbl"] / total)
        .sort_values("bbl", ascending=False)
    )


def ais_hub_blocked_table(refreshed: pd.DataFrame) -> pd.DataFrame:
    """
    Tankers whose AIS dest was a Gulf hub (Fujairah etc.) and was suppressed.

    Use with ``allow_ais_hubs=True`` on a re-run if you need to manually amend.
    """
    if refreshed is None or refreshed.empty or "ais_hub_blocked" not in refreshed.columns:
        return pd.DataFrame()
    hit = refreshed.loc[refreshed["ais_hub_blocked"].fillna(False)].copy()
    if hit.empty:
        return hit
    cols = [
        c
        for c in (
            "as_of",
            "imo",
            "vessel_name",
            "metric_bbl",
            "load_grade",
            "load_origin_class",
            "load_location",
            "ais_hub_text",
            "ais_destination",
            "destination",
            "dest_country",
            "dest_status",
        )
        if c in hit.columns
    ]
    return hit[cols].sort_values("metric_bbl", ascending=False).reset_index(drop=True)


def load_origin_dest_matrix(refreshed: pd.DataFrame) -> pd.DataFrame:
    """load_origin_class × destination country (mbbl)."""
    if refreshed is None or refreshed.empty:
        return pd.DataFrame()
    df = refreshed.copy()
    df["dest_for_matrix"] = df["dest_country"].map(lambda x: x or "(unknown)")
    if "load_origin_class" not in df.columns:
        df["load_origin_class"] = "(unknown)"
    else:
        df["load_origin_class"] = df["load_origin_class"].fillna("(unknown)")
    return (
        df.pivot_table(
            index="load_origin_class",
            columns="dest_for_matrix",
            values="metric_bbl",
            aggfunc="sum",
            fill_value=0.0,
        )
        / 1e6
    )


def grade_dest_matrix(refreshed: pd.DataFrame) -> pd.DataFrame:
    """load grade × destination country (mbbl)."""
    if refreshed is None or refreshed.empty:
        return pd.DataFrame()
    df = refreshed.copy()
    df["dest_for_matrix"] = df["dest_country"].map(lambda x: x or "(unknown)")
    if "grade_for_matrix" not in df.columns:
        df["grade_for_matrix"] = "(unknown grade)"
    mat = (
        df.pivot_table(
            index="grade_for_matrix",
            columns="dest_for_matrix",
            values="metric_bbl",
            aggfunc="sum",
            fill_value=0.0,
        )
        / 1e6
    )
    mat["_tot"] = mat.sum(axis=1)
    mat = mat.sort_values("_tot", ascending=False).drop(columns="_tot")
    return mat


def asia_share(refreshed: pd.DataFrame) -> dict:
    """EC headline: Asia share of known destinations, firm vs provisional."""
    asia = {"India", "China", "South Korea", "Japan", "Taiwan", "Vietnam"}
    if refreshed is None or refreshed.empty:
        return {
            "known_mbbl": 0.0,
            "asia_mbbl": 0.0,
            "asia_share_of_known": None,
            "asia_firm_mbbl": 0.0,
            "asia_provisional_mbbl": 0.0,
            "unknown_mbbl": 0.0,
        }
    df = refreshed.copy()
    if "dest_confidence" not in df.columns:
        df["dest_confidence"] = df.get("dest_source", pd.Series(index=df.index)).map(
            _confidence_for_source
        )
    known = df.loc[df["dest_country"].notna()]
    known_bbl = float(known["metric_bbl"].sum())
    asia_rows = known.loc[known["dest_country"].isin(asia)]
    asia_bbl = float(asia_rows["metric_bbl"].sum())
    return {
        "known_mbbl": known_bbl / 1e6,
        "asia_mbbl": asia_bbl / 1e6,
        "asia_share_of_known": (asia_bbl / known_bbl) if known_bbl else None,
        "asia_firm_mbbl": float(
            asia_rows.loc[asia_rows["dest_confidence"] == "firm", "metric_bbl"].sum()
        )
        / 1e6,
        "asia_provisional_mbbl": float(
            asia_rows.loc[asia_rows["dest_confidence"] == "provisional", "metric_bbl"].sum()
        )
        / 1e6,
        "unknown_mbbl": float(df.loc[df["dest_country"].isna(), "metric_bbl"].sum()) / 1e6,
    }


def plot_destination_bars(
    country_tbl: pd.DataFrame, *, title: str = "Outbound barrels by destination"
):
    """Stacked firm (solid) + provisional (hatched) country bars."""
    import plotly.graph_objects as go

    if country_tbl is None or country_tbl.empty:
        return go.Figure()
    df = country_tbl.reset_index().rename(columns={"dest_for_matrix": "destination"})
    df = df.sort_values("mbbl", ascending=True)
    firm = df["firm_mbbl"] if "firm_mbbl" in df.columns else df["mbbl"]
    prov = df["provisional_mbbl"] if "provisional_mbbl" in df.columns else 0.0
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="firm",
            x=firm,
            y=df["destination"],
            orientation="h",
            marker_color="#1abc9c",
            hovertemplate="%{y} firm: %{x:.2f} mbbl<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="provisional",
            x=prov,
            y=df["destination"],
            orientation="h",
            marker_color="#f39c12",
            hovertemplate="%{y} provisional: %{x:.2f} mbbl<extra></extra>",
        )
    )
    # Unknown total drawn via provisional_mbbl in destination_country_table
    fig.update_layout(
        barmode="stack",
        title=title + "  (teal=firm · amber=provisional/unknown)",
        xaxis_title="Million barrels (sum in window)",
        yaxis_title="",
        height=max(320, 28 * len(df) + 120),
        margin=dict(l=20, r=40, t=50, b=40),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def plot_grade_dest_heatmap(matrix_mbbl: pd.DataFrame, *, title: str = "Grade × destination (mbbl)"):
    """Plotly heatmap for grade × country matrix."""
    import plotly.graph_objects as go

    if matrix_mbbl is None or matrix_mbbl.empty:
        return go.Figure()
    z = matrix_mbbl.to_numpy()
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=list(matrix_mbbl.columns),
            y=list(matrix_mbbl.index),
            colorscale="Tealgrn",
            hovertemplate="grade=%{y}<br>dest=%{x}<br>%{z:.2f} mbbl<extra></extra>",
            colorbar=dict(title="mbbl"),
        )
    )
    fig.update_layout(
        title=title,
        height=max(360, 28 * len(matrix_mbbl) + 120),
        margin=dict(l=20, r=20, t=50, b=80),
        template="plotly_white",
        xaxis=dict(tickangle=-35),
    )
    return fig


__all__ = [
    "ais_hub_blocked_table",
    "append_destination_revisions",
    "asia_share",
    "counted_crossings",
    "destination_country_table",
    "destination_source_summary",
    "destination_status_summary",
    "grade_dest_matrix",
    "load_origin_dest_matrix",
    "plot_destination_bars",
    "plot_grade_dest_heatmap",
    "refresh_destinations",
]
