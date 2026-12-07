"""
Fill unknown destinations the same way as polygon_tracker §7.

Priority (mirrors ``destination_panel._resolve_live_dest``):
1. Keep non-hub trade country when present
2. Infer country from destination *location* text (port names / ISO-2)
3. Next PortCall discharge (realized, then forecast)
4. Bloomberg AIS snap (hubs blocked by default)

Hub AIS/trade (Fujairah Light, Sohar, for orders) stays unknown → side panel.
"""

from __future__ import annotations

import warnings

import pandas as pd

from destinations.unknowns import annotate_unknown_status
from polygon_tracker.config import Settings as PolySettings
from polygon_tracker.destination_panel import (
    _ais_dest,
    _attach_live_bbg_ais,
    _confidence_for_source,
    _country_from_ais_text,
    _is_ais_hub_text,
    _next_discharge_dest,
    _norm_dest,
)
from polygon_tracker.enrich import fetch_port_calls_for_imos


def _infer_from_location(row: pd.Series) -> tuple[str | None, str | None, str]:
    """Map blank trade country from port / AIS-style location text."""
    reject = set()
    oc = _norm_dest(row.get("origin_country"))
    if oc:
        reject.add(oc)
    loc = row.get("dest_location") or row.get("dest_country_raw")
    if _is_ais_hub_text(loc, row.get("dest_location"), row.get("dest_country_raw")):
        return None, _norm_dest(loc), "hub_blocked"
    country, loc_out = _country_from_ais_text(
        row.get("dest_location"),
        row.get("dest_country_raw"),
        reject_countries=reject,
    )
    if country:
        return country, loc_out or _norm_dest(loc), "location_infer"
    return None, None, "none"


def _safe_str(val) -> str | None:
    """Avoid ``bool(pd.NA)`` crashes inside destination_panel AIS helpers."""
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "<na>"}:
        return None
    return s


def _row_for_panel(row: pd.Series) -> pd.Series:
    """Shape a loadings row so destination_panel helpers see expected fields."""
    r = row.copy()
    # PortCall discharge matcher anchors on load_end / as_of
    load_end = r.get("exit_ts") if "exit_ts" in r.index else None
    load_ts = r.get("load_ts") if "load_ts" in r.index else None
    if "load_end" not in r.index or pd.isna(r.get("load_end")):
        r["load_end"] = load_end if pd.notna(load_end) else load_ts
    if "load_start" not in r.index or pd.isna(r.get("load_start")):
        r["load_start"] = load_ts
    if "as_of" not in r.index or pd.isna(r.get("as_of")):
        r["as_of"] = load_end if pd.notna(load_end) else load_ts
    # AIS / dest text fields: replace pd.NA so ``a or b`` in _ais_dest is safe
    for c in (
        "destination",
        "dest_location",
        "ais_destination",
        "ais_dest_norm",
        "ais_country_region",
        "destination_normalized",
        "normalized_destination",
        "destination_country",
        "dest_loc_at_event",
    ):
        if c in r.index:
            r[c] = _safe_str(r.get(c))
    if not r.get("destination"):
        r["destination"] = _safe_str(r.get("dest_location"))
    return r


def enrich_unknown_destinations(
    flows: pd.DataFrame,
    *,
    refresh_kpler: bool = False,
    allow_ais_hubs: bool = False,
) -> pd.DataFrame:
    """
    Upgrade ``(unknown)`` rows via location infer → PortCalls → BBG AIS.

    Known trade countries are left alone. Re-annotates unknown status afterward.
    """
    if flows is None or flows.empty:
        return flows

    out = flows.copy()
    # Preserve trade-book source on already-known rows
    if "dest_source" not in out.columns:
        out["dest_source"] = "trade"
    out.loc[out["dest_for_matrix"].ne("(unknown)"), "dest_source"] = out.loc[
        out["dest_for_matrix"].ne("(unknown)"), "dest_source"
    ].fillna("trade")

    unk_mask = out["dest_for_matrix"].eq("(unknown)") | out["dest_country"].fillna("").eq("")
    if not unk_mask.any():
        return annotate_unknown_status(out)

    # --- cheap: infer country from location text on unknowns ---
    for idx in out.index[unk_mask]:
        row = out.loc[idx]
        c, loc, src = _infer_from_location(row)
        if src == "hub_blocked":
            out.at[idx, "dest_is_hub"] = True
            if loc and (not row.get("dest_location")):
                out.at[idx, "dest_location"] = loc
            continue
        if c:
            out.at[idx, "dest_country"] = c
            out.at[idx, "dest_for_matrix"] = c
            out.at[idx, "dest_source"] = src
            if loc:
                out.at[idx, "dest_location"] = loc
            out.at[idx, "dest_is_hub"] = False

    unk_mask = out["dest_for_matrix"].eq("(unknown)")
    if not unk_mask.any():
        return annotate_unknown_status(out)

    # --- PortCalls for remaining unknown IMOs ---
    settings = PolySettings()
    imos = (
        pd.to_numeric(out.loc[unk_mask, "imo"], errors="coerce")
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    port_calls = pd.DataFrame()
    if imos:
        try:
            port_calls = fetch_port_calls_for_imos(
                settings,
                imos,
                lookback_days=max(getattr(settings, "trade_lookback_days", 90), 120),
                lookahead_days=90,
                refresh=refresh_kpler,
                with_forecast=True,
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"PortCalls enrich skipped: {exc}")
            port_calls = pd.DataFrame()

    # --- live BBG AIS onto unknown rows (same snap as §7) ---
    try:
        out = _attach_live_bbg_ais(out, settings)
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"BBG AIS attach skipped: {exc}")

    still_unk = out["dest_for_matrix"].eq("(unknown)")
    for idx in out.index[still_unk]:
        row = _row_for_panel(out.loc[idx])
        live_c, live_l, live_src = None, None, "none"

        if port_calls is not None and not port_calls.empty:
            live_c, live_l, live_src = _next_discharge_dest(
                row, port_calls, allow_forecast=False
            )
            if not live_c and not live_l:
                live_c, live_l, live_src = _next_discharge_dest(
                    row, port_calls, allow_forecast=True
                )

        if not live_c:
            ais_c, ais_l, ais_src = _ais_dest(row, allow_hubs=allow_ais_hubs)
            if ais_src == "ais_hub_blocked":
                out.at[idx, "dest_is_hub"] = True
                if ais_l:
                    out.at[idx, "dest_location"] = ais_l
                out.at[idx, "dest_source"] = "ais_hub_blocked"
                continue
            if ais_c:
                live_c, live_l, live_src = ais_c, ais_l, ais_src

        if live_c:
            out.at[idx, "dest_country"] = live_c
            out.at[idx, "dest_for_matrix"] = live_c
            out.at[idx, "dest_source"] = live_src
            out.at[idx, "dest_is_hub"] = False
            if live_l:
                out.at[idx, "dest_location"] = live_l

    out = annotate_unknown_status(out)
    # Confidence from final source (overrides trade-only heuristic)
    out["dest_confidence"] = out["dest_source"].map(_confidence_for_source)
    out.loc[out["dest_for_matrix"].eq("(unknown)"), "dest_confidence"] = "unknown"
    return out
