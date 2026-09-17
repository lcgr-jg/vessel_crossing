"""Diff consecutive zone states into ENTER / LEAVE / DARK_TRANSIT events."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pandas as pd

from polygon_tracker.config import (
    EAST_OF_HORMUZ_ZONES,
    GULF_SIDE_ZONES,
    ZONE_ARABIAN_SEA,
    ZONE_BAY_OF_BENGAL,
    ZONE_BLOCKADE,
    ZONE_GULF_OF_ADEN,
    ZONE_INDIAN_OCEAN,
    ZONE_LACCADIVE,
    ZONE_MALACCA,
    ZONE_NO_POSITION,
    ZONE_OUTSIDE,
    ZONE_PERSIAN_GULF,
    ZONE_RED_SEA,
    ZONE_SUEZ,
)

EVENT_COLUMNS = [
    "as_of",
    "imo",
    "vessel_name",
    "event",
    "from_zone",
    "to_zone",
    "outbound_direction",
    "latitude",
    "longitude",
    "heading",
    "cargo_group",
    "cargo_product",
    "loading_state",
    "volume_bbl",
    "deadweight",
    "origin_country",
    "destination_country",
    "destination",
    "fleet",
    "detail",
]

ACTIONABLE_EVENTS = frozenset(
    {"ENTER", "LEAVE", "DARK_TRANSIT", "WENT_DARK", "REAPPEARED"}
)

# Bearing from blockade centroid toward Hormuz/Gulf vs open Arabian Sea.
# Rough local geography: west/NW (~225–360 & 0–45) → Hormuz/Gulf;
# east/SE (~45–225) → Arabian Sea.
_HORMUZ_BEARING_MIN = 225.0  # through north wrap handled below


def _empty_events() -> pd.DataFrame:
    return pd.DataFrame(columns=EVENT_COLUMNS)


def _bearing_deg(lon1, lat1, lon2, lat2) -> float | None:
    """Initial bearing degrees [0, 360) from point 1 → 2."""
    try:
        lon1, lat1, lon2, lat2 = map(float, (lon1, lat1, lon2, lat2))
    except (TypeError, ValueError):
        return None
    if any(math.isnan(x) for x in (lon1, lat1, lon2, lat2)):
        return None
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    x = math.sin(dlon) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlon)
    brng = (math.degrees(math.atan2(x, y)) + 360.0) % 360.0
    return brng


def _bearing_to_direction(bearing: float | None) -> str | None:
    if bearing is None or (isinstance(bearing, float) and math.isnan(bearing)):
        return None
    # 45–225 → Arabian Sea / east-south; else → Hormuz / Gulf
    if 45.0 <= bearing < 225.0:
        return "arabian_sea"
    return "strait_of_hormuz"


def _heading_to_direction(heading: float | None) -> str | None:
    """AIS heading is where the bow points; same sector rule as bearing."""
    try:
        h = float(heading)
    except (TypeError, ValueError):
        return None
    if math.isnan(h):
        return None
    return _bearing_to_direction(h % 360.0)


def _zone_to_direction(to_zone: str) -> str | None:
    z = str(to_zone or "")
    if z == ZONE_PERSIAN_GULF:
        return "strait_of_hormuz"
    if z in {
        ZONE_ARABIAN_SEA,
        ZONE_LACCADIVE,
        ZONE_BAY_OF_BENGAL,
        ZONE_INDIAN_OCEAN,
        ZONE_MALACCA,
        ZONE_OUTSIDE,
    }:
        return "arabian_sea"
    if z in {ZONE_GULF_OF_ADEN, ZONE_RED_SEA, ZONE_SUEZ}:
        return "red_sea_corridor"
    return None


def classify_outbound_direction(
    *,
    from_zone: str | None,
    to_zone: str | None,
    prev_lat=None,
    prev_lon=None,
    lat=None,
    lon=None,
    heading=None,
) -> str:
    """
    Where is the vessel going when leaving the blockade / crossing Hormuz?

    Priority: destination zone → movement bearing → AIS heading → unknown.
    """
    zdir = _zone_to_direction(str(to_zone or ""))
    if zdir:
        return zdir
    bdir = _bearing_to_direction(_bearing_deg(prev_lon, prev_lat, lon, lat))
    if bdir:
        return bdir
    hdir = _heading_to_direction(heading)
    if hdir:
        return hdir
    return "unknown"


def _meta_from_row(row: pd.Series) -> dict:
    # Prefer Kpler deadweight; BBG dumps often label the same field `dwt`.
    dwt = row.get("deadweight")
    if dwt is None or (isinstance(dwt, float) and pd.isna(dwt)):
        dwt = row.get("dwt")
    return {
        "vessel_name": row.get("vessel_name") or "",
        "heading": row.get("heading"),
        "cargo_group": row.get("cargo_group"),
        "cargo_product": row.get("cargo_product"),
        "loading_state": row.get("loading_state"),
        "volume_bbl": row.get("volume_bbl"),
        "deadweight": dwt,
        "origin_country": row.get("origin_country"),
        "destination_country": row.get("destination_country"),
        "destination": row.get("destination"),
        "fleet": row.get("fleet"),
    }


def diff_zone_state(
    current: pd.DataFrame,
    previous: pd.DataFrame | None,
    *,
    target_zone_id: str = ZONE_BLOCKADE,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Compare zone membership between runs.

    Classic blockade:
      ENTER / LEAVE / STILL_INSIDE for ``target_zone_id`` (usa_blockade)

    Dark / corridor:
      DARK_TRANSIT — was in Persian Gulf, next AIS fix is Arabian Sea / beyond
        without being seen in the blockade (skipped AIS through Hormuz)
      WENT_DARK — had a fix, now no_position / missing from current
      REAPPEARED — was no_position, now has a fix again (informational)
    """
    if current is None or current.empty:
        return _empty_events()

    as_of = as_of or pd.Timestamp(datetime.now(timezone.utc))
    cur = current.set_index("imo", drop=False)
    prev = (
        previous.set_index("imo", drop=False)
        if previous is not None and not previous.empty
        else pd.DataFrame()
    )

    rows: list[dict] = []
    seen_imos: set[int] = set()

    for imo, row in cur.iterrows():
        seen_imos.add(int(imo))
        inside = bool(row.get("inside_target"))
        zid = str(row.get("zone_id") or "")
        lat = row.get("latitude")
        lon = row.get("longitude")
        meta = _meta_from_row(row)

        if prev.empty or imo not in prev.index:
            if inside:
                rows.append(
                    {
                        "as_of": as_of,
                        "imo": int(imo),
                        "event": "ENTER",
                        "from_zone": None,
                        "to_zone": zid,
                        "outbound_direction": None,
                        "latitude": lat,
                        "longitude": lon,
                        "detail": f"First seen inside {target_zone_id}",
                        **meta,
                    }
                )
            continue

        old = prev.loc[imo]
        if isinstance(old, pd.DataFrame):
            old = old.iloc[-1]
        was_inside = bool(old.get("inside_target"))
        old_zone = str(old.get("zone_id") or "")
        prev_lat, prev_lon = old.get("latitude"), old.get("longitude")

        # --- blockade ENTER / LEAVE ---
        if not was_inside and inside:
            rows.append(
                {
                    "as_of": as_of,
                    "imo": int(imo),
                    "event": "ENTER",
                    "from_zone": old_zone,
                    "to_zone": zid,
                    "outbound_direction": None,
                    "latitude": lat,
                    "longitude": lon,
                    "detail": f"{old_zone} → {zid}",
                    **meta,
                }
            )
        elif was_inside and not inside:
            direction = classify_outbound_direction(
                from_zone=old_zone,
                to_zone=zid,
                prev_lat=prev_lat,
                prev_lon=prev_lon,
                lat=lat,
                lon=lon,
                heading=row.get("heading"),
            )
            rows.append(
                {
                    "as_of": as_of,
                    "imo": int(imo),
                    "event": "LEAVE",
                    "from_zone": old_zone,
                    "to_zone": zid,
                    "outbound_direction": direction,
                    "latitude": lat,
                    "longitude": lon,
                    "detail": f"{old_zone} → {zid} ({direction})",
                    **meta,
                }
            )
        elif was_inside and inside:
            rows.append(
                {
                    "as_of": as_of,
                    "imo": int(imo),
                    "event": "STILL_INSIDE",
                    "from_zone": old_zone,
                    "to_zone": zid,
                    "outbound_direction": None,
                    "latitude": lat,
                    "longitude": lon,
                    "detail": "Still inside target AOI",
                    **meta,
                }
            )

        # --- dark transit: Gulf → east of Hormuz, never AIS-seen in blockade ---
        if (
            old_zone in GULF_SIDE_ZONES
            and zid in EAST_OF_HORMUZ_ZONES
            and zid != target_zone_id
            and old_zone != target_zone_id
        ):
            direction = classify_outbound_direction(
                from_zone=old_zone,
                to_zone=zid,
                prev_lat=prev_lat,
                prev_lon=prev_lon,
                lat=lat,
                lon=lon,
                heading=row.get("heading"),
            )
            rows.append(
                {
                    "as_of": as_of,
                    "imo": int(imo),
                    "event": "DARK_TRANSIT",
                    "from_zone": old_zone,
                    "to_zone": zid,
                    "outbound_direction": direction or "arabian_sea",
                    "latitude": lat,
                    "longitude": lon,
                    "detail": (
                        f"AIS gap through Hormuz/blockade: {old_zone} → {zid} "
                        f"(no {target_zone_id} fix)"
                    ),
                    **meta,
                }
            )

        # --- reappeared after no position ---
        if old_zone == ZONE_NO_POSITION and zid != ZONE_NO_POSITION:
            rows.append(
                {
                    "as_of": as_of,
                    "imo": int(imo),
                    "event": "REAPPEARED",
                    "from_zone": old_zone,
                    "to_zone": zid,
                    "outbound_direction": _zone_to_direction(zid),
                    "latitude": lat,
                    "longitude": lon,
                    "detail": f"AIS reacquired in {zid}",
                    **meta,
                }
            )

        # --- went dark (had fix, now no_position) ---
        if old_zone != ZONE_NO_POSITION and zid == ZONE_NO_POSITION:
            rows.append(
                {
                    "as_of": as_of,
                    "imo": int(imo),
                    "event": "WENT_DARK",
                    "from_zone": old_zone,
                    "to_zone": zid,
                    "outbound_direction": None,
                    "latitude": lat,
                    "longitude": lon,
                    "detail": f"Lost AIS while in/after {old_zone}",
                    **meta,
                }
            )

    # Hulls that disappeared entirely from the current snapshot
    if not prev.empty:
        for imo, old in prev.iterrows():
            if int(imo) in seen_imos:
                continue
            old_zone = str(old.get("zone_id") or "")
            if old_zone == ZONE_NO_POSITION:
                continue
            meta = _meta_from_row(old)
            rows.append(
                {
                    "as_of": as_of,
                    "imo": int(imo),
                    "event": "WENT_DARK",
                    "from_zone": old_zone,
                    "to_zone": ZONE_NO_POSITION,
                    "outbound_direction": None,
                    "latitude": old.get("latitude"),
                    "longitude": old.get("longitude"),
                    "detail": f"Missing from snapshot (last zone {old_zone})",
                    **meta,
                }
            )

    if not rows:
        return _empty_events()
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def filter_actionable(events: pd.DataFrame) -> pd.DataFrame:
    """Keep ENTER / LEAVE / DARK_TRANSIT / WENT_DARK / REAPPEARED."""
    if events is None or events.empty:
        return _empty_events()
    return events.loc[events["event"].isin(ACTIONABLE_EVENTS)].reset_index(drop=True)
