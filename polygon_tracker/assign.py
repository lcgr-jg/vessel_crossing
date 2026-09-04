"""Load GeoJSON AOIs and assign vessels to zones (first match wins by ZONE_ORDER)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from shapely.geometry import MultiPolygon, Point, Polygon, shape
from shapely.geometry.base import BaseGeometry

from polygon_tracker.config import ZONE_NO_POSITION, ZONE_ORDER, ZONE_OUTSIDE

_AREA_TYPES = (Polygon, MultiPolygon)


def iter_exteriors(geom: BaseGeometry):
    """Yield ``(xs, ys)`` exterior rings for map plotting (Polygon or MultiPolygon)."""
    if isinstance(geom, Polygon):
        yield geom.exterior.xy
    elif isinstance(geom, MultiPolygon):
        for part in geom.geoms:
            yield part.exterior.xy


@lru_cache(maxsize=4)
def load_zones(path: str) -> list[dict[str, Any]]:
    """
    Return zones as ``{id, name, polygon}`` in ``ZONE_ORDER`` priority
    (first match wins for overlapping AOIs).

    ``polygon`` may be a Shapely ``Polygon`` or ``MultiPolygon`` (IHO seas).
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    by_id: dict[str, dict[str, Any]] = {}
    for feat in raw.get("features") or []:
        props = feat.get("properties") or {}
        zone_id = str(props.get("id") or "").strip()
        if not zone_id:
            continue
        geom = feat.get("geometry")
        if not geom:
            continue
        poly = shape(geom)
        if not isinstance(poly, _AREA_TYPES) or poly.is_empty:
            continue
        by_id[zone_id] = {
            "id": zone_id,
            "name": str(props.get("name") or zone_id),
            "polygon": poly,
        }

    ordered: list[dict[str, Any]] = []
    for zone_id in ZONE_ORDER:
        if zone_id in by_id:
            ordered.append(by_id.pop(zone_id))
    ordered.extend(by_id.values())
    return ordered


def assign_zone(
    longitude: float | None,
    latitude: float | None,
    zones: list[dict[str, Any]],
) -> tuple[str, str]:
    """Return ``(zone_id, zone_name)`` for a lon/lat; outside / no_position otherwise."""
    if longitude is None or latitude is None:
        return ZONE_NO_POSITION, "No position"
    try:
        lon = float(longitude)
        lat = float(latitude)
    except (TypeError, ValueError):
        return ZONE_NO_POSITION, "No position"
    if lon != lon or lat != lat:  # NaN
        return ZONE_NO_POSITION, "No position"

    pt = Point(lon, lat)
    for zone in zones:
        if zone["polygon"].covers(pt):
            return zone["id"], zone["name"]
    return ZONE_OUTSIDE, "Outside defined zones"


def assign_zones_to_frame(
    df: pd.DataFrame,
    zones_path: Path | str,
    *,
    lon_col: str = "longitude",
    lat_col: str = "latitude",
) -> pd.DataFrame:
    """Add ``zone_id`` / ``zone_name`` columns from lon/lat."""
    out = df.copy()
    zones = load_zones(str(Path(zones_path).resolve()))
    if out.empty:
        out["zone_id"] = pd.Series(dtype=str)
        out["zone_name"] = pd.Series(dtype=str)
        return out

    ids: list[str] = []
    names: list[str] = []
    for _, row in out.iterrows():
        zid, zname = assign_zone(row.get(lon_col), row.get(lat_col), zones)
        ids.append(zid)
        names.append(zname)
    out["zone_id"] = ids
    out["zone_name"] = names
    return out
