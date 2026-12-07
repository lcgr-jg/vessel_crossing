"""Iran oil-on-water proxies from Kpler FleetMetrics (Approach C).

Inventories Iran-zone OOW (Approach A) cannot encode \"outside the blockade\".
FleetMetrics ``LoadedVessels`` split by ``OriginCountries``, filtered to current
seas *east of Hormuz / away from the Gulf*, tracks the published chart's shape
(blockade → drain → lift rebound → reimpose drain) much better.

Caveat: end-Oct levels stay ~30 mb here vs ~0.9 mb on the published chart —
definition still differs (grades, FS-only, stricter AOI, etc.).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from polygon_tracker.config import Settings
from polygon_tracker.enrich import _sdk_config

# Seas where Iranian crude is "outside" the Hormuz/blockade pocket.
# Empty / no-Iran responses are skipped at pull time.
OUTSIDE_SEAS: tuple[str, ...] = (
    "Arabian Sea",
    "West Indian Ocean",
    "East Indian Ocean",
    "Bay of Bengal",
    "Malacca Strait",
    "Singapore Strait",
    "South China Sea",
    "Eastern China Sea",
    "Yellow Sea",
    "Japan Sea",
    "Mediterranean Sea",
    "Caribbean Sea",
    "South West Atlantic Ocean",
)

# Gulf-side locations to subtract when building world − inside residual.
INSIDE_SEAS: tuple[str, ...] = (
    "Persian Gulf",
    "Gulf of Oman",
)


def _client(settings: Settings | None = None):
    from kpler.sdk.resources.fleet_metrics import FleetMetrics

    return FleetMetrics(_sdk_config(settings or Settings()))


def _iran_mb_series(
    client,
    *,
    start: date,
    end: date,
    zones: list[str] | None = None,
    products: list[str] | None = None,
) -> pd.Series | None:
    """Daily Iran-origin loaded crude (mb) for optional current-location zone."""
    from kpler.sdk import (
        FleetMetricsAlgo,
        FleetMetricsMeasurementUnit,
        FleetMetricsPeriod,
        FleetMetricsSplit,
    )

    kw: dict = dict(
        start_date=start,
        end_date=end,
        period=FleetMetricsPeriod.Daily,
        unit=FleetMetricsMeasurementUnit.BBL,
        products=products or ["crude"],
        metric=FleetMetricsAlgo.LoadedVessels,
        split=FleetMetricsSplit.OriginCountries,
    )
    if zones:
        kw["zones"] = zones
    df = client.get(**kw)
    if df is None or df.empty or "Iran" not in df.columns:
        return None
    return pd.Series(
        pd.to_numeric(df["Iran"], errors="coerce").to_numpy() / 1e6,
        index=pd.to_datetime(df["Date"]),
        name=(zones[0] if zones else "world"),
    )


def fetch_fleet_metrics_oow(
    *,
    start: date = date(2026, 3, 1),
    end: date = date(2026, 10, 9),
    refresh: bool = False,
    settings: Settings | None = None,
    outside_seas: tuple[str, ...] = OUTSIDE_SEAS,
) -> pd.DataFrame:
    """Pull / cache daily Iran OOW proxies (mb).

    Columns
    -------
    world_iran_mb
        All loaded Iranian-origin crude, any current location.
    outside_seas_iran_mb
        Sum of Iran-origin loaded crude currently in ``outside_seas``.
    pg_iran_mb / goo_iran_mb
        Persian Gulf / Gulf of Oman current location.
    residual_world_minus_pg_goo
        world − PG − GoO (alternative \"outside\" definition).
    """
    settings = settings or Settings()
    settings.ensure_dirs()
    cache = settings.cache_dir / "iran_fleet_metrics_oow.parquet"
    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
        df["Date"] = pd.to_datetime(df["Date"])
        return df

    client = _client(settings)
    world = _iran_mb_series(client, start=start, end=end)
    if world is None:
        raise RuntimeError("FleetMetrics world Iran LoadedVessels returned empty")

    by_zone: dict[str, pd.Series] = {}
    for z in (*outside_seas, *INSIDE_SEAS):
        s = _iran_mb_series(client, start=start, end=end, zones=[z])
        if s is not None:
            by_zone[z] = s

    idx = world.index
    outside = sum(
        (by_zone[z].reindex(idx).fillna(0.0) for z in outside_seas if z in by_zone),
        start=pd.Series(0.0, index=idx),
    )
    pg = by_zone.get("Persian Gulf", pd.Series(0.0, index=idx)).reindex(idx).fillna(0.0)
    goo = by_zone.get("Gulf of Oman", pd.Series(0.0, index=idx)).reindex(idx).fillna(0.0)

    out = pd.DataFrame(
        {
            "Date": idx,
            "world_iran_mb": world.reindex(idx).to_numpy(),
            "outside_seas_iran_mb": outside.to_numpy(),
            "pg_iran_mb": pg.to_numpy(),
            "goo_iran_mb": goo.to_numpy(),
            "residual_world_minus_pg_goo": (world.reindex(idx).fillna(0) - pg - goo).to_numpy(),
        }
    )
    # Per-sea audit columns (mb) for notebooks that want a breakdown.
    for z, s in by_zone.items():
        col = "sea_" + z.lower().replace(" ", "_")
        out[col] = s.reindex(idx).fillna(0.0).to_numpy()

    out.to_parquet(cache, index=False)
    return out


def snapshot_iran_outside_blockade(
    settings: Settings | None = None,
    *,
    run_id: str | None = None,
) -> pd.DataFrame:
    """Latest (or chosen) BBG/Kpler snapshot: Iran-origin volume outside gulf/blockade.

    Only as good as enrichment coverage — typically undercounts vs FleetMetrics.
    """
    from polygon_tracker.config import ZONE_BLOCKADE, ZONE_PERSIAN_GULF
    from polygon_tracker.store import list_runs, load_snapshot

    settings = settings or Settings()
    if run_id is None:
        runs = list_runs(settings, limit=1)
        if runs.empty:
            return pd.DataFrame()
        run_id = str(runs.iloc[0]["run_id"])

    snap = load_snapshot(settings, run_id=run_id)
    if snap.empty or "origin_country" not in snap.columns:
        return snap

    iran = snap[
        snap["origin_country"].astype(str).str.contains("Iran", case=False, na=False)
    ].copy()
    iran["outside_blockade"] = ~iran["zone_id"].isin(
        {ZONE_PERSIAN_GULF, ZONE_BLOCKADE}
    )
    return iran


def _latest_enriched_ais(settings: Settings) -> pd.DataFrame:
    """Most recent ``enriched_*.csv`` for AIS last_seen / OFAC fleet join."""
    paths = sorted(settings.output_dir.glob("enriched_*.csv"))
    if not paths:
        return pd.DataFrame()
    df = pd.read_csv(paths[-1])
    if "imo" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    df["imo"] = pd.to_numeric(df["imo"], errors="coerce").astype("Int64")
    keep = [
        c
        for c in (
            "imo",
            "last_seen",
            "zone_id",
            "zone_name",
            "latitude",
            "longitude",
            "fleet",
            "sanctioned_iran",
            "sanctioned_sdn",
            "sanctioned_any",
            "navigation_status",
            "reported_speed_knots",
        )
        if c in df.columns
    ]
    return df[keep].drop_duplicates(subset=["imo"], keep="last")


def fetch_last_datapoint_vessels(
    *,
    as_of: date | None = None,
    refresh: bool = False,
    settings: Settings | None = None,
    outside_seas: tuple[str, ...] = OUTSIDE_SEAS,
    grade_filter: str = "Iran",
) -> pd.DataFrame:
    """Vessel-level breakdown for the last Approach-C datapoint.

    Pulls ``FleetMetricsVessels`` Loaded crude for each outside sea on ``as_of``,
    keeps rows whose grade matches ``grade_filter`` (proxy for Iran-origin crude —
    the series OriginCountries split has no vessel twin), then joins latest BBG
    enriched AIS for ``days_dark`` (= as_of − last_seen).

    Cached under ``cache/iran_oow_vessels_{as_of}.parquet``.
    """
    settings = settings or Settings()
    settings.ensure_dirs()

    if as_of is None:
        series = fetch_fleet_metrics_oow(settings=settings, refresh=False)
        as_of = pd.Timestamp(series["Date"].max()).date()

    cache = settings.cache_dir / f"iran_oow_vessels_{as_of.isoformat()}.parquet"
    if cache.exists() and not refresh:
        out = pd.read_parquet(cache)
        out["Date"] = pd.to_datetime(out["Date"])
        if "last_seen" in out.columns:
            out["last_seen"] = pd.to_datetime(out["last_seen"], errors="coerce")
        return out

    from kpler.sdk import FleetMetricsVesselsAlgo, FleetMetricsVesselsMeasurementUnit
    from kpler.sdk.resources.fleet_metrics_vessels import FleetMetricsVessels

    client = FleetMetricsVessels(_sdk_config(settings))
    frames: list[pd.DataFrame] = []
    for sea in outside_seas:
        try:
            df = client.get(
                start_date=as_of,
                end_date=as_of,
                zones=[sea],
                metric=FleetMetricsVesselsAlgo.LoadedVessels,
                products=["crude"],
                unit=FleetMetricsVesselsMeasurementUnit.BBL,
            )
        except Exception:
            continue
        if df is None or df.empty:
            continue
        frames.append(df.copy())

    if not frames:
        raise RuntimeError(f"FleetMetricsVessels empty for outside seas on {as_of}")

    raw = pd.concat(frames, ignore_index=True)
    # Same hull can appear if zone polygons overlap — keep max quantity.
    raw["IMO"] = pd.to_numeric(raw["IMO"], errors="coerce").astype("Int64")
    raw = (
        raw.sort_values("Quantity (bbl)", ascending=False)
        .drop_duplicates(subset=["IMO"], keep="first")
        .reset_index(drop=True)
    )

    grade = raw["Grade"].astype(str)
    iran = raw.loc[grade.str.contains(grade_filter, case=False, na=False)].copy()

    iran["volume_mb"] = pd.to_numeric(iran["Quantity (bbl)"], errors="coerce") / 1e6
    iran["as_of"] = pd.Timestamp(as_of)

    # Rename Kpler cols before AIS join so we don't end up with duplicate ``imo``.
    rename = {
        "IMO": "imo",
        "Name": "vessel_name",
        "Dead Weight Tonnage": "dwt",
        "Quantity (bbl)": "volume_bbl",
        "Grade": "grade",
        "Product": "product",
        "Current Sea": "current_sea",
        "Current Country": "current_country",
        "Current Continent": "current_continent",
    }
    iran = iran.rename(columns={k: v for k, v in rename.items() if k in iran.columns})

    ais = _latest_enriched_ais(settings)
    if not ais.empty:
        # Drop AIS columns that would collide with Kpler names (keep vessel-side).
        collide = {"vessel_name", "volume_bbl", "dwt"}
        ais = ais[[c for c in ais.columns if c not in collide]]
        iran = iran.merge(ais, on="imo", how="left")
        iran["last_seen"] = pd.to_datetime(iran["last_seen"], errors="coerce", utc=True)
        # Compare calendar dates in UTC so "days dark" is stable vs local TZ.
        as_of_ts = pd.Timestamp(as_of, tz="UTC")
        iran["days_dark"] = (as_of_ts - iran["last_seen"]).dt.total_seconds() / 86400.0
        # Negative = last_seen after as_of (snapshot newer than series day) → treat as 0.
        iran.loc[iran["days_dark"] < 0, "days_dark"] = 0.0
        iran["days_dark"] = iran["days_dark"].round(1)
    else:
        iran["last_seen"] = pd.NaT
        iran["days_dark"] = pd.NA
        iran["fleet"] = pd.NA
        iran["zone_id"] = pd.NA

    cols = [
        c
        for c in (
            "Date",
            "imo",
            "vessel_name",
            "volume_mb",
            "volume_bbl",
            "dwt",
            "grade",
            "product",
            "current_sea",
            "current_country",
            "current_continent",
            "zone_id",
            "zone_name",
            "last_seen",
            "days_dark",
            "fleet",
            "sanctioned_any",
            "sanctioned_iran",
            "navigation_status",
            "reported_speed_knots",
            "latitude",
            "longitude",
        )
        if c in iran.columns
    ]
    out = iran[cols].sort_values("volume_mb", ascending=False).reset_index(drop=True)
    out.to_parquet(cache, index=False)
    return out


def vessel_filter_summary(vessels: pd.DataFrame) -> pd.DataFrame:
    """Totals under common days_dark / fleet cuts (for the notebook filter strip)."""
    if vessels.empty:
        return pd.DataFrame()

    total_mb = float(vessels["volume_mb"].sum())
    rows = [
        {"filter": "all (Iran grade)", "n": len(vessels), "volume_mb": total_mb},
    ]
    if "days_dark" in vessels.columns:
        dark = pd.to_numeric(vessels["days_dark"], errors="coerce")
        for thr in (1, 7, 14, 30):
            m = dark >= thr
            rows.append(
                {
                    "filter": f"days_dark >= {thr}",
                    "n": int(m.sum()),
                    "volume_mb": float(vessels.loc[m, "volume_mb"].sum()),
                }
            )
            m2 = dark.isna() | (dark < thr)
            rows.append(
                {
                    "filter": f"days_dark < {thr} or unknown",
                    "n": int(m2.sum()),
                    "volume_mb": float(vessels.loc[m2, "volume_mb"].sum()),
                }
            )
        unknown = dark.isna()
        rows.append(
            {
                "filter": "days_dark unknown (no AIS join)",
                "n": int(unknown.sum()),
                "volume_mb": float(vessels.loc[unknown, "volume_mb"].sum()),
            }
        )
    if "fleet" in vessels.columns:
        for label in vessels["fleet"].dropna().unique():
            m = vessels["fleet"] == label
            rows.append(
                {
                    "filter": f"fleet = {label}",
                    "n": int(m.sum()),
                    "volume_mb": float(vessels.loc[m, "volume_mb"].sum()),
                }
            )
    return pd.DataFrame(rows)
