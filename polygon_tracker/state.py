"""Persist per-IMO last known zone (+ light enrichment) for enter/leave diffs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

STATE_COLUMNS = [
    "imo",
    "vessel_name",
    "zone_id",
    "zone_name",
    "latitude",
    "longitude",
    "heading",
    "as_of",
    "inside_target",
    "cargo_group",
    "cargo_product",
    "loading_state",
    "volume_bbl",
    "deadweight",
    "origin_country",
    "destination_country",
    "destination",
    "fleet",
]


def _empty_state() -> pd.DataFrame:
    return pd.DataFrame(columns=STATE_COLUMNS)


def load_state(path: Path) -> pd.DataFrame:
    if not path.exists():
        return _empty_state()
    try:
        df = pd.read_parquet(path)
    except Exception:
        csv = path.with_suffix(".csv")
        if csv.exists():
            df = pd.read_csv(csv)
        else:
            return _empty_state()
    for col in STATE_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[STATE_COLUMNS]


def save_state(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    if "imo" in out.columns:
        out["imo"] = pd.to_numeric(out["imo"], errors="coerce")
        out = out.dropna(subset=["imo"])
        out["imo"] = out["imo"].astype("int64")
    try:
        out.to_parquet(path, index=False)
        return path
    except ImportError:
        csv = path.with_suffix(".csv")
        out.to_csv(csv, index=False)
        return csv


def snapshot_to_state(
    positions: pd.DataFrame,
    *,
    target_zone_id: str,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """Collapse assigned (+ enriched) positions to one row per IMO."""
    if positions is None or positions.empty:
        return _empty_state()

    df = positions.copy()
    df["imo"] = pd.to_numeric(df.get("imo"), errors="coerce")
    df = df.dropna(subset=["imo"])
    if df.empty:
        return _empty_state()

    df["_has_pos"] = df["latitude"].notna() & df["longitude"].notna()
    df = df.sort_values(["imo", "_has_pos"], ascending=[True, False])
    df = df.drop_duplicates(subset=["imo"], keep="first")

    def col(name: str, default=pd.NA):
        return df[name] if name in df.columns else default

    rows = pd.DataFrame(
        {
            "imo": df["imo"].astype("int64"),
            "vessel_name": col("vessel_name", ""),
            "zone_id": df["zone_id"].astype(str),
            "zone_name": df["zone_name"].astype(str),
            "latitude": pd.to_numeric(df["latitude"], errors="coerce"),
            "longitude": pd.to_numeric(df["longitude"], errors="coerce"),
            "heading": pd.to_numeric(col("heading"), errors="coerce"),
            "as_of": as_of,
            "inside_target": df["zone_id"].astype(str).eq(target_zone_id),
            "cargo_group": col("cargo_group"),
            "cargo_product": col("cargo_product"),
            "loading_state": col("loading_state"),
            "volume_bbl": pd.to_numeric(col("volume_bbl"), errors="coerce"),
            # Capacity for ballast inbound panels (DWT tonnes).
            "deadweight": pd.to_numeric(
                col("deadweight", col("dwt")), errors="coerce"
            ),
            "origin_country": col("origin_country"),
            "destination_country": col("destination_country"),
            "destination": col("destination"),
            "fleet": col("fleet"),
        }
    )
    return rows[STATE_COLUMNS]
