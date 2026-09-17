"""
Append-only history store (Snowflake-shaped parquet + optional DuckDB views).

Tables (local parquet, future Snowflake load targets):
  runs              — one row per pull
  vessel_snapshots  — one row per IMO per run
  zone_events       — one row per detected event

Re-running the same run_id replaces that run's snapshots/events (idempotent retry).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd

from polygon_tracker.config import Settings
from polygon_tracker.events import EVENT_COLUMNS

logger = logging.getLogger(__name__)

SourceKind = Literal["bloomberg", "bloomberg_compare", "csv", "unknown"]

RUN_COLUMNS = [
    "run_id",
    "as_of",
    "source",
    "target_zone",
    "n_vessels",
    "n_events",
    "enriched",
    "created_at",
]

SNAPSHOT_COLUMNS = [
    "run_id",
    "as_of",
    "imo",
    "vessel_name",
    "zone_id",
    "zone_name",
    "latitude",
    "longitude",
    "heading",
    "inside_target",
    "vessel_type",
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

EVENT_STORE_COLUMNS = ["run_id", "event_id", *EVENT_COLUMNS]


def make_run_id(as_of: pd.Timestamp) -> str:
    """Stable run key aligned with output file stamps (UTC)."""
    return pd.Timestamp(as_of).strftime("%Y%m%d_%H%M%S")


def make_event_id(run_id: str, row: pd.Series) -> str:
    imo = int(row["imo"]) if pd.notna(row.get("imo")) else 0
    return (
        f"{run_id}_{imo}_{row.get('event', '')}_"
        f"{row.get('from_zone', '')}_{row.get('to_zone', '')}"
    )


def _empty(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=columns)


def _read_table(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        return _empty(columns)
    try:
        df = pd.read_parquet(path)
    except Exception:
        csv = path.with_suffix(".csv")
        if csv.exists():
            df = pd.read_csv(csv)
        else:
            return _empty(columns)
    for col in columns:
        if col not in df.columns:
            df[col] = pd.NA
    return df[columns]


def _write_table(path: Path, df: pd.DataFrame, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df[columns].copy() if not df.empty else _empty(columns)
    try:
        out.to_parquet(path, index=False)
    except ImportError:
        out.to_csv(path.with_suffix(".csv"), index=False)


def _append_rows(
    path: Path,
    new_rows: pd.DataFrame,
    columns: list[str],
    *,
    replace_run_ids: set[str] | None = None,
) -> None:
    existing = _read_table(path, columns)
    if replace_run_ids and not existing.empty and "run_id" in existing.columns:
        existing = existing.loc[~existing["run_id"].astype(str).isin(replace_run_ids)]
    if existing.empty:
        combined = new_rows.copy()
    elif new_rows.empty:
        combined = existing.copy()
    else:
        combined = pd.concat([existing, new_rows], ignore_index=True)
    _write_table(path, combined, columns)


def _snapshots_from_positions(
    positions: pd.DataFrame,
    *,
    run_id: str,
    as_of: pd.Timestamp,
    target_zone_id: str,
) -> pd.DataFrame:
    if positions is None or positions.empty:
        return _empty(SNAPSHOT_COLUMNS)

    df = positions.copy()
    df["imo"] = pd.to_numeric(df.get("imo"), errors="coerce")
    df = df.dropna(subset=["imo"])
    if df.empty:
        return _empty(SNAPSHOT_COLUMNS)

    df["_has_pos"] = df["latitude"].notna() & df["longitude"].notna()
    df = df.sort_values(["imo", "_has_pos"], ascending=[True, False])
    df = df.drop_duplicates(subset=["imo"], keep="first")

    def col(name: str, default=pd.NA):
        return df[name] if name in df.columns else default

    rows = pd.DataFrame(
        {
            "run_id": run_id,
            "as_of": as_of,
            "imo": df["imo"].astype("int64"),
            "vessel_name": col("vessel_name", ""),
            "zone_id": df["zone_id"].astype(str),
            "zone_name": df["zone_name"].astype(str),
            "latitude": pd.to_numeric(df["latitude"], errors="coerce"),
            "longitude": pd.to_numeric(df["longitude"], errors="coerce"),
            "heading": pd.to_numeric(col("heading"), errors="coerce"),
            "inside_target": df["zone_id"].astype(str).eq(target_zone_id),
            "vessel_type": col("vessel_type"),
            "cargo_group": col("cargo_group"),
            "cargo_product": col("cargo_product"),
            "loading_state": col("loading_state"),
            "volume_bbl": pd.to_numeric(col("volume_bbl"), errors="coerce"),
            "deadweight": pd.to_numeric(
                col("deadweight", col("dwt")), errors="coerce"
            ),
            "origin_country": col("origin_country"),
            "destination_country": col("destination_country"),
            "destination": col("destination"),
            "fleet": col("fleet"),
        }
    )
    return rows[SNAPSHOT_COLUMNS]


def _events_for_store(
    events: pd.DataFrame,
    *,
    run_id: str,
) -> pd.DataFrame:
    if events is None or events.empty:
        return _empty(EVENT_STORE_COLUMNS)

    df = events.copy()
    for col in EVENT_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    df["run_id"] = run_id
    df["event_id"] = [make_event_id(run_id, row) for _, row in df.iterrows()]
    return df[EVENT_STORE_COLUMNS]


def persist_run(
    settings: Settings,
    *,
    run_id: str,
    as_of: pd.Timestamp,
    source: SourceKind,
    positions: pd.DataFrame,
    events: pd.DataFrame,
    enriched: bool = False,
) -> None:
    """Append run metadata, vessel snapshot, and events (replace prior rows for run_id)."""
    settings.ensure_dirs()
    replace = {run_id}

    snapshots = _snapshots_from_positions(
        positions,
        run_id=run_id,
        as_of=as_of,
        target_zone_id=settings.target_zone_id,
    )
    event_rows = _events_for_store(events, run_id=run_id)

    run_row = pd.DataFrame(
        [
            {
                "run_id": run_id,
                "as_of": as_of,
                "source": source,
                "target_zone": settings.target_zone_id,
                "n_vessels": len(snapshots),
                "n_events": len(event_rows),
                "enriched": enriched,
                "created_at": pd.Timestamp(datetime.now(timezone.utc)),
            }
        ]
    )

    _append_rows(settings.runs_path, run_row, RUN_COLUMNS, replace_run_ids=replace)
    _append_rows(
        settings.snapshots_path,
        snapshots,
        SNAPSHOT_COLUMNS,
        replace_run_ids=replace,
    )
    _append_rows(
        settings.events_store_path,
        event_rows,
        EVENT_STORE_COLUMNS,
        replace_run_ids=replace,
    )

    write_latest_exports(settings, events=events, positions=positions)
    ensure_duckdb_views(settings)

    logger.info(
        "Stored run %s (%s vessels, %s events) → %s",
        run_id,
        len(snapshots),
        len(event_rows),
        settings.cache_dir.name,
    )


def write_latest_exports(
    settings: Settings,
    *,
    events: pd.DataFrame,
    positions: pd.DataFrame,
) -> None:
    """Desk-friendly CSVs that always reflect the most recent run."""
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    events_path = settings.output_dir / "events_latest.csv"
    inside_path = settings.output_dir / "inside_blockade_latest.csv"

    export_events = events if events is not None else _empty(list(EVENT_COLUMNS))
    export_events.to_csv(events_path, index=False)

    if positions is not None and not positions.empty and "zone_id" in positions.columns:
        inside = positions.loc[
            positions["zone_id"].astype(str).eq(settings.target_zone_id)
        ].copy()
    else:
        inside = pd.DataFrame()
    inside.to_csv(inside_path, index=False)


def list_runs(settings: Settings, *, limit: int = 50) -> pd.DataFrame:
    df = _read_table(settings.runs_path, RUN_COLUMNS)
    if df.empty:
        return df
    df = df.sort_values("as_of", ascending=False)
    return df.head(limit).reset_index(drop=True)


def load_snapshot(
    settings: Settings,
    *,
    run_id: str | None = None,
    as_of: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Load vessel snapshot rows for a run_id or exact as_of timestamp."""
    df = _read_table(settings.snapshots_path, SNAPSHOT_COLUMNS)
    if df.empty:
        return df

    if run_id:
        return df.loc[df["run_id"].astype(str).eq(run_id)].reset_index(drop=True)

    if as_of is not None:
        target = pd.Timestamp(as_of)
        runs = _read_table(settings.runs_path, RUN_COLUMNS)
        if runs.empty:
            return _empty(SNAPSHOT_COLUMNS)
        runs["_as_of"] = pd.to_datetime(runs["as_of"], utc=True)
        match = runs.loc[runs["_as_of"] == target]
        if match.empty:
            return _empty(SNAPSHOT_COLUMNS)
        rid = str(match.iloc[0]["run_id"])
        return df.loc[df["run_id"].astype(str).eq(rid)].reset_index(drop=True)

    return _empty(SNAPSHOT_COLUMNS)


def load_events(
    settings: Settings,
    *,
    run_id: str | None = None,
    since: pd.Timestamp | str | None = None,
    until: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    df = _read_table(settings.events_store_path, EVENT_STORE_COLUMNS)
    if df.empty:
        return df
    if run_id:
        df = df.loc[df["run_id"].astype(str).eq(run_id)]
    if since is not None:
        df = df.loc[pd.to_datetime(df["as_of"], utc=True) >= pd.Timestamp(since)]
    if until is not None:
        df = df.loc[pd.to_datetime(df["as_of"], utc=True) <= pd.Timestamp(until)]
    return df.reset_index(drop=True)


def ensure_duckdb_views(settings: Settings) -> Path | None:
    """Mirror parquet tables as DuckDB views (local SQL dev, Snowflake-shaped names)."""
    try:
        import duckdb
    except ImportError:
        logger.debug("duckdb not installed — skipping view refresh")
        return None

    settings.ensure_dirs()
    con = duckdb.connect(str(settings.db_path))
    try:
        bindings = [
            ("runs", settings.runs_path, RUN_COLUMNS),
            ("vessel_snapshots", settings.snapshots_path, SNAPSHOT_COLUMNS),
            ("zone_events", settings.events_store_path, EVENT_STORE_COLUMNS),
        ]
        for view_name, path, columns in bindings:
            if path.exists():
                con.execute(
                    f"CREATE OR REPLACE VIEW {view_name} AS "
                    f"SELECT * FROM read_parquet('{path.as_posix()}')"
                )
            else:
                cols_sql = ", ".join(f"NULL AS {c}" for c in columns)
                con.execute(
                    f"CREATE OR REPLACE VIEW {view_name} AS "
                    f"SELECT {cols_sql} WHERE false"
                )
    finally:
        con.close()
    return settings.db_path
