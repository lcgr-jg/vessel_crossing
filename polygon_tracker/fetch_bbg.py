"""Bloomberg comdty:ship BSRCH — delegates to desk_core when installed."""

from __future__ import annotations

import logging
from typing import Iterable

import pandas as pd

logger = logging.getLogger(__name__)


def fetch_tanker_snapshot(
    settings=None,
    *,
    vessel_types: Iterable[str] | None = None,
    on_server: bool | None = None,
):
    """
    One Bloomberg ship snapshot for configured tanker types.

    Default: B-PIPE server (``settings.bbg_on_server=True``). Set ``--bbg-local`` or
    ``BBG_ON_SERVER=false`` for desktop Terminal.
    """
    from polygon_tracker.config import Settings

    settings = settings or Settings()
    types = list(vessel_types or settings.vessel_types)
    use_server = settings.bbg_on_server if on_server is None else on_server

    try:
        from desk_core.bloomberg.ships import TankerSnapshotConfig, fetch_tanker_snapshot as _fetch

        cfg = TankerSnapshotConfig(
            vessel_types=types,
            operational_status=settings.operational_status,
            ship_output_fields=settings.ship_output_fields,
        )
        logger.info(
            "Bloomberg BSRCH via %s",
            "B-PIPE" if use_server else "desktop Terminal",
        )
        return _fetch(cfg, on_server=use_server)
    except ImportError as exc:
        raise ImportError(
            "desk_core is required for Bloomberg ship snapshots. "
            "From Coding/: pip install -e desk_core"
        ) from exc


def load_positions_csv(path) -> pd.DataFrame:
    """Load a CSV with at least imo, latitude, longitude (optional vessel_name)."""
    df = pd.read_csv(path, comment="#")
    rename = {c: c.strip().lower().replace(" ", "_") for c in df.columns}
    df = df.rename(columns=rename)
    required = {"imo", "latitude", "longitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    df["imo"] = pd.to_numeric(df["imo"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    if "vessel_name" not in df.columns:
        df["vessel_name"] = ""
    return df
