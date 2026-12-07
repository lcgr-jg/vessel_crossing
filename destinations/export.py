"""Write the rolling long CSV for Tableau / sharing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from destinations.config import OUTPUT_DIR, long_csv_path

# Stable column order for Tableau (one row per loading in the window).
LONG_COLUMNS = [
    "window_start",
    "window_end",
    "origin_preset",
    "origin_label",
    "product_key",
    "date_axis",
    "load_ts",
    "exit_ts",
    "discharge_ts",
    "axis_ts",
    "imo",
    "vessel_name",
    "origin_terminal",
    "origin_country",
    "grade",
    "grade_for_matrix",
    "product",
    "volume_bbl",
    "status",
    "realization",
    "dest_country",
    "dest_for_matrix",
    "dest_location",
    "dest_country_raw",
    "dest_is_hub",
    "is_unknown_dest",
    "dest_status_detail",
    "dest_confidence",
    "dest_source",
    "sts_role",
    "sts_counterparty_imo",
    "sts_counterparty_name",
    "sts_zone",
    "sts_ts",
    "sts_drop",
    "dest_at_load",
]


def flows_to_long(flows: pd.DataFrame) -> pd.DataFrame:
    """Select / rename columns for the rolling extract."""
    if flows is None or flows.empty:
        return pd.DataFrame(columns=LONG_COLUMNS)
    out = flows.copy()
    if "axis_ts" not in out.columns and "_axis_ts" in out.columns:
        out["axis_ts"] = out["_axis_ts"]
    cols = [c for c in LONG_COLUMNS if c in out.columns]
    missing = [c for c in LONG_COLUMNS if c not in out.columns]
    for c in missing:
        out[c] = pd.NA
    return out[LONG_COLUMNS].copy()


def write_long_csv(flows: pd.DataFrame, path: Path | None = None) -> Path:
    """
    Overwrite the rolling ``destination_flows_long.csv``.

    Returns the path written (share this file with Tableau).
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = path or long_csv_path()
    long_df = flows_to_long(flows)
    long_df.to_csv(path, index=False)
    return path
