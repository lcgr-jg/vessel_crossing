"""Aggregations and CSV persistence for Hormuz / ME incidents."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from hormuz_incidents import config as cfg


def _week_start(ts: pd.Timestamp) -> pd.Timestamp:
    """Monday start of the Sun-ending week containing *ts* (matches W-SUN periods)."""
    return pd.Timestamp(ts).to_period("W-SUN").start_time


def by_week(df: pd.DataFrame, as_of: date | None = None) -> pd.DataFrame:
    """
    Weekly totals. Always includes the *as_of* calendar week (even at 0 incidents)
    and flags it ``is_partial=True`` until that week has fully ended.
    """
    today = pd.Timestamp(as_of or date.today()).normalize()
    cols = [
        "week_start",
        "incidents",
        "fatalities",
        "injured",
        "missing",
        "is_partial",
    ]
    if df.empty or df["date"].isna().all():
        # Still emit the current week shell so charts can show an in-progress bar
        cur = _week_start(today)
        return pd.DataFrame(
            [
                {
                    "week_start": cur,
                    "incidents": 0,
                    "fatalities": 0,
                    "injured": 0,
                    "missing": 0,
                    "is_partial": True,
                }
            ],
            columns=cols,
        )

    tmp = df.dropna(subset=["date"]).copy()
    # Monday-start ISO week for stable bars
    tmp["week_start"] = tmp["date"].map(_week_start)
    g = (
        tmp.groupby("week_start", as_index=False)
        .agg(
            incidents=("ship_name", "size"),
            fatalities=("fatalities", "sum"),
            injured=("injured", "sum"),
            missing=("missing", "sum"),
        )
        .sort_values("week_start")
    )

    # Keep the open week visible even before its first strike lands
    current_week = _week_start(today)
    if current_week not in set(g["week_start"]):
        g = pd.concat(
            [
                g,
                pd.DataFrame(
                    [
                        {
                            "week_start": current_week,
                            "incidents": 0,
                            "fatalities": 0,
                            "injured": 0,
                            "missing": 0,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        ).sort_values("week_start")

    week_end = g["week_start"] + pd.Timedelta(days=6)
    g["is_partial"] = week_end >= today
    return g.reset_index(drop=True)


def by_month(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or df["date"].isna().all():
        return pd.DataFrame(columns=["month", "incidents", "fatalities", "injured"])
    tmp = df.dropna(subset=["date"]).copy()
    tmp["month"] = tmp["date"].dt.to_period("M").astype(str)
    return (
        tmp.groupby("month", as_index=False)
        .agg(
            incidents=("ship_name", "size"),
            fatalities=("fatalities", "sum"),
            injured=("injured", "sum"),
            missing=("missing", "sum"),
            pollution_events=("pollution", lambda s: (s == "yes").sum()),
            abandoned=("abandoned", "sum"),
        )
        .sort_values("month")
    )


def by_region(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["region", "incidents", "fatalities", "injured"])
    return (
        df.groupby("region", as_index=False)
        .agg(
            incidents=("ship_name", "size"),
            fatalities=("fatalities", "sum"),
            injured=("injured", "sum"),
            missing=("missing", "sum"),
            pollution_events=("pollution", lambda s: (s == "yes").sum()),
            abandoned=("abandoned", "sum"),
        )
        .sort_values("incidents", ascending=False)
    )


def repeat_vessels(df: pd.DataFrame) -> pd.DataFrame:
    """Vessels appearing more than once (prefer IMO key, else ship name)."""
    if df.empty:
        return pd.DataFrame(
            columns=["key", "ship_name", "imo", "incidents", "first_date", "last_date", "dates"]
        )

    work = df.copy()
    work["key"] = work["imo"].fillna(work["ship_name"].str.upper())
    counts = work.groupby("key").size()
    multi = counts[counts > 1].index
    if len(multi) == 0:
        return pd.DataFrame(
            columns=["key", "ship_name", "imo", "incidents", "first_date", "last_date", "dates"]
        )

    rows = []
    for key, grp in work[work["key"].isin(multi)].groupby("key"):
        dates = sorted(d.date() for d in grp["date"].dropna())
        rows.append(
            {
                "key": key,
                "ship_name": grp["ship_name"].iloc[0],
                "imo": grp["imo"].dropna().iloc[0] if grp["imo"].notna().any() else None,
                "incidents": len(grp),
                "first_date": dates[0] if dates else None,
                "last_date": dates[-1] if dates else None,
                "dates": "; ".join(str(d) for d in dates),
                "locations": "; ".join(grp["location"].astype(str)),
                "fatalities": int(grp["fatalities"].sum()),
                "injured": int(grp["injured"].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["incidents", "last_date"], ascending=[False, False]
    ).reset_index(drop=True)


def impact_summary(df: pd.DataFrame, meta: dict[str, Any] | None = None) -> pd.DataFrame:
    meta = meta or {}
    parsed_fatalities = int(df["fatalities"].sum()) if not df.empty else 0
    rows = [
        ("incidents_parsed", len(df)),
        ("page_incident_count", meta.get("page_incident_count")),
        ("unique_vessels", df["imo"].nunique(dropna=True) if not df.empty else 0),
        ("repeat_vessel_keys", len(repeat_vessels(df))),
        ("fatalities_parsed", parsed_fatalities),
        ("page_fatalities", meta.get("page_fatalities")),
        ("injured_parsed", int(df["injured"].sum()) if not df.empty else 0),
        ("missing_parsed", int(df["missing"].sum()) if not df.empty else 0),
        ("pollution_yes", int((df["pollution"] == "yes").sum()) if not df.empty else 0),
        ("pollution_unconfirmed", int((df["pollution"] == "unconfirmed").sum()) if not df.empty else 0),
        ("abandoned", int(df["abandoned"].sum()) if not df.empty else 0),
        ("sunk", int(df["sunk"].sum()) if not df.empty else 0),
        ("detained", int(df["detained"].sum()) if not df.empty else 0),
        ("seized", int(df["seized"].sum()) if not df.empty else 0),
        ("fire", int(df["fire"].sum()) if not df.empty else 0),
        ("as_at_date", str(meta.get("as_at_date") or "")),
        ("fetched_at", meta.get("fetched_at")),
        ("source_url", meta.get("source_url") or cfg.IMO_URL),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def build_aggregates(
    df: pd.DataFrame, meta: dict[str, Any] | None = None
) -> dict[str, pd.DataFrame]:
    return {
        "by_week": by_week(df),
        "by_month": by_month(df),
        "by_region": by_region(df),
        "repeat_vessels": repeat_vessels(df),
        "impact_summary": impact_summary(df, meta),
    }


def persist_outputs(
    df: pd.DataFrame,
    aggregates: dict[str, pd.DataFrame],
    meta: dict[str, Any],
    out_dir: Path | None = None,
) -> Path:
    """Write CSVs + last_run.json; return output directory."""
    out = Path(out_dir or cfg.OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    # Dates as ISO strings for CSV stability
    incidents = df.copy()
    if "date" in incidents.columns:
        incidents["date"] = incidents["date"].dt.strftime("%Y-%m-%d")

    incidents.to_csv(out / cfg.INCIDENTS_CSV, index=False)
    aggregates["by_week"].to_csv(out / cfg.BY_WEEK_CSV, index=False)
    aggregates["by_month"].to_csv(out / cfg.BY_MONTH_CSV, index=False)
    aggregates["by_region"].to_csv(out / cfg.BY_REGION_CSV, index=False)
    aggregates["repeat_vessels"].to_csv(out / cfg.REPEAT_VESSELS_CSV, index=False)
    aggregates["impact_summary"].to_csv(out / cfg.IMPACT_SUMMARY_CSV, index=False)

    serializable = {
        k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in meta.items()
    }
    (out / cfg.META_JSON).write_text(
        json.dumps(serializable, indent=2), encoding="utf-8"
    )
    return out
