"""Load + enrich SoH crossings and build a period window."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from kpler_vs_soh.crossings import print_class_resolution_summary
from kpler_vs_soh.util import attach_hull_class, infer_cargo
from paths import BASE, OUTPUT

CROSSING_PATH = BASE / "soh_crossing_hist.xlsx"
AFRA_PATH = BASE / "afra_scale_mapping.xlsx"
OFAC_IRAN_PATH = BASE / "ofac_iran_vessels_history.csv"
OFAC_SDN_PATH = BASE / "ofac_sdn_vessels_2026-07-13.csv"
SNAPSHOT_DIR = BASE / "crossing_snapshots"

DEFAULT_START = date(2026, 6, 17)


def parse_dmy(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, dayfirst=True, errors="coerce")


def to_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def normalize_imo(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("Int64")


@dataclass
class PeriodContext:
    crossings: pd.DataFrame
    period: pd.DataFrame
    exited: pd.DataFrame
    entered: pd.DataFrame
    crude_exits: pd.DataFrame
    start_date: date
    end: date
    as_of: date
    data_min: date
    data_max: date
    period_label: str
    base: Path = field(default_factory=lambda: BASE)
    output: Path = field(default_factory=lambda: OUTPUT)


def load_enriched_crossings(
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    as_of: date | None = None,
    crossing_path: Path | None = None,
    quiet: bool = False,
) -> PeriodContext:
    """Full morning data prep: Excel + AFRA + OFAC + cargo/volume + period slice."""
    start_date = start_date or DEFAULT_START
    xlsx = crossing_path or CROSSING_PATH

    raw = pd.read_excel(xlsx, sheet_name="SoH Crossing")
    afra = pd.read_excel(AFRA_PATH)
    ofac_iran = pd.read_csv(OFAC_IRAN_PATH)
    ofac_sdn = pd.read_csv(OFAC_SDN_PATH)

    crossings = raw.copy()
    crossings["Crossing Date"] = parse_dmy(crossings["Crossing Date"])
    crossings["IMO"] = pd.to_numeric(crossings["IMO"], errors="coerce").astype("Int64")
    crossings["Quantity"] = to_number(crossings["Quantity"]).fillna(0.0)
    crossings["Deadweight"] = to_number(crossings["Deadweight"])
    crossings["dwt_kdwt"] = crossings["Deadweight"] / 1000.0

    crossings = attach_hull_class(crossings, afra)
    if not quiet:
        print_class_resolution_summary(crossings)

    cargo_info = crossings.apply(infer_cargo, axis=1, result_type="expand")
    cargo_info.columns = ["cargo_group", "cargo_source"]
    crossings = pd.concat([crossings, cargo_info], axis=1)

    volume_groups = {"crude", "likely_crude", "products"}
    crossings["volume_bbl"] = np.where(
        crossings["cargo_group"].isin(volume_groups),
        crossings["Quantity"],
        0.0,
    )

    iran_imos = set(normalize_imo(ofac_iran["imo"]).dropna().astype(int))
    sdn_imos = set(normalize_imo(ofac_sdn["imo"]).dropna().astype(int))
    crossings["sanctioned_iran"] = crossings["IMO"].isin(iran_imos)
    crossings["sanctioned_sdn"] = crossings["IMO"].isin(sdn_imos)
    crossings["sanctioned_any"] = crossings["sanctioned_iran"] | crossings["sanctioned_sdn"]
    crossings["is_dark_route"] = crossings["Crossing Type"].eq("Dark/Unknown Route")
    crossings["is_dark_fleet"] = crossings["sanctioned_any"]
    crossings["fleet"] = np.where(crossings["is_dark_fleet"], "dark fleet", "clean fleet")

    data_max = crossings["Crossing Date"].max().date()
    data_min = crossings["Crossing Date"].min().date()
    end = end_date or (data_max + timedelta(days=1))
    as_of_d = as_of or end

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    period = crossings.loc[
        (crossings["Crossing Date"] >= start_ts) & (crossings["Crossing Date"] <= end_ts)
    ].copy()
    exited = period[period["Direction"] == "Exited MEG"].sort_values("Crossing Date")
    entered = period[period["Direction"] == "Entered MEG"].sort_values("Crossing Date")
    crude_exits = exited[exited["cargo_group"].isin(["crude", "likely_crude"])]

    if not quiet:
        print(
            f"Rows: {len(crossings):,} | window {start_date} → {end} | "
            f"period events {len(period):,}"
        )

    return PeriodContext(
        crossings=crossings,
        period=period,
        exited=exited,
        entered=entered,
        crude_exits=crude_exits,
        start_date=start_date,
        end=end,
        as_of=as_of_d,
        data_min=data_min,
        data_max=data_max,
        period_label=f"{start_date} → {end}",
    )
