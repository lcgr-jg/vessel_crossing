"""Snapshot / backfill table for the morning Word 'Retroactively added' block."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from IPython.display import display

from paths import BASE, OUTPUT
from soh_morning.crossings import PeriodContext, SNAPSHOT_DIR, parse_dmy

BACKFILL_CSV = BASE / "backfilled.csv"

SHOW_COLS = [
    "Vessel Name",
    "IMO",
    "Vessel Classification",
    "Flag Name",
    "Direction",
    "Crossing Date",
    "Crossing Type",
    "Loading State",
    "Cargo Type",
    "Quantity",
    "Last Cargo Country",
    "Next Port Country",
    "fleet",
]


def show_retro_adds(ctx: PeriodContext | None = None) -> pd.DataFrame:
    """
    Show vessels retroactively added vs the previous crossing snapshot.

    Prefers `backfilled.csv` written by soh_crossing_analysis §3b when present;
    otherwise diffs the two newest archives under crossing_snapshots/.
    """
    df = pd.DataFrame()
    if BACKFILL_CSV.is_file():
        df = pd.read_csv(BACKFILL_CSV)
        print(f"Retro adds from {BACKFILL_CSV.name} ({len(df)} rows)")
    else:
        snaps = sorted(SNAPSHOT_DIR.glob("soh_crossing_*")) if SNAPSHOT_DIR.is_dir() else []
        snaps = [p for p in snaps if p.suffix.lower() in {".parquet", ".pkl"}]
        if len(snaps) >= 2 and ctx is not None:
            prev_path, curr_path = snaps[-2], snaps[-1]
            prev = (
                pd.read_parquet(prev_path)
                if prev_path.suffix.lower() == ".parquet"
                else pd.read_pickle(prev_path)
            )
            key = ["IMO", "Crossing Date", "Direction"]
            # Crossing dates are DMY strings (same as soh_crossing_hist / backfilled.csv)
            for frame in (prev, ctx.crossings):
                frame["Crossing Date"] = parse_dmy(frame["Crossing Date"])
            prev_keys = prev.drop_duplicates(key).set_index(key).index
            cur = ctx.crossings.drop_duplicates(key)
            cur_idx = cur.set_index(key).index
            added = cur.loc[~cur_idx.isin(prev_keys)].copy()
            prev_max = prev["Crossing Date"].max()
            df = added.loc[added["Crossing Date"] <= prev_max].copy()
            print(
                f"Retro adds from snapshot diff {prev_path.name} → {curr_path.name} "
                f"({len(df)} backfill rows)"
            )
        else:
            print(
                "No backfilled.csv and fewer than 2 crossing_snapshots — "
                "run soh_crossing_analysis §3b once to archive/diff."
            )
            return df

    if df.empty:
        print("No retroactive adds in this drop.")
        return df

    cols = [c for c in SHOW_COLS if c in df.columns]
    show = df[cols].copy() if cols else df
    if "Crossing Date" in show.columns:
        show["Crossing Date"] = parse_dmy(show["Crossing Date"])
        show = show.sort_values("Crossing Date", ascending=False)
    display(show)
    return show
