"""
Compare a fresh Bloomberg pull to the last saved zone_state (real ENTER/LEAVE/DARK).

Usage (from vessel_crossing root, Coding\\.venv; B-PIPE by default):

  # 1) Ensure you already have zone_state from an earlier run (do NOT --reset-state)
  python -m polygon_tracker.run --bloomberg --enrich

  # 2) Hours later — pull again without resetting state:
  python -m polygon_tracker.compare_snapshots

Or pass an older enriched CSV as the \"previous\" baseline:

  python -m polygon_tracker.compare_snapshots --previous-csv polygon_tracker/output/enriched_YYYYMMDD_HHMMSS.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from polygon_tracker.assign import assign_zones_to_frame
from polygon_tracker.config import Settings
from polygon_tracker.enrich import classify_cargo_group, enrich_positions
from polygon_tracker.events import diff_zone_state, filter_actionable
from polygon_tracker.fetch_bbg import fetch_tanker_snapshot
from polygon_tracker.state import load_state, snapshot_to_state, save_state
from polygon_tracker.store import make_run_id, persist_run

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("polygon_tracker.compare")


def _backfill_cargo_group(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "cargo_product" not in out.columns:
        for c in ("cargo_product_y", "cargo_product_x", "bbg_cargo_product"):
            if c in out.columns:
                out["cargo_product"] = out[c]
                break
    out["cargo_group"] = [
        classify_cargo_group(
            r.get("cargo_product"),
            bbg_cargo_product=r.get("bbg_cargo_product"),
            loading_state=r.get("loading_state"),
            volume_bbl=r.get("volume_bbl"),
        )
        for _, r in out.iterrows()
    ]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fresh BBG pull vs previous state — real movement events"
    )
    parser.add_argument(
        "--previous-csv",
        type=Path,
        help="Optional enriched_*.csv to use as previous baseline instead of zone_state.parquet",
    )
    parser.add_argument(
        "--no-enrich",
        action="store_true",
        help="Skip Kpler enrich on the new pull (faster geography-only test)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Diff only; do not overwrite zone_state.parquet",
    )
    parser.add_argument(
        "--bbg-local",
        action="store_true",
        help="Use desktop Bloomberg Terminal instead of B-PIPE server (default: server)",
    )
    args = parser.parse_args(argv)

    settings = Settings()
    if args.bbg_local:
        settings.bbg_on_server = False
    settings.ensure_dirs()
    as_of = pd.Timestamp(datetime.now(timezone.utc))

    logger.info("Pulling Bloomberg tanker snapshot…")
    positions = fetch_tanker_snapshot(settings)
    if positions.empty:
        logger.error("Empty Bloomberg snapshot")
        return 1
    logger.info("BBG rows: %s", len(positions))

    assigned = assign_zones_to_frame(positions, settings.zones_path)
    if args.no_enrich:
        current_pos = assigned
    else:
        current_pos = enrich_positions(assigned, settings, refresh=False)

    current_pos = _backfill_cargo_group(current_pos)
    print("\nCurrent zone mix:")
    print(current_pos["zone_id"].value_counts(dropna=False).to_string())

    current = snapshot_to_state(
        current_pos, target_zone_id=settings.target_zone_id, as_of=as_of
    )

    if args.previous_csv:
        prev_raw = pd.read_csv(args.previous_csv)
        prev_raw = assign_zones_to_frame(prev_raw, settings.zones_path)
        prev_raw = _backfill_cargo_group(prev_raw)
        previous = snapshot_to_state(
            prev_raw,
            target_zone_id=settings.target_zone_id,
            as_of=pd.Timestamp.utcnow(),
        )
        logger.info("Previous baseline from %s (%s rows)", args.previous_csv.name, len(previous))
    else:
        previous = load_state(settings.state_path)
        if previous.empty:
            logger.error(
                "No previous zone_state at %s. Run once with:\n"
                "  python -m polygon_tracker.run --bloomberg --enrich\n"
                "then wait and re-run this compare (without --reset-state).",
                settings.state_path,
            )
            return 1
        logger.info("Previous baseline from zone_state (%s rows)", len(previous))
        if "as_of" in previous.columns and previous["as_of"].notna().any():
            logger.info("Previous as_of sample: %s", previous["as_of"].iloc[0])

    events = filter_actionable(
        diff_zone_state(
            current,
            previous,
            target_zone_id=settings.target_zone_id,
            as_of=as_of,
        )
    )

    stamp = as_of.strftime("%Y%m%d_%H%M%S")
    out_events = settings.output_dir / f"compare_events_{stamp}.csv"
    out_enriched = settings.output_dir / f"enriched_{stamp}.csv"
    events.to_csv(out_events, index=False)
    current_pos.to_csv(out_enriched, index=False)

    print("\nActionable events:", len(events))
    if not events.empty:
        print(events["event"].value_counts().to_string())
        if "outbound_direction" in events.columns:
            leave = events.loc[events["event"].eq("LEAVE")]
            if not leave.empty:
                print("\nLEAVE by direction / cargo_group:")
                print(
                    leave.groupby(
                        ["outbound_direction", "cargo_group"], dropna=False
                    )
                    .size()
                    .rename("n")
                    .to_string()
                )
        show = [
            c
            for c in (
                "imo",
                "vessel_name",
                "event",
                "from_zone",
                "to_zone",
                "outbound_direction",
                "cargo_group",
                "cargo_product",
                "loading_state",
                "detail",
            )
            if c in events.columns
        ]
        print("\n" + events[show].head(30).to_string(index=False))
    else:
        print(
            "No ENTER/LEAVE/DARK events — positions may be unchanged, "
            "or the fleet did not cross zone boundaries in this window."
        )

    print(f"\nWrote {out_events.name} and {out_enriched.name}")

    run_id = make_run_id(as_of)
    persist_run(
        settings,
        run_id=run_id,
        as_of=as_of,
        source="bloomberg_compare",
        positions=current_pos,
        events=events,
        enriched=not args.no_enrich,
    )

    if args.dry_run:
        logger.info("Dry-run: zone_state not updated")
    else:
        save_state(current, settings.state_path)
        logger.info("Updated %s", settings.state_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
