"""
Run one polygon_tracker cycle: positions → zone assign → Kpler enrich → ENTER/LEAVE.

Examples (from vessel_crossing root, Coding\\.venv active):

  python -m polygon_tracker.run --csv polygon_tracker/sample_positions.csv --reset-state
  python -m polygon_tracker.run --csv polygon_tracker/sample_positions.csv --enrich
  python -m polygon_tracker.run --bloomberg --enrich --reset-state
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
from polygon_tracker.enrich import enrich_events, enrich_positions
from polygon_tracker.events import diff_zone_state, filter_actionable
from polygon_tracker.fetch_bbg import fetch_tanker_snapshot, load_positions_csv
from polygon_tracker.state import load_state, save_state, snapshot_to_state
from polygon_tracker.store import SourceKind, make_run_id, persist_run

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("polygon_tracker")


def run_cycle(
    settings: Settings,
    positions: pd.DataFrame,
    *,
    enrich: bool = False,
    refresh_kpler: bool = False,
    keep_still_inside: bool = False,
    reset_state: bool = False,
    source: SourceKind = "unknown",
    persist: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Returns ``(assigned, enriched, events, actionable)``.

    ``enriched`` equals ``assigned`` when *enrich* is False.
    """
    settings.ensure_dirs()
    as_of = pd.Timestamp(datetime.now(timezone.utc))

    assigned = assign_zones_to_frame(positions, settings.zones_path)
    if enrich:
        enriched = enrich_positions(assigned, settings, refresh=refresh_kpler)
    else:
        enriched = assigned

    current = snapshot_to_state(
        enriched, target_zone_id=settings.target_zone_id, as_of=as_of
    )
    previous = None if reset_state else load_state(settings.state_path)
    events = diff_zone_state(
        current,
        previous,
        target_zone_id=settings.target_zone_id,
        as_of=as_of,
    )
    if enrich:
        events = enrich_events(events, enriched)
    actionable = events if keep_still_inside else filter_actionable(events)

    save_state(current, settings.state_path)

    run_id = make_run_id(as_of)
    if persist:
        persist_run(
            settings,
            run_id=run_id,
            as_of=as_of,
            source=source,
            positions=enriched,
            events=actionable,
            enriched=enrich,
        )

    stamp = run_id
    inside = enriched.loc[enriched["zone_id"].astype(str).eq(settings.target_zone_id)].copy()
    inside_path = settings.output_dir / f"inside_{stamp}.csv"
    events_path = settings.output_dir / f"events_{stamp}.csv"
    enriched_path = settings.output_dir / f"enriched_{stamp}.csv"
    inside.to_csv(inside_path, index=False)
    actionable.to_csv(events_path, index=False)
    if enrich:
        enriched.to_csv(enriched_path, index=False)
        logger.info("Enriched snapshot → %s", enriched_path.name)
    logger.info(
        "Inside %s: %s vessels → %s",
        settings.target_zone_id,
        len(inside),
        inside_path.name,
    )
    logger.info("Actionable events: %s → %s", len(actionable), events_path.name)
    return assigned, enriched, events, actionable


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="US blockade polygon enter/leave tracker")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--bloomberg", action="store_true", help="Pull live BBG tanker snapshot")
    src.add_argument("--csv", type=Path, help="Positions CSV (imo,latitude,longitude[,vessel_name])")
    parser.add_argument("--enrich", action="store_true", help="Join Kpler Liquids + OFAC on IMO")
    parser.add_argument(
        "--refresh-kpler",
        action="store_true",
        help="Bypass Kpler parquet cache",
    )
    parser.add_argument("--reset-state", action="store_true", help="Ignore previous zone state")
    parser.add_argument(
        "--keep-still-inside",
        action="store_true",
        help="Include STILL_INSIDE rows in the events CSV",
    )
    parser.add_argument(
        "--vessel-type",
        action="append",
        dest="vessel_types",
        help="BBG VESSEL_TYPE override (repeatable)",
    )
    parser.add_argument(
        "--bbg-local",
        action="store_true",
        help="Use desktop Bloomberg Terminal instead of B-PIPE server (default: server)",
    )
    args = parser.parse_args(argv)

    settings = Settings()
    if args.vessel_types:
        settings.vessel_types = list(args.vessel_types)
    if args.bloomberg and args.bbg_local:
        settings.bbg_on_server = False

    if args.csv:
        positions = load_positions_csv(args.csv)
        logger.info("Loaded %s rows from %s", len(positions), args.csv)
    else:
        positions = fetch_tanker_snapshot(settings)
        logger.info("Bloomberg snapshot rows: %s", len(positions))
        if positions.empty:
            logger.error(
                "Empty Bloomberg snapshot — check B-PIPE / network or vessel_type labels "
                "(use --bbg-local if Terminal is intended)"
            )
            return 1
        snap_path = settings.cache_dir / f"bbg_snap_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.csv"
        positions.to_csv(snap_path, index=False)
        logger.info("Cached snapshot → %s", snap_path)

    source = "bloomberg" if args.bloomberg else "csv"
    _, _, _, actionable = run_cycle(
        settings,
        positions,
        enrich=args.enrich,
        refresh_kpler=args.refresh_kpler,
        keep_still_inside=args.keep_still_inside,
        reset_state=args.reset_state,
        source=source,
    )
    if not actionable.empty:
        show = [
            c
            for c in (
                "as_of",
                "imo",
                "vessel_name",
                "event",
                "from_zone",
                "to_zone",
                "outbound_direction",
                "cargo_group",
                "cargo_product",
                "loading_state",
                "volume_bbl",
                "origin_country",
                "destination_country",
                "fleet",
                "detail",
            )
            if c in actionable.columns
        ]
        print(actionable[show].to_string(index=False))
    else:
        print("No actionable events this cycle.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
