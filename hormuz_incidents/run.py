"""
Refresh IMO Middle East / Hormuz incident CSVs (no notebook).

From vessel_crossing root (Coding\\.venv active):

  python -m hormuz_incidents.run
  python -m hormuz_incidents.run --out hormuz_incidents/output

Scheduled job example (same pattern as port_loading_gaps email):

  Program:   Coding\\.venv\\Scripts\\python.exe
  Arguments: -m hormuz_incidents.run
  Start in:  Coding\\vessel_crossing
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hormuz_incidents import config as cfg
from hormuz_incidents.analyze import build_aggregates, persist_outputs
from hormuz_incidents.fetch import fetch_incidents

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("hormuz_incidents")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fetch IMO ME incidents and write CSVs")
    p.add_argument(
        "--url",
        default=None,
        help="Override IMO page URL (default: config.IMO_URL)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"Output directory (default: {cfg.OUT_DIR})",
    )
    args = p.parse_args(argv)

    df, meta = fetch_incidents(args.url)
    aggs = build_aggregates(df, meta)
    out = persist_outputs(df, aggs, meta, out_dir=args.out)

    logger.info(
        "Wrote %s rows -> %s (page count=%s, as_at=%s)",
        len(df),
        out,
        meta.get("page_incident_count"),
        meta.get("as_at_date"),
    )
    repeats = aggs["repeat_vessels"]
    if not repeats.empty:
        logger.info(
            "Repeat vessels: %s",
            ", ".join(
                f"{r.ship_name} x{r.incidents}" for r in repeats.itertuples(index=False)
            ),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
