"""
Optional / stale-aware morning deps for soh_desk.

- ENSURE_GOO: refresh goo_sts artifacts via goo_sts.run_goo_refresh (not the notebook)
- ENSURE_POLYGON: bloomberg+enrich CLI + outbound daily CSV export

Failures warn and return False so the desk can still render what it has.
"""
from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from paths import BASE, OUTPUT

CROSSING_XLSX = BASE / "soh_crossing_hist.xlsx"
GOO_UNACCOUNTED_TS = OUTPUT / "goo_sts_unaccounted_hormuz_ts.csv"
OUTBOUND_DAILY = BASE / "polygon_tracker" / "output" / "outbound_daily_latest.csv"
ZONE_EVENTS = BASE / "polygon_tracker" / "cache" / "zone_events.parquet"


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _fmt_mtime(path: Path) -> str:
    m = _mtime(path)
    if m is None:
        return "missing"
    return datetime.fromtimestamp(m, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def goo_is_stale(*, vs_crossing: bool = True) -> bool:
    """True if unaccounted STS CSV is missing or older than the crossing tape."""
    goo_m = _mtime(GOO_UNACCOUNTED_TS)
    if goo_m is None:
        return True
    if not vs_crossing:
        return False
    x_m = _mtime(CROSSING_XLSX)
    if x_m is None:
        return False
    return goo_m < x_m


def polygon_is_stale(*, max_age_hours: float = 18.0) -> bool:
    """True if outbound daily missing, or zone_events older than max_age_hours."""
    if _mtime(OUTBOUND_DAILY) is None and _mtime(ZONE_EVENTS) is None:
        return True
    # Prefer freshness of the event store (source of truth for the panel).
    src = ZONE_EVENTS if ZONE_EVENTS.is_file() else OUTBOUND_DAILY
    m = _mtime(src)
    if m is None:
        return True
    age_h = (datetime.now(tz=timezone.utc).timestamp() - m) / 3600.0
    return age_h > max_age_hours


def ensure_goo(*, force: bool = False, refresh_kpler: bool | None = None) -> bool:
    """
    Refresh goo_sts unaccounted CSVs when stale (or force=True).

    Uses goo_sts.run_goo_refresh (shared Kpler caches) — not the full notebook.
    ``refresh_kpler`` defaults to True when force/stale so STS catches new days;
    pass False to reuse parquet caches only.

    Returns True on success / already fresh; False on failure (desk should continue).
    """
    if not force and not goo_is_stale():
        print(f"ENSURE_GOO: skip (fresh)  {GOO_UNACCOUNTED_TS.name}={_fmt_mtime(GOO_UNACCOUNTED_TS)}")
        return True

    hit_api = True if refresh_kpler is None else refresh_kpler
    print(
        f"ENSURE_GOO: goo_sts.run_goo_refresh(refresh_kpler={hit_api}) "
        f"(crossing={_fmt_mtime(CROSSING_XLSX)}, goo={_fmt_mtime(GOO_UNACCOUNTED_TS)}) …",
        flush=True,
    )
    try:
        from goo_sts import run_goo_refresh

        run_goo_refresh(refresh_kpler=hit_api, quiet=False)
    except Exception as exc:  # noqa: BLE001
        print(f"ENSURE_GOO: FAIL — {exc}", flush=True)
        return False

    ok = GOO_UNACCOUNTED_TS.is_file()
    print(
        f"ENSURE_GOO: {'OK' if ok else 'WARN — refresh finished but CSV missing'} "
        f"({_fmt_mtime(GOO_UNACCOUNTED_TS)})",
        flush=True,
    )
    return ok


def ensure_polygon(
    *,
    force: bool = False,
    max_age_hours: float = 18.0,
    run_bloomberg: bool = True,
    export_outbound: bool = True,
) -> bool:
    """
    Optionally pull BBG+enrich, then export outbound_daily_latest.csv.

    Returns True if outbound daily exists afterward (even if BBG pull failed
    but prior cache was enough to export).
    """
    stale = force or polygon_is_stale(max_age_hours=max_age_hours)
    need_outbound_csv = export_outbound and _mtime(OUTBOUND_DAILY) is None

    if not stale and not need_outbound_csv:
        print(
            f"ENSURE_POLYGON: skip (fresh)  zone_events={_fmt_mtime(ZONE_EVENTS)} "
            f"outbound={_fmt_mtime(OUTBOUND_DAILY)}"
        )
        return True

    py = sys.executable
    # BBG pull only when the event store itself is stale (not merely missing CSV).
    if run_bloomberg and stale:
        print("ENSURE_POLYGON: python -m polygon_tracker.run --bloomberg --enrich …", flush=True)
        try:
            subprocess.run(
                [py, "-m", "polygon_tracker.run", "--bloomberg", "--enrich"],
                cwd=str(BASE),
                check=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"ENSURE_POLYGON: WARN — CLI failed ({exc}); will try export from cache", flush=True)

    if export_outbound:
        try:
            from desk_daily import export_outbound_daily

            daily = export_outbound_daily()
            print(f"ENSURE_POLYGON: wrote outbound daily ({len(daily)} days)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"ENSURE_POLYGON: FAIL — outbound export ({exc})", flush=True)
            return OUTBOUND_DAILY.is_file()

    ok = OUTBOUND_DAILY.is_file() or ZONE_EVENTS.is_file()
    print(f"ENSURE_POLYGON: {'OK' if ok else 'FAIL'}", flush=True)
    return ok


def ensure_morning_deps(
    *,
    ensure_goo_flag: bool = True,
    ensure_polygon_flag: bool = True,
    force_goo: bool = False,
    force_polygon: bool = False,
) -> dict[str, bool]:
    """Run optional deps; always returns a status dict (never raises)."""
    status = {"goo": True, "polygon": True}
    if ensure_goo_flag:
        status["goo"] = ensure_goo(force=force_goo)
    else:
        print("ENSURE_GOO: disabled")
    if ensure_polygon_flag:
        status["polygon"] = ensure_polygon(force=force_polygon)
    else:
        print("ENSURE_POLYGON: disabled")
    return status
