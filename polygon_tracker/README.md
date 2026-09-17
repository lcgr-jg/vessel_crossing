# polygon_tracker

AIS point-in-polygon enter/leave tracker for **oil & product tankers**, starting with the
**US blockade** AOI outside Hormuz.

Polygon geometry was copied from
`eu_dashboard_power/core/qatar_monitor/zones/qatar_fleet_zones.geojson`
(`outside_hormuz_inside_blockade` → local id `usa_blockade`).

## Layout

| Path | Purpose |
|------|---------|
| `zones/maritime_zones.geojson` | Full AOI set (IHO seas from Marine Regions + Hormuz corridor) |
| `zones/hormuz_corridor.geojson` | Same content (compat copy) |
| `store.py` | Append-only history: `runs`, `vessel_snapshots`, `zone_events` (+ DuckDB views) |
| `outbound_range.py` | Date-range panels; STS/PortCall/Trade volume backfill; load origin class (inside Hormuz / STS / GoO ex-STS) |
| `compare_snapshots.py` | Fresh BBG pull vs last `zone_state` (real movement test) |
| `zones/usa_blockade.geojson` | Legacy single-AOI copy (kept for reference) |
| `assign.py` | Shapely point-in-polygon (priority order) |
| `state.py` | Last-known zone per IMO + cargo fields |
| `events.py` | ENTER / LEAVE / DARK_TRANSIT / WENT_DARK + outbound_direction |
| `enrich.py` | Kpler Liquids vessels + latest trade + OFAC + cargo_group |
| `fetch_bbg.py` | Bloomberg `comdty:ship` BSRCH (desktop Terminal) |
| `run.py` | One cycle CLI |
| `polygon_tracker.ipynb` | Playground notebook |
| `cache/` | State + history parquet + optional `polygon_tracker.duckdb` |
| `output/` | Timestamped CSVs + `events_latest.csv`, `inside_blockade_latest.csv` |

## History store (Batch A)

Each run appends to Snowflake-shaped parquet under `cache/`:

| File | Grain |
|------|--------|
| `runs.parquet` | One row per pull (`run_id`, `as_of`, `source`, …) |
| `vessel_snapshots.parquet` | One row per IMO per run |
| `zone_events.parquet` | One row per actionable event |

`run_id` matches the timestamp stamp (`YYYYMMDD_HHMMSS` UTC). Re-running the same
`run_id` replaces that run's snapshot/event rows (idempotent retry).

DuckDB views (`runs`, `vessel_snapshots`, `zone_events`) are refreshed after each
persist when `duckdb` is installed — open `cache/polygon_tracker.duckdb` for local SQL.

List recent runs from Python:

```python
from polygon_tracker.config import Settings
from polygon_tracker.store import list_runs, load_snapshot, load_events

runs = list_runs(Settings(), limit=20)
snap = load_snapshot(Settings(), run_id=runs.iloc[0]["run_id"])
events = load_events(Settings(), since="2026-09-01")
```

Future Snowflake migration: bulk-load the same parquet files (or connector append)
into `DESK_MARITIME.RUNS`, `VESSEL_SNAPSHOTS`, `ZONE_EVENTS`.

## Run

From `vessel_crossing` root with `Coding\.venv`:

```powershell
# Offline smoke test (two fake ships)
python -m polygon_tracker.run --csv polygon_tracker/sample_positions.csv --reset-state
python -m polygon_tracker.run --csv polygon_tracker/sample_positions.csv

# With Kpler enrichment (+ OFAC). Needs vessel_crossing/.env
python -m polygon_tracker.run --csv polygon_tracker/sample_positions.csv --enrich --reset-state

# Live Bloomberg + enrichment (B-PIPE server by default; no local Terminal needed)
python -m polygon_tracker.run --bloomberg --enrich

# Force desktop Terminal instead of B-PIPE
python -m polygon_tracker.run --bloomberg --enrich --bbg-local
```

Open `polygon_tracker/polygon_tracker.ipynb`:

- **§0–1** — load latest snapshot + corridor map  
- **§2** — synthetic demos (clearly labelled; not real movement)  
- **§3** — **real compare** between two `enriched_*.csv` files or history-store runs + map  
- **§5** — **dark fleet monitor** (OFAC concentrations, Laccadive pulse, zone-move tracks)  
- **§6** — **range panels** (daily volume: outbound / enter blockade / enter·exit SoH)
- **§7** — **destinations** (realized → forecast → trade → AIS; firm vs provisional; grade matrix; revision log)  

For §3 with CSV mode you need at least two `enriched_*.csv` in `output/`. With store mode set `USE_STORE = True` after two Bloomberg/compare runs.

Second CSV run should emit no ENTER/LEAVE if positions are unchanged (only the first
run treats “first seen inside” as ENTER).

If BBG vessel-type labels differ on your Terminal, override:

```powershell
python -m polygon_tracker.run --bloomberg --vessel-type "CRUDE OIL TANKER"
```

## Kpler enrichment columns

When `--enrich` is set, positions/events gain (when available):

`vessel_classification`, `deadweight`, `loading_state`, `cargo_product`, `cargo_grade`,
`volume_bbl`, `origin_*`, `destination_*`, `trade_status`, `fleet` (OFAC dark/clean).

Default trade products: `crude`, `DPP`, `Clean Products` (adjust in `config.py` if your
account uses different ids).

## Next (not built yet)

- Extra AOIs (country import polygons) in `zones/`
- Diversions alert module ([Kpler Diversions](https://python-sdk.dev.kpler.com/resources/diversions.html) — confirm Liquids vs LNG platform)
