# Destination matrix

Grade × destination country volumes from **Kpler loadings** (not §7 counted crossings).

**Outputs**
- Notebook: wide matrix (Excel-like) + unknown side panel + optional A/B compare
- Rolling CSV for Tableau: `output/destination_flows_long.csv` (overwrite each run)

## Quick start

From `vessel_crossing` with repo `.venv`:

```powershell
Coding\.venv\Scripts\python.exe -c "from destinations import build_destination_flows, write_long_csv, RunConfig; from datetime import date; f=build_destination_flows(RunConfig(start=date(2026,9,2))); print(write_long_csv(f))"
```

Or open `destination_matrix.ipynb`, edit knobs, run all.

## Knobs

| Knob | Default | Notes |
|------|---------|--------|
| `ORIGIN_KEY` | `meg_plus_yanbu` | MEG country zones (incl. Oman / Yanbu via Saudi). Also `gulf_of_oman` for STS/light AOI loads |
| `START` / `END` | ~51d → today | Analysis window |
| `PRODUCT_KEY` | `crude` | Also `crude_co`, `dpp`, `clean`, `all_liquids` |
| `DATE_AXIS` | `load` | Also `exit`, `discharge` |
| `BOOK` | `all` | Or `realized_only` |

## Reducing unknowns (same logic as polygon_tracker §7)

When `enrich_live=True` (default), unknowns are filled in order:

1. Infer country from destination **location** text (port names / ISO-2)
2. Next **PortCall discharge** (realized, then forecast)
3. Latest **Bloomberg AIS** snap under `polygon_tracker/cache/bbg_snap_*.csv`

Gulf STS/bunker hubs (Fujairah Light, Sohar, for orders) stay unknown on purpose.

## §3 view filters

After the §2 pull, re-run **only §3** to change:

- `VIEW_START` / `VIEW_END`
- `ORIGIN_COUNTRY` / `ORIGIN_TERMINAL` / `DEST_FILTER`
- `STATUS_FILTER` (`Delivered`, `In Transit`, `Loading`, `Scheduled`)
- `UNIT`: `mbbl` or `kbd` (kbd = Σ bbl ÷ 1000 ÷ inclusive days in the view window)

## STS double-count guard + daughter beneficiary

When `sts_dedupe=True` (default), ShipToShips pairs (Gulf of Oman) are matched to load rows:

- If **giver + receiver** both appear as origin loads for the **same STS cargo**
  (dates consistent with the transfer + volumes within ±25%) → keep giver, **drop receiver**
- **Beneficiary dest:** kept row uses the **daughter’s final country** (`sts_daughter_dest` / `sts_daughter_trade`), not the STS hub; prior dest kept in `dest_at_load`
- Hulls that both appear in the book but on *different* voyages are only flagged, not dropped
- Receiver-only rows are kept (only representation of those barrels)
- Trade flag `origin_reload_sts_partial` (Kpler often `"Partial"`) → `sts_role=reload_partial` (informational; dropped only if a ShipToShips giver is also in the book)

Columns on the CSV: `sts_role`, `sts_counterparty_*`, `sts_zone`, `sts_ts`, `dest_at_load`.

## Unknown side panel

Matrix keeps one `(unknown)` column. Side panel splits remaining barrels into:

- `loading_or_scheduled`
- `in_transit_no_dest`
- `sts_or_hub` (Fujairah / Sohar / for orders, …)
- `delivered_unknown`
- `other_unknown`

## Tableau

Point at `destinations/output/destination_flows_long.csv`. Grain = one loading in the window. Useful dimensions: `dest_for_matrix`, `grade_for_matrix`, `dest_status_detail`, `origin_terminal`, dates.

## vs polygon_tracker §7

This pack uses **all Kpler loadings** from origin presets. §7 is counted blockade/SoH crossings with live dest refresh — compare later if needed; not wired in v1.
