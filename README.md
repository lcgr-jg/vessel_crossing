# vessel_crossing

Strait of Hormuz vessel crossing analysis, Kpler reconciliation, terminal loading reports, and related desk tools.

**Git:** this folder is its own repo (`vessel_crossing/.git`), not the parent `Coding` repo.

**Credentials:** `vessel_crossing/.env` — `KPLER_EMAIL` / `KPLER_PASSWORD`; Sentinel Hub vars for satellite panels.

**Kernel:** repo `.venv` at `Coding/.venv` (one level up).

**Paths:** import shared locations from `paths.py` instead of hardcoding OneDrive paths:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() if (Path.cwd() / "paths.py").is_file()
                        else next(p for p in Path.cwd().parents if (p / "paths.py").is_file())))
from paths import BASE, OUTPUT, SCRATCH
```

Shared inputs (crossing tapes, OFAC, afra mapping) stay at the project root. Generated CSVs and scratch files go under `output/` and `_scratch/`.

## Layout

| Path | Purpose |
|------|---------|
| Root `.xlsx` / `.csv` | Shared inputs — `soh_crossing_hist.xlsx`, OFAC, `manual_loading_adjustments.xlsx`, … |
| `output/` | Generated artifacts from root notebooks |
| `_scratch/` | One-off probes and scratch files |
| `crossing_snapshots/` | Timestamped archives from `soh_crossing_analysis.ipynb` |
| `kpler_vs_soh/` | Hull-level Kpler vs SoH pipeline (package + notebook) |
| `port_loading_gaps/` | Terminal loading report (`email_report.py`) + hybrid S2/S1 timelines (`hybrid_timeline_report.py`) |
| `desk_daily.py` / `desk_deps.py` | Combined blockade+Hormuz desk table + optional goo/polygon ensure-deps |
| `goo_sts/` | Morning GoO STS → unaccounted Hormuz CSVs (`run_goo_refresh`) |
| `soh_morning/` | Shared morning Summary charts (loadings/exits/MTD/capacity) used by `soh_desk` + `soh_crossing_analysis` |
| `soh_desk.ipynb` | Morning Word Summary pack + combined blockade/Hormuz panel |
| `inventory_soh_residual/` | Kayrros COI vs Kpler vs SoH barrel balance |
| `red_sea_yanbu_bypass/` | Red Sea / Yanbu bypass trace |
| `polygon_tracker/` | AIS + GeoJSON enter/leave (US blockade AOI; oil/product tankers + Kpler enrich) |
| `destinations/` | Grade × dest matrix from Kpler loadings + rolling Tableau CSV (`destination_matrix.ipynb`) |
| `hormuz_incidents/` | IMO Middle East / SoH confirmed-incident scrape + report |
| `pgsa_kpler_cache/` | PGSA port-call cache |

## Morning checklist (two entrypoints)

1. Drop fresh `soh_crossing_hist.xlsx` into this folder.
2. **Hybrid timelines** (all terminals, no `COMPARE_TERMINAL` scrolling):
   ```text
   Coding\.venv\Scripts\python.exe vessel_crossing\port_loading_gaps\hybrid_timeline_report.py --save-only
   ```
   Optional Task Scheduler job (same pattern as `email_report.py`). Does **not** change the existing loading-report email.
3. Glance hybrids → edit `manual_loading_adjustments.xlsx`.
4. Refresh Hormuz loadings if adjustments changed: run `soh_crossing_analysis.ipynb` through §10e (writes `output/hormuz_loadings_daily_totals.csv`).
5. Open **`soh_desk.ipynb`** → `run_morning_summary()`:
   - Retro adds, exits (+STS), loadings, load-vs-exit, unladen entries, MTD, manual-adj pivots
   - Combined blockade+Hormuz daily → `output/desk_daily_combined.csv`
   - Set `ENSURE_GOO` / `ENSURE_POLYGON` False for a fast re-run after tweaking adjustments

Narrative Exits/Entries/per-terminal Loadings blurbs stay manual (hybrid judgment).  
Deep dives stay in `soh_crossing_analysis.ipynb` (§10e/10f/10d now call `soh_morning/`).

## Root notebooks

| Notebook | Description |
|----------|-------------|
| `soh_desk.ipynb` | Morning desk: ensure-deps, Hormuz panel, combined blockade+Hormuz table; optional PortCalls vs Trades vs Flows check (`soh_morning/loadings_source_compare.py`) |
| `soh_crossing_analysis.ipynb` | Full SoH crossing enrichment and charts (deep dive + §10e Hormuz CSV) |
| `goo_sts/` | Morning GoO STS refresh (`run_goo_refresh`) → unaccounted CSVs; used by `desk_deps.ensure_goo` |
| `goo_sts_vs_soh.ipynb` | GoO STS deep dive (Sankey, examples, viz); morning path no longer executes this notebook |
| `kpler_vs_soh.ipynb` | Kpler trades/port-calls vs crossings |
| `soh_vessel_lifecycle.ipynb` | Crude MEG vessel lifecycle panel |
| `bem_crossing_analysis.ipynb` | Bab el-Mandeb crossing analysis |
| `ofac_sanctioned_vessels.ipynb` | OFAC SDN vessel parse |
| `pgsa_iran_target_list_review.ipynb` | PGSA Iran target list enrichment |

## External dependencies

- `kpler.sdk` — repo `.venv`
- `kayros/kayrros_api` — sibling folder under `Coding/` (Kayrros COI)

## Scheduled jobs

Terminal loading report (unchanged):

```text
Program:   Coding\.venv\Scripts\python.exe
Arguments: vessel_crossing\port_loading_gaps\email_report.py
Start in:  Coding
```

Hybrid S2/S1 timelines (optional second job):

```text
Program:   Coding\.venv\Scripts\python.exe
Arguments: vessel_crossing\port_loading_gaps\hybrid_timeline_report.py
Start in:  Coding
```
