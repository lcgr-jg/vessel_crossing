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
| `port_loading_gaps/` | Terminal loading report + daily email (`email_report.py`) |
| `inventory_soh_residual/` | Kayrros COI vs Kpler vs SoH barrel balance |
| `red_sea_yanbu_bypass/` | Red Sea / Yanbu bypass trace |
| `polygon_tracker/` | AIS + GeoJSON enter/leave (US blockade AOI; oil/product tankers + Kpler enrich) |
| `hormuz_incidents/` | IMO Middle East / SoH confirmed-incident scrape + report |
| `pgsa_kpler_cache/` | PGSA port-call cache |

## Root notebooks

| Notebook | Description |
|----------|-------------|
| `soh_crossing_analysis.ipynb` | Main SoH crossing enrichment and charts |
| `goo_sts_vs_soh.ipynb` | Gulf of Oman STS vs SoH exits |
| `kpler_vs_soh.ipynb` | Kpler trades/port-calls vs crossings |
| `soh_vessel_lifecycle.ipynb` | Crude MEG vessel lifecycle panel |
| `bem_crossing_analysis.ipynb` | Bab el-Mandeb crossing analysis |
| `ofac_sanctioned_vessels.ipynb` | OFAC SDN vessel parse |
| `pgsa_iran_target_list_review.ipynb` | PGSA Iran target list enrichment |

## External dependencies

- `kpler.sdk` — repo `.venv`
- `kayros/kayrros_api` — sibling folder under `Coding/` (Kayrros COI)

## Scheduled job

```text
Program:   Coding\.venv\Scripts\python.exe
Arguments: vessel_crossing\port_loading_gaps\email_report.py
Start in:  Coding
```
