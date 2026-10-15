# Hormuz / Middle East — IMO highlighted incidents

Pulls the live [IMO Middle East highlighted (confirmed) incidents](https://www.imo.org/en/mediacentre/hottopics/pages/middle-east-highlighted-incidents.aspx) table, cleans it, and produces a desk report (tempo, geography, impact, repeat targets).

IMO updates the page when new strikes are confirmed — re-run the CLI or notebook whenever you need a fresh cut.

## How to run

**Kernel / env:** repo `.venv` at `Coding/.venv`.

**CLI (headless refresh):**

```text
# Start in: vessel_crossing
python -m hormuz_incidents.run
```

**Notebook (charts + tables):**

1. Open `hormuz_incidents.ipynb`
2. Run all cells top-to-bottom

## Outputs

Written under `hormuz_incidents/output/` (overwritten each run):

| File | Contents |
|------|----------|
| `incidents.csv` | One row per incident (date, ship, IMO, region, impact flags) |
| `by_week.csv` | Weekly incident / casualty totals |
| `by_month.csv` | Monthly totals |
| `by_region.csv` | Counts by normalized region |
| `repeat_vessels.csv` | Vessels appearing more than once |
| `impact_summary.csv` | Headline metrics vs page-stated counts |
| `last_run.json` | Fetch metadata (`as_at`, URL, timestamps) |

## Scheduled job

```text
Program:   Coding\.venv\Scripts\python.exe
Arguments: -m hormuz_incidents.run
Start in:  Coding\vessel_crossing
```

## Knobs

Edit `config.py`:

- `IMO_URL` — page URL
- `DEFAULT_YEAR` — fallback if page "as at" year cannot be parsed
- `REGION_RULES` — keyword → region mapping (first match wins)
- `OUT_DIR` — CSV destination
