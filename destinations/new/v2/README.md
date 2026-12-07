# Destination explorer

A small toolkit for one recurring question: where are Gulf crude loadings going, and how has the grade mix by destination changed? Everything runs locally with pandas and a browser. Nothing calls an outside service.

## Files

| File | What it is |
|---|---|
| `explorer_template.html` | The interactive page with no data inside. Open it directly and use **Load notebook CSV**, or let the build script fill it. |
| `build_explorer.py` | Bakes `destination_flows_long.csv` into a standalone HTML file you can open offline or email. |
| `mix_tables.py` | The same calculations in pandas, for figures you need to paste or check, plus an Excel export. |
| `sts_attribution.py` | Resolves unknown-destination Gulf cargoes from the Gulf of Oman STS loadings and writes an audit workbook. Replaces the manual summary-sheet adjustments. |
| `destination_explorer.html` | Example output built from the sample CSV. |

Keep `build_explorer.py`, `mix_tables.py` and `explorer_template.html` in the same folder, for example next to `destinations.py` in `vessel_crossing/`.

## Weekly routine

1. Run the destination matrix notebook as usual. It writes `output/destination_flows_long.csv`.
2. Add this as the last notebook cell, once both the Gulf and the Gulf of Oman runs have written their CSVs:

   ```python
   import pandas as pd
   from sts_attribution import attribute, write_audit
   from build_explorer import write_explorer
   from mix_tables import load_flows, export_excel

   gulf = pd.read_csv("output/destination_flows_long.csv")
   goo = pd.read_csv("output/goo_loadings_long.csv")
   flows, audit = attribute(gulf, goo)
   flows.to_csv("output/destination_flows_attributed.csv", index=False)
   write_audit(audit, "output/sts_attribution_audit.xlsx")

   write_explorer("output/destination_flows_attributed.csv", "output/destination_explorer.html")
   export_excel(load_flows("output/destination_flows_attributed.csv"), "output/destination_mix.xlsx",
                start="2026-08", end="2026-10")
   ```

   Or from the command line:

   ```
   python sts_attribution.py output/destination_flows_long.csv output/goo_loadings_long.csv -o output/destination_flows_attributed.csv
   python build_explorer.py output/destination_flows_attributed.csv
   ```

   The un-attributed CSV still works everywhere; the STS attribution control simply doesn't appear.

3. Open `destination_explorer.html` in a browser. The file holds its own data, so you can forward it to the PM and it works on their machine too.

The page only needs these CSV columns: `load_ts` (or `axis_ts`), `volume_bbl`, `dest_for_matrix`, `grade_for_matrix`, `origin_country`, `status`, and optionally `origin_terminal`. Extra columns are ignored.

## Answering common PM questions

| Question | In the page | In pandas |
|---|---|---|
| Is the volume going to the same places as in August? | Flows by **destination**, **Share %**. The right panel ranks gains and losses, first to last period. | `mix(flows, "d", "2026-08", "2026-10")["share"]` |
| How much did China take, in kb/d, month by month? | Flows by destination, **kb/d**. | `mix(...)["kbd"].loc["China"]` |
| What grades is China taking now versus August? | Click **China**, bottom panel by **grade**, **Mix %**. | `mix(flows, "g", ..., focus={"d": "China"})["share"]` |
| Where is Murban going? | Flows by **grade**, click **Murban**, bottom panel by destination. | `mix(flows, "d", ..., focus={"g": "Murban"})["share"]` |
| Same question, Iraqi barrels only | **Origin** filter = Iraq. | add `origin="Iraq"` |
| Where is Fujairah (or Yanbu) crude going? | Flows by **loading port**, click **Fujairah**, bottom panel by destination. Or set the **Loading port** filter and keep Flows by destination. | `mix(flows, "d", ..., port="Fujairah")["share"]` |
| Which grades load at Yanbu? | Loading port filter = Yanbu, Flows by **grade**. | `mix(flows, "g", ..., port="Yanbu")["share"]` |
| A single terminal, ungrouped | Flows by **terminal**. | `focus={"t": "ADCOP Fujairah"}` |
| What's inside "Other"? | Click **Other**. The bottom panel lists every member. Or set **Rows** to 20 or All. | `top_n=99` |
| How much of China is reported vs inferred? | Click China, bottom panel by **attribution**. | `mix(flows, "a", ..., focus={"d": "China"})` |
| Numbers without any STS inference | **STS attribution: As reported**. | `attribution="reported"` |
| Realised barrels only | Untick Loading and Scheduled. | `status=["Delivered", "In Transit"]` |
| Weekly rather than monthly | **Periods: Week**. | `grain="W"` |

## Methodology

**kb/d.** Barrels loaded in a period ÷ days in that period ÷ 1,000. The day count covers only days the data actually spans: a month the file starts or ends partway through is divided by the covered days, not the calendar month. The table header shows the day count whenever a period is partial.

**Weeks.** Weeks run Monday to Sunday. Weeks cut to fewer than 4 days by the edges of the selected range are left out, because they are too short to compare.

**Shares.** The share of each row in the period total. With **Shares of known destinations only** on (the default), destination shares are calculated over cargoes with a known destination, and `(unknown)` gets no share. Grade and origin shares always use the full total.

**Grouping.** The top 12 rows by total volume over the selected range are shown individually. The rest are summed into **Other**. In the breakdown panel the limit is 9.

**Δ columns.** Each period minus the one before, in kb/d or in share points (pp). The last column compares the first and last periods in the range.

**Cleaning.** Blank values become `(unknown)`. Destination merges live in `DEST_ALIASES` and terminal-to-port grouping in `PORT_GROUPS`, both in `build_explorer.py`. That is the single place to edit them: `mix_tables.py` imports them, and the build script writes them into each HTML file, so the page's **Load notebook CSV** button uses the same rules. (`DEFAULT_MAPS` in the template only applies when you open the empty template directly.)

**Loading ports.** Terminals not listed in `PORT_GROUPS` are their own port. Current groups: Fujairah = ADCOP Fujairah + FOTT + Fujairah Light.; Yanbu = Yanbu + Yanbu Crude; Sohar = Sohar + Sohar Light.; Al Shaheen = the Al Shaheen FSOs; Muscat is folded into Mina Al Fahal. The Muscat merge is a judgment call, so remove it if Kpler's Muscat label covers something else in your data.

**Dates.** Loadings are bucketed by load date, as the notebook does with `DATE_AXIS = "load"`. If the CSV has no `load_ts`, the page falls back to `axis_ts`.

## STS attribution

`sts_attribution.py` assigns destinations to Gulf cargoes whose destination is unknown, using the Gulf of Oman (GoO) STS loadings. It works cargo by cargo, in tiers from strongest to weakest evidence. The method is recorded on every row in `attrib_method`.

| Tier | Method | Rule |
|---|---|---|
| 1 | `sts_link` | The Gulf cargo names its STS counterparty and that vessel loads in the GoO within 5 days of the STS date. Or the GoO receiver names the Gulf vessel and loads within 10 days of its hub arrival. Links where both vessels name each other go first, then the smallest time gap. |
| 2 | `same_vessel` | The same vessel loads in the GoO within 10 days of arriving there. |
| 3 | `ais_declared` | The vessel's AIS destination names a country other than the UAE or Oman. Only runs if the Gulf CSV has an `ais_country_region` column (the GoO output already has it; adding it to the Gulf output would help the in-transit unknowns). |
| 4 | `goo_estimate` | A still-unknown STS/hub cargo takes the destination mix of the GoO receivers that loaded between 2 days before and 15 days after its hub arrival and still have volume left. This is an estimate and is labelled as one. |
| | `unresolved` | Whatever is left stays `(unknown)`. |

**Rules that prevent the summary-sheet problems:**

- **Negative unknowns.** The manual approach added every GoO loading to its destination and subtracted the total from (unknown). That went negative in Aug and Sep because GoO loadings include barrels that never sat in the unknown pool: July loadings, cargoes already counted with a known destination, and barrels from outside the Gulf dataset. Here each GoO loading's volume can be used once, a Gulf cargo can never receive more than its own volume, and nothing is added to totals.
- **Month mismatch.** Barrels stay in the month the Gulf cargo loaded, not the month of the STS. The carry-forward into October is no longer needed.
- **Double counting.** GoO loadings linked to a Gulf cargo whose destination is already known, with matching destinations, are used up first.
- **Stale counterparties.** If a known-destination giver's link points to a receiver going somewhere else (FELICITY to GRAND LADY in the sample), the link is dropped and listed on the `link_conflicts` sheet.
- **Grade.** A GoO loading with a specific grade only matches Gulf cargoes of that grade. Generic grades (ME, Crude) match any grade.
- **Splits.** A cargo split across several receivers becomes several rows. `attrib_share` is each row's fraction of the original cargo, and `attrib_via` names the GoO vessel(s).

**Audit workbook** (`sts_attribution_audit.xlsx`):

- `summary_mb`: volume by load month and method, against the unknown volume before attribution.
- `allocations`: every attributed piece, with the Gulf vessel, the GoO vessel and the barrels.
- `goo_usage`: how each GoO loading was used. `not_traced_to_gulf` is the part that couldn't come from the unknown pool.
- `link_conflicts`: links rejected for a destination or grade clash.

**Tuning.** All windows are in `Config` at the top of the file:

```python
from sts_attribution import attribute, Config
flows, audit = attribute(gulf, goo, Config(est_window=(-2, 10), link_window_days=3))
```

Use `--no-estimate` (or `Config(estimate_details=())`) to keep only the evidence-based tiers.

**In the page** the **STS attribution** control has three levels:

- **As reported:** Kpler's destinations only.
- **+ Linked:** tiers 1–3 added.
- **+ Estimated:** tier 4 added as well.

The strip under the filters shows how much of each period was resolved by links and by estimates. Choose **Flows by attribution**, or break any row down by attribution, to see the split.

## Caveats to state when you share numbers

The latest month is provisional. The strip under the filters shows the share of each period's volume whose destination is still unknown. A large share means cargoes are still at sea or not yet declared, and the mix will change as they resolve. The same applies to the generic `Crude` grade, which marks cargoes not yet assigned a grade.

A destination such as Oman or the UAE can reflect storage or ship-to-ship transfers at Sohar or Fujairah rather than refinery demand. Check the vessels before reading a jump there as a trend.

`Fujairah Light.` and `Sohar Light.` are lightering areas, so cargoes there are ship-to-ship reloads rather than pipeline barrels. With `STS_DEDUPE = True` in the notebook, reloads whose giver is already counted are dropped, but any that remain sit inside the Fujairah and Sohar port totals. Use Flows by **terminal** to separate them.

Scheduled cargoes are forecasts. Untick Scheduled when you want realised flows only.

## Changing things

| To change | Where |
|---|---|
| Number of rows shown | the **Rows** selector in the page (default in `state.topN`); `top_n` in `mix()` |
| Default date range | `setupControls()` in the template (last 3 months with 15+ days of data) |
| Colours | `PALETTE` and the CSS variables at the top of the template |
| Title | the `<h1>` in the template |
