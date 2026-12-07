# Destination explorer

A small toolkit for one recurring question: where are Gulf crude loadings going, and how has the grade mix by destination changed? Everything runs locally with pandas and a browser. Nothing calls an outside service.

## Files

| File | What it is |
|---|---|
| `explorer_template.html` | The interactive page with no data inside. Open it directly and use **Load notebook CSV**, or let the build script fill it. |
| `build_explorer.py` | Bakes `destination_flows_long.csv` into a standalone HTML file you can open offline or email. |
| `mix_tables.py` | The same calculations in pandas, for figures you need to paste or check, plus an Excel export. |
| `destination_explorer.html` | Example output built from the sample CSV. |

Keep `build_explorer.py`, `mix_tables.py` and `explorer_template.html` in the same folder, for example next to `destinations.py` in `vessel_crossing/`.

## Weekly routine

1. Run the destination matrix notebook as usual. It writes `output/destination_flows_long.csv`.
2. Add this as the last notebook cell (or run it from the command line):

   ```python
   from build_explorer import write_explorer
   from mix_tables import load_flows, export_excel

   write_explorer("output/destination_flows_long.csv")              # -> output/destination_explorer.html
   flows = load_flows("output/destination_flows_long.csv")
   export_excel(flows, "output/destination_mix.xlsx", start="2026-08", end="2026-10")
   ```

   ```
   python build_explorer.py output/destination_flows_long.csv
   ```

3. Open `destination_explorer.html` in a browser. The file holds its own data, so you can forward it to the PM and it works on their machine too.

The page only needs these CSV columns: `load_ts` (or `axis_ts`), `volume_bbl`, `dest_for_matrix`, `grade_for_matrix`, `origin_country`, `status`. Extra columns are ignored.

## Answering common PM questions

| Question | In the page | In pandas |
|---|---|---|
| Is the volume going to the same places as in August? | Flows by **destination**, **Share %**. The right panel ranks gains and losses, first to last period. | `mix(flows, "d", "2026-08", "2026-10")["share"]` |
| How much did China take, in kb/d, month by month? | Flows by destination, **kb/d**. | `mix(...)["kbd"].loc["China"]` |
| What grades is China taking now versus August? | Click **China**, bottom panel by **grade**, **Mix %**. | `mix(flows, "g", ..., focus={"d": "China"})["share"]` |
| Where is Murban going? | Flows by **grade**, click **Murban**, bottom panel by destination. | `mix(flows, "d", ..., focus={"g": "Murban"})["share"]` |
| Same question, Iraqi barrels only | **Origin** filter = Iraq. | add `origin="Iraq"` |
| Realised barrels only | Untick Loading and Scheduled. | `status=["Delivered", "In Transit"]` |
| Weekly rather than monthly | **Periods: Week**. | `grain="W"` |

## Methodology

**kb/d.** Barrels loaded in a period ÷ days in that period ÷ 1,000. The day count covers only days the data actually spans: a month the file starts or ends partway through is divided by the covered days, not the calendar month. The table header shows the day count whenever a period is partial.

**Weeks.** Weeks run Monday to Sunday. Weeks cut to fewer than 4 days by the edges of the selected range are left out, because they are too short to compare.

**Shares.** The share of each row in the period total. With **Shares of known destinations only** on (the default), destination shares are calculated over cargoes with a known destination, and `(unknown)` gets no share. Grade and origin shares always use the full total.

**Grouping.** The top 12 rows by total volume over the selected range are shown individually. The rest are summed into **Other**. In the breakdown panel the limit is 9.

**Δ columns.** Each period minus the one before, in kb/d or in share points (pp). The last column compares the first and last periods in the range.

**Cleaning.** Blank values become `(unknown)`. `Singapore Republic` is merged into `Singapore`. Add other merges to `DEST_ALIASES` in `build_explorer.py`; `mix_tables.py` picks them up automatically, but the **Load notebook CSV** button in the page uses its own copy in `cleanDest()` inside the template, so change both.

**Dates.** Loadings are bucketed by load date, as the notebook does with `DATE_AXIS = "load"`. If the CSV has no `load_ts`, the page falls back to `axis_ts`.

## Caveats to state when you share numbers

The latest month is provisional. The strip under the filters shows the share of each period's volume whose destination is still unknown. A large share means cargoes are still at sea or not yet declared, and the mix will change as they resolve. The same applies to the generic `Crude` grade, which marks cargoes not yet assigned a grade.

A destination such as Oman or the UAE can reflect storage or ship-to-ship transfers at Sohar or Fujairah rather than refinery demand. Check the vessels before reading a jump there as a trend.

Scheduled cargoes are forecasts. Untick Scheduled when you want realised flows only.

## Changing things

| To change | Where |
|---|---|
| Number of rows shown | `build(rows, state.dim, P, 12)` in the template; `top_n` in `mix()` |
| Default date range | `setupControls()` in the template (last 3 months with 15+ days of data) |
| Colours | `PALETTE` and the CSS variables at the top of the template |
| Title | the `<h1>` in the template |
