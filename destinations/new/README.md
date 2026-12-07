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
2. In the notebook, §4c runs `dark_sts_offset(flows, goo_flows)` from `goo_sts.py` and writes the adjusted CSV. Then build the page, either as the last notebook cell:

   ```python
   from build_explorer import write_explorer
   from mix_tables import load_flows, export_excel

   write_explorer("output/destination_flows_long.csv")              # -> output/destination_explorer.html
   export_excel(load_flows("output/destination_flows_long.csv"), "output/destination_mix.xlsx",
                start="2026-08", end="2026-10")
   ```

   or from the command line:

   ```
   python build_explorer.py output/destination_flows_long.csv
   ```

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
| How are grade groups moving, with subtotals? | Flows by **grade group ▸ grade**. Click ▸ to open a group (or **Expand all**). Click a row to see its destinations. | `mix(flows, "g1", ...)`, then `focus={"g1": "UAE"}` with `by="g"` |
| What grade groups does China take? | Click China, bottom panel by **grade group** (or grade subgroup). | `mix(flows, "g1", ..., focus={"d": "China"})` |
| What's inside "Other"? | Click **Other**. The bottom panel lists every member. Or set **Rows** to 20 or All. | `top_n=99` |
| How much of China is reported vs inferred? | Click China, bottom panel by **attribution**. | `mix(flows, "a", ..., focus={"d": "China"})` |
| Numbers without the dark STS offset | **Dark STS offset: Off**. | `attribution="reported"` |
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

## Grade groups

Grades roll up into two levels set in `GRADE_GROUPS` in `build_explorer.py`, for example Zakum ▸ UAE SoH ▸ UAE and Murban ▸ Murban ▸ UAE.

- **Where it shows up:** Flows by **grade group ▸ grade** shows each group as a subtotal row that opens to its subgroups and grades.
- **Repeated levels are skipped:** when a level only repeats its parent's name, it's left out. Arab opens straight to its grades, and Oman is a single row.
- **Comparisons:** the shift panel compares top-level groups only, so barrels aren't counted twice.
- **Breakdowns:** **grade group** and **grade subgroup** also appear as breakdown options for any other row, e.g. China by grade group.
- **Unlisted grades:** any grade not in the map becomes its own group, so nothing is dropped.
- **Edits to the map:** the entries under "suggested" (Iran, Crude/ME, Mubarraz, UAE Crude and others) were added for grades in the data that weren't on the original list. Change them as you see fit. Das is set to level 1 = UAE; the original list said "UAE SoH", which would have made Das its own top-level group.
- **Rebuilding:** run `build_explorer.py` again after editing the map.

## Dark STS offset

Cargoes that discharge at an unnamed STS place in the Gulf of Oman have no known destination. Their barrels leave on daughter tankers that load in the Gulf of Oman with no named partner, and those daughters' destinations are known. `dark_sts_offset()` in `goo_sts.py` uses that:

- **Dark mothers (U):** rows in the main book that are still unknown with `sts_role == "unknown_daughter"`, counted in the month of their STS.
- **Dark daughters (D):** rows in the Gulf of Oman book with `sts_role == "none"` and a known, non-hub destination, counted in their load month.
- **Each month, step 1:** daughters with a specific grade go to mothers of the same grade (`dest_source = goo_dark_sts_grade`).
- **Each month, step 2:** generic daughters (ME, Crude) plus step-1 leftovers go to every remaining mother (`dest_source = goo_dark_sts_mix`).
- Each step moves at most min(U, D), so (unknown) can't go negative and totals don't change. Mothers keep their origin, terminal, grade and load month; only the destination changes. Anything not covered stays (unknown).

The coverage table it returns (`dark_cov` in the notebook) shows U, D, what was matched by grade and by mix, what's left and the daughter excess, month by month.

**In the page** the **Dark STS offset** control has three settings:

- **Off:** Kpler destinations only.
- **Grade-matched only:** step 1.
- **All:** both steps.

The strip under the filters shows how much of each period the offset filled. Break any row down by **attribution** (e.g. click China) to see reported against inferred barrels. The control only appears when the CSV contains offset rows. `mix_tables.mix(..., attribution="reported" | "linked" | "all")` does the same in pandas.

**Settings that matter.** Set `GOO_START = START` in §4b so the Gulf of Oman pull covers the same months as the main book. Mothers whose STS falls outside it stay unknown.

**Caveats.**

- The latest month keeps moving, because hub-bound cargoes that haven't done their STS yet find their daughters the following month.
- The mix step assumes dark daughters go where dark mothers' barrels go. The month-by-month balance of U and D supports that, but it is an inference, and the page labels it as one.

## Caveats to state when you share numbers

The latest month is provisional. The strip under the filters shows the share of each period's volume whose destination is still unknown. A large share means cargoes are still at sea or not yet declared, and the mix will change as they resolve. The same applies to the generic `Crude` grade, which marks cargoes not yet assigned a grade.

A destination such as Oman or the UAE can reflect storage or ship-to-ship transfers at Sohar or Fujairah rather than refinery demand. Check the vessels before reading a jump there as a trend.

`Fujairah Light.` and `Sohar Light.` are lightering areas, so cargoes there are ship-to-ship reloads rather than pipeline barrels. With `STS_DEDUPE = True` in the notebook, reloads whose giver is already counted are dropped, but any that remain sit inside the Fujairah and Sohar port totals. Use Flows by **terminal** to separate them.

Scheduled cargoes are forecasts. Untick Scheduled when you want realised flows only.

## Changing things

| To change | Where |
|---|---|
| Grade groups | `GRADE_GROUPS` in `build_explorer.py` |
| Number of rows shown | the **Rows** selector in the page (default in `state.topN`); `top_n` in `mix()` |
| Default date range | `setupControls()` in the template (last 3 months with 15+ days of data) |
| Colours | `PALETTE` and the CSS variables at the top of the template |
| Title | the `<h1>` in the template |
