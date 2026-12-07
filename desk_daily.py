"""
Desk daily panels: blockade outbound + Hormuz loadings, joined on date.

Used by soh_desk.ipynb. Reads/writes CSVs under output/ and polygon_tracker/output/.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from paths import BASE, OUTPUT

HORMUZ_TOTALS = OUTPUT / "hormuz_loadings_daily_totals.csv"
OUTBOUND_DAILY = BASE / "polygon_tracker" / "output" / "outbound_daily_latest.csv"
COMBINED_CSV = OUTPUT / "desk_daily_combined.csv"

# Match polygon_tracker.ipynb §6 defaults for the USN blockade outbound panel.
DEFAULT_OUTBOUND_PRESET = "45d"
DEFAULT_OUTBOUND_MODE = "both"


def export_outbound_daily(
    *,
    preset: str = DEFAULT_OUTBOUND_PRESET,
    outbound_mode: str = DEFAULT_OUTBOUND_MODE,
    include_ballast: bool = False,
    path: Path | None = None,
) -> pd.DataFrame:
    """Build outbound daily summary from polygon history store; write CSV."""
    from polygon_tracker.config import Settings
    from polygon_tracker.outbound_range import (
        build_flow_events,
        daily_summary,
        resolve_window,
    )

    settings = Settings()
    start, end = resolve_window(preset=preset)  # type: ignore[arg-type]
    kept, _omitted = build_flow_events(
        settings,
        flow="outbound",
        start=start,
        end=end,
        outbound_mode=outbound_mode,  # type: ignore[arg-type]
        include_ballast=include_ballast,
    )
    daily = daily_summary(kept)
    out = path or OUTBOUND_DAILY
    out.parent.mkdir(parents=True, exist_ok=True)
    if daily.empty:
        flat = pd.DataFrame(columns=["date", "blockade_bbl", "blockade_tankers"])
    else:
        flat = daily[["day", "metric_bbl", "n_tankers"]].copy()
        flat["date"] = pd.to_datetime(flat["day"], utc=True).dt.tz_convert(None).dt.date
        flat = flat.rename(
            columns={"metric_bbl": "blockade_bbl", "n_tankers": "blockade_tankers"}
        )
        flat = flat[["date", "blockade_bbl", "blockade_tankers"]]
    flat.to_csv(out, index=False)
    return flat


def load_hormuz_totals(path: Path | None = None) -> pd.DataFrame:
    p = path or HORMUZ_TOTALS
    if not p.is_file():
        return pd.DataFrame(
            columns=["date", "SoH", "SoH+Yanbu", "SoH+East", "SoH+Yanbu+East"]
        )
    df = pd.read_csv(p)
    if "date" not in df.columns:
        df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.date
    # Older CSVs only had SoH / +Yanbu / +Yanbu+East — derive SoH+East (no Yanbu).
    if "SoH+East" not in df.columns and {"SoH", "SoH+Yanbu", "SoH+Yanbu+East"} <= set(
        df.columns
    ):
        df["SoH+East"] = pd.to_numeric(df["SoH"], errors="coerce") + (
            pd.to_numeric(df["SoH+Yanbu+East"], errors="coerce")
            - pd.to_numeric(df["SoH+Yanbu"], errors="coerce")
        )
    return df


def load_outbound_daily(path: Path | None = None) -> pd.DataFrame:
    p = path or OUTBOUND_DAILY
    if not p.is_file():
        return pd.DataFrame(columns=["date", "blockade_bbl", "blockade_tankers"])
    df = pd.read_csv(p)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def join_desk_daily(
    *,
    hormuz: pd.DataFrame | None = None,
    outbound: pd.DataFrame | None = None,
    write: bool = True,
) -> pd.DataFrame:
    """Outer-join Hormuz mbbl columns with blockade mbbl/tankers on date."""
    h = hormuz if hormuz is not None else load_hormuz_totals()
    o = outbound if outbound is not None else load_outbound_daily()

    if h.empty and o.empty:
        combined = pd.DataFrame(
            columns=[
                "date",
                "blockade_mbbl",
                "blockade_tankers",
                "SoH",
                "SoH+Yanbu",
                "SoH+East",
                "SoH+Yanbu+East",
            ]
        )
    else:
        if not h.empty:
            h = h.copy()
            h["date"] = pd.to_datetime(h["date"]).dt.date
        if not o.empty:
            o = o.copy()
            o["date"] = pd.to_datetime(o["date"]).dt.date
            # Combined desk uses mbbl to match Hormuz columns; raw outbound CSV stays in bbl.
            if "blockade_bbl" in o.columns and "blockade_mbbl" not in o.columns:
                o["blockade_mbbl"] = (
                    pd.to_numeric(o["blockade_bbl"], errors="coerce") / 1e6
                )
                o = o.drop(columns=["blockade_bbl"])
        combined = pd.merge(h, o, on="date", how="outer")
        # Oldest → newest for desk reading / scroll-to-latest.
        combined = combined.sort_values("date", ascending=True).reset_index(drop=True)
        if "blockade_mbbl" in combined.columns:
            combined["blockade_mbbl"] = pd.to_numeric(
                combined["blockade_mbbl"], errors="coerce"
            ).round(2)

    if write:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        # Stable column order for the desk CSV.
        cols = [
            "date",
            "blockade_mbbl",
            "SoH+East",
            "blockade_tankers",
            "SoH",
            "SoH+Yanbu",
            "SoH+Yanbu+East",
        ]
        ordered = [c for c in cols if c in combined.columns] + [
            c for c in combined.columns if c not in cols
        ]
        combined[ordered].to_csv(COMBINED_CSV, index=False)
        return combined[ordered]
    return combined


def _day_dot_color(i: int, n: int) -> str:
    if n <= 1:
        return "#9b59b6"
    t = i / (n - 1)
    stops = [
        (0.0, (155, 89, 182)),
        (0.55, (26, 188, 156)),
        (1.0, (230, 126, 34)),
    ]
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            rgb = tuple(int(a + (b - a) * u) for a, b in zip(c0, c1))
            return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    return "#e67e22"


def _fmt_bbl(n: float) -> str:
    return f"{n:,.0f} bbl"


def _fmt_mbbl(n: float) -> str:
    return f"{n:,.2f} mbbl"


def render_hormuz_from_csv_html(df: pd.DataFrame | None = None) -> str:
    """Rebuild the Hormuz loadings desk panel from hormuz_loadings_daily_totals.csv."""
    data = df if df is not None else load_hormuz_totals()
    if data.empty:
        body = '<div style="opacity:0.55;padding:18px 8px;">No hormuz_loadings_daily_totals.csv — run soh_crossing_analysis §10e first.</div>'
        avg_line = "—"
        period = "missing"
    else:
        data = data.sort_values("date", ascending=True).reset_index(drop=True)
        n = len(data)
        rows = [
            '<div style="display:flex;align-items:baseline;gap:10px;'
            'padding:4px 4px 8px;border-bottom:1px solid rgba(255,255,255,0.10);'
            'color:#8b95a5;font-size:11px;letter-spacing:0.03em;">'
            '<span style="width:8px;flex:0 0 auto;"></span>'
            '<span style="width:108px;">DATE</span>'
            '<span style="flex:1;text-align:right;">SoH</span>'
            '<span style="flex:1;text-align:right;">SoH+Yanbu</span>'
            '<span style="flex:1;text-align:right;">SoH+Yanbu+East</span>'
            "</div>"
        ]
        for i, r in data.iterrows():
            color = _day_dot_color(int(i), n)
            day = pd.Timestamp(r["date"]).strftime("%Y-%m-%d")
            rows.append(
                f'<div style="display:flex;align-items:baseline;gap:10px;'
                f'padding:7px 4px;border-bottom:1px solid rgba(255,255,255,0.06);">'
                f'<span style="width:8px;height:8px;border-radius:50%;'
                f'background:{color};flex:0 0 auto;margin-top:5px;"></span>'
                f'<span style="width:108px;color:#c5cdd8;font-variant-numeric:tabular-nums;">'
                f"{day}</span>"
                f'<span style="flex:1;text-align:right;color:#f2f5f8;'
                f'font-variant-numeric:tabular-nums;">{_fmt_mbbl(float(r["SoH"]))}</span>'
                f'<span style="flex:1;text-align:right;color:#f2f5f8;'
                f'font-variant-numeric:tabular-nums;">{_fmt_mbbl(float(r["SoH+Yanbu"]))}</span>'
                f'<span style="flex:1;text-align:right;color:#f2f5f8;'
                f'font-variant-numeric:tabular-nums;">{_fmt_mbbl(float(r["SoH+Yanbu+East"]))}</span>'
                f"</div>"
            )
        body = "".join(rows)
        avg_line = (
            f"{n} day average: "
            f"SoH {float(data['SoH'].sum()) / n:.2f} Mbpd · "
            f"+Yanbu {float(data['SoH+Yanbu'].sum()) / n:.2f} Mbpd · "
            f"+East {float(data['SoH+Yanbu+East'].sum()) / n:.2f} Mbpd"
        )
        period = (
            f"{data['date'].min()} -> {data['date'].max()}"
            if n
            else "—"
        )

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""
<div style="
  font-family: 'Segoe UI', system-ui, sans-serif;
  background: linear-gradient(180deg, #0b1220 0%, #121a2b 100%);
  color: #e8eef7;
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 10px;
  padding: 18px 20px 14px;
  max-width: 820px;
">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;">
    <div>
      <div style="font-size:15px;letter-spacing:0.04em;font-weight:600;">HORMUZ LOADINGS — DAILY</div>
      <div style="margin-top:4px;color:#8b95a5;font-size:12px;">From CSV · {period}</div>
    </div>
    <div style="color:#5dade2;font-size:11px;white-space:nowrap;">mbbl</div>
  </div>
  <div style="margin-top:14px;max-height:420px;overflow:auto;padding-right:4px;">
    {body}
  </div>
  <div style="margin-top:14px;padding-top:10px;border-top:1px solid rgba(255,255,255,0.08);">
    <div style="font-size:13px;color:#d5dde8;">{avg_line}</div>
    <div style="margin-top:8px;font-size:11px;color:#6b7585;">Reconstructed {stamp}</div>
  </div>
</div>
"""


def _blockade_mbbl_series(data: pd.DataFrame) -> pd.Series:
    """Daily blockade mbbl; prefer mbbl column, else bbl→mbbl."""
    if "blockade_mbbl" in data.columns:
        return pd.to_numeric(data["blockade_mbbl"], errors="coerce")
    if "blockade_bbl" in data.columns:
        return pd.to_numeric(data["blockade_bbl"], errors="coerce") / 1e6
    return pd.Series(np.nan, index=data.index, dtype=float)


def _series_7d_mtd(
    series: pd.Series, *, as_of: pd.Timestamp
) -> tuple[float | None, float | None]:
    """Trailing 7d mean + MTD mean (mbpd / avg units) through as_of."""
    s = pd.to_numeric(series, errors="coerce").astype(float)
    if s.empty or as_of is None or pd.isna(as_of):
        return None, None
    s = s.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    as_of = pd.Timestamp(as_of).normalize()
    hist = s.loc[:as_of]
    d7 = float(hist.tail(7).mean()) if len(hist) and hist.notna().any() else None
    mtd_start = as_of.replace(day=1)
    mtd = hist.loc[mtd_start:as_of].dropna()
    mtd_days = max(int((as_of - mtd_start).days) + 1, 1)
    mtd_avg = float(mtd.sum() / mtd_days) if len(mtd) else None
    return d7, mtd_avg


def render_combined_html(df: pd.DataFrame | None = None) -> str:
    """Desk panel: daily rows + sticky header + trailing MTD / 7dMA summary rows."""
    data = df if df is not None else join_desk_daily(write=False)
    if data.empty:
        body = '<div style="opacity:0.55;padding:18px 8px;">No combined rows — refresh deps / SoH loadings first.</div>'
        avg_line = "—"
    else:
        data = data.sort_values("date", ascending=True).reset_index(drop=True)
        n = len(data)
        # Sticky header: solid bg so rows do not bleed through while scrolling.
        header = (
            '<div style="display:flex;align-items:baseline;gap:6px;'
            'position:sticky;top:0;z-index:2;'
            'padding:8px 4px 10px;margin:0 -4px;padding-left:4px;padding-right:4px;'
            'background:#0f1624;border-bottom:1px solid rgba(255,255,255,0.14);'
            'color:#8b95a5;font-size:10px;letter-spacing:0.02em;">'
            '<span style="width:8px;flex:0 0 auto;"></span>'
            '<span style="width:96px;">DATE</span>'
            '<span style="flex:1.1;text-align:right;">Blockade</span>'
            '<span style="flex:1.1;text-align:right;">SoH+East</span>'
            '<span style="width:56px;text-align:right;">Tankers</span>'
            '<span style="flex:1;text-align:right;">SoH</span>'
            '<span style="flex:1;text-align:right;">+Yanbu</span>'
            '<span style="flex:1;text-align:right;">+Yanbu+East</span>'
            "</div>"
        )
        rows: list[str] = [header]
        for i, r in data.iterrows():
            color = _day_dot_color(int(i), n)
            day = pd.Timestamp(r["date"]).strftime("%Y-%m-%d")
            mbbl = r.get("blockade_mbbl")
            if pd.isna(mbbl) and pd.notna(r.get("blockade_bbl")):
                mbbl = float(r["blockade_bbl"]) / 1e6
            tank = r.get("blockade_tankers")
            soh = r.get("SoH")
            yan = r.get("SoH+Yanbu")
            soh_east = r.get("SoH+East")
            full = r.get("SoH+Yanbu+East")
            mbbl_s = _fmt_mbbl(float(mbbl)) if pd.notna(mbbl) else "—"
            tank_s = f"{int(tank)}" if pd.notna(tank) else "—"
            soh_s = _fmt_mbbl(float(soh)) if pd.notna(soh) else "—"
            yan_s = _fmt_mbbl(float(yan)) if pd.notna(yan) else "—"
            soh_east_s = _fmt_mbbl(float(soh_east)) if pd.notna(soh_east) else "—"
            full_s = _fmt_mbbl(float(full)) if pd.notna(full) else "—"
            # Column order: Blockade | SoH+East | Tankers | SoH | +Yanbu | +Yanbu+East
            rows.append(
                f'<div style="display:flex;align-items:baseline;gap:6px;'
                f'padding:7px 4px;border-bottom:1px solid rgba(255,255,255,0.06);">'
                f'<span style="width:8px;height:8px;border-radius:50%;'
                f'background:{color};flex:0 0 auto;margin-top:5px;"></span>'
                f'<span style="width:96px;color:#c5cdd8;font-variant-numeric:tabular-nums;">'
                f"{day}</span>"
                f'<span style="flex:1.1;text-align:right;color:#f2f5f8;'
                f'font-variant-numeric:tabular-nums;">{mbbl_s}</span>'
                f'<span style="flex:1.1;text-align:right;color:#f2f5f8;'
                f'font-variant-numeric:tabular-nums;">{soh_east_s}</span>'
                f'<span style="width:56px;text-align:right;color:#8b95a5;'
                f'font-variant-numeric:tabular-nums;">{tank_s}</span>'
                f'<span style="flex:1;text-align:right;color:#f2f5f8;'
                f'font-variant-numeric:tabular-nums;">{soh_s}</span>'
                f'<span style="flex:1;text-align:right;color:#f2f5f8;'
                f'font-variant-numeric:tabular-nums;">{yan_s}</span>'
                f'<span style="flex:1;text-align:right;color:#f2f5f8;'
                f'font-variant-numeric:tabular-nums;">{full_s}</span>'
                f"</div>"
            )

        # Summary rows: same columns, MTD (mbpd) then 7d MA (mbbl/d).
        # Why: as-of = last SoH print (not max calendar/blockade day) so MTD
        # matches the morning loadings MTD table denominator.
        dated = data.copy()
        dated["date"] = pd.to_datetime(dated["date"])
        by_date = dated.set_index("date").sort_index()
        soh = pd.to_numeric(by_date.get("SoH"), errors="coerce")
        soh_last = soh.dropna().index.max() if soh.notna().any() else None
        as_of = pd.Timestamp(soh_last if soh_last is not None else dated["date"].max()).normalize()
        blk = spread_forward_gap_average(_blockade_mbbl_series(by_date))
        tank = pd.to_numeric(by_date.get("blockade_tankers"), errors="coerce")
        yan = pd.to_numeric(by_date.get("SoH+Yanbu"), errors="coerce")
        soh_east = pd.to_numeric(by_date.get("SoH+East"), errors="coerce")
        full = pd.to_numeric(by_date.get("SoH+Yanbu+East"), errors="coerce")

        def _cell_mbbl(v: float | None) -> str:
            return _fmt_mbbl(float(v)) if v is not None and not np.isnan(v) else "—"

        def _cell_tank(v: float | None) -> str:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return "—"
            return f"{v:.1f}"

        def _summary_row(label: str, *, d7: bool) -> str:
            # Same order as daily rows: Blockade | SoH+East | Tankers | SoH | +Yanbu | +Yanbu+East
            vals = []
            for series, kind in [
                (blk, "mbbl"),
                (soh_east, "mbbl"),
                (tank, "tank"),
                (soh, "mbbl"),
                (yan, "mbbl"),
                (full, "mbbl"),
            ]:
                d7v, mtdv = _series_7d_mtd(series, as_of=as_of)
                v = d7v if d7 else mtdv
                vals.append(_cell_tank(v) if kind == "tank" else _cell_mbbl(v))
            return (
                f'<div style="display:flex;align-items:baseline;gap:6px;'
                f'padding:9px 4px;border-top:1px solid rgba(255,255,255,0.16);'
                f'background:rgba(255,255,255,0.03);">'
                f'<span style="width:8px;flex:0 0 auto;"></span>'
                f'<span style="width:96px;color:#5dade2;font-weight:600;'
                f'font-variant-numeric:tabular-nums;">{label}</span>'
                f'<span style="flex:1.1;text-align:right;color:#f2f5f8;font-weight:600;'
                f'font-variant-numeric:tabular-nums;">{vals[0]}</span>'
                f'<span style="flex:1.1;text-align:right;color:#f2f5f8;font-weight:600;'
                f'font-variant-numeric:tabular-nums;">{vals[1]}</span>'
                f'<span style="width:56px;text-align:right;color:#c5cdd8;font-weight:600;'
                f'font-variant-numeric:tabular-nums;">{vals[2]}</span>'
                f'<span style="flex:1;text-align:right;color:#f2f5f8;font-weight:600;'
                f'font-variant-numeric:tabular-nums;">{vals[3]}</span>'
                f'<span style="flex:1;text-align:right;color:#f2f5f8;font-weight:600;'
                f'font-variant-numeric:tabular-nums;">{vals[4]}</span>'
                f'<span style="flex:1;text-align:right;color:#f2f5f8;font-weight:600;'
                f'font-variant-numeric:tabular-nums;">{vals[5]}</span>'
                f"</div>"
            )

        as_of_s = pd.Timestamp(as_of).strftime("%d %b")
        rows.append(_summary_row(f"MTD ({as_of_s})", d7=False))
        rows.append(_summary_row("7d MA", d7=True))
        body = "".join(rows)

        def _avg(col: str, scale: float = 1.0) -> str:
            if col not in data.columns:
                return "—"
            s = pd.to_numeric(data[col], errors="coerce").dropna()
            if s.empty:
                return "—"
            return f"{float(s.sum()) / len(s) / scale:.2f}"

        blk_col = "blockade_mbbl" if "blockade_mbbl" in data.columns else "blockade_bbl"
        blk_scale = 1.0 if blk_col == "blockade_mbbl" else 1_000_000.0
        avg_line = (
            f"{n} calendar rows · "
            f"blockade {_avg(blk_col, blk_scale)} Mbpd · "
            f"SoH {_avg('SoH')} Mbpd · "
            f"+Yanbu {_avg('SoH+Yanbu')} Mbpd · "
            f"SoH+East {_avg('SoH+East')} Mbpd · "
            f"+Yanbu+East {_avg('SoH+Yanbu+East')} Mbpd · "
            f"MTD / 7d MA through last SoH print ({as_of.date()}) · blockade gap-filled"
        )

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""
<div style="
  font-family: 'Segoe UI', system-ui, sans-serif;
  background: linear-gradient(180deg, #0b1220 0%, #121a2b 100%);
  color: #e8eef7;
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 10px;
  padding: 18px 20px 14px;
  max-width: 1100px;
">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;">
    <div>
      <div style="font-size:15px;letter-spacing:0.04em;font-weight:600;">DESK DAILY — BLOCKADE + HORMUZ</div>
      <div style="margin-top:4px;color:#8b95a5;font-size:12px;">
        Outer join on date · blockade + Hormuz in mbbl · SoH+East = SoH + east (no Yanbu)
      </div>
    </div>
    <div style="color:#5dade2;font-size:11px;white-space:nowrap;">mbbl</div>
  </div>
  <div style="margin-top:14px;max-height:480px;overflow:auto;padding-right:4px;">
    {body}
  </div>
  <div style="margin-top:14px;padding-top:10px;border-top:1px solid rgba(255,255,255,0.08);">
    <div style="font-size:13px;color:#d5dde8;">{avg_line}</div>
    <div style="margin-top:8px;font-size:11px;color:#6b7585;">Reconstructed {stamp}</div>
  </div>
</div>
"""


def spread_forward_gap_average(series: pd.Series) -> pd.Series:
    """
    Spread a print across preceding missing calendar days.

    When a pull was skipped (e.g. weekend) and the next run carries the
    cumulative volume, divide that next print by (gap days + 1) and assign
    the same daily average to each day in the gap including the print day.

    Example: 9th=16.58, 10th=NaN, 11th=27.18 → 10th=11th=13.59 (= 27.18/2).
    Trailing NaNs (no later print) stay NaN.
    """
    s = pd.to_numeric(series, errors="coerce").astype(float).copy()
    if s.empty:
        return s
    values = s.to_numpy(dtype=float, copy=True)
    n = len(values)
    i = 0
    while i < n:
        if not np.isnan(values[i]):
            i += 1
            continue
        # Start of a NaN run.
        gap_start = i
        while i < n and np.isnan(values[i]):
            i += 1
        if i >= n:
            break  # trailing gap — nothing to spread
        # values[i] is the next print; spread over [gap_start, i] inclusive.
        span = i - gap_start + 1
        daily = float(values[i]) / span
        values[gap_start : i + 1] = daily
        i += 1
    out = pd.Series(values, index=s.index, name=s.name)
    return out


def _add_dual_series_callout(
    ax,
    *,
    day: pd.Timestamp,
    blockade: float | None,
    soh: float | None,
    blockade_dod: float | None,
    soh_dod: float | None,
    blockade_color: str,
    soh_color: str,
    soh_label: str,
) -> None:
    """Lower-left chip with latest prints for both series (+ DoD when available)."""
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, VPacker

    def _dod_txt(dod: float | None) -> tuple[str, str]:
        if dod is None or (isinstance(dod, float) and np.isnan(dod)):
            return "", "#888888"
        color = "#2d6a2d" if dod >= 0 else "#a03c3c"
        return f"{dod:+.2f}", color

    date_str = pd.Timestamp(day).strftime("%d %b")
    rows = [
        TextArea(date_str, textprops=dict(size=9, weight="bold", color="black")),
    ]
    if blockade is not None and not (isinstance(blockade, float) and np.isnan(blockade)):
        dod_s, dod_c = _dod_txt(blockade_dod)
        children = [
            TextArea("Blk ", textprops=dict(size=9, color=blockade_color, weight="bold")),
            TextArea(f"{blockade:,.2f}", textprops=dict(size=9, color="black")),
        ]
        if dod_s:
            children.append(TextArea(f"  {dod_s}", textprops=dict(size=9, color=dod_c)))
        rows.append(HPacker(children=children, align="center", pad=0, sep=0))
    if soh is not None and not (isinstance(soh, float) and np.isnan(soh)):
        dod_s, dod_c = _dod_txt(soh_dod)
        children = [
            TextArea(
                f"{soh_label} ",
                textprops=dict(size=9, color=soh_color, weight="bold"),
            ),
            TextArea(f"{soh:,.2f}", textprops=dict(size=9, color="black")),
        ]
        if dod_s:
            children.append(TextArea(f"  {dod_s}", textprops=dict(size=9, color=dod_c)))
        rows.append(HPacker(children=children, align="center", pad=0, sep=0))

    pack = VPacker(children=rows, align="left", pad=0, sep=2)
    box = AnchoredOffsetbox(
        loc="lower left",
        child=pack,
        pad=0.4,
        borderpad=0.5,
        frameon=True,
        prop=dict(size=9),
    )
    box.patch.set_boxstyle("round,pad=0.35")
    box.patch.set_facecolor("white")
    box.patch.set_edgecolor("#c8c8c8")
    box.patch.set_alpha(0.95)
    ax.add_artist(box)


def plot_blockade_vs_soh_east(
    df: pd.DataFrame | None = None,
    *,
    soh_col: str = "SoH+East",
    soh_label: str = "SoH+East",
    start: str | pd.Timestamp | None = None,
    y_tick_mbbl: float = 5.0,
    ma_window: int = 7,
    show: bool = True,
) -> pd.DataFrame:
    """
    Daily lines: blockade outbound vs SoH+East loadings (mbbl).

    SoH+East = inside-gulf Hormuz loadings + east-of-Hormuz (no Yanbu/Red Sea).
    Blockade gaps are filled by spreading the next print across missing days
    (weekend / missed-pull consolidation). Dashed overlays show trailing
    ``ma_window``-day means (default 7) so the trend is readable through daily noise.
    """
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np

    from soh_morning.style import COLORS, _style_date_axis

    data = df if df is not None else join_desk_daily(write=False)
    if data.empty:
        print("No combined desk rows to plot.")
        return data

    plot = data.copy()
    plot["date"] = pd.to_datetime(plot["date"])
    plot = plot.sort_values("date").reset_index(drop=True)

    # Prefer overlap window where blockade exists (shorter history than Hormuz).
    if "blockade_mbbl" in plot.columns:
        has_blk = plot["blockade_mbbl"].notna()
        if has_blk.any() and start is None:
            start = plot.loc[has_blk, "date"].min()
    if start is not None:
        plot = plot.loc[plot["date"] >= pd.Timestamp(start)].reset_index(drop=True)

    if soh_col not in plot.columns:
        raise KeyError(f"{soh_col!r} not in combined desk columns: {list(plot.columns)}")

    day_index = plot["date"]
    blockade_raw = pd.to_numeric(plot.get("blockade_mbbl"), errors="coerce")
    blockade = spread_forward_gap_average(blockade_raw)
    soh = pd.to_numeric(plot[soh_col], errors="coerce")
    blockade.index = day_index
    soh.index = day_index
    # Same min_periods convention as morning MAV charts — no partial window at the start.
    blockade_ma = blockade.rolling(ma_window, min_periods=ma_window).mean()
    soh_ma = soh.rolling(ma_window, min_periods=ma_window).mean()

    n_filled = int((blockade.notna() & blockade_raw.isna()).sum())
    if n_filled:
        print(f"Blockade gap-fill: spread next print across {n_filled} missing day(s)")

    period_label = (
        f"{day_index.min().strftime('%Y-%m-%d')} → {day_index.max().strftime('%Y-%m-%d')}"
        if len(day_index)
        else ""
    )

    blk_color = COLORS["Exited MEG"]
    soh_color = COLORS["Entered MEG"]
    ma_label = f"{ma_window}d MA"

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(day_index))
    ax.plot(
        x,
        blockade.to_numpy(),
        color=blk_color,
        linewidth=1.5,
        marker="o",
        markersize=3,
        alpha=0.55,
        label="Blockade outbound",
        zorder=3,
    )
    ax.plot(
        x,
        soh.to_numpy(),
        color=soh_color,
        linewidth=1.5,
        marker="o",
        markersize=3,
        alpha=0.55,
        label=soh_label,
        zorder=3,
    )
    # Smoother trend on top of the daily spikes (same colors, dashed, no markers).
    ax.plot(
        x,
        blockade_ma.to_numpy(),
        color=blk_color,
        linewidth=2.5,
        linestyle="--",
        label=f"Blockade {ma_label}",
        zorder=4,
    )
    ax.plot(
        x,
        soh_ma.to_numpy(),
        color=soh_color,
        linewidth=2.5,
        linestyle="--",
        label=f"{soh_label} {ma_label}",
        zorder=4,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%d %b") for d in day_index])
    _style_date_axis(ax)

    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(y_tick_mbbl))
    ax_r = ax.twinx()
    ax_r.set_ylim(ax.get_ylim())
    ax_r.yaxis.set_major_locator(mticker.MultipleLocator(y_tick_mbbl))
    ax_r.spines["right"].set_visible(True)
    ax.callbacks.connect("ylim_changed", lambda a: ax_r.set_ylim(a.get_ylim()))

    # Callout: last date where BOTH series have a print (skip trailing one-sided days).
    both = pd.DataFrame({"blk": blockade, "soh": soh}).dropna(how="any")
    if not both.empty:
        last_day = both.index[-1]
        blk_v = float(both["blk"].iloc[-1])
        soh_v = float(both["soh"].iloc[-1])
        # DoD vs previous day that also had both prints.
        blk_dod = (
            float(both["blk"].iloc[-1] - both["blk"].iloc[-2]) if len(both) >= 2 else None
        )
        soh_dod = (
            float(both["soh"].iloc[-1] - both["soh"].iloc[-2]) if len(both) >= 2 else None
        )
        _add_dual_series_callout(
            ax,
            day=last_day,
            blockade=blk_v,
            soh=soh_v,
            blockade_dod=blk_dod,
            soh_dod=soh_dod,
            blockade_color=blk_color,
            soh_color=soh_color,
            soh_label=soh_label,
        )

    ax.set_ylabel("Volume (mbbl)")
    ax.set_title(f"Blockade outbound vs {soh_label} — {period_label}")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    if show:
        plt.show()

    out = plot[["date"]].copy()
    out["blockade_mbbl_raw"] = blockade_raw.to_numpy()
    out["blockade_mbbl"] = blockade.to_numpy()
    out[soh_label] = soh.to_numpy()
    out[f"blockade_{ma_window}d_ma"] = blockade_ma.to_numpy()
    out[f"{soh_label}_{ma_window}d_ma"] = soh_ma.to_numpy()
    return out


def build_desk_artifacts(
    *,
    refresh_outbound: bool = True,
    outbound_preset: str = DEFAULT_OUTBOUND_PRESET,
) -> pd.DataFrame:
    """Export outbound daily (optional) and write combined CSV; return combined frame."""
    outbound = None
    if refresh_outbound:
        try:
            outbound = export_outbound_daily(preset=outbound_preset)
            print(f"Wrote {OUTBOUND_DAILY} ({len(outbound)} days)")
        except Exception as exc:  # noqa: BLE001
            print(f"WARN: outbound export failed ({exc}); using existing CSV if any")
            outbound = load_outbound_daily()
    combined = join_desk_daily(outbound=outbound, write=True)
    print(f"Wrote {COMBINED_CSV} ({len(combined)} rows)")
    return combined
