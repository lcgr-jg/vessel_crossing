"""§10f MTD loadings tables + manual-adjustment monthly pivots."""

from __future__ import annotations

import re
from datetime import date

import pandas as pd
from IPython.display import display

from soh_morning.crossings import PeriodContext


def mtd_country_loadings_table(
    kpler_daily_mbbl: pd.DataFrame,
    manual_daily_mbbl: pd.DataFrame,
    *,
    as_of: date | None = None,
) -> pd.DataFrame:
    """Summarise Hormuz-side Kpler + manual loadings by country for the MTD window."""
    as_of_ts = pd.Timestamp(as_of).normalize()
    mtd_start = as_of_ts.replace(day=1)
    mtd_end = as_of_ts
    mtd_days = (mtd_end - mtd_start).days + 1

    kpler_mtd = kpler_daily_mbbl.loc[mtd_start:mtd_end].sum()
    manual_mtd = manual_daily_mbbl.loc[mtd_start:mtd_end].sum()

    countries = sorted(set(kpler_mtd.index) | set(manual_mtd.index))
    rows = []
    for country in countries:
        kpler_mbbl = float(kpler_mtd.get(country, 0.0))
        manual_mbbl = float(manual_mtd.get(country, 0.0))
        total_mbbl = kpler_mbbl + manual_mbbl
        total_kb = total_mbbl * 1_000.0
        rows.append(
            {
                "origin_country": country,
                "kpler_kb": kpler_mbbl * 1_000.0,
                "manual_kb": manual_mbbl * 1_000.0,
                "total_kb": total_kb,
                "total_kbd": total_kb / mtd_days if mtd_days else float("nan"),
            }
        )

    out = pd.DataFrame(rows).sort_values("total_kb", ascending=False).reset_index(drop=True)
    totals = {
        "origin_country": "TOTAL",
        "kpler_kb": out["kpler_kb"].sum(),
        "manual_kb": out["manual_kb"].sum(),
        "total_kb": out["total_kb"].sum(),
        "total_kbd": out["total_kb"].sum() / mtd_days if mtd_days else float("nan"),
    }
    out = pd.concat([out, pd.DataFrame([totals])], ignore_index=True)
    out.attrs["mtd_start"] = mtd_start
    out.attrs["mtd_end"] = mtd_end
    out.attrs["mtd_days"] = mtd_days
    return out


def _mtd_filter_yanbu_loads(loads: pd.DataFrame) -> pd.DataFrame:
    if loads is None or loads.empty:
        return pd.DataFrame()
    name_cols = [
        c
        for c in ("zone_name", "installation_name", "location_name", "origin_location_name")
        if c in loads.columns
    ]
    if not name_cols:
        return pd.DataFrame()

    def _hit(row) -> bool:
        zone = str(row.get("zone_name", "") or "").strip().lower()
        if zone and re.search(r"(?<![a-z])yanbu(?![a-z])", zone):
            return True
        if zone and re.search(r"(?<![a-z])muajjiz(?![a-z])", zone):
            return True
        if not zone:
            blob = " ".join(str(row.get(c, "") or "") for c in name_cols).lower()
            return bool(
                re.search(r"(?<![a-z])yanbu(?![a-z])", blob)
                or re.search(r"(?<![a-z])muajjiz(?![a-z])", blob)
            )
        return False

    return loads.loc[loads.apply(_hit, axis=1)].copy()


def _mtd_filter_east_loads(
    loads: pd.DataFrame,
    *,
    include_jask: bool = False,
) -> pd.DataFrame:
    if loads is None or loads.empty or "route_bucket" not in loads.columns:
        return pd.DataFrame()
    east = loads.loc[loads["route_bucket"].astype(str).eq("bypass_east")].copy()
    if east.empty:
        return east
    if not include_jask:
        name_cols = [
            c
            for c in ("zone_name", "installation_name", "location_name", "origin_location_name")
            if c in east.columns
        ]
        if name_cols:
            blob = (
                east[name_cols].astype("string").fillna("").agg(" ".join, axis=1).str.lower()
            )
            east = east.loc[
                ~blob.str.contains(r"(?<![a-z])jask(?![a-z])", regex=True, na=False)
            ]
    return east


def mtd_yanbu_east_loadings_table(
    loads: pd.DataFrame,
    *,
    as_of: date | None = None,
    include_jask: bool = False,
) -> pd.DataFrame:
    as_of_ts = pd.Timestamp(as_of).normalize()
    mtd_start = as_of_ts.replace(day=1)
    mtd_end = as_of_ts
    mtd_days = (mtd_end - mtd_start).days + 1

    def _country_rows(sub: pd.DataFrame, bucket: str) -> list[dict]:
        if sub.empty or "load_day" not in sub.columns:
            return []
        in_mtd = sub.loc[
            (sub["load_day"] >= mtd_start) & (sub["load_day"] <= mtd_end)
        ].copy()
        if in_mtd.empty:
            return []
        if "origin_country" not in in_mtd.columns:
            in_mtd["origin_country"] = "Unknown"
        grouped = (
            in_mtd.groupby("origin_country", dropna=False)["volume_bbl"].sum() / 1_000.0
        )
        rows = []
        for country, kb in grouped.items():
            rows.append(
                {
                    "bucket": bucket,
                    "origin_country": str(country) if pd.notna(country) else "Unknown",
                    "kpler_kb": float(kb),
                    "total_kb": float(kb),
                    "total_kbd": float(kb) / mtd_days if mtd_days else float("nan"),
                }
            )
        return rows

    yanbu = _mtd_filter_yanbu_loads(loads)
    east = _mtd_filter_east_loads(loads, include_jask=include_jask)
    rows = _country_rows(yanbu, "Yanbu") + _country_rows(east, "East")
    out = pd.DataFrame(
        rows,
        columns=["bucket", "origin_country", "kpler_kb", "total_kb", "total_kbd"],
    )
    if out.empty:
        out = pd.DataFrame(
            [
                {
                    "bucket": "TOTAL",
                    "origin_country": "",
                    "kpler_kb": 0.0,
                    "total_kb": 0.0,
                    "total_kbd": 0.0,
                }
            ]
        )
    else:
        bucket_rank = {"Yanbu": 0, "East": 1}
        out["_rank"] = out["bucket"].map(bucket_rank).fillna(9)
        out = (
            out.sort_values(["_rank", "total_kb"], ascending=[True, False])
            .drop(columns="_rank")
            .reset_index(drop=True)
        )
        totals = {
            "bucket": "TOTAL",
            "origin_country": "",
            "kpler_kb": out["kpler_kb"].sum(),
            "total_kb": out["total_kb"].sum(),
            "total_kbd": out["total_kb"].sum() / mtd_days if mtd_days else float("nan"),
        }
        out = pd.concat([out, pd.DataFrame([totals])], ignore_index=True)

    out.attrs["mtd_start"] = mtd_start
    out.attrs["mtd_end"] = mtd_end
    out.attrs["mtd_days"] = mtd_days
    out.attrs["include_jask"] = include_jask
    return out


def show_mtd_tables(
    ctx: PeriodContext,
    *,
    load_kpler_hz: pd.DataFrame,
    load_manual_hz: pd.DataFrame,
    realized_loads: pd.DataFrame,
    include_jask: bool = False,
    as_of: date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Display the two MTD tables from the morning Word report.

    as_of overrides ctx.end so you can pin MTD to a prior month-end
    (e.g. on the 1st, pass the last day of the previous month).
    """
    as_of = as_of or ctx.end
    mtd = mtd_country_loadings_table(load_kpler_hz, load_manual_hz, as_of=as_of)
    print(
        f"MTD Hormuz-side loadings by country: "
        f"{mtd.attrs['mtd_start'].date()} -> {mtd.attrs['mtd_end'].date()} "
        f"({mtd.attrs['mtd_days']} days, incl. manual/auto adjustments)"
    )
    display(
        mtd.round(
            {"kpler_kb": 1, "manual_kb": 1, "total_kb": 1, "total_kbd": 2}
        )
    )

    ye = mtd_yanbu_east_loadings_table(
        realized_loads, as_of=as_of, include_jask=include_jask
    )
    jask_note = "incl. Jask" if include_jask else "excl. Jask"
    print(
        f"\nMTD Yanbu + East loadings (separate from Hormuz): "
        f"{ye.attrs['mtd_start'].date()} -> {ye.attrs['mtd_end'].date()} "
        f"({ye.attrs['mtd_days']} days; East = Oman/UAE, {jask_note})"
    )
    display(ye.round({"kpler_kb": 1, "total_kb": 1, "total_kbd": 2}))
    return mtd, ye


def manual_adjustments_monthly(
    manual_adj: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Word-report 'Manual adjustments' pivots: mb by terminal×month and mbd.

    Expects columns load_day, terminal_id, volume_mbbl (enabled rows already filtered).
    """
    if manual_adj is None or manual_adj.empty:
        empty = pd.DataFrame()
        return empty, empty

    df = manual_adj.copy()
    df["load_day"] = pd.to_datetime(df["load_day"])
    df["month"] = df["load_day"].dt.month
    if "terminal_id" not in df.columns:
        df["terminal_id"] = "unknown"
    df["terminal_id"] = df["terminal_id"].fillna("unknown").astype(str)

    mb = (
        df.groupby(["terminal_id", "month"], dropna=False)["volume_mbbl"]
        .sum()
        .unstack("month", fill_value=0.0)
        .sort_index()
    )
    # days in each calendar month present in the data (for mbd)
    days = (
        df.assign(day=df["load_day"].dt.normalize())
        .groupby("month")["day"]
        .nunique()
    )
    mbd = mb.copy()
    for col in mbd.columns:
        n = float(days.get(col, 0)) or float("nan")
        mbd[col] = mbd[col] / n if n == n else float("nan")

    print("(mb)/Month")
    display(mb.round(2))
    print("\nmbd")
    display(mbd.round(2))
    if not mbd.empty:
        print("\nTotal mbd by month:")
        display(mbd.sum(axis=0).round(2).to_frame("Total").T)
    return mb, mbd
