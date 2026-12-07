"""Same numbers as the HTML explorer, as pandas tables and an Excel export.

Use this when you need figures to paste into an email or deck, or to check the page.

    from mix_tables import load_flows, mix, export_excel

    flows = load_flows("output/destination_flows_long.csv")

    # Q1: where is the volume going, Aug to Oct?
    t = mix(flows, by="d", start="2026-08", end="2026-10")
    t["share"], t["kbd"], t["d_share"], t["change"]

    # Q2: grades going into China
    mix(flows, by="g", start="2026-08", end="2026-10", focus={"d": "China"})["share"]

    # Where Murban goes
    mix(flows, by="d", start="2026-08", end="2026-10", focus={"g": "Murban"})["share"]

    export_excel(flows, "output/destination_mix.xlsx", start="2026-08", end="2026-10")

    # Dark STS offset on/off: "reported" (off), "linked" (grade-matched only) or "all"
    mix(flows, by="d", start="2026-08", end="2026-10", attribution="reported")["kbd"]

    # Where Fujairah and Yanbu crude goes
    mix(flows, by="d", start="2026-08", end="2026-10", port="Fujairah")["share"]
    mix(flows, by="d", start="2026-08", end="2026-10", focus={"p": "Yanbu"})["share"]

    # Grade groups (GRADE_GROUPS in build_explorer.py): g1 = level 1, g2 = level 2
    mix(flows, by="g1", start="2026-08", end="2026-10", focus={"d": "China"})["kbd"]
    mix(flows, by="g", start="2026-08", end="2026-10", focus={"g1": "UAE"})["kbd"]   # drill into UAE

Column codes: d = destination, g = grade, g1 / g2 = grade group levels, o = origin country, p = loading port,
t = terminal, s = status.
"""
from __future__ import annotations

import pandas as pd

from build_explorer import normalise

UNKNOWN = "(unknown)"
DIM_NAMES = {"d": "destination", "g": "grade", "g1": "grade group", "g2": "grade subgroup",
             "o": "origin country", "p": "loading port", "t": "terminal",
             "a": "attribution"}
# Same levels as the page's "Dark STS offset" control (see dark_sts_offset in goo_sts.py).
LEVEL_METHODS = {"reported": set(),
                 "linked": {"goo_dark_sts_grade", "sts_link", "same_vessel", "ais_declared"},
                 "all": {"goo_dark_sts_grade", "goo_dark_sts_mix", "sts_link", "same_vessel", "ais_declared",
                         "goo_estimate"}}
METHOD_LABEL = {"reported": "Reported", "goo_dark_sts_grade": "Dark STS, same grade",
                "goo_dark_sts_mix": "Dark STS, daughter mix", "sts_link": "STS link", "same_vessel": "Same vessel reload",
                "ais_declared": "AIS declared", "goo_estimate": "GoO STS estimate", "unresolved": "Unresolved"}


def load_flows(csv_path) -> pd.DataFrame:
    f = normalise(pd.read_csv(csv_path))
    f["date"] = pd.to_datetime(f["day"], unit="D")
    # Data bounds come from the whole file, before any filter, exactly like the page.
    f.attrs["data_min"], f.attrs["data_max"] = f["date"].min(), f["date"].max()
    return f


def _periods(start: str, end: str, grain: str, dmin, dmax) -> pd.DataFrame:
    rs = pd.Period(start, "M").start_time
    re = pd.Period(end, "M").end_time.normalize()
    lo, hi = max(rs, dmin), min(re, dmax)
    rows = []
    if grain == "M":
        for p in pd.period_range(start, end, freq="M"):
            a, b = max(p.start_time, lo), min(p.end_time.normalize(), hi)
            rows.append((p.start_time, p.strftime("%b-%y"), (b - a).days + 1))
    else:  # weeks starting Monday; weeks cut below 4 days by the range edges are dropped
        w = rs - pd.Timedelta(days=rs.weekday())
        while w <= re:
            a, b = max(w, lo), min(w + pd.Timedelta(days=6), hi)
            days = (b - a).days + 1
            if days >= 4:
                rows.append((w, f"w/c {w.day} {w:%b}", days))
            w += pd.Timedelta(days=7)
    P = pd.DataFrame(rows, columns=["start", "label", "days"])
    return P[P["days"] > 0].reset_index(drop=True), rs, re


def mix(flows: pd.DataFrame, by: str = "d", start: str = "2026-08", end: str = "2026-10",
        grain: str = "M", status=None, origin=None, port=None, focus: dict | None = None,
        known_only: bool = True, top_n: int = 12, attribution: str = "all") -> dict[str, pd.DataFrame]:
    """Rows = top_n values of `by` (+ Other, + (unknown) for destinations), columns = periods.

    Returns bbl, kbd, share, d_kbd, d_share (vs previous period) and change (first to last).
    known_only: destination shares exclude cargoes with no known destination.
    focus: e.g. {"d": "China"} keeps only those cargoes before breaking down by `by`.
    """
    P, rs, re = _periods(start, end, grain, flows.attrs["data_min"], flows.attrs["data_max"])
    f = flows[(flows["date"] >= rs) & (flows["date"] <= re)].copy()
    use = f["am"].isin(LEVEL_METHODS[attribution])
    f["d"] = f["d"].where(use, f["d0"])
    f["a"] = f["am"].map(METHOD_LABEL).where(use, f["d0"].eq(UNKNOWN).map({True: "Unresolved", False: "Reported"}))
    if status:
        f = f[f["s"].isin(status)]
    if origin:
        f = f[f["o"] == origin]
    if port:
        f = f[f["p"] == port]
    for col, val in (focus or {}).items():
        f = f[f[col].isin(val if isinstance(val, (list, set, tuple)) else [val])]

    key = f["date"].dt.to_period("M").dt.start_time if grain == "M" else \
        f["date"] - pd.to_timedelta(f["date"].dt.weekday, unit="D")
    f = f.assign(period=key)
    f = f[f["period"].isin(P["start"])]

    bbl = f.pivot_table(index=by, columns="period", values="v", aggfunc="sum", fill_value=0)
    bbl = bbl.reindex(columns=P["start"], fill_value=0)
    bbl.columns = P["label"]

    unk = bbl.loc[[UNKNOWN]] if (by == "d" and UNKNOWN in bbl.index) else None
    known = bbl.drop(index=UNKNOWN, errors="ignore")
    order = known.sum(axis=1).sort_values(ascending=False).index
    top, rest = known.loc[order[:top_n]], known.loc[order[top_n:]]
    parts = [top]
    if len(rest):
        parts.append(rest.sum().to_frame("Other").T)
    if unk is not None:
        parts.append(unk)
    bbl = pd.concat(parts)
    bbl.index.name = DIM_NAMES[by]

    days = P["days"].to_numpy()
    kbd = bbl / days / 1000
    denom = bbl.drop(index=UNKNOWN, errors="ignore").sum() if (by == "d" and known_only) else bbl.sum()
    share = bbl.div(denom.replace(0, pd.NA)) * 100
    if by == "d" and known_only and UNKNOWN in share.index:
        share.loc[UNKNOWN] = pd.NA

    first, last = kbd.columns[0], kbd.columns[-1]
    change = pd.DataFrame({
        f"kbd {first} to {last}": kbd[last] - kbd[first],
        f"share pp {first} to {last}": share[last] - share[first],
    })
    kbd.loc["Total"] = kbd.sum()
    return {
        "bbl": bbl, "kbd": kbd, "share": share,
        "d_kbd": kbd.diff(axis=1).iloc[:, 1:], "d_share": share.diff(axis=1).iloc[:, 1:],
        "change": change, "periods": P,
    }


def grade_by_destination(flows, start, end, grain="M", status=None, origin=None,
                         dests=None, known_only=True, top_dests=12) -> pd.DataFrame:
    """Long table: period, destination, grade, kb/d and share of that destination's intake."""
    top = mix(flows, "d", start, end, grain, status, origin, known_only=known_only, top_n=top_dests)
    dests = dests or [d for d in top["bbl"].index if d not in ("Other", UNKNOWN)]
    out = []
    for d in dests:
        t = mix(flows, "g", start, end, grain, status, origin, focus={"d": d}, top_n=99)
        k = t["kbd"].drop(index="Total").stack().rename("kbd")
        s = t["share"].stack().rename("share_of_destination_pct")
        out.append(pd.concat([k, s], axis=1).reset_index().assign(destination=d))
    long = pd.concat(out, ignore_index=True).rename(columns={"label": "period"})
    return long[["period", "destination", "grade", "kbd", "share_of_destination_pct"]]


def export_excel(flows, path, start, end, grain="M", status=None, origin=None, known_only=True):
    d = mix(flows, "d", start, end, grain, status, origin, known_only=known_only)
    g = mix(flows, "g", start, end, grain, status, origin, known_only=known_only)
    long = grade_by_destination(flows, start, end, grain, status, origin, known_only=known_only)
    with pd.ExcelWriter(path) as xw:
        for name, t in (("dest_kbd", d["kbd"]), ("dest_share", d["share"]), ("dest_mom_share", d["d_share"]),
                        ("dest_mom_kbd", d["d_kbd"]), ("dest_change", d["change"]),
                        ("grade_kbd", g["kbd"]), ("grade_share", g["share"]), ("grade_change", g["change"])):
            t.round(1).to_excel(xw, sheet_name=name)
        long.round(1).to_excel(xw, sheet_name="grade_x_dest", index=False)
        d["periods"].to_excel(xw, sheet_name="periods", index=False)
    print(f"Wrote {path}")
