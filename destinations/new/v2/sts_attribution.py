"""Resolve Gulf cargoes with unknown destinations using Gulf of Oman (GoO) STS loadings.

Replaces the manual reallocation on the summary sheet. Each unknown Gulf cargo is matched
to the GoO loadings it most plausibly fed, in tiers from strongest to weakest evidence:

  sts_link      The Gulf cargo names its STS counterparty and that vessel loads in the GoO
                within a few days of the STS date (or the GoO receiver names the Gulf vessel).
  same_vessel   The same vessel reloads in the GoO shortly after arriving there.
  ais_declared  The vessel's AIS destination names a country (only if the CSV has AIS columns).
  goo_estimate  Still-unknown STS/hub cargoes take the destination mix of GoO receivers that
                loaded in their arrival window and have spare volume. This is an estimate.
  unresolved    Whatever is left.

Rules that keep the numbers honest:
  * Barrels stay in the month the Gulf cargo loaded, not the month of the STS.
  * Each GoO loading's volume can be used once. GoO loadings already linked to a Gulf cargo
    with a known destination are used up first, so those barrels are never counted twice.
  * A Gulf cargo can never receive more than its own volume, and nothing is added to totals,
    so (unknown) can't go negative.
  * GoO loadings with a specific grade (e.g. Basrah Med.) only match Gulf cargoes of that grade.
    Generic grades (ME, Crude) match any grade.

Usage:
    python sts_attribution.py output/destination_flows_long.csv output/goo_loadings_long.csv
    python sts_attribution.py gulf.csv goo_loadings_long.xlsx -o attributed.csv --audit audit.xlsx

    from sts_attribution import attribute, Config
    flows, audit = attribute(gulf_df, goo_df, Config(est_window=(-2, 10)))
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

UNKNOWN = "(unknown)"
GENERIC_GRADES = {"ME", "Crude", UNKNOWN, ""}
NON_COUNTRIES = {"Status", "Unknown", "Other", "FOR ORDERS", "For Orders", ""}
HUB_COUNTRIES = {"United Arab Emirates", "Oman"}      # an AIS destination here usually means the STS hub
LINKED_METHODS = ("sts_link", "same_vessel", "ais_declared")
ESTIMATED_METHODS = ("goo_estimate",)
DATE_COLS = ("load_ts", "exit_ts", "discharge_ts", "sts_ts")


@dataclass
class Config:
    link_window_days: int = 5        # |GoO receiver load - giver's STS date| for a named counterparty
    reverse_window_days: int = 10    # |GoO receiver load - giver's hub arrival| when only the receiver names the giver
    max_voyage_days: int = 45        # a GoO receiver must load within this many days after the giver loaded
    same_vessel_max_days: int = 10   # same IMO loads in the GoO within this many days of its hub arrival
    transit_days: int = 3            # Gulf exit -> GoO arrival, used when discharge_ts is missing
    est_window: tuple = (-2, 15)     # GoO receivers loading in [arrival - 2d, arrival + 15d] can feed an estimate
    estimate_details: tuple = ("sts_or_hub",)   # dest_status_detail values eligible for goo_estimate
    use_ais: bool = True


# ---------------------------------------------------------------- preparation
def _is_unknown(s: pd.Series) -> pd.Series:
    return s.isna() | s.astype(str).str.strip().isin(["", UNKNOWN, "nan"])


def _prep_gulf(g: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    g = g.copy().reset_index(drop=True)
    for c in DATE_COLS:
        if c in g.columns:
            g[c] = pd.to_datetime(g[c], errors="coerce")
    g["row_id"] = np.arange(len(g))
    g["dest_original"] = g["dest_for_matrix"].where(~_is_unknown(g["dest_for_matrix"]), UNKNOWN)
    g["unknown"] = g["dest_original"].eq(UNKNOWN)
    g["arr"] = g.get("discharge_ts", pd.Series(pd.NaT, index=g.index))
    g["arr"] = g["arr"].fillna(g["exit_ts"] + pd.Timedelta(days=cfg.transit_days)) if "exit_ts" in g else g["arr"]
    g["arr"] = g["arr"].fillna(g["load_ts"] + pd.Timedelta(days=cfg.transit_days + 2))
    g["grade_key"] = g["grade_for_matrix"].fillna(UNKNOWN).astype(str)
    return g


def _prep_goo(o: pd.DataFrame) -> pd.DataFrame:
    o = o.copy().reset_index(drop=True)
    for c in DATE_COLS:
        if c in o.columns:
            o[c] = pd.to_datetime(o[c], errors="coerce")
    o["goo_id"] = np.arange(len(o))
    o["dest"] = o["dest_for_matrix"].where(~_is_unknown(o["dest_for_matrix"]), UNKNOWN)
    o["grade_key"] = o["grade_for_matrix"].fillna(UNKNOWN).astype(str)
    o["generic"] = o["grade_key"].isin(GENERIC_GRADES)
    o["cap"] = o["volume_bbl"].astype(float)
    for c in ("used_known", "used_link", "used_same", "used_est"):
        o[c] = 0.0
    return o


def _grade_ok(giver_grade: str, goo_rows: pd.DataFrame) -> pd.Series:
    return goo_rows["generic"] | goo_rows["grade_key"].eq(giver_grade) | (giver_grade in GENERIC_GRADES)


# ---------------------------------------------------------------- tier 1: explicit links
def _link_pairs(g: pd.DataFrame, o: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Candidate giver -> receiver pairs with direction flags and a time gap in days."""
    cols = ["row_id", "goo_id", "fw", "rv", "gap"]
    found = []
    if {"sts_counterparty_imo", "sts_ts"} <= set(g.columns):
        fw = g[g["sts_counterparty_imo"].notna() & g["sts_ts"].notna()]
        fw = fw[["row_id", "sts_counterparty_imo", "sts_ts", "load_ts"]].merge(
            o[["goo_id", "imo", "load_ts"]], left_on="sts_counterparty_imo", right_on="imo", suffixes=("", "_goo"))
        gap = (fw["load_ts_goo"] - fw["sts_ts"]).abs()
        fw = fw[(gap <= pd.Timedelta(days=cfg.link_window_days)) & (fw["load_ts_goo"] >= fw["load_ts"])]
        found.append(fw.assign(fw=True, rv=False, gap=gap.dt.total_seconds() / 86400)[cols])
    if "sts_counterparty_imo" in o.columns:
        rv = o[o["sts_counterparty_imo"].notna()][["goo_id", "sts_counterparty_imo", "load_ts"]].merge(
            g[["row_id", "imo", "load_ts", "arr"]], left_on="sts_counterparty_imo", right_on="imo", suffixes=("_goo", ""))
        lag = rv["load_ts_goo"] - rv["load_ts"]
        gap = (rv["load_ts_goo"] - rv["arr"]).abs()
        rv = rv[(lag >= pd.Timedelta(0)) & (lag <= pd.Timedelta(days=cfg.max_voyage_days))
                & (gap <= pd.Timedelta(days=cfg.reverse_window_days))]
        found.append(rv.assign(fw=False, rv=True, gap=gap.dt.total_seconds() / 86400)[cols])
    if not found:
        return pd.DataFrame(columns=cols + ["strength"])
    p = pd.concat(found).groupby(["row_id", "goo_id"], as_index=False).agg(fw=("fw", "max"), rv=("rv", "max"),
                                                                           gap=("gap", "min"))
    p["strength"] = p["fw"].astype(int) + p["rv"].astype(int)   # 2 = both vessels name each other
    return p.sort_values(["strength", "gap"], ascending=[False, True])


def _draw(o: pd.DataFrame, ids, need: float, col: str):
    """Take up to `need` barrels from GoO rows `ids`, pro rata to their spare volume."""
    ids = [i for i in ids if o.at[i, "cap"] > 0]
    avail = o.loc[ids, "cap"]
    total = avail.sum()
    if total <= 0 or need <= 0:
        return []
    take = min(need, total)
    out = []
    for i, a in avail.items():
        v = take * a / total
        o.at[i, "cap"] -= v
        o.at[i, col] += v
        out.append((i, v))
    return out


# ---------------------------------------------------------------- main
def attribute(gulf: pd.DataFrame, goo: pd.DataFrame, cfg: Config | None = None):
    cfg = cfg or Config()
    g, o = _prep_gulf(gulf, cfg), _prep_goo(goo)
    o_idx = o.set_index("goo_id", drop=False)
    resid = g.set_index("row_id")["volume_bbl"].astype(float).where(g.set_index("row_id")["unknown"], 0.0)
    parts = []   # (row_id, dest, method, volume, via_goo_id or None)

    # Tier 1: explicit links, strongest first (both vessels name each other, then smallest time gap).
    # A giver whose destination is already known only uses up a receiver's volume when the two
    # destinations agree; a disagreement means the counterparty field is stale, so the link is dropped.
    conflicts = []
    pairs = _link_pairs(g, o, cfg)
    pairs = pairs.join(g.set_index("row_id")[["unknown", "dest_original", "grade_key"]], on="row_id")
    pairs = pairs.join(o_idx[["dest", "grade_key", "generic"]].rename(columns={"grade_key": "goo_grade"}), on="goo_id")
    grade_ok = pairs["generic"] | pairs["goo_grade"].eq(pairs["grade_key"]) | pairs["grade_key"].isin(GENERIC_GRADES)
    clash = ~pairs["unknown"] & pairs["dest"].ne(pairs["dest_original"])
    conflicts = pairs[clash | ~grade_ok]
    pairs = pairs[~clash & grade_ok]
    known_left = g.set_index("row_id")["volume_bbl"].astype(float)
    for known_pass in (True, False):          # consistent known-destination givers first
        for r in pairs[~pairs["unknown"] == known_pass].itertuples():
            i, rid = r.goo_id, r.row_id
            if known_pass:
                v = min(known_left[rid], o_idx.at[i, "cap"])
                known_left[rid] -= v
                o_idx.at[i, "cap"] -= v
                o_idx.at[i, "used_known"] += v
            else:
                v = min(resid[rid], o_idx.at[i, "cap"])
                if v <= 0:
                    continue
                resid[rid] -= v
                o_idx.at[i, "cap"] -= v
                o_idx.at[i, "used_link"] += v
                parts.append((rid, o_idx.at[i, "dest"], "sts_link", v, i))

    # Tier 2: the same vessel reloads in the GoO soon after arriving.
    for rid in g[g["unknown"]].sort_values("arr")["row_id"]:
        if resid[rid] <= 0:
            continue
        row = g.loc[rid]
        lag = o_idx["load_ts"] - row["arr"]
        cand = o_idx[(o_idx["imo"] == row["imo"]) & (o_idx["load_ts"] >= row["load_ts"])
                     & (lag >= pd.Timedelta(0)) & (lag <= pd.Timedelta(days=cfg.same_vessel_max_days))]
        cand = cand[_grade_ok(row["grade_key"], cand)]
        for i, v in _draw(o_idx, cand.index, resid[rid], "used_same"):
            resid[rid] -= v
            parts.append((rid, o_idx.at[i, "dest"], "same_vessel", v, i))

    # Tier 3: AIS-declared destination, when the Gulf CSV carries it.
    ais_col = next((c for c in ("ais_country_region", "ais_dest_country") if c in g.columns), None)
    if cfg.use_ais and ais_col:
        country = g[ais_col].astype(str).str.split(",").str[0].str.strip()
        for rid in g[g["unknown"]]["row_id"]:
            c = country[rid]
            if resid[rid] > 0 and c not in NON_COUNTRIES and c != "nan" and c not in HUB_COUNTRIES:
                parts.append((rid, c, "ais_declared", resid[rid], None))
                resid[rid] = 0.0

    # Tier 4: estimate from the destination mix of GoO receivers in the arrival window.
    lo, hi = (pd.Timedelta(days=d) for d in cfg.est_window)
    eligible = g[g["unknown"] & g["dest_status_detail"].isin(cfg.estimate_details)] \
        if "dest_status_detail" in g.columns else g[g["unknown"]]
    known_dest = o_idx["dest"].ne(UNKNOWN)
    for rid in eligible.sort_values("arr")["row_id"]:
        if resid[rid] <= 0:
            continue
        row = g.loc[rid]
        cand = o_idx[known_dest & (o_idx["cap"] > 0)
                     & (o_idx["load_ts"] >= row["arr"] + lo) & (o_idx["load_ts"] <= row["arr"] + hi)
                     & (o_idx["load_ts"] >= row["load_ts"])]
        cand = cand[_grade_ok(row["grade_key"], cand)]
        for i, v in _draw(o_idx, cand.index, resid[rid], "used_est"):
            resid[rid] -= v
            parts.append((rid, o_idx.at[i, "dest"], "goo_estimate", v, i))

    for rid, v in resid.items():
        if v > 0.5:
            parts.append((rid, UNKNOWN, "unresolved", v, None))

    # ------------------------------------------------------------ assemble outputs
    P = pd.DataFrame(parts, columns=["row_id", "dest", "method", "vol", "goo_id"])
    known = g[~g["unknown"]].assign(dest_for_matrix=g["dest_original"], attrib_method="reported",
                                    attrib_via="", attrib_share=1.0)
    if len(P):
        via = o_idx[["vessel_name", "load_ts"]].rename(columns={"vessel_name": "via_name", "load_ts": "via_load"})
        P = P.join(via, on="goo_id")
        P["via"] = np.where(P["via_name"].notna(),
                            P["via_name"].astype(str) + " " + P["via_load"].dt.strftime("%d %b").fillna(""), "")
        agg = (P.groupby(["row_id", "dest", "method"], as_index=False)
               .agg(vol=("vol", "sum"), via=("via", lambda s: "; ".join(sorted({x for x in s if x})))))
        base = g.set_index("row_id")
        split = agg.join(base, on="row_id")
        split["attrib_share"] = split["vol"] / split["volume_bbl"]
        split["volume_bbl"] = split["vol"]
        split["dest_for_matrix"] = split["dest"]
        split["attrib_method"] = split["method"]
        split["attrib_via"] = split["via"]
        split = split.drop(columns=["vol", "dest", "method", "via"])
        out = pd.concat([known, split], ignore_index=True)
    else:
        out = known
    out = out.sort_values(["load_ts", "row_id"]).drop(columns=["unknown", "arr", "grade_key"])

    audit = _audit(g, o_idx, P, out, conflicts)
    return out, audit


def _audit(g, o, P, out, conflicts) -> dict:
    month = out["load_ts"].dt.to_period("M").astype(str)
    summary = (out.assign(month=month).pivot_table(index="month", columns="attrib_method", values="volume_bbl",
                                                    aggfunc="sum", fill_value=0) / 1e6).round(2)
    summary["unknown_before"] = (g[g["unknown"]].groupby(g["load_ts"].dt.to_period("M").astype(str))
                                 ["volume_bbl"].sum() / 1e6).round(2)
    goo_use = o[["vessel_name", "imo", "load_ts", "dest", "grade_key", "volume_bbl",
                 "used_known", "used_link", "used_same", "used_est", "cap"]].rename(
        columns={"cap": "not_traced_to_gulf", "grade_key": "grade"})
    links = pd.DataFrame()
    if len(P):
        links = P.join(g.set_index("row_id")[["vessel_name", "load_ts", "origin_terminal", "grade_for_matrix",
                                              "volume_bbl", "dest_status_detail"]], on="row_id")
        links = links.rename(columns={"vessel_name": "gulf_vessel", "load_ts": "gulf_load",
                                      "volume_bbl": "gulf_volume", "vol": "attributed_bbl", "via_name": "goo_vessel",
                                      "via_load": "goo_load"}).drop(columns=["goo_id", "via"])
    clash = conflicts.join(g.set_index("row_id")[["vessel_name", "load_ts", "grade_for_matrix"]], on="row_id") \
        .join(o[["vessel_name", "load_ts"]].rename(columns={"vessel_name": "goo_vessel", "load_ts": "goo_load"}),
              on="goo_id").drop(columns=["unknown", "generic", "grade_key"], errors="ignore") if len(conflicts) else conflicts
    return {"summary_mb": summary, "allocations": links, "goo_usage": goo_use, "link_conflicts": clash}


def write_audit(audit: dict, path) -> None:
    with pd.ExcelWriter(path) as xw:
        for name, df in audit.items():
            df.to_excel(xw, sheet_name=name[:31], index=(name == "summary_mb"))


def _read(path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        xl = pd.ExcelFile(path)
        sheet = "goo_loadings_long" if "goo_loadings_long" in xl.sheet_names else xl.sheet_names[0]
        return pd.read_excel(xl, sheet_name=sheet)
    return pd.read_csv(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gulf", help="destination_flows_long.csv (Gulf loadings)")
    ap.add_argument("goo", help="goo_loadings_long.csv or .xlsx (Gulf of Oman STS loadings)")
    ap.add_argument("-o", "--out", help="attributed CSV (default: <gulf>_attributed.csv)")
    ap.add_argument("--audit", help="audit workbook (default: sts_attribution_audit.xlsx next to the output)")
    ap.add_argument("--no-estimate", action="store_true", help="skip the goo_estimate tier")
    a = ap.parse_args()
    cfg = Config(estimate_details=() if a.no_estimate else Config.estimate_details)
    flows, audit = attribute(_read(a.gulf), _read(a.goo), cfg)
    out = Path(a.out) if a.out else Path(a.gulf).with_name(Path(a.gulf).stem + "_attributed.csv")
    flows.to_csv(out, index=False)
    write_audit(audit, a.audit or out.with_name("sts_attribution_audit.xlsx"))
    print(f"Wrote {out}")
    print(audit["summary_mb"].to_string())
