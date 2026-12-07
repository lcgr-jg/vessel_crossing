"""First draft: Gulf of Oman unknown-mother STS as a virtual origin.

These rows are a hint for where barrels with a lost destination may have gone.
They are not Kpler fixtures. Volume is capped later so we never assign more
than the origin book lost, or more than showed up in GoO.
"""

from __future__ import annotations

import pandas as pd

from destinations.unknowns import unknown_mother_proxy_flows

# Specific grades only. Generic labels (Crude, ME) are left unassigned.
GRADE_ORIGIN_COUNTRY = {
    "murban": "United Arab Emirates",
    "das": "United Arab Emirates",
    "zakum": "United Arab Emirates",
    "upper zakum": "United Arab Emirates",
    "umm lulu": "United Arab Emirates",
    "fateh": "United Arab Emirates",
    "mubarraz": "United Arab Emirates",
    "uae crude": "United Arab Emirates",
    "basrah": "Iraq",
    "basrah hy": "Iraq",
    "basrah hy.": "Iraq",
    "basrah med": "Iraq",
    "basrah med.": "Iraq",
    "basrah light": "Iraq",
    "basrah lt": "Iraq",
    "basrah lt.": "Iraq",
    "arab": "Saudi Arabia",
    "arab hy": "Saudi Arabia",
    "arab hy.": "Saudi Arabia",
    "arab lt": "Saudi Arabia",
    "arab lt.": "Saudi Arabia",
    "arab light": "Saudi Arabia",
    "arab m": "Saudi Arabia",
    "arab medium": "Saudi Arabia",
    "arab xlt": "Saudi Arabia",
    "arab xlt.": "Saudi Arabia",
    "arab extra light": "Saudi Arabia",
    "kuwait": "Kuwait",
    "kuwait crude": "Kuwait",
    "kec": "Kuwait",
    "qatar land": "Qatar",
    "qatar mar": "Qatar",
    "qatar mar.": "Qatar",
    "shaheen": "Qatar",
    "al shaheen": "Qatar",
    "rayyan": "Qatar",
    "oman": "Oman",
    "iran": "Iran",
    "sirri": "Iran",
    "lavan": "Iran",
    "soroosh": "Iran",
}

VIRTUAL_TERMINAL = "GoO STS"
# Daughters whose mother is not in the GoO book. A matched pair is already linked.
PROXY_ROLES = ("receiver_only", "reload_partial")


def origin_country_from_grade(grade) -> str:
    key = str(grade or "").strip().lower().rstrip(".")
    if key.endswith("."):
        key = key[:-1]
    return GRADE_ORIGIN_COUNTRY.get(key, GRADE_ORIGIN_COUNTRY.get(key + ".", ""))


def goo_sts_virtual_flows(goo_flows: pd.DataFrame) -> pd.DataFrame:
    """
    Unknown-mother GoO loadings with a real destination, retagged as ``GoO STS``.

    Origin country comes from the grade. Generic grades and hub/unknown
    destinations are dropped.
    """
    proxy = unknown_mother_proxy_flows(goo_flows)
    if proxy.empty:
        return proxy
    role = proxy["sts_role"].fillna("none").astype(str) if "sts_role" in proxy.columns else ""
    proxy = proxy.loc[role.isin(PROXY_ROLES)].copy()
    if proxy.empty:
        return proxy

    dest = proxy["dest_for_matrix"].fillna("").astype(str).str.strip() if "dest_for_matrix" in proxy.columns else ""
    hub = proxy["dest_is_hub"].fillna(False) if "dest_is_hub" in proxy.columns else False
    known = dest.ne("") & ~dest.str.lower().isin({"(unknown)", "nan", "none"}) & ~hub
    proxy = proxy.loc[known].copy()
    if proxy.empty:
        return proxy

    proxy["origin_country_inferred"] = proxy["grade_for_matrix"].map(origin_country_from_grade)
    proxy = proxy.loc[proxy["origin_country_inferred"].ne("")].copy()
    if proxy.empty:
        return proxy

    proxy["origin_country"] = proxy["origin_country_inferred"]
    proxy["origin_terminal"] = VIRTUAL_TERMINAL
    proxy["dest_source"] = "goo_sts_inferred"
    proxy["dest_confidence"] = "inferred"
    return proxy.reset_index(drop=True)


def _as_float(val) -> float:
    """Numeric value, with pandas NA / blank treated as zero."""
    try:
        if pd.isna(val):
            return 0.0
    except (TypeError, ValueError):
        return 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def _unknown_by_grade(origin_flows: pd.DataFrame) -> pd.Series:
    if origin_flows is None or origin_flows.empty:
        return pd.Series(dtype=float)
    unk = origin_flows["is_unknown_dest"].fillna(False) if "is_unknown_dest" in origin_flows.columns else False
    hit = origin_flows.loc[unk]
    if hit.empty or "grade_for_matrix" not in hit.columns:
        return pd.Series(dtype=float)
    vol = pd.to_numeric(hit["volume_bbl"], errors="coerce").fillna(0.0)
    return vol.groupby(hit["grade_for_matrix"].astype(str)).sum()


def goo_sts_coverage(origin_flows: pd.DataFrame, virtual: pd.DataFrame) -> pd.DataFrame:
    """
    Grade-level comparison: unknown in the origin book vs GoO STS proxy.

    ``offset_bbl`` is the volume that can be moved: the smaller of the two.
    """
    unk = _unknown_by_grade(origin_flows)
    if virtual is None or virtual.empty:
        goo = pd.Series(dtype=float)
    else:
        vol = pd.to_numeric(virtual["volume_bbl"], errors="coerce").fillna(0.0)
        goo = vol.groupby(virtual["grade_for_matrix"].astype(str)).sum()
    grades = sorted(set(unk.index) | set(goo.index))
    rows = []
    for g in grades:
        u = _as_float(unk.get(g, 0.0))
        p = _as_float(goo.get(g, 0.0))
        offset = min(u, p)
        rows.append(
            {
                "grade": g,
                "origin_country": origin_country_from_grade(g) or "(unassigned)",
                "unknown_bbl": u,
                "goo_sts_bbl": p,
                "offset_bbl": offset,
                "unknown_left_bbl": u - offset,
                "offset_pct_of_unknown": (100.0 * offset / u) if u else 0.0,
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("offset_bbl", ascending=False).reset_index(drop=True)


def goo_sts_offset_flows(virtual: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    """
    Scale the virtual rows so each grade sums to ``offset_bbl``.

    The time shape and destination mix stay those of the GoO daughters.
    Grades with nothing to move are dropped.
    """
    if virtual is None or virtual.empty or coverage is None or coverage.empty:
        return pd.DataFrame()
    cap = pd.to_numeric(coverage.set_index("grade")["offset_bbl"], errors="coerce").fillna(0.0)
    goo = pd.to_numeric(coverage.set_index("grade")["goo_sts_bbl"], errors="coerce").fillna(0.0)
    factor = cap.div(goo.where(goo > 0)).fillna(0.0)
    out = virtual.copy()
    out["_f"] = pd.to_numeric(out["grade_for_matrix"].astype(str).map(factor), errors="coerce").fillna(0.0)
    out = out.loc[out["_f"] > 0].copy()
    if out.empty:
        return out
    out["volume_bbl"] = pd.to_numeric(out["volume_bbl"], errors="coerce").fillna(0.0) * out["_f"]
    out["dest_source"] = "goo_sts_offset"
    out["origin_terminal"] = VIRTUAL_TERMINAL
    return out.drop(columns=["_f"]).reset_index(drop=True)


def goo_sts_dest_mix(flows: pd.DataFrame) -> pd.DataFrame:
    """Grade × destination barrels for a GoO STS frame (virtual or offset)."""
    if flows is None or flows.empty:
        return pd.DataFrame()
    vol = pd.to_numeric(flows["volume_bbl"], errors="coerce").fillna(0.0)
    g = (
        flows.assign(_bbl=vol)
        .groupby(["origin_country", "grade_for_matrix", "dest_for_matrix"], dropna=False)["_bbl"]
        .sum()
        .reset_index()
        .rename(columns={"_bbl": "bbl", "grade_for_matrix": "grade", "dest_for_matrix": "destination"})
    )
    g["mbbl"] = g["bbl"] / 1e6
    return g.sort_values(["origin_country", "bbl"], ascending=[True, False]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Dark STS offset: dark mothers (origin book) vs dark daughters (GoO book)
# ---------------------------------------------------------------------------

GENERIC_GRADES = {"", "me", "crude", "(unknown grade)", "nan", "none"}


def _grade_key(grade) -> str:
    return str(grade or "").strip().lower().rstrip(".").strip()


def _flag(df: pd.DataFrame, col: str) -> pd.Series:
    """Boolean column that may be missing or read from CSV as text."""
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    s = df[col]
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def dark_sts_offset(flows: pd.DataFrame, goo_flows: pd.DataFrame):
    """
    Give dark-STS mothers the destinations of dark GoO daughters, month by month.

    Mothers  = origin-book rows still unknown with ``sts_role == "unknown_daughter"``
               (they discharged at an unnamed STS place). Bucketed by STS month.
    Daughters = GoO-book rows with ``sts_role == "none"`` (no named pair) and a known,
               non-hub destination. Bucketed by load month.

    Within each month:
      1. Daughters with a specific grade go to mothers of the same grade.
      2. Generic daughters (ME / Crude) plus step-1 leftovers go to all remaining mothers.
    Each step moves at most min(mothers, daughters). Mothers keep their origin, grade and
    load month; only the destination changes. Whatever isn't covered stays (unknown).

    Returns (adjusted_flows, coverage). Totals are unchanged.
    """
    unk = _flag(flows, "is_unknown_dest")
    U = flows.loc[unk & flows["sts_role"].eq("unknown_daughter")].copy()
    sts_when = pd.to_datetime(U["sts_ts"], errors="coerce").fillna(
        pd.to_datetime(U["discharge_ts"], errors="coerce"))
    U["_month"] = sts_when.dt.to_period("M")
    U = U.loc[U["_month"].notna()]
    U["_g"] = U["grade_for_matrix"].map(_grade_key)
    U["_vol"] = pd.to_numeric(U["volume_bbl"], errors="coerce").fillna(0.0)

    D = goo_flows.loc[goo_flows["sts_role"].eq("none")
                      & ~_flag(goo_flows, "is_unknown_dest")
                      & ~_flag(goo_flows, "dest_is_hub")].copy()
    D["_month"] = pd.to_datetime(D["load_ts"], errors="coerce").dt.to_period("M")
    D["_g"] = D["grade_for_matrix"].map(_grade_key)
    D["_vol"] = pd.to_numeric(D["volume_bbl"], errors="coerce").fillna(0.0)

    left = U["_vol"].to_dict()          # mother row -> barrels still unknown
    parts = []                          # (mother row, destination, barrels, source)
    cov_rows = []

    def _allocate(mother_idx, daughters_by_dest, budget, source):
        """Spread `budget` over mothers pro rata to what they have left, using the daughters' mix."""
        have = sum(left[i] for i in mother_idx)
        if have <= 0 or budget <= 0 or daughters_by_dest.sum() <= 0:
            return 0.0
        take = min(have, budget)
        mix = daughters_by_dest / daughters_by_dest.sum()
        for i in mother_idx:
            v = take * left[i] / have
            left[i] -= v
            for dest, share in mix.items():
                if share > 0:
                    parts.append((i, dest, v * share, source))
        return take

    for month in sorted(set(U["_month"]) | set(D["_month"].dropna())):
        Um, Dm = U.loc[U["_month"].eq(month)], D.loc[D["_month"].eq(month)]
        spare = []                      # daughter barrels not used in step 1, by destination

        # Step 1: specific grades matched to mothers of the same grade
        by_grade = 0.0
        for g, Dg in Dm.loc[~Dm["_g"].isin(GENERIC_GRADES)].groupby("_g"):
            dests = Dg.groupby("dest_for_matrix")["_vol"].sum()
            used = _allocate(list(Um.index[Um["_g"].eq(g)]), dests, dests.sum(), "goo_dark_sts_grade")
            by_grade += used
            if dests.sum() > used:
                spare.append(dests * (1 - used / dests.sum()))

        # Step 2: generic daughters + step-1 leftovers to every mother with barrels left
        generic = Dm.loc[Dm["_g"].isin(GENERIC_GRADES)].groupby("dest_for_matrix")["_vol"].sum()
        pool = pd.concat([generic, *spare]).groupby(level=0).sum() if (len(generic) or spare) else pd.Series(dtype=float)
        by_mix = _allocate(list(Um.index), pool, pool.sum(), "goo_dark_sts_mix") if len(pool) else 0.0

        cov_rows.append({
            "sts_month": str(month),
            "U_dark_mothers_bbl": Um["_vol"].sum(),
            "D_dark_daughters_bbl": Dm["_vol"].sum(),
            "D_specific_grade_bbl": Dm.loc[~Dm["_g"].isin(GENERIC_GRADES), "_vol"].sum(),
            "offset_by_grade_bbl": by_grade,
            "offset_by_mix_bbl": by_mix,
            "U_left_bbl": sum(left[i] for i in Um.index),
            "D_excess_bbl": Dm["_vol"].sum() - by_grade - by_mix,
        })

    # Rebuild the mother rows: attributed pieces + whatever is still unknown
    keep = [c for c in flows.columns]
    new_rows = []
    for i, dest, v, src in parts:
        r = flows.loc[i, keep].to_dict()
        r.update(dest_for_matrix=dest, dest_country=dest, volume_bbl=v, dest_source=src,
                 dest_confidence="inferred", is_unknown_dest=False, dest_status_detail="known")
        new_rows.append(r)
    for i, v in left.items():
        if v > 0.5:
            r = flows.loc[i, keep].to_dict()
            r.update(volume_bbl=v)
            new_rows.append(r)

    adjusted = pd.concat([flows.drop(index=U.index), pd.DataFrame(new_rows, columns=keep)],
                         ignore_index=True)
    coverage = pd.DataFrame(cov_rows)
    return adjusted, coverage