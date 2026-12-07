"""Classify unknown / hub destinations for the side panel (matrix keeps one (unknown) column)."""

from __future__ import annotations

import pandas as pd

# Side-panel buckets (stable labels for Tableau + notebook).
UNKNOWN_BUCKETS = (
    "loading_or_scheduled",
    "in_transit_no_dest",
    "sts_or_hub",
    "delivered_unknown",
    "other_unknown",
)


def annotate_unknown_status(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add ``dest_status_detail`` and ``is_unknown_dest``.

    Known countries stay ``known``. Unknown / hub rows get a status bucket so the
    matrix can keep a single ``(unknown)`` column while the side panel splits them.
    """
    out = df.copy()
    known = out["dest_for_matrix"].ne("(unknown)") if "dest_for_matrix" in out.columns else False
    status = out["status_norm"] if "status_norm" in out.columns else pd.Series("", index=out.index)
    is_hub = out["dest_is_hub"].fillna(False) if "dest_is_hub" in out.columns else False
    src = out["dest_source"] if "dest_source" in out.columns else pd.Series("", index=out.index)
    hub_src = src.isin(["ais_hub_blocked", "hub_blocked"])

    detail = pd.Series("known", index=out.index, dtype=object)
    unk = ~known if isinstance(known, pd.Series) else pd.Series(False, index=out.index)

    detail.loc[unk & (is_hub | hub_src)] = "sts_or_hub"
    detail.loc[unk & ~is_hub & ~hub_src & status.isin(["scheduled", "loading"])] = (
        "loading_or_scheduled"
    )
    detail.loc[unk & ~is_hub & ~hub_src & status.eq("in transit")] = "in_transit_no_dest"
    detail.loc[unk & ~is_hub & ~hub_src & status.eq("delivered")] = "delivered_unknown"
    leftover = unk & detail.eq("known")
    detail.loc[leftover] = "other_unknown"

    out["dest_status_detail"] = detail
    out["is_unknown_dest"] = unk

    # Keep enrich fills; only backfill missing source on known trade rows
    if "dest_source" not in out.columns:
        out["dest_source"] = pd.NA
    src_str = out["dest_source"].astype(str).str.strip().str.lower()
    miss_src = known & (out["dest_source"].isna() | src_str.isin(["", "none", "nan"]))
    out.loc[miss_src, "dest_source"] = "trade"
    out.loc[unk & (out["dest_source"].isna() | src_str.isin(["", "nan"])), "dest_source"] = "none"

    if "dest_confidence" not in out.columns:
        out["dest_confidence"] = "unknown"
    # Trade-known: firm if realized book, else provisional
    trade_known = known & out["dest_source"].eq("trade")
    if "realization" in out.columns:
        out.loc[trade_known, "dest_confidence"] = out.loc[trade_known, "realization"].map(
            lambda r: "firm" if r == "realized" else "provisional"
        )
    else:
        out.loc[trade_known, "dest_confidence"] = "firm"
    out.loc[unk, "dest_confidence"] = "unknown"
    return out


def unknown_side_panel(flows: pd.DataFrame) -> pd.DataFrame:
    """
    Barrel / tanker breakdown of unknown destinations only.

    Returns empty frame when nothing is unknown.
    """
    if flows is None or flows.empty:
        return pd.DataFrame(
            columns=["dest_status_detail", "events", "tankers", "bbl", "mbbl", "share_pct"]
        )
    unk = flows.loc[flows["is_unknown_dest"].fillna(False)].copy()
    if unk.empty:
        return pd.DataFrame(
            columns=["dest_status_detail", "events", "tankers", "bbl", "mbbl", "share_pct"]
        )
    total = float(unk["volume_bbl"].sum()) or 1.0
    g = (
        unk.groupby("dest_status_detail", dropna=False)
        .agg(
            events=("imo", "size"),
            tankers=("imo", "nunique"),
            bbl=("volume_bbl", "sum"),
        )
        .assign(
            mbbl=lambda d: d["bbl"] / 1e6,
            share_pct=lambda d: 100.0 * d["bbl"] / total,
        )
        .reset_index()
    )
    rank = {b: i for i, b in enumerate(UNKNOWN_BUCKETS)}
    g["_ord"] = g["dest_status_detail"].map(lambda x: rank.get(x, 99))
    return (
        g.sort_values(["_ord", "bbl"], ascending=[True, False])
        .drop(columns="_ord")
        .reset_index(drop=True)
    )


def unknown_vessel_detail(flows: pd.DataFrame) -> pd.DataFrame:
    """Vessel rows behind the unknown side panel (for drill-down)."""
    if flows is None or flows.empty:
        return pd.DataFrame()
    cols = [
        c
        for c in (
            "_axis_ts",
            "load_ts",
            "exit_ts",
            "vessel_name",
            "imo",
            "origin_terminal",
            "grade_for_matrix",
            "volume_bbl",
            "status",
            "dest_status_detail",
            "dest_source",
            "dest_location",
            "dest_country_raw",
        )
        if c in flows.columns
    ]
    hit = flows.loc[flows["is_unknown_dest"].fillna(False), cols].copy()
    return hit.sort_values("volume_bbl", ascending=False).reset_index(drop=True)


# GoO daughter loads where the mother/giver is not in this origin book
UNKNOWN_MOTHER_STS_ROLES = (
    "receiver_only",   # STS pair found; giver not among these flows
    "reload_partial",  # Kpler origin_reload_sts_partial
    "receiver",        # both sides in book (usually dropped under sts_dedupe)
)


def unknown_mother_proxy_flows(flows: pd.DataFrame) -> pd.DataFrame:
    """
    Keep STS / reload loads that signal an unknown or absent mother.

    Typical use: Gulf of Oman origin pull — daughters whose giver never appears
    in the MEG book. Their ``dest_for_matrix`` is a proxy for where that cargo
    (and by extension the unknown mother) was going.
    """
    if flows is None or flows.empty:
        return pd.DataFrame()
    out = flows.copy()
    if "sts_role" not in out.columns:
        out["sts_role"] = "none"
    role = out["sts_role"].fillna("none").astype(str)
    hit = out.loc[role.isin(UNKNOWN_MOTHER_STS_ROLES)].copy()
    if hit.empty:
        return hit
    hit["mother_proxy"] = hit["sts_role"].map(
        {
            "receiver_only": "sts_giver_absent",
            "reload_partial": "kpler_partial_reload",
            "receiver": "sts_receiver_kept",
        }
    )
    return hit.reset_index(drop=True)


def unknown_mother_dest_mix(flows: pd.DataFrame) -> pd.DataFrame:
    """Destination totals for unknown-mother proxy loads (mbbl + share)."""
    from destinations.matrix import destination_totals

    proxy = unknown_mother_proxy_flows(flows)
    if proxy.empty:
        return pd.DataFrame(
            columns=["dest_for_matrix", "events", "tankers", "bbl", "mbbl", "share_pct"]
        )
    return destination_totals(proxy)
