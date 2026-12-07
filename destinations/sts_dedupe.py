"""
Flag / drop STS receiver reloads that would double-count origin barrels.

Kpler ShipToShips: ``discharge_vessel`` = giver, ``load_vessel`` = receiver.
When both appear as load trades from the same origin preset, keep the giver
and drop the receiver (optional). Also flags ``origin_reload_sts_partial``.

**Beneficiary dest:** counted ``dest_for_matrix`` on the kept (giver) row is the
daughter/receiver's final country when known — not the STS hub.
"""

from __future__ import annotations

import hashlib
import warnings
from datetime import date, timedelta

import pandas as pd

from destinations.config import CACHE_DIR, HUB_DEST_KEYWORDS, STS_MATCH_DAYS, STS_ZONES
from destinations.loadings import _available_columns, _read_cache, _sdk_config, _write_cache
from kpler_vs_soh.util import normalize_imo


def _is_hub_text(text) -> bool:
    low = str(text or "").strip().lower()
    if not low or low in {"nan", "none", "(unknown)"}:
        return False
    return any(k in low for k in HUB_DEST_KEYWORDS)


def _known_beneficiary(country, location=None) -> str | None:
    """Return a usable end-buyer country, or None if blank/hub."""
    c = str(country or "").strip()
    if not c or c.lower() in {"nan", "none", "(unknown)"}:
        return None
    if _is_hub_text(c) or _is_hub_text(location):
        return None
    return c


def _apply_daughter_dest(out: pd.DataFrame, giver_idx, *, country, location=None, source: str = "sts_daughter_dest") -> bool:
    """Overwrite giver dest with daughter's final country. Returns True if applied."""
    c = _known_beneficiary(country, location)
    if not c:
        return False
    if "dest_at_load" not in out.columns:
        out["dest_at_load"] = out.get("dest_for_matrix")
    # Keep pre-STS dest for audit once
    if pd.isna(out.at[giver_idx, "dest_at_load"]) or out.at[giver_idx, "dest_at_load"] == "":
        out.at[giver_idx, "dest_at_load"] = out.at[giver_idx, "dest_for_matrix"]
    out.at[giver_idx, "dest_country"] = c
    out.at[giver_idx, "dest_for_matrix"] = c
    if location:
        out.at[giver_idx, "dest_location"] = location
    out.at[giver_idx, "dest_is_hub"] = False
    out.at[giver_idx, "is_unknown_dest"] = False
    out.at[giver_idx, "dest_status_detail"] = "known"
    out.at[giver_idx, "dest_source"] = source
    out.at[giver_idx, "dest_confidence"] = "provisional"
    return True

STS_PAIR_COLUMNS = [
    "load_vessel_name",
    "load_vessel_imo",
    "discharge_vessel_name",
    "discharge_vessel_imo",
    "zone_name",
    "start",
    "end",
    "cargo_origin_barrels_split_by_product",
    "closest_ancestor_grade",
    "ship_to_ship_id",
]


def _sts_cache_tag(products: list[str], start: date, end: date, zones: tuple[str, ...]) -> str:
    raw = "|".join([",".join(zones), ",".join(products), str(start), str(end)])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def fetch_sts_pairs(
    *,
    products: list[str],
    start: date,
    end: date,
    zones: tuple[str, ...] = STS_ZONES,
    refresh: bool = False,
) -> pd.DataFrame:
    """Named STS pairs in GoO (Fujairah Light / Sohar Light / …)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"sts_{_sts_cache_tag(products, start, end, zones)}.parquet"
    if not refresh:
        cached = _read_cache(cache_path)
        if cached is not None:
            return cached

    from kpler.sdk.resources.ship_to_ships import ShipToShips

    client = ShipToShips(_sdk_config())
    columns = _available_columns(client, STS_PAIR_COLUMNS)
    frames: list[pd.DataFrame] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for zone in zones:
            for product in products:
                try:
                    chunk = client.get(
                        zones=[zone],
                        products=[product],
                        start_date=start,
                        end_date=end,
                        columns=columns,
                        size=10000,
                    )
                except Exception as exc:  # noqa: BLE001
                    warnings.warn(f"ShipToShips skipped zone={zone!r} product={product!r}: {exc}")
                    continue
                if chunk is None or chunk.empty:
                    continue
                chunk = chunk.copy()
                chunk["_query_zone"] = zone
                chunk["_query_product"] = product
                frames.append(chunk)

    if not frames:
        empty = pd.DataFrame(columns=columns)
        _write_cache(empty, cache_path)
        return empty

    df = pd.concat(frames, ignore_index=True)
    _write_cache(df, cache_path)
    return df


def _truthy(series: pd.Series) -> pd.Series:
    """Kpler may return bool or strings like ``Partial`` / ``true``."""
    if series is None or series.empty:
        return pd.Series(False, index=getattr(series, "index", None))
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    low = series.astype(str).str.strip().str.lower()
    return low.isin({"true", "1", "yes", "y", "partial"})


def _grade_tokens(val) -> set[str]:
    """Specific grade words. Generic labels like 'crude' do not count."""
    stop = {
        "",
        "nan",
        "none",
        "crude",
        "unknown",
        "grade",
        "med",
        "light",
        "heavy",
        "sweet",
        "sour",
    }
    parts = "".join(ch if ch.isalnum() else " " for ch in str(val or "").lower()).split()
    return {p for p in parts if len(p) > 2 and p not in stop}


def _grades_compatible(left, right) -> bool:
    """False only when both sides name a specific grade and they differ."""
    a, b = _grade_tokens(left), _grade_tokens(right)
    if not a or not b:
        return True
    return bool(a & b)


def _is_unnamed_sts_place(text) -> bool:
    """Kpler placeholders for an STS with no named daughter."""
    low = str(text or "").strip().lower()
    if not low or low in {"nan", "none", "(unknown)"}:
        return False
    if "unknown" in low:
        return True
    if low in {"status, other", "status other", "mideast gulf", "gulf of oman", "other"}:
        return True
    return "light." in low or low.endswith(" light")


def annotate_sts_flags(flows: pd.DataFrame) -> pd.DataFrame:
    """Add empty STS columns + mark Kpler ``origin_reload_sts_partial``."""
    out = flows.copy()
    out["sts_role"] = "none"
    out["sts_counterparty_imo"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out["sts_counterparty_name"] = pd.NA
    out["sts_zone"] = pd.NA
    out["sts_ts"] = pd.NaT
    out["sts_drop"] = False
    # Pre-STS / pre-daughter dest for audit when we overwrite with beneficiary
    if "dest_at_load" not in out.columns:
        out["dest_at_load"] = out["dest_for_matrix"] if "dest_for_matrix" in out.columns else pd.NA

    if "origin_reload_sts_partial" in out.columns:
        partial = _truthy(out["origin_reload_sts_partial"])
        out.loc[partial, "sts_role"] = "reload_partial"
    return out


def dedupe_sts_receivers(
    flows: pd.DataFrame,
    *,
    products: list[str],
    window_start: date,
    window_end: date,
    match_days: int = STS_MATCH_DAYS,
    drop_receivers: bool = True,
    refresh: bool = False,
) -> pd.DataFrame:
    """
    When giver + receiver both have load rows in ``flows``, flag the receiver
    and optionally drop it. Prefer keeping the giver; if the giver dest is
    unknown and the receiver has a known dest, copy dest onto the giver.
    """
    if flows is None or flows.empty:
        return flows

    out = annotate_sts_flags(flows)
    # Pad STS pull around the analysis window so late transfers still match.
    sts_start = window_start - timedelta(days=7)
    sts_end = window_end + timedelta(days=match_days)
    try:
        sts = fetch_sts_pairs(
            products=products,
            start=sts_start,
            end=sts_end,
            refresh=refresh,
        )
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"STS dedupe skipped (ShipToShips failed): {exc}")
        return out

    if sts is None or sts.empty:
        return out

    sts = sts.copy()
    sts["giver_imo"] = normalize_imo(sts["discharge_vessel_imo"])
    sts["recv_imo"] = normalize_imo(sts["load_vessel_imo"])
    sts["sts_ts"] = pd.to_datetime(sts["start"], errors="coerce")
    sts = sts.dropna(subset=["giver_imo", "recv_imo", "sts_ts"])
    if sts.empty:
        return out

    out["_imo"] = pd.to_numeric(out["imo"], errors="coerce")
    out["_load"] = pd.to_datetime(out["load_ts"], errors="coerce")
    pad = pd.Timedelta(days=match_days)

    drop_idx: set = set()
    n_pairs = 0

    def _stem_rows(imo: int, sts_ts) -> pd.Index:
        """Rows of the cargo still on this hull at the transfer.

        Keep the latest loading on or before the STS, but only if that cargo
        has not already discharged and the transfer is not after a newer loading.
        Same-day splits stay together so two daughters of one cargo can both attach.
        """
        mask = out["_imo"].eq(imo) & out["_load"].notna()
        mask &= out["_load"] <= (sts_ts + pd.Timedelta(days=3))
        mask &= out["_load"] >= (sts_ts - pad)
        if "discharge_ts" in out.columns:
            disc = pd.to_datetime(out["discharge_ts"], errors="coerce")
            already_gone = disc.notna() & (sts_ts > disc + pd.Timedelta(days=2))
            mask &= ~already_gone
        hits = out.index[mask]
        if len(hits) == 0:
            return hits
        latest_day = out.loc[hits, "_load"].max().normalize()
        # A newer loading of this hull means the older cargo is finished
        newer = out["_imo"].eq(imo) & out["_load"].notna()
        newer &= out["_load"].dt.normalize() > latest_day
        if newer.any():
            next_load = out.loc[newer, "_load"].min()
            if sts_ts >= next_load - pd.Timedelta(days=1):
                return out.index[:0]
        stem = hits[out.loc[hits, "_load"].dt.normalize().eq(latest_day)]
        if "grade_for_matrix" in out.columns and len(stem):
            # filled by caller via st grade; placeholder, filtered below
            pass
        return stem

    def _remember_party(idx, *, role: str, name, imo, zone, sts_ts) -> None:
        """Record a daughter/mother. A second transfer on the same cargo is kept."""
        name = str(name or "").strip()
        if not name or name.lower() in {"nan", "none"}:
            return
        prev = out.at[idx, "sts_counterparty_name"]
        prev_s = "" if pd.isna(prev) else str(prev).strip()
        already = {p.strip() for p in prev_s.split("|")} if prev_s else set()
        if name in already:
            return
        prev_ts = out.at[idx, "sts_ts"]
        if not prev_s or pd.isna(prev_ts) or pd.Timestamp(sts_ts) < pd.Timestamp(prev_ts):
            out.at[idx, "sts_counterparty_name"] = name if not prev_s else f"{name} | {prev_s}"
            if imo is not None and not (isinstance(imo, float) and pd.isna(imo)):
                out.at[idx, "sts_counterparty_imo"] = imo
            out.at[idx, "sts_ts"] = sts_ts
            out.at[idx, "sts_zone"] = zone
        else:
            out.at[idx, "sts_counterparty_name"] = f"{prev_s} | {name}"
        if out.at[idx, "sts_role"] in {"none", "reload_partial"}:
            out.at[idx, "sts_role"] = role

    for _, st in sts.iterrows():
        giver_imo = int(st["giver_imo"])
        recv_imo = int(st["recv_imo"])
        if giver_imo == recv_imo:
            continue
        sts_ts = st["sts_ts"]

        # Cargo still on board — mother and daughter each use their own loadings
        sts_grade = st.get("closest_ancestor_grade")
        g_hits = _stem_rows(giver_imo, sts_ts)
        r_hits = _stem_rows(recv_imo, sts_ts)
        if len(g_hits) and not _grades_compatible(
            out.at[g_hits[0], "grade_for_matrix"] if "grade_for_matrix" in out.columns else "",
            sts_grade,
        ):
            g_hits = g_hits[:0]
        if len(r_hits) and not _grades_compatible(
            out.at[r_hits[0], "grade_for_matrix"] if "grade_for_matrix" in out.columns else "",
            sts_grade,
        ):
            r_hits = r_hits[:0]

        if len(g_hits) == 0 or len(r_hits) == 0:
            # Only one side in the book — keep whatever we have; still annotate
            zone = st.get("zone_name") or st.get("_query_zone")
            if len(r_hits) and not len(g_hits):
                for idx in r_hits:
                    _remember_party(
                        idx,
                        role="receiver_only",
                        name=st.get("discharge_vessel_name"),
                        imo=giver_imo,
                        zone=zone,
                        sts_ts=sts_ts,
                    )
            if len(g_hits) and not len(r_hits):
                for idx in g_hits:
                    _remember_party(
                        idx,
                        role="giver",
                        name=st.get("load_vessel_name"),
                        imo=recv_imo,
                        zone=zone,
                        sts_ts=sts_ts,
                    )
            continue

        # Prefer the largest giver / receiver row when multiple matches.
        # Volume of the cargo is the whole same-day stem, not one product slice.
        g_idx = out.loc[g_hits, "volume_bbl"].astype(float).fillna(0).idxmax()
        g_vol = float(out.loc[g_hits, "volume_bbl"].astype(float).fillna(0).sum())

        # Only drop receiver rows whose volume looks like the same cargo (±25%).
        # Unrelated stems on the same hull (different dates/volumes) stay.
        r_drop_hits = []
        for idx in r_hits:
            r_vol = float(out.at[idx, "volume_bbl"] or 0)
            if g_vol > 0 and r_vol > 0 and abs(r_vol - g_vol) / g_vol <= 0.25:
                r_drop_hits.append(idx)
        if not r_drop_hits:
            # Linked but volumes disagree — annotate only, do not drop
            zone = st.get("zone_name") or st.get("_query_zone")
            for idx in g_hits:
                _remember_party(
                    idx,
                    role="giver",
                    name=st.get("load_vessel_name"),
                    imo=recv_imo,
                    zone=zone,
                    sts_ts=sts_ts,
                )
            for idx in r_hits:
                _remember_party(
                    idx,
                    role="receiver_other_vol",
                    name=st.get("discharge_vessel_name"),
                    imo=giver_imo,
                    zone=zone,
                    sts_ts=sts_ts,
                )
            continue

        n_pairs += 1
        r_idx = out.loc[r_drop_hits, "volume_bbl"].astype(float).fillna(0).idxmax()

        zone = st.get("zone_name") or st.get("_query_zone")
        for idx in g_hits:
            _remember_party(
                idx,
                role="giver",
                name=st.get("load_vessel_name"),
                imo=recv_imo,
                zone=zone,
                sts_ts=sts_ts,
            )

        for idx in r_drop_hits:
            out.at[idx, "sts_role"] = "receiver"
            out.at[idx, "sts_counterparty_imo"] = giver_imo
            out.at[idx, "sts_counterparty_name"] = st.get("discharge_vessel_name")
            out.at[idx, "sts_zone"] = st.get("zone_name") or st.get("_query_zone")
            out.at[idx, "sts_ts"] = sts_ts
            out.at[idx, "sts_drop"] = True
            drop_idx.add(idx)

        # Attribute end-buyer only when this STS is the one tied to the stem
        if out.at[g_idx, "sts_ts"] == sts_ts or (
            pd.notna(out.at[g_idx, "sts_ts"]) and pd.Timestamp(out.at[g_idx, "sts_ts"]) == sts_ts
        ):
            _apply_daughter_dest(
                out,
                g_idx,
                country=out.at[r_idx, "dest_country"] or out.at[r_idx, "dest_for_matrix"],
                location=out.at[r_idx, "dest_location"] if "dest_location" in out.columns else None,
                source="sts_daughter_dest",
            )

    # Second pass: Kpler ``origin_reload_sts_partial`` rows whose STS giver
    # is already a load in this book → same barrels, drop the reload.
    partial_drop = 0
    if drop_receivers:
        partial_mask = out["sts_role"].eq("reload_partial")
        for idx in out.index[partial_mask]:
            if idx in drop_idx:
                continue
            recv_imo = out.at[idx, "_imo"]
            if pd.isna(recv_imo):
                continue
            recv_imo = int(recv_imo)
            load_ts = out.at[idx, "_load"]
            cand = sts.loc[sts["recv_imo"].eq(recv_imo)].copy()
            if cand.empty:
                continue
            # Prefer STS near this reload timestamp
            if pd.notna(load_ts):
                cand = cand.assign(_dt=(cand["sts_ts"] - load_ts).abs())
                cand = cand.loc[cand["_dt"] <= pad].sort_values("_dt")
            if cand.empty:
                continue
            best = cand.iloc[0]
            giver_imo = int(best["giver_imo"])
            giver_in_book = out["_imo"].eq(giver_imo) & ~out.index.isin(drop_idx)
            if not giver_in_book.any():
                continue
            out.at[idx, "sts_role"] = "receiver"
            out.at[idx, "sts_counterparty_imo"] = giver_imo
            out.at[idx, "sts_counterparty_name"] = best.get("discharge_vessel_name")
            out.at[idx, "sts_zone"] = best.get("zone_name") or best.get("_query_zone")
            out.at[idx, "sts_ts"] = best["sts_ts"]
            out.at[idx, "sts_drop"] = True
            drop_idx.add(idx)
            partial_drop += 1
            # Tag only the stem that still has this cargo, if still unmarked
            for gidx in _stem_rows(giver_imo, best["sts_ts"]):
                if gidx in drop_idx:
                    continue
                if out.at[gidx, "sts_role"] in {"none", "reload_partial"}:
                    _remember_party(
                        gidx,
                        role="giver",
                        name=best.get("load_vessel_name"),
                        imo=recv_imo,
                        zone=best.get("zone_name") or best.get("_query_zone"),
                        sts_ts=best["sts_ts"],
                    )

    # Named list had no daughter, but the trade discharged at an unnamed STS place
    if "dest_location" in out.columns and "discharge_ts" in out.columns:
        named = out["sts_counterparty_name"].fillna("").astype(str).str.strip()
        named_ok = named.ne("") & ~named.str.lower().isin(["nan", "none"])
        disc = pd.to_datetime(out["discharge_ts"], errors="coerce")
        mark = ~named_ok & disc.notna() & out["dest_location"].map(_is_unnamed_sts_place)
        out.loc[mark, "sts_counterparty_name"] = "unknown vessel"
        out.loc[mark & out["sts_role"].isin(["none", "reload_partial"]), "sts_role"] = (
            "unknown_daughter"
        )
        out.loc[mark & out["sts_ts"].isna(), "sts_ts"] = disc.loc[mark & out["sts_ts"].isna()]

    dropped = 0
    if drop_receivers and drop_idx:
        dropped = len(drop_idx)
        out = out.drop(index=list(drop_idx)).copy()

    # Giver still unknown/hub but we know the daughter IMO → pull her trade dest
    n_filled = _fill_daughter_dest_from_trades(out, products=products, refresh=refresh)

    out = out.drop(columns=["_imo", "_load"], errors="ignore")
    print(
        f"STS dedupe: {n_pairs} timed pairs + {partial_drop} reload_partial; "
        f"dropped {dropped} receiver rows; daughter-dest fills={n_filled}"
        if drop_receivers
        else f"STS dedupe: {n_pairs} pairs flagged (drop disabled); daughter-dest fills={n_filled}"
    )
    return out.reset_index(drop=True)


def _fill_daughter_dest_from_trades(
    out: pd.DataFrame,
    *,
    products: list[str],
    refresh: bool = False,
) -> int:
    """For STS givers still without a real dest, use the daughter's latest trade dest."""
    need = out["sts_role"].isin(["giver", "reload_partial"])
    if "sts_counterparty_imo" not in out.columns:
        return 0
    need &= out["sts_counterparty_imo"].notna()
    dest = out["dest_for_matrix"].astype(str)
    hub = (
        out["dest_is_hub"].fillna(False)
        if "dest_is_hub" in out.columns
        else pd.Series(False, index=out.index)
    )
    need &= dest.isin(["(unknown)", ""]) | hub | dest.map(_is_hub_text)
    idxs = out.index[need]
    if len(idxs) == 0:
        return 0

    recv_imos = (
        pd.to_numeric(out.loc[idxs, "sts_counterparty_imo"], errors="coerce")
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    if not recv_imos:
        return 0

    try:
        from polygon_tracker.config import Settings as PolySettings
        from polygon_tracker.enrich import fetch_trades_for_imos
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"daughter dest trade pull skipped: {exc}")
        return 0

    settings = PolySettings()
    try:
        trades = fetch_trades_for_imos(
            settings, recv_imos, lookback_days=120, refresh=refresh, products=products
        )
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"daughter dest trade pull failed: {exc}")
        return 0
    if trades is None or trades.empty:
        return 0

    t = trades.copy()
    imo_col = "imo" if "imo" in t.columns else "vessel_imo"
    t["_imo"] = pd.to_numeric(t[imo_col], errors="coerce")
    if "destination_country_name" not in t.columns:
        return 0
    t["_dest"] = t["destination_country_name"].astype(str).str.strip()
    t["_loc"] = (
        t["destination_location_name"].astype(str).str.strip()
        if "destination_location_name" in t.columns
        else ""
    )
    # latest trade per IMO by origin_end / start
    for c in ("origin_end", "origin_start", "start"):
        if c in t.columns:
            t["_ts"] = pd.to_datetime(t[c], errors="coerce")
            break
    else:
        t["_ts"] = pd.NaT
    t = t.dropna(subset=["_imo"]).sort_values("_ts")
    latest = t.groupby("_imo", as_index=False).tail(1)

    filled = 0
    by_imo = {int(r["_imo"]): r for _, r in latest.iterrows()}
    for idx in idxs:
        rim = pd.to_numeric(out.at[idx, "sts_counterparty_imo"], errors="coerce")
        if pd.isna(rim):
            continue
        row = by_imo.get(int(rim))
        if row is None:
            continue
        if _apply_daughter_dest(
            out,
            idx,
            country=row.get("_dest"),
            location=row.get("_loc"),
            source="sts_daughter_trade",
        ):
            filled += 1
    return filled


def sts_summary(flows: pd.DataFrame) -> pd.DataFrame:
    """Quick rollup of STS roles remaining in the book."""
    if flows is None or flows.empty or "sts_role" not in flows.columns:
        return pd.DataFrame(columns=["sts_role", "events", "mbbl"])
    return (
        flows.groupby("sts_role", dropna=False)
        .agg(events=("imo", "size"), bbl=("volume_bbl", "sum"))
        .assign(mbbl=lambda d: d["bbl"] / 1e6)
        .sort_values("bbl", ascending=False)
        .drop(columns="bbl")
        .reset_index()
    )
