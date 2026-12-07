"""Pull Kpler Trades for an origin preset and normalize to a vessel-level fact table."""

from __future__ import annotations

import hashlib
import warnings
from datetime import date, timedelta

import pandas as pd

from destinations.config import (
    CACHE_DIR,
    ENV_PATH,
    HUB_DEST_KEYWORDS,
    TRADE_COLUMNS,
    OriginPreset,
    RunConfig,
)
from destinations.unknowns import annotate_unknown_status
from kpler_vs_soh.util import normalize_imo, parse_env, to_number


def _sdk_config():
    cred = parse_env(ENV_PATH)
    email = cred.get("KPLER_EMAIL") or cred.get("EMAIL")
    password = cred.get("KPLER_PASSWORD") or cred.get("PASSWORD")
    if not email or not password:
        raise RuntimeError(f"Missing KPLER_EMAIL / KPLER_PASSWORD in {ENV_PATH}")
    from kpler.sdk import Platform
    from kpler.sdk.configuration import Configuration

    return Configuration(Platform.Liquids, email, password)


def _available_columns(client, wanted: list[str]) -> list[str]:
    try:
        cols = client.get_columns()
        available = set(cols["id"].astype(str))
        kept = [c for c in wanted if c in available]
        return kept or wanted
    except Exception:
        return wanted


def _read_cache(path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_parquet(path)
    csv_path = path.with_suffix(".csv")
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return None


def _write_cache(df: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
    except ImportError:
        df.to_csv(path.with_suffix(".csv"), index=False)


def _cache_tag(origin: OriginPreset, products: list[str], start: date, end: date) -> str:
    # Include TRADE_COLUMNS length so adding STS fields busts stale caches.
    from destinations.config import TRADE_COLUMNS

    raw = "|".join(
        [
            origin.key,
            ",".join(origin.zones),
            ",".join(origin.installations),
            ",".join(products),
            str(start),
            str(end),
            f"cols{len(TRADE_COLUMNS)}",
        ]
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _clean_str(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "<na>"}:
        return ""
    return s


def _first_nonempty(row: pd.Series, cols: tuple[str, ...]) -> str:
    for c in cols:
        if c in row.index:
            txt = _clean_str(row.get(c))
            if txt:
                return txt
    return ""


def _is_hub_dest(text: str) -> bool:
    low = (text or "").lower()
    if not low:
        return False
    return any(k in low for k in HUB_DEST_KEYWORDS)


def fetch_trades_for_preset(
    origin: OriginPreset,
    *,
    products: list[str],
    start: date,
    end: date,
    refresh: bool = False,
) -> pd.DataFrame:
    """
    Kpler Trades for zone and/or installation origins in the preset.

    One API call per zone/installation × product to stay under the 10k cap.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"trades_{_cache_tag(origin, products, start, end)}.parquet"
    if not refresh:
        cached = _read_cache(cache_path)
        if cached is not None:
            return cached

    from kpler.sdk import TradesStatus
    from kpler.sdk.resources.trades import Trades

    client = Trades(_sdk_config())
    columns = _available_columns(client, TRADE_COLUMNS)
    statuses = [
        TradesStatus.Scheduled,
        TradesStatus.Loading,
        TradesStatus.InTransit,
        TradesStatus.Delivered,
    ]

    queries: list[tuple[str, str, str]] = []
    for z in origin.zones:
        for p in products:
            queries.append(("zone", z, p))
    for inst in origin.installations:
        for p in products:
            queries.append(("installation", inst, p))

    if not queries:
        raise ValueError(f"Origin preset {origin.key!r} has no zones or installations")

    frames: list[pd.DataFrame] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kind, name, product in queries:
            kwargs = {
                "products": [product],
                "start_date": start,
                "end_date": end,
                "with_forecast": True,
                "with_intra_country": True,
                "with_intra_region": True,
                "trade_status": statuses,
                "columns": columns,
                "size": 10000,
            }
            if kind == "zone":
                kwargs["from_zones"] = [name]
            else:
                kwargs["from_installations"] = [name]
            try:
                chunk = client.get(**kwargs)
            except Exception as exc:  # noqa: BLE001
                warnings.warn(f"Trades skipped {kind}={name!r} product={product!r}: {exc}")
                continue
            if chunk is None or chunk.empty:
                continue
            chunk = chunk.copy()
            chunk["_query_kind"] = kind
            chunk["_query_name"] = name
            chunk["_query_product"] = product
            frames.append(chunk)
            if len(chunk) >= 10000:
                warnings.warn(
                    f"Hit 10k cap for {kind}={name!r} product={product!r} — narrow the window."
                )

    if not frames:
        empty = pd.DataFrame(columns=columns)
        _write_cache(empty, cache_path)
        return empty

    df = pd.concat(frames, ignore_index=True)
    _write_cache(df, cache_path)
    return df


def _axis_timestamp(df: pd.DataFrame, date_axis: str) -> pd.Series:
    """Pick the date column used to filter the analysis window."""
    if date_axis == "load":
        return df["load_ts"]
    if date_axis == "exit":
        # Left load berth; fall back to load_ts when origin_end missing.
        return df["exit_ts"].fillna(df["load_ts"])
    if date_axis == "discharge":
        return df["discharge_ts"]
    raise ValueError(f"date_axis must be load|exit|discharge, got {date_axis!r}")


def normalize_trades(raw: pd.DataFrame, cfg: RunConfig) -> pd.DataFrame:
    """Map raw Kpler trades → fact rows ready for matrix / unknown panel / CSV."""
    if raw is None or raw.empty:
        return pd.DataFrame()

    df = raw.copy()
    for col in (
        "start",
        "end",
        "origin_start",
        "origin_end",
        "origin_eta_date",
        "destination_start",
        "destination_end",
        "destination_eta",
    ):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
        else:
            df[col] = pd.NaT

    df["imo"] = normalize_imo(df["vessel_imo"] if "vessel_imo" in df.columns else pd.Series(dtype=float))
    df["vessel_name"] = df["vessel_name"] if "vessel_name" in df.columns else pd.NA
    df["volume_bbl"] = to_number(
        df["cargo_origin_barrels_split_by_product"]
        if "cargo_origin_barrels_split_by_product" in df.columns
        else pd.Series(dtype=float)
    )
    df["status"] = (
        df["status"].map(_clean_str) if "status" in df.columns else pd.Series("", index=df.index)
    )
    df["status_norm"] = df["status"].str.lower()

    # load = berth start preference (matches terminal_destinations); exit = left berth
    df["load_ts"] = df["origin_start"].fillna(df["origin_eta_date"]).fillna(df["start"])
    df["exit_ts"] = df["origin_end"].fillna(df["load_ts"])
    df["discharge_ts"] = (
        df["destination_start"].fillna(df["destination_end"]).fillna(df["destination_eta"])
    )

    df["origin_terminal"] = df.apply(
        lambda r: _first_nonempty(
            r,
            (
                "origin_location_name",
                "installation_origin_name",
                "zone_origin_name",
            ),
        ),
        axis=1,
    )
    df["origin_country"] = df.get("origin_country_name", pd.Series("", index=df.index)).map(
        _clean_str
    )
    df["dest_location"] = df.apply(
        lambda r: _first_nonempty(
            r,
            (
                "destination_location_name",
                "installation_destination_name",
                "next_forecasted_destination_location_name",
                "zone_destination_name",
            ),
        ),
        axis=1,
    )
    df["dest_country_raw"] = df.get(
        "destination_country_name", pd.Series("", index=df.index)
    ).map(_clean_str)

    # Hub / for-orders destinations are not end buyers — treat as unknown for the matrix.
    hub_mask = df["dest_location"].map(_is_hub_dest) | df["dest_country_raw"].map(_is_hub_dest)
    df["dest_is_hub"] = hub_mask
    df["dest_country"] = df["dest_country_raw"].where(~hub_mask & df["dest_country_raw"].ne(""), other="")

    grade = df.get("closest_ancestor_grade", pd.Series(dtype=object)).map(_clean_str)
    product = df.get("closest_ancestor_product", pd.Series(dtype=object)).map(_clean_str)
    df["grade"] = grade.where(grade.ne(""), product)
    df["product"] = product.where(product.ne(""), "(unknown product)")
    df["grade_for_matrix"] = df["grade"].where(df["grade"].ne(""), "(unknown grade)")
    df["dest_for_matrix"] = df["dest_country"].where(df["dest_country"].ne(""), "(unknown)")
    df["dest_source"] = "trade"
    df.loc[df["dest_for_matrix"].eq("(unknown)"), "dest_source"] = "none"

    df["realization"] = df["status_norm"].map(
        lambda s: "realized" if s in {"loading", "in transit", "delivered"} else "forecast"
    )

    # Light annotate before window filter; live enrich runs after (on filtered set)
    df = annotate_unknown_status(df)

    # Window filter on chosen date axis
    axis_ts = _axis_timestamp(df, cfg.date_axis)
    df["_axis_ts"] = axis_ts
    df["_axis_date"] = pd.to_datetime(axis_ts, errors="coerce").dt.normalize()
    window_end = cfg.resolved_end()
    pull_end = window_end + timedelta(days=cfg.forward_days)

    mask = df["_axis_date"].notna()
    mask &= df["_axis_date"].dt.date >= cfg.start
    realized = df["realization"].eq("realized")
    mask &= (
        (realized & (df["_axis_date"].dt.date <= window_end))
        | (~realized & (df["_axis_date"].dt.date <= pull_end))
    )
    out = df.loc[mask].copy()
    if cfg.book == "realized_only":
        out = out.loc[out["realization"].eq("realized")].copy()

    # Dedupe same cargo if multi-zone overlap (same IMO + load_ts + grade + vol)
    out["load_id"] = (
        out["imo"].astype(str)
        + "|"
        + out["load_ts"].astype(str)
        + "|"
        + out["grade_for_matrix"].astype(str)
        + "|"
        + out["volume_bbl"].round(0).astype(str)
    )
    out = out.drop_duplicates(subset=["load_id"], keep="last")

    out["origin_preset"] = cfg.origin_key
    out["origin_label"] = cfg.origin().label
    out["date_axis"] = cfg.date_axis
    out["product_key"] = cfg.product_key
    out["window_start"] = cfg.start.isoformat()
    out["window_end"] = window_end.isoformat()

    return out.sort_values(["_axis_ts", "vessel_name"], na_position="last").reset_index(drop=True)


def build_destination_flows(cfg: RunConfig | None = None, **kwargs) -> pd.DataFrame:
    """
    End-to-end: pull trades → normalize → optional live dest enrich (PortCalls + AIS).

    Pass a ``RunConfig`` or the same fields as kwargs (origin_key, start, …).
    """
    if cfg is None:
        cfg = RunConfig(**kwargs)
    elif kwargs:
        for k, v in kwargs.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    cfg.ensure_dirs()
    if cfg.date_axis not in ("load", "exit", "discharge"):
        raise ValueError(f"date_axis must be load|exit|discharge, got {cfg.date_axis!r}")

    origin = cfg.origin()
    pull_end = cfg.resolved_end() + timedelta(days=cfg.forward_days)
    raw = fetch_trades_for_preset(
        origin,
        products=cfg.products(),
        start=cfg.start,
        end=pull_end,
        refresh=cfg.refresh,
    )
    flows = normalize_trades(raw, cfg)
    if not flows.empty and cfg.sts_dedupe:
        from destinations.sts_dedupe import dedupe_sts_receivers

        # Before live enrich so we don't spend PortCalls on dropped receivers
        flows = dedupe_sts_receivers(
            flows,
            products=cfg.products(),
            window_start=cfg.start,
            window_end=cfg.resolved_end(),
            match_days=cfg.sts_match_days,
            drop_receivers=True,
            refresh=cfg.refresh,
        )
    elif not flows.empty:
        from destinations.sts_dedupe import annotate_sts_flags

        flows = annotate_sts_flags(flows)

    if cfg.enrich_live and not flows.empty:
        from destinations.enrich_dest import enrich_unknown_destinations

        flows = enrich_unknown_destinations(
            flows,
            refresh_kpler=cfg.refresh,
            allow_ais_hubs=cfg.allow_ais_hubs,
        )
    return flows
