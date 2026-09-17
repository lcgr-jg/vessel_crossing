"""Kpler Liquids enrichment for AIS positions / blockade events (join on IMO)."""

from __future__ import annotations

import logging
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from polygon_tracker.config import Settings

logger = logging.getLogger(__name__)

# Prefer open / in-progress cargoes when picking "the" trade for a hull.
_OPEN_STATUS = {"loading", "scheduled", "in transit", "in_transit"}

VESSEL_COLUMNS = [
    "vessel_imo",
    "vessel_name",
    "vessel_type",
    "vessel_classification",
    "deadweight",
    "flag_name",
    "beneficial_owner_name",
    "commercial_operator_name",
    "status",
]

TRADE_COLUMNS = [
    "vessel_name",
    "vessel_imo",
    "status",
    "closest_ancestor_product",
    "closest_ancestor_grade",
    "origin_location_name",
    "origin_country_name",
    "destination_location_name",
    "destination_country_name",
    "start",
    "end",
    "origin_start",
    "origin_end",
    "cargo_origin_barrels_split_by_product",
]

ENRICH_COLUMNS = [
    "kpler_vessel_name",
    "vessel_classification",
    "deadweight",
    "flag_name",
    "beneficial_owner_name",
    "trade_status",
    "loading_state",
    "cargo_group",
    "cargo_product",
    "cargo_grade",
    "volume_bbl",
    "origin_location",
    "origin_country",
    "destination_location",
    "destination_country",
    "load_ts",
    "sanctioned_iran",
    "sanctioned_sdn",
    "sanctioned_any",
    "fleet",
]

_CRUDE_TOKENS = ("crude", "condensat", "crude/co", "crude/condensat")
_PRODUCT_TOKENS = (
    "clean product",
    "cpp",
    "dpp",
    "dirty petroleum",
    "product",
    "gasoline",
    "diesel",
    "naphtha",
    "jet",
    "fuel oil",
    "gasoil",
    "chemical",
    "methanol",
)


def classify_cargo_group(
    cargo_product: object = None,
    *,
    bbg_cargo_product: object = None,
    loading_state: object = None,
    volume_bbl: object = None,
) -> str:
    """Map Kpler/BBG product labels → crude | products | ballast | unknown."""
    ls = str(loading_state or "").strip().lower()
    if ls == "ballast":
        return "ballast"
    try:
        vol = float(volume_bbl) if volume_bbl is not None and pd.notna(volume_bbl) else None
    except (TypeError, ValueError):
        vol = None
    if vol is not None and vol == 0 and ls in {"", "unknown", "nan"}:
        return "ballast"

    text = " ".join(
        str(x).lower()
        for x in (cargo_product, bbg_cargo_product)
        if x is not None and str(x).strip() and str(x).lower() not in {"nan", "none"}
    )
    if not text:
        return "unknown"
    if any(tok in text for tok in _CRUDE_TOKENS):
        return "crude"
    if any(tok in text for tok in _PRODUCT_TOKENS):
        return "products"
    return "other"


def _product_text(*values: object) -> str:
    return " ".join(
        str(x).lower()
        for x in values
        if x is not None and str(x).strip() and str(x).lower() not in {"nan", "none", "<na>"}
    )


def _family_from_type_text(text: str) -> str | None:
    """Map vessel-type strings → crude | products, else None."""
    if not text:
        return None
    # Crude before products: "Crude Oil Tanker" must not match the bare "product" token.
    if any(tok in text for tok in _CRUDE_TOKENS) or "crude oil" in text:
        return "crude"
    if any(tok in text for tok in _PRODUCT_TOKENS) or "products tanker" in text:
        return "products"
    return None


def _row_dwt(get) -> float | None:
    """Read DWT from common BBG / Kpler column names (case variants)."""
    for key in ("deadweight", "dwt", "DWT", "Deadweight"):
        dwt = get(key)
        if dwt is None or (isinstance(dwt, float) and pd.isna(dwt)):
            continue
        try:
            return float(dwt)
        except (TypeError, ValueError):
            continue
    return None


def infer_product_family(
    row: object,
    *,
    crude_dwt_min: float = 80_000.0,
) -> str:
    """
    Best-effort family for filtering: crude | products | ballast | unknown | other.

    Order:
    1. Explicit product label (cargo_product / bbg_cargo_product / cargo_grade) —
       including when currently ballast (last laden still useful).
    2. cargo_group when already crude/products.
    3. Vessel type (vessel_type / bbg_vessel_type_query / vessel_classification).
    4. DWT heuristic (≥ crude_dwt_min → crude-like; else products if DWT > 0).
    """
    if hasattr(row, "get"):
        get = row.get
    else:
        get = lambda k, default=None: default  # noqa: E731

    text = _product_text(
        get("cargo_product"),
        get("bbg_cargo_product"),
        get("cargo_grade"),
        get("closest_ancestor_product"),
    )
    if any(tok in text for tok in _CRUDE_TOKENS) or "crude/co" in text:
        return "crude"
    if any(tok in text for tok in _PRODUCT_TOKENS):
        return "products"

    group = str(get("cargo_group") or "").strip().lower()
    if group in {"crude", "products"}:
        return group

    # Prefer declared hull type over size when cargo labels are blank (e.g. ballast).
    type_text = _product_text(
        get("vessel_type"),
        get("bbg_vessel_type_query"),
        get("vessel_classification"),
        get("VESSEL_TYPE"),
    )
    typed = _family_from_type_text(type_text)
    if typed:
        return typed

    dwt_f = _row_dwt(get)
    if dwt_f is not None:
        if dwt_f >= crude_dwt_min:
            return "crude"
        if dwt_f > 0:
            return "products"

    if group == "ballast":
        return "ballast"
    return group or "unknown"


def matches_product_filter(
    row: object,
    scope: str = "crude",
    *,
    crude_dwt_min: float = 80_000.0,
) -> bool:
    """Return True if *row* passes ``scope``: crude | products | all."""
    scope = (scope or "all").strip().lower()
    if scope in {"", "all", "*"}:
        return True
    family = infer_product_family(row, crude_dwt_min=crude_dwt_min)
    if scope == "crude":
        return family == "crude"
    if scope in {"products", "product"}:
        return family == "products"
    raise ValueError(f"product filter must be crude|products|all, got {scope!r}")


def filter_by_product(
    df: pd.DataFrame,
    scope: str = "crude",
    *,
    crude_dwt_min: float = 80_000.0,
) -> pd.DataFrame:
    """Filter a positions/events frame by product family (see ``matches_product_filter``)."""
    if df is None or df.empty:
        return df.iloc[0:0].copy() if df is not None else pd.DataFrame()
    scope = (scope or "all").strip().lower()
    if scope in {"", "all", "*"}:
        return df.copy()
    mask = [
        matches_product_filter(r, scope, crude_dwt_min=crude_dwt_min)
        for _, r in df.iterrows()
    ]
    return df.loc[mask].copy()


def _parse_env(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def _sdk_config(settings: Settings):
    cred = _parse_env(settings.env_path)
    email = cred.get("KPLER_EMAIL") or cred.get("EMAIL")
    password = cred.get("KPLER_PASSWORD") or cred.get("PASSWORD")
    if not email or not password:
        raise RuntimeError(
            f"Missing KPLER_EMAIL / KPLER_PASSWORD in {settings.env_path}"
        )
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


def _read_cache(path: Path) -> pd.DataFrame | None:
    if path.exists():
        try:
            return pd.read_parquet(path)
        except Exception:
            pass
    csv = path.with_suffix(".csv")
    if csv.exists():
        return pd.read_csv(csv)
    return None


def _write_cache(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
    except ImportError:
        df.to_csv(path.with_suffix(".csv"), index=False)


def _normalize_imo(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("Int64")


def _chunked(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def ofac_imo_sets(settings: Settings) -> tuple[set[int], set[int]]:
    iran: set[int] = set()
    sdn: set[int] = set()
    if settings.ofac_iran_path.exists():
        iran_df = pd.read_csv(settings.ofac_iran_path)
        col = "imo" if "imo" in iran_df.columns else iran_df.columns[0]
        iran = set(_normalize_imo(iran_df[col]).dropna().astype(int))
    if settings.ofac_sdn_path.exists():
        sdn_df = pd.read_csv(settings.ofac_sdn_path)
        col = "imo" if "imo" in sdn_df.columns else sdn_df.columns[0]
        sdn = set(_normalize_imo(sdn_df[col]).dropna().astype(int))
    return iran, sdn


def fetch_vessels_snapshot(
    settings: Settings,
    *,
    refresh: bool = False,
) -> pd.DataFrame:
    """Full Liquids vessels snapshot (cached)."""
    settings.ensure_dirs()
    cache_path = settings.cache_dir / "kpler_vessels.parquet"
    if not refresh:
        cached = _read_cache(cache_path)
        if cached is not None:
            return cached

    from kpler.sdk.resources.vessels import Vessels

    client = Vessels(_sdk_config(settings))
    columns = _available_columns(client, VESSEL_COLUMNS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = client.get(columns=columns)
    if df is None:
        df = pd.DataFrame(columns=columns)
    else:
        df = df.copy()
    imo_col = "vessel_imo" if "vessel_imo" in df.columns else "imo"
    if imo_col in df.columns:
        df["imo"] = _normalize_imo(df[imo_col])
    _write_cache(df, cache_path)
    logger.info("Kpler vessels snapshot: %s rows", len(df))
    return df


def fetch_trades_for_imos(
    settings: Settings,
    imos: Iterable[int | str],
    *,
    lookback_days: int | None = None,
    refresh: bool = False,
    products: list[str] | None = None,
) -> pd.DataFrame:
    """
    Recent Liquids trades for the given IMOs (batched).

    Uses ``vessels=[imo, ...]`` so we are not limited to MEG origin zones.
    """
    settings.ensure_dirs()
    lookback = lookback_days if lookback_days is not None else settings.trade_lookback_days
    end = date.today()
    start = end - timedelta(days=lookback)
    imo_list = sorted(
        {str(int(x)) for x in pd.to_numeric(list(imos), errors="coerce") if pd.notna(x)}
    )
    if not imo_list:
        return pd.DataFrame(columns=TRADE_COLUMNS)

    # Cache key ignores IMO set order; for notebook play we keep a daily cache of
    # "all pulled today" and filter — simpler: cache per IMO batch hash.
    cache_tag = f"{start}_{end}_{len(imo_list)}_{hash(tuple(imo_list)) & 0xFFFFFFFF:x}"
    cache_path = settings.cache_dir / f"kpler_trades_{cache_tag}.parquet"
    if not refresh:
        cached = _read_cache(cache_path)
        if cached is not None:
            return cached

    from kpler.sdk import TradesStatus
    from kpler.sdk.resources.trades import Trades

    client = Trades(_sdk_config(settings))
    columns = _available_columns(client, TRADE_COLUMNS)
    products = products or list(settings.kpler_products)
    status = [
        TradesStatus.Scheduled,
        TradesStatus.Loading,
        TradesStatus.InTransit,
        TradesStatus.Delivered,
    ]

    frames: list[pd.DataFrame] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for batch in _chunked(imo_list, settings.trade_imo_batch_size):
            for product in products:
                try:
                    chunk = client.get(
                        vessels=batch,
                        products=[product],
                        start_date=start,
                        end_date=end,
                        with_forecast=True,
                        with_intra_country=True,
                        with_intra_region=True,
                        trade_status=status,
                        columns=columns,
                        size=10000,
                    )
                except Exception as exc:  # noqa: BLE001 — one bad product should not kill enrich
                    logger.warning(
                        "Kpler trades skipped product=%s batch=%s: %s",
                        product,
                        len(batch),
                        exc,
                    )
                    continue
                if chunk is None or chunk.empty:
                    continue
                chunk = chunk.copy()
                chunk["_product_query"] = product
                frames.append(chunk)

    if not frames:
        empty = pd.DataFrame(columns=columns)
        _write_cache(empty, cache_path)
        return empty

    df = pd.concat(frames, ignore_index=True)
    imo_col = "vessel_imo" if "vessel_imo" in df.columns else "imo"
    if imo_col in df.columns:
        df["imo"] = _normalize_imo(df[imo_col])
    _write_cache(df, cache_path)
    logger.info("Kpler trades for %s IMOs: %s rows", len(imo_list), len(df))
    return df


def latest_trade_by_imo(trades: pd.DataFrame) -> pd.DataFrame:
    """One row per IMO: prefer open statuses, then most recent origin/start time."""
    if trades is None or trades.empty:
        return pd.DataFrame()

    df = trades.copy()
    if "imo" not in df.columns:
        imo_col = "vessel_imo" if "vessel_imo" in df.columns else None
        if imo_col is None:
            return pd.DataFrame()
        df["imo"] = _normalize_imo(df[imo_col])
    df = df.dropna(subset=["imo"])

    status = df["status"].fillna("").astype(str).str.strip().str.lower() if "status" in df.columns else ""
    df["_open"] = status.isin(_OPEN_STATUS) if isinstance(status, pd.Series) else False

    time_col = next(
        (c for c in ("origin_end", "origin_start", "start", "end") if c in df.columns),
        None,
    )
    if time_col:
        df["_ts"] = pd.to_datetime(df[time_col], errors="coerce", utc=True)
    else:
        df["_ts"] = pd.NaT

    df = df.sort_values(["imo", "_open", "_ts"], ascending=[True, False, False])
    return df.drop_duplicates(subset=["imo"], keep="first")


# ShipToShips: load_vessel = receiver (daughter); discharge_vessel = giver (mother).
STS_COLUMNS = [
    "load_vessel_name",
    "load_vessel_imo",
    "discharge_vessel_name",
    "discharge_vessel_imo",
    "cargo_origin_barrels_split_by_product",
    "closest_ancestor_product",
    "closest_ancestor_grade",
    "zone_name",
    "start",
    "end",
    "ship_to_ship_id",
]


def fetch_sts_for_imos(
    settings: Settings,
    imos: Iterable[int | str],
    *,
    lookback_days: int | None = None,
    refresh: bool = False,
    products: list[str] | None = None,
) -> pd.DataFrame:
    """
    Named↔named STS transfers involving any of the given IMOs.

    Kpler roles (same as goo_sts_vs_soh):
      load_vessel      = receiver / daughter (takes cargo on)
      discharge_vessel = giver / mother (discharges cargo)
    """
    settings.ensure_dirs()
    lookback = lookback_days if lookback_days is not None else settings.trade_lookback_days
    end = date.today()
    start = end - timedelta(days=lookback)
    imo_list = sorted(
        {str(int(x)) for x in pd.to_numeric(list(imos), errors="coerce") if pd.notna(x)}
    )
    if not imo_list:
        return pd.DataFrame(columns=STS_COLUMNS)

    cache_tag = f"sts_{start}_{end}_{len(imo_list)}_{hash(tuple(imo_list)) & 0xFFFFFFFF:x}"
    cache_path = settings.cache_dir / f"kpler_{cache_tag}.parquet"
    if not refresh:
        cached = _read_cache(cache_path)
        if cached is not None:
            return cached

    from kpler.sdk.resources.ship_to_ships import ShipToShips

    client = ShipToShips(_sdk_config(settings))
    columns = _available_columns(client, STS_COLUMNS)
    products = products or list(settings.kpler_products)

    frames: list[pd.DataFrame] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for batch in _chunked(imo_list, settings.trade_imo_batch_size):
            for product in products:
                try:
                    chunk = client.get(
                        vessels=batch,
                        products=[product],
                        start_date=start,
                        end_date=end,
                        columns=columns,
                        size=10000,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Kpler STS skipped product=%s batch=%s: %s",
                        product,
                        len(batch),
                        exc,
                    )
                    continue
                if chunk is None or chunk.empty:
                    continue
                chunk = chunk.copy()
                chunk["_product_query"] = product
                frames.append(chunk)

    if not frames:
        empty = pd.DataFrame(columns=columns)
        _write_cache(empty, cache_path)
        return empty

    df = pd.concat(frames, ignore_index=True)
    for col in ("load_vessel_imo", "discharge_vessel_imo"):
        if col in df.columns:
            df[col] = _normalize_imo(df[col])
    if "ship_to_ship_id" in df.columns:
        df = df.drop_duplicates(subset=["ship_to_ship_id"], keep="first")
    _write_cache(df, cache_path)
    logger.info("Kpler STS for %s IMOs: %s rows", len(imo_list), len(df))
    return df


PORTCALL_COLUMNS = [
    "vessel_name",
    "vessel_imo",
    "start",
    "end",
    "zone_name",
    "location_name",
    "country_name",
    "is_sts",
    "is_forecasted",
    "confidence",
    "cargo_origin_barrels_split_by_product",
    "closest_ancestor_product",
    "closest_ancestor_grade",
]


def fetch_port_calls_for_imos(
    settings: Settings,
    imos: Iterable[int | str],
    *,
    lookback_days: int | None = None,
    lookahead_days: int = 0,
    refresh: bool = False,
    with_forecast: bool = False,
) -> pd.DataFrame:
    """
    PortCalls for IMOs (loads + discharges).

    Default ``with_forecast=False`` — forecast rows revise often; callers that
    want them must opt in and check ``is_forecasted``.

    ``lookahead_days`` extends ``end_date`` past today so planned future
    discharges are visible (needed when ``with_forecast=True``).
    """
    settings.ensure_dirs()
    lookback = lookback_days if lookback_days is not None else settings.trade_lookback_days
    today = date.today()
    start = today - timedelta(days=lookback)
    end = today + timedelta(days=max(0, int(lookahead_days)))
    imo_list = sorted(
        {str(int(x)) for x in pd.to_numeric(list(imos), errors="coerce") if pd.notna(x)}
    )
    if not imo_list:
        return pd.DataFrame(columns=PORTCALL_COLUMNS)

    cache_tag = (
        f"pc_{start}_{end}_{int(with_forecast)}_{len(imo_list)}_"
        f"{hash(tuple(imo_list)) & 0xFFFFFFFF:x}"
    )
    cache_path = settings.cache_dir / f"kpler_{cache_tag}.parquet"
    if not refresh:
        cached = _read_cache(cache_path)
        if cached is not None:
            return cached

    from kpler.sdk.resources.port_calls import PortCalls

    client = PortCalls(_sdk_config(settings))
    columns = _available_columns(client, PORTCALL_COLUMNS)

    frames: list[pd.DataFrame] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for batch in _chunked(imo_list, settings.trade_imo_batch_size):
            try:
                chunk = client.get(
                    vessels=batch,
                    start_date=start,
                    end_date=end,
                    columns=columns,
                    size=10000,
                    with_forecast=with_forecast,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Kpler PortCalls skipped batch=%s: %s", len(batch), exc)
                continue
            if chunk is None or chunk.empty:
                continue
            frames.append(chunk.copy())

    if not frames:
        empty = pd.DataFrame(columns=columns)
        _write_cache(empty, cache_path)
        return empty

    df = pd.concat(frames, ignore_index=True)
    imo_col = "vessel_imo" if "vessel_imo" in df.columns else "imo"
    if imo_col in df.columns:
        df["imo"] = _normalize_imo(df[imo_col])
        # API sometimes ignores vessels= — keep only requested IMOs.
        wanted = {int(x) for x in imo_list}
        df = df.loc[df["imo"].isin(wanted)].copy()
    if "is_sts" in df.columns:
        df["is_sts"] = df["is_sts"].fillna(False).astype(bool)
    if "is_forecasted" in df.columns:
        df["is_forecasted"] = df["is_forecasted"].fillna(False).astype(bool)
    _write_cache(df, cache_path)
    logger.info("Kpler PortCalls for %s IMOs: %s rows", len(imo_list), len(df))
    return df


def _loading_state(trade_status: object, volume: float | None) -> str:
    s = str(trade_status or "").strip().lower()
    if s in {"", "nan", "none"}:
        if volume is not None and volume > 0:
            return "Laden"
        return "Unknown"
    if s in _OPEN_STATUS or s == "delivered":
        if volume is not None and volume == 0:
            return "Ballast"
        return "Laden"
    return str(trade_status)


def enrich_positions(
    positions: pd.DataFrame,
    settings: Settings | None = None,
    *,
    refresh: bool = False,
    vessels: pd.DataFrame | None = None,
    trades: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Left-join Kpler vessel attributes + latest trade + OFAC onto a positions frame.

    ``positions`` must include ``imo``. Pass pre-fetched ``vessels`` / ``trades``
    to avoid API calls (notebook / tests).
    """
    settings = settings or Settings()
    out = positions.copy()
    out["imo"] = _normalize_imo(out["imo"])
    # BBG ship snapshots also expose cargo_product — keep it as bbg_cargo_product
    # so the Kpler trade field can own ``cargo_product`` after the join.
    if "cargo_product" in out.columns:
        out = out.rename(columns={"cargo_product": "bbg_cargo_product"})

    # Vessel master
    if vessels is None:
        try:
            vessels = fetch_vessels_snapshot(settings, refresh=refresh)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Kpler vessels pull failed: %s", exc)
            vessels = pd.DataFrame()

    vessel_keep = [c for c in (
        "imo",
        "vessel_name",
        "vessel_classification",
        "vessel_type",
        "deadweight",
        "flag_name",
        "beneficial_owner_name",
        "commercial_operator_name",
    ) if c in (vessels.columns if vessels is not None else [])]
    if vessels is not None and not vessels.empty and "imo" in vessels.columns and vessel_keep:
        v = vessels[vessel_keep].drop_duplicates(subset=["imo"], keep="first")
        rename = {"vessel_name": "kpler_vessel_name"}
        v = v.rename(columns={k: rename.get(k, k) for k in v.columns})
        out = out.merge(v, on="imo", how="left", suffixes=("", "_kpler"))

    # Latest trade per IMO in the snapshot
    imos = out["imo"].dropna().astype(int).unique().tolist()
    if trades is None and imos:
        try:
            trades = fetch_trades_for_imos(settings, imos, refresh=refresh)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Kpler trades pull failed: %s", exc)
            trades = pd.DataFrame()

    latest = latest_trade_by_imo(trades) if trades is not None else pd.DataFrame()
    if not latest.empty:
        t = latest.copy()
        vol_col = "cargo_origin_barrels_split_by_product"
        t["volume_bbl"] = (
            pd.to_numeric(t[vol_col], errors="coerce") if vol_col in t.columns else pd.NA
        )
        t["trade_status"] = t["status"] if "status" in t.columns else pd.NA
        t["cargo_product"] = (
            t["closest_ancestor_product"] if "closest_ancestor_product" in t.columns else pd.NA
        )
        t["cargo_grade"] = (
            t["closest_ancestor_grade"] if "closest_ancestor_grade" in t.columns else pd.NA
        )
        t["origin_location"] = (
            t["origin_location_name"] if "origin_location_name" in t.columns else pd.NA
        )
        t["origin_country"] = (
            t["origin_country_name"] if "origin_country_name" in t.columns else pd.NA
        )
        t["destination_location"] = (
            t["destination_location_name"] if "destination_location_name" in t.columns else pd.NA
        )
        t["destination_country"] = (
            t["destination_country_name"] if "destination_country_name" in t.columns else pd.NA
        )
        t["load_ts"] = pd.to_datetime(
            t.get("origin_end", t.get("origin_start", t.get("start"))),
            errors="coerce",
            utc=True,
        )
        t["loading_state"] = [
            _loading_state(s, float(v) if pd.notna(v) else None)
            for s, v in zip(t["trade_status"], t["volume_bbl"], strict=True)
        ]
        keep = [
            "imo",
            "trade_status",
            "loading_state",
            "cargo_product",
            "cargo_grade",
            "volume_bbl",
            "origin_location",
            "origin_country",
            "destination_location",
            "destination_country",
            "load_ts",
        ]
        keep = [c for c in keep if c in t.columns]
        out = out.merge(t[keep], on="imo", how="left")

    # OFAC
    iran, sdn = ofac_imo_sets(settings)
    out["sanctioned_iran"] = out["imo"].isin(iran)
    out["sanctioned_sdn"] = out["imo"].isin(sdn)
    out["sanctioned_any"] = out["sanctioned_iran"] | out["sanctioned_sdn"]
    out["fleet"] = out["sanctioned_any"].map({True: "dark fleet", False: "clean fleet"})

    # Fill vessel_name from Kpler when BBG blank
    if "vessel_name" in out.columns and "kpler_vessel_name" in out.columns:
        blank = out["vessel_name"].fillna("").astype(str).str.strip().eq("")
        out.loc[blank, "vessel_name"] = out.loc[blank, "kpler_vessel_name"]

    out["cargo_group"] = [
        classify_cargo_group(
            row.get("cargo_product"),
            bbg_cargo_product=row.get("bbg_cargo_product"),
            loading_state=row.get("loading_state"),
            volume_bbl=row.get("volume_bbl"),
        )
        for _, row in out.iterrows()
    ]

    out["enriched_at"] = datetime.now(timezone.utc)
    return out


def enrich_events(events: pd.DataFrame, enriched_positions: pd.DataFrame) -> pd.DataFrame:
    """Attach enrichment columns onto event rows by IMO (fill only missing)."""
    if events is None or events.empty:
        return events
    if enriched_positions is None or enriched_positions.empty:
        return events

    cols = ["imo"] + [c for c in ENRICH_COLUMNS if c in enriched_positions.columns]
    meta = enriched_positions[cols].drop_duplicates(subset=["imo"], keep="first")
    # Don't duplicate columns already present on events from state
    already = set(events.columns) - {"imo"}
    meta = meta.drop(columns=[c for c in meta.columns if c in already and c != "imo"])
    out = events.merge(meta, on="imo", how="left")
    return out