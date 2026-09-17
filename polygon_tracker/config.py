"""Settings for polygon_tracker (maritime AOIs for oil/product tankers)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent  # vessel_crossing root

# Zone ids (must match maritime_zones.geojson). First match wins in assign().
ZONE_PERSIAN_GULF = "persian_gulf"
ZONE_BLOCKADE = "usa_blockade"
ZONE_ARABIAN_SEA = "arabian_sea"
ZONE_LACCADIVE = "laccadive_sea"
ZONE_BAY_OF_BENGAL = "bay_of_bengal"
ZONE_INDIAN_OCEAN = "indian_ocean"
ZONE_MALACCA = "strait_of_malacca"
ZONE_SINGAPORE = "singapore_strait"
ZONE_ANDAMAN = "andaman_sea"
ZONE_SOUTH_CHINA = "south_china_sea"
ZONE_GULF_OF_ADEN = "gulf_of_aden"
ZONE_RED_SEA = "red_sea"
ZONE_SUEZ = "suez_canal"
ZONE_OUTSIDE = "outside"
ZONE_NO_POSITION = "no_position"

# Tight corridors first; large catch-alls last.
ZONE_ORDER = (
    ZONE_PERSIAN_GULF,
    ZONE_BLOCKADE,
    ZONE_SUEZ,
    ZONE_SINGAPORE,
    ZONE_MALACCA,
    ZONE_GULF_OF_ADEN,
    ZONE_RED_SEA,
    ZONE_ANDAMAN,
    ZONE_SOUTH_CHINA,
    ZONE_ARABIAN_SEA,
    ZONE_LACCADIVE,
    ZONE_BAY_OF_BENGAL,
    ZONE_INDIAN_OCEAN,
)

# Groupings for future monitors / filters
HORMUZ_EAST_ZONES = frozenset(
    {
        ZONE_PERSIAN_GULF,
        ZONE_BLOCKADE,
        ZONE_ARABIAN_SEA,
        ZONE_LACCADIVE,
        ZONE_BAY_OF_BENGAL,
        ZONE_INDIAN_OCEAN,
        ZONE_MALACCA,
        ZONE_SINGAPORE,
        ZONE_ANDAMAN,
        ZONE_SOUTH_CHINA,
    }
)
RED_SEA_CORRIDOR_ZONES = frozenset(
    {ZONE_GULF_OF_ADEN, ZONE_RED_SEA, ZONE_SUEZ}
)
SE_ASIA_CORRIDOR_ZONES = frozenset(
    {ZONE_SINGAPORE, ZONE_MALACCA, ZONE_ANDAMAN, ZONE_SOUTH_CHINA}
)

# East of Hormuz (left the gulf without necessarily being AIS-seen in blockade)
EAST_OF_HORMUZ_ZONES = frozenset(
    {
        ZONE_ARABIAN_SEA,
        ZONE_LACCADIVE,
        ZONE_BAY_OF_BENGAL,
        ZONE_INDIAN_OCEAN,
        ZONE_MALACCA,
        ZONE_SINGAPORE,
        ZONE_ANDAMAN,
        ZONE_SOUTH_CHINA,
        ZONE_OUTSIDE,
    }
)
GULF_SIDE_ZONES = frozenset({ZONE_PERSIAN_GULF})

# Dark-fleet staging / flow AOIs (desk monitor — Laccadive gathering + eastbound routes)
DARK_FLEET_FOCUS_ZONES = (
    ZONE_LACCADIVE,
    ZONE_ARABIAN_SEA,
    ZONE_INDIAN_OCEAN,
    ZONE_BAY_OF_BENGAL,
    ZONE_ANDAMAN,
    ZONE_MALACCA,
    ZONE_SINGAPORE,
    ZONE_SOUTH_CHINA,
    ZONE_BLOCKADE,
    ZONE_PERSIAN_GULF,
    ZONE_GULF_OF_ADEN,
    ZONE_RED_SEA,
    ZONE_SUEZ,
)


def _default_bbg_on_server() -> bool:
    """Default B-PIPE server; set BBG_ON_SERVER=false to use desktop Terminal."""
    v = os.getenv("BBG_ON_SERVER", "true").strip().lower()
    return v not in ("0", "false", "no", "off")


@dataclass
class Settings:
    zones_path: Path = HERE / "zones" / "maritime_zones.geojson"
    # Primary AOI for classic ENTER/LEAVE alerts
    target_zone_id: str = ZONE_BLOCKADE
    cache_dir: Path = HERE / "cache"
    output_dir: Path = HERE / "output"
    state_path: Path = HERE / "cache" / "zone_state.parquet"
    # Append-only history (Snowflake-shaped; parquet now, warehouse later)
    runs_path: Path = HERE / "cache" / "runs.parquet"
    snapshots_path: Path = HERE / "cache" / "vessel_snapshots.parquet"
    events_store_path: Path = HERE / "cache" / "zone_events.parquet"
    dest_revisions_path: Path = HERE / "cache" / "destination_revisions.parquet"
    db_path: Path = HERE / "cache" / "polygon_tracker.duckdb"
    env_path: Path = BASE / ".env"
    ofac_iran_path: Path = BASE / "ofac_iran_vessels_history.csv"

    # Kpler Liquids enrichment
    trade_lookback_days: int = 60
    trade_imo_batch_size: int = 40
    kpler_products: list[str] = field(
        # Account-specific Liquids ids (CPP 400'd; Clean Products is valid).
        default_factory=lambda: ["crude", "DPP", "Clean Products"]
    )

    # Bloomberg comdty:ship BSRCH — oil/product tankers (not LNG).
    # True → B-PIPE (no local Terminal). False → desktop Terminal on this machine.
    bbg_on_server: bool = field(default_factory=_default_bbg_on_server)
    vessel_types: list[str] = field(
        default_factory=lambda: [
            "CRUDE OIL TANKER",
            "PRODUCT TANKER",
            "CHEMICAL/OIL PRODUCTS TANKER",
        ]
    )
    operational_status: str = "In Service/Commission"
    ship_output_fields: str = (
        "IMO|VESSEL_NAME|LAST_SEEN|ETA|LATITUDE|LONGITUDE|DEPART_TIME|"
        "NAVIGATION_STATUS|NORMALIZED_DESTINATION|NORMALIZED_COUNTRY_REGION|"
        "REPORTED_SPEED|DESTINATION|VESSEL_TYPE|DWT|CARGO_STATUS|CARGO_PRODUCT|"
        "VESSEL_CLASS|FLAG|HEADING|OPERATIONAL_STATUS|MOVEMENT_SOURCE|"
    )

    @property
    def ofac_sdn_path(self) -> Path:
        files = sorted(BASE.glob("ofac_sdn_vessels_*.csv"))
        if files:
            return files[-1]
        return BASE / "ofac_sdn_vessels_2026-07-13.csv"

    def ensure_dirs(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
