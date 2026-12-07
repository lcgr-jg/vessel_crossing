"""Origin presets, products, date axes, and output paths for destination matrix."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from kpler_vs_soh.config import MEG_ORIGIN_ZONES
from paths import BASE

HERE = BASE / "destinations"
OUTPUT_DIR = HERE / "output"
CACHE_DIR = HERE / "cache"
ENV_PATH = BASE / ".env"

# Rolling Tableau extract (overwrite each run).
LONG_CSV_NAME = "destination_flows_long.csv"

# Trade columns needed for matrix + unknown side panel + Tableau.
TRADE_COLUMNS = [
    "vessel_name",
    "vessel_imo",
    "vessel_type",
    "status",
    "closest_ancestor_product",
    "closest_ancestor_grade",
    "origin_location_name",
    "installation_origin_name",
    "zone_origin_name",
    "origin_country_name",
    "destination_location_name",
    "installation_destination_name",
    "next_forecasted_destination_location_name",
    "zone_destination_name",
    "destination_country_name",
    "continent_destination_name",
    "destination_subcontinent_name",
    "start",
    "end",
    "origin_start",
    "origin_end",
    "origin_eta_date",
    "destination_start",
    "destination_end",
    "destination_eta",
    "cargo_origin_barrels_split_by_product",
    "load_port_call_id",
    # STS / reload signals (used to flag double-counted receiver legs)
    "origin_reload_sts_partial",
    "destination_reload_sts_partial",
    "ship_to_ship_installation_1",
    "ship_to_ship_volume_1",
]

# ShipToShips zones for giver↔receiver matching (same as goo_sts).
STS_ZONES = ("Gulf of Oman",)

# How far after a load we still link an STS to that cargo.
STS_MATCH_DAYS = 21

# Dest text that is not a real end-buyer country (collapsed into unknown + side panel).
HUB_DEST_KEYWORDS = (
    "fujairah",
    "sohar",
    "gulf of oman",
    "adcop",
    "kalba",
    "khor fakkan",
    "khorfakkan",
    "for order",
    "for orders",
)

DATE_AXES = ("load", "exit", "discharge")
DEFAULT_DATE_AXIS = "load"

# product_key → Kpler products= list
PRODUCT_SETS: dict[str, list[str]] = {
    "crude": ["crude"],
    "crude_co": ["crude"],  # Excel label; Kpler product id is still "crude"
    "dpp": ["DPP"],
    "clean": ["Clean Products"],
    "all_liquids": ["crude", "DPP", "Clean Products"],
}
DEFAULT_PRODUCT = "crude"


@dataclass(frozen=True)
class OriginPreset:
    """One dropdown option: pull trades from these Kpler zones and/or installations."""

    key: str
    label: str
    zones: tuple[str, ...] = ()
    installations: tuple[str, ...] = ()


# East-coast UAE load terminals (never SoH) — explicit so country-zone pulls don't miss them.
FUJAIRAH_INSTALLATIONS = ("ADCOP Fujairah", "Vopak Fujairah")
FUJAIRAH_ZONES = ("Fujairah",)

# Default matches the Excel sheet title (MEG + Oman + Yanbu + east-coast UAE).
ORIGIN_PRESETS: dict[str, OriginPreset] = {
    "meg_plus_yanbu": OriginPreset(
        key="meg_plus_yanbu",
        label="MEG + Oman + Yanbu + Fujairah (east coast UAE)",
        zones=tuple(MEG_ORIGIN_ZONES) + FUJAIRAH_ZONES,
        installations=FUJAIRAH_INSTALLATIONS,
    ),
    "meg_gulf": OriginPreset(
        key="meg_gulf",
        label="MEG gulf (excl. Oman / Fujairah)",
        zones=tuple(z for z in MEG_ORIGIN_ZONES if z.lower() != "oman"),
    ),
    "fujairah": OriginPreset(
        key="fujairah",
        label="Fujairah (east coast UAE)",
        zones=FUJAIRAH_ZONES,
        installations=FUJAIRAH_INSTALLATIONS,
    ),
    "gulf_of_oman": OriginPreset(
        key="gulf_of_oman",
        label="Gulf of Oman (STS / light AOI loads)",
        zones=("Gulf of Oman",),
    ),
    "yanbu": OriginPreset(key="yanbu", label="Yanbu", zones=("Yanbu",)),
    "das": OriginPreset(key="das", label="Das Island", zones=("Das Island",)),
    "zirku": OriginPreset(key="zirku", label="Zirku", zones=("Zirku",)),
    "umm_lulu": OriginPreset(
        key="umm_lulu",
        label="Umm Lulu",
        installations=("Umm Lulu",),
    ),
    "al_basrah": OriginPreset(
        key="al_basrah",
        label="Al Basrah",
        zones=("Al Basrah",),
    ),
    "mina_al_ahmadi": OriginPreset(
        key="mina_al_ahmadi",
        label="Mina Al-Ahmadi",
        zones=("Mina Al-Ahmadi",),
    ),
    "ras_tanura": OriginPreset(
        key="ras_tanura",
        label="Ras Tanura",
        zones=("Ras Tanura",),
    ),
    "halul": OriginPreset(key="halul", label="Halul", zones=("Halul Island",)),
    "mesaieed": OriginPreset(key="mesaieed", label="Mesaieed", zones=("Mesaieed",)),
    "shaheen": OriginPreset(
        key="shaheen",
        label="Al Shaheen",
        installations=("FSO Qatar Petroleum Al Shaheen I",),
    ),
    "kharg": OriginPreset(key="kharg", label="Kharg", zones=("Kharg Island",)),
    "cpc": OriginPreset(
        key="cpc",
        label="CPC Terminal",
        installations=("CPC Terminal",),
    ),
}

DEFAULT_ORIGIN = "meg_plus_yanbu"


@dataclass
class RunConfig:
    """Notebook / CLI knobs for one extract."""

    origin_key: str = DEFAULT_ORIGIN
    start: date = field(default_factory=lambda: date.today() - timedelta(days=51))
    end: date | None = None
    product_key: str = DEFAULT_PRODUCT
    date_axis: str = DEFAULT_DATE_AXIS
    book: str = "all"  # all | realized_only
    forward_days: int = 14  # scheduled fixtures past end
    refresh: bool = False
    # Same stack as polygon_tracker §7: PortCall discharge → forecast → BBG AIS
    enrich_live: bool = True
    allow_ais_hubs: bool = False
    # Drop STS receiver reload rows when the giver load is already in the book
    sts_dedupe: bool = True
    sts_match_days: int = STS_MATCH_DAYS

    def resolved_end(self) -> date:
        return self.end or date.today()

    def origin(self) -> OriginPreset:
        if self.origin_key not in ORIGIN_PRESETS:
            raise KeyError(
                f"Unknown origin_key={self.origin_key!r}. "
                f"Choose from: {sorted(ORIGIN_PRESETS)}"
            )
        return ORIGIN_PRESETS[self.origin_key]

    def products(self) -> list[str]:
        if self.product_key not in PRODUCT_SETS:
            raise KeyError(
                f"Unknown product_key={self.product_key!r}. "
                f"Choose from: {sorted(PRODUCT_SETS)}"
            )
        return list(PRODUCT_SETS[self.product_key])

    def ensure_dirs(self) -> None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)


def long_csv_path() -> Path:
    return OUTPUT_DIR / LONG_CSV_NAME


def list_origins() -> list[tuple[str, str]]:
    return [(p.key, p.label) for p in ORIGIN_PRESETS.values()]
