"""
IMO Middle East highlighted-incidents pipeline — knobs.

Source: https://www.imo.org/en/mediacentre/hottopics/pages/middle-east-highlighted-incidents.aspx
Re-run when IMO posts new confirmed strikes.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUT_DIR = HERE / "output"

IMO_URL = (
    "https://www.imo.org/en/mediacentre/hottopics/pages/"
    "middle-east-highlighted-incidents.aspx"
)

# Used only if the page "as at" year cannot be parsed
DEFAULT_YEAR = 2026

REQUEST_TIMEOUT_S = 60
USER_AGENT = (
    "Mozilla/5.0 (compatible; vessel_crossing/hormuz_incidents; +local desk tool)"
)

# First matching keyword wins (order matters: SoH before generic Oman, etc.)
REGION_RULES: list[tuple[str, list[str]]] = [
    (
        "Strait of Hormuz",
        ["strait of hormuz", "southeast of strait of hormuz", "near strait of hormuz"],
    ),
    # Before Oman — "Gulf of Oman" also contains "of oman"
    ("Gulf of Oman", ["gulf of oman"]),
    (
        "Oman / Musandam",
        [
            "khasab",
            "kumzar",
            "limah",
            "lima,",
            "lima ",
            "musandam",
            "ash shishah",
            "umm al-fayarin",
            "dahit",
            "sohar",
            "shinas",
            "duqm",
            "masirah",
            "muscat",
            "coast of oman",
            "east of oman",
            "north of oman",
            "off oman",
            "northeast of oman",
            ", oman",
        ],
    ),
    (
        "UAE",
        [
            "uae",
            "dubai",
            "fujairah",
            "dibba",
            "ras al-khaimah",
            "ra’s al khaymah",
            "ras al khaymah",
            "jebel ali",
            "port rashid",
            "mina saqr",
            "khor fakkan",
            "al jazeera",
        ],
    ),
    ("Qatar", ["qatar", "doha", "ras laffan", "madinat ash shamal"]),
    ("Iraq", ["iraq", "al-faw", "umm qasr", "khor al zubair"]),
    (
        "Iran",
        [
            "islamic republic of iran",
            "iran",
            "bushehr",
            "chabahar",
            "kish island",
            "sirik",
            "persian gulf",
        ],
    ),
    ("Kuwait", ["kuwait", "mubarak al kabeer"]),
    ("Saudi Arabia", ["saudi arabia", "al jubayl", "jubayl"]),
    ("Bahrain", ["bahrain"]),
    ("Pakistan", ["pakistan", "gwadar"]),
]

# Output filenames (overwritten each run so the folder stays current)
INCIDENTS_CSV = "incidents.csv"
BY_WEEK_CSV = "by_week.csv"
BY_MONTH_CSV = "by_month.csv"
BY_REGION_CSV = "by_region.csv"
REPEAT_VESSELS_CSV = "repeat_vessels.csv"
IMPACT_SUMMARY_CSV = "impact_summary.csv"
META_JSON = "last_run.json"
