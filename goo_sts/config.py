"""Paths + knobs for the morning GoO STS refresh (aligned with goo_sts_vs_soh.ipynb)."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from paths import BASE, OUTPUT

CROSSING_PATH = BASE / "soh_crossing_hist.xlsx"
ENV_PATH = BASE / ".env"

# Match goo_sts_vs_soh.ipynb (slightly longer than kpler_vs_soh.Settings.sts_lag_days=14).
STS_LAG_DAYS = 15
STS_LOOKAHEAD_DAYS = 5
STS_PAIR_MATCH_DAYS = 3
TRADE_ORIGIN_LOOKBACK_DAYS = 60
TRADE_ORIGIN_WINDOW_DAYS = 45

DEFAULT_START = date(2026, 6, 17)
PRODUCT = "crude"

OUT_STS = OUTPUT / "goo_sts_raw.csv"
OUT_UNKNOWN_STS = OUTPUT / "goo_sts_unknown_partner.csv"
OUT_UNACCOUNTED = OUTPUT / "goo_sts_unaccounted_hormuz.csv"
OUT_UNACCOUNTED_TS = OUTPUT / "goo_sts_unaccounted_hormuz_ts.csv"
OUT_NAMED_GIVER_NOT_SOH = OUTPUT / "goo_sts_named_giver_not_soh.csv"

# Soft/hard share-of-SoH cues (printed only; desk charts use the TS CSV).
SOFT_SHARE = 0.05
HARD_SHARE = 0.15
