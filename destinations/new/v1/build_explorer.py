"""Bake destination_flows_long.csv into a standalone, offline HTML explorer.

Usage (command line):
    python build_explorer.py output/destination_flows_long.csv
    python build_explorer.py output/destination_flows_long.csv -o output/destination_explorer.html

Usage (end of the notebook, after the CSV is written):
    from build_explorer import write_explorer
    write_explorer("output/destination_flows_long.csv")

The output is a single HTML file with the data inside it. It opens in any browser,
needs no server or internet, and can be emailed as-is. The "Load notebook CSV"
button in the page still works for swapping in a newer file.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "explorer_template.html"
PLACEHOLDER = "/*DATA*/null/*END*/"

# Keep these in step with mix_tables.py so the page and the Excel export agree.
DATE_COLS = ("load_ts", "axis_ts", "_axis_ts")   # first one present is used
DEST_ALIASES = {"Singapore Republic": "Singapore"}
REQUIRED = ("volume_bbl", "dest_for_matrix", "grade_for_matrix", "origin_country", "status")


def _clean(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.mask(s.isna() | s.eq("") | s.str.lower().eq("nan"), "(unknown)")


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Return day / o / g / d / s / v columns, cleaned the same way the page cleans them."""
    missing = [c for c in REQUIRED if c not in df.columns]
    date_col = next((c for c in DATE_COLS if c in df.columns), None)
    if missing or date_col is None:
        raise ValueError(f"CSV is missing columns: {missing + ([] if date_col else ['load_ts'])}")
    dates = pd.to_datetime(df[date_col].astype(str).str[:10], errors="coerce")
    out = pd.DataFrame({
        "day": (dates - pd.Timestamp("1970-01-01")).dt.days,
        "o": _clean(df["origin_country"]),
        "g": _clean(df["grade_for_matrix"]),
        "d": _clean(df["dest_for_matrix"]).replace(DEST_ALIASES),
        "s": _clean(df["status"]),
        "v": pd.to_numeric(df["volume_bbl"], errors="coerce"),
    }).dropna(subset=["day", "v"])
    out = out[out["v"] > 0].copy()
    out["day"] = out["day"].astype(int)
    return out


def build_payload(df: pd.DataFrame, label: str) -> dict:
    flows = normalise(df)
    payload: dict = {"label": label}
    codes = {}
    for k in "ogds":
        cats = sorted(flows[k].unique().tolist())
        payload[k] = cats
        codes[k] = flows[k].map({c: i for i, c in enumerate(cats)}).astype(int)
    payload["r"] = pd.DataFrame({
        "day": flows["day"], "o": codes["o"], "g": codes["g"],
        "d": codes["d"], "s": codes["s"], "v": flows["v"].round().astype("int64"),
    }).values.tolist()
    return payload


def write_explorer(csv_path: str | Path, out_path: str | Path | None = None,
                   template: str | Path = TEMPLATE) -> Path:
    csv_path = Path(csv_path)
    out_path = Path(out_path) if out_path else csv_path.with_name("destination_explorer.html")
    html = Path(template).read_text(encoding="utf-8")
    if PLACEHOLDER not in html:
        raise ValueError(f"{template} has no {PLACEHOLDER} placeholder. Use the original template.")
    label = f"{csv_path.name}, built {datetime.now():%d %b %Y %H:%M}"
    payload = build_payload(pd.read_csv(csv_path), label)
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    out_path.write_text(html.replace(PLACEHOLDER, data), encoding="utf-8")
    print(f"Wrote {out_path} ({len(payload['r']):,} cargoes, {out_path.stat().st_size/1e3:,.0f} kB)")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="destination_flows_long.csv written by the notebook")
    ap.add_argument("-o", "--out", help="output HTML (default: next to the CSV)")
    ap.add_argument("--template", default=str(TEMPLATE))
    a = ap.parse_args()
    write_explorer(a.csv, a.out, a.template)
