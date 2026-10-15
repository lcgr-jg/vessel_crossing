"""Fetch and parse the IMO Middle East highlighted-incidents page."""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

from hormuz_incidents import config as cfg

_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

_WORD_NUM = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

# "VALTHERA (IMO 9296389)" or "CYPRUS PROSPERITY(IMO 9595216)"
_SHIP_IMO_RE = re.compile(
    r"^(?P<name>.+?)\s*\(\s*IMO\s*(?P<imo>\d+)\s*\)\s*$",
    re.IGNORECASE,
)
# Keep leading ship when barge is appended: "VOLANS (IMO 9298856) / BADR (BARGE)"
_SHIP_IMO_PREFIX_RE = re.compile(
    r"^(?P<name>.+?)\s*\(\s*IMO\s*(?P<imo>\d+)\s*\)",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"^(?P<day>\d{1,2})\s+(?P<month>[A-Za-z]+)\s*$",
    re.IGNORECASE,
)
_AS_AT_RE = re.compile(
    r"confirmed incidents as at\s+(?P<when>[^:]+):\s*(?P<n>\d+)",
    re.IGNORECASE,
)
_PAGE_FATALITIES_RE = re.compile(
    r"confirmed seafarer fatalities:\s*(?P<n>\d+)",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    """Normalize NBSP / odd unicode whitespace from SharePoint HTML."""
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text))
    t = t.replace("\xa0", " ").replace("\u200b", "")
    return re.sub(r"\s+", " ", t).strip()


def _parse_count_phrase(text: str, kinds: tuple[str, ...]) -> int:
    """Extract counts like 'Two seafarer fatalities' / 'Eleven seafarers injured'."""
    total = 0
    for kind in kinds:
        # word or digit immediately before the casualty noun phrase
        pat = re.compile(
            rf"\b(?P<n>\d+|{ '|'.join(_WORD_NUM) })\s+"
            rf"(?:seafarer(?:s)?|shipyard worker(?:s)?|crew(?: members?)?)?\s*"
            rf"{kind}\b",
            re.IGNORECASE,
        )
        for m in pat.finditer(text):
            raw = m.group("n").lower()
            total += int(raw) if raw.isdigit() else _WORD_NUM[raw]
    return total


def parse_impact(description: str) -> dict[str, Any]:
    """Derive structured impact flags from the free-text Description column."""
    d = _clean(description)
    dl = d.lower()

    fatalities = _parse_count_phrase(d, ("fatalit(?:y|ies)",))
    injured = _parse_count_phrase(d, ("injured", "severely injured", "seriously injured"))
    missing = _parse_count_phrase(d, ("missing",))

    # Explicit "No injuries" should not leave phantom zeros confused with unknown
    no_injuries = bool(re.search(r"\bno injuries\b", dl))

    pollution: str
    if re.search(r"\bno pollution\b", dl):
        pollution = "none"
    elif re.search(r"pollution unconfirmed", dl):
        pollution = "unconfirmed"
    elif re.search(r"oil leak|oil slick|pollution", dl):
        pollution = "yes"
    else:
        pollution = "unknown"

    abandoned = bool(re.search(r"\babandon(?:ed|ment)\b", dl))
    sunk = bool(re.search(r"\bsunk\b", dl))
    detained = bool(re.search(r"\bdetained\b", dl))
    seized = bool(re.search(r"\bseized\b", dl))
    fire = bool(re.search(r"\bfire\b", dl))

    return {
        "fatalities": fatalities,
        "injured": injured,
        "missing": missing,
        "no_injuries_stated": no_injuries,
        "pollution": pollution,
        "abandoned": abandoned,
        "sunk": sunk,
        "detained": detained,
        "seized": seized,
        "fire": fire,
    }


def assign_region(location: str) -> str:
    loc = _clean(location).lower()
    for region, keywords in cfg.REGION_RULES:
        if any(k in loc for k in keywords):
            return region
    return "Other"


def parse_ship(ship_cell: str) -> tuple[str, str | None, str | None]:
    """Return (ship_name, imo, raw_ship_cell extras note)."""
    raw = _clean(ship_cell)
    m = _SHIP_IMO_RE.match(raw)
    if m:
        return _clean(m.group("name")), m.group("imo"), None
    m = _SHIP_IMO_PREFIX_RE.match(raw)
    if m:
        # e.g. VOLANS + barge suffix kept as note
        note = _clean(raw[m.end() :]) or None
        return _clean(m.group("name")), m.group("imo"), note
    return raw, None, None


def parse_incident_date(date_cell: str, year: int) -> date | None:
    cell = _clean(date_cell)
    m = _DATE_RE.match(cell)
    if not m:
        return None
    month = _MONTHS.get(m.group("month").lower())
    if month is None:
        return None
    day = int(m.group("day"))
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _assign_years(month_nums: list[int], as_of_year: int) -> list[int]:
    """
    Table is newest-first. Walk downward; when month increases vs previous row,
    we crossed into the prior calendar year.
    """
    years: list[int] = []
    year = as_of_year
    prev_month: int | None = None
    for month in month_nums:
        if prev_month is not None and month > prev_month:
            year -= 1
        years.append(year)
        prev_month = month
    return years


def parse_page_meta(soup: BeautifulSoup) -> dict[str, Any]:
    text = _clean(soup.get_text(" ", strip=True))
    as_at_date: date | None = None
    page_incident_count: int | None = None
    page_fatalities: int | None = None

    m = _AS_AT_RE.search(text)
    if m:
        page_incident_count = int(m.group("n"))
        when = _clean(m.group("when"))
        # "12 October 2026"
        try:
            as_at_date = datetime.strptime(when, "%d %B %Y").date()
        except ValueError:
            try:
                as_at_date = datetime.strptime(when, "%d %b %Y").date()
            except ValueError:
                as_at_date = None

    m2 = _PAGE_FATALITIES_RE.search(text)
    if m2:
        page_fatalities = int(m2.group("n"))

    return {
        "as_at_date": as_at_date,
        "page_incident_count": page_incident_count,
        "page_fatalities": page_fatalities,
        "source_url": cfg.IMO_URL,
    }


def _month_num(date_cell: str) -> int | None:
    m = _DATE_RE.match(_clean(date_cell))
    if not m:
        return None
    return _MONTHS.get(m.group("month").lower())


def parse_html(html: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse raw HTML into a tidy incidents DataFrame + page metadata."""
    soup = BeautifulSoup(html, "html.parser")
    meta = parse_page_meta(soup)
    as_of_year = meta["as_at_date"].year if meta["as_at_date"] else cfg.DEFAULT_YEAR

    table = soup.find("table")
    if table is None:
        raise ValueError("No <table> found on IMO incidents page")

    rows = table.find_all("tr")
    if len(rows) < 2:
        raise ValueError("IMO incidents table has no data rows")

    raw_rows: list[dict[str, str]] = []
    for tr in rows[1:]:
        cells = [_clean(td.get_text(" ", strip=True)) for td in tr.find_all(["td", "th"])]
        if len(cells) < 4:
            continue
        raw_rows.append(
            {
                "date_raw": cells[0],
                "ship_raw": cells[1],
                "location": cells[2],
                "description": cells[3],
            }
        )

    month_nums = [_month_num(r["date_raw"]) or 0 for r in raw_rows]
    years = _assign_years(month_nums, as_of_year)

    records: list[dict[str, Any]] = []
    for r, year in zip(raw_rows, years):
        ship_name, imo, ship_note = parse_ship(r["ship_raw"])
        incident_date = parse_incident_date(r["date_raw"], year)
        impact = parse_impact(r["description"])
        records.append(
            {
                "date": incident_date,
                "date_raw": r["date_raw"],
                "ship_name": ship_name,
                "imo": imo,
                "ship_note": ship_note,
                "ship_raw": r["ship_raw"],
                "location": r["location"],
                "region": assign_region(r["location"]),
                "description": r["description"],
                **impact,
            }
        )

    df = pd.DataFrame.from_records(records)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.sort_values(["date", "ship_name"], ascending=[False, True]).reset_index(
            drop=True
        )

    meta["parsed_rows"] = len(df)
    meta["fetched_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return df, meta


def fetch_html(url: str | None = None) -> str:
    url = url or cfg.IMO_URL
    resp = requests.get(
        url,
        timeout=cfg.REQUEST_TIMEOUT_S,
        headers={"User-Agent": cfg.USER_AGENT},
    )
    resp.raise_for_status()
    return resp.text


def fetch_incidents(url: str | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download the live IMO page and return (incidents, meta)."""
    return parse_html(fetch_html(url))
