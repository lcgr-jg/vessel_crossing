"""In-memory filters for the §3 matrix cell (no Kpler re-pull)."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

STATUS_OPTIONS = ("Delivered", "In Transit", "Loading", "Scheduled")
UNIT_OPTIONS = ("mbbl", "kbd", "bbl")

# Slice × breakdown model (Excel-style: filter one value, stack by another)
DIM_COLUMNS = {
    "country origin": "origin_country",
    "destination country": "dest_for_matrix",
    "origin terminal": "origin_terminal",
    "grade": "grade_for_matrix",
}
# What you can focus/filter on
FOCUS_DIM_OPTIONS = (
    "destination country",
    "country origin",
    "origin terminal",
)
# Allowed breakdowns given the focus (never the same axis twice)
BREAKDOWNS_FOR_FOCUS = {
    "destination country": ("country origin", "grade", "origin terminal"),
    "country origin": ("destination country", "grade", "origin terminal"),
    "origin terminal": ("destination country", "grade", "country origin"),
}
# After picking a category on the parent breakdown, stack by this next level
DEFAULT_DRILL_BREAKDOWN = {
    "country origin": "grade",
    "destination country": "grade",
    "origin terminal": "grade",
    "grade": "origin terminal",
}
# Back-compat aliases
STACK_DIM_OPTIONS = FOCUS_DIM_OPTIONS
STACK_DIM_COLUMNS = {k: DIM_COLUMNS[k] for k in FOCUS_DIM_OPTIONS}
TIME_GRAIN_OPTIONS = ("D", "W", "M")  # day / week / month


def _norm_status(s: str) -> str:
    t = str(s or "").strip()
    low = t.lower()
    # Canonical labels matching Kpler trade status strings
    if low == "in transit":
        return "In Transit"
    if low == "delivered":
        return "Delivered"
    if low == "loading":
        return "Loading"
    if low == "scheduled":
        return "Scheduled"
    return t


def filter_days(start: date, end: date) -> int:
    """Inclusive calendar days in the view window (min 1)."""
    return max((end - start).days + 1, 1)


def filter_flows(
    flows: pd.DataFrame,
    *,
    start: date | None = None,
    end: date | None = None,
    origin_country: list[str] | str | None = None,
    origin_terminal: list[str] | str | None = None,
    dest_for_matrix: list[str] | str | None = None,
    status: list[str] | str | None = None,
    date_col: str = "_axis_ts",
) -> pd.DataFrame:
    """
    Slice ``flows`` for the matrix view.

    ``None`` / empty list = no filter on that field.
    Date filter uses ``date_col`` (default analysis axis from the pull).
    """
    if flows is None or flows.empty:
        return flows if flows is not None else pd.DataFrame()

    out = flows.copy()
    ts = pd.to_datetime(out[date_col] if date_col in out.columns else out.get("load_ts"), errors="coerce")
    out["_view_date"] = ts.dt.normalize()

    if start is not None:
        out = out.loc[out["_view_date"].dt.date >= start]
    if end is not None:
        out = out.loc[out["_view_date"].dt.date <= end]

    def _as_list(val) -> list[str] | None:
        if val is None:
            return None
        if isinstance(val, str):
            val = [val]
        vals = [str(v).strip() for v in val if str(v).strip()]
        return vals or None

    oc = _as_list(origin_country)
    if oc and "origin_country" in out.columns:
        out = out.loc[out["origin_country"].isin(oc)]

    ot = _as_list(origin_terminal)
    if ot and "origin_terminal" in out.columns:
        out = out.loc[out["origin_terminal"].isin(ot)]

    dd = _as_list(dest_for_matrix)
    if dd and "dest_for_matrix" in out.columns:
        out = out.loc[out["dest_for_matrix"].isin(dd)]

    st = _as_list(status)
    if st and "status" in out.columns:
        want = {_norm_status(s) for s in st}
        out = out.loc[out["status"].map(_norm_status).isin(want)]

    return out.reset_index(drop=True)


def volume_in_unit(flows: pd.DataFrame, *, unit: str, start: date, end: date) -> pd.Series:
    """
    Per-row volume in ``mbbl`` or ``kbd``.

    kbd = total bbl / 1000 / inclusive days in [start, end]
    (same day-count applied to every row so the matrix sums to window kbd).
    """
    bbl = pd.to_numeric(flows["volume_bbl"], errors="coerce").fillna(0.0)
    unit = (unit or "mbbl").lower()
    if unit == "mbbl":
        return bbl / 1e6
    if unit == "kbd":
        days = filter_days(start, end)
        return bbl / 1000.0 / days
    raise ValueError(f"unit must be mbbl|kbd, got {unit!r}")


def grade_dest_matrix_unit(
    flows: pd.DataFrame,
    *,
    unit: str = "mbbl",
    start: date,
    end: date,
) -> pd.DataFrame:
    """Grade × dest pivot in mbbl or kbd for the filtered view."""
    if flows is None or flows.empty:
        return pd.DataFrame()
    df = flows.copy()
    df["_vol"] = volume_in_unit(df, unit=unit, start=start, end=end)
    if "grade_for_matrix" not in df.columns:
        df["grade_for_matrix"] = "(unknown grade)"
    if "dest_for_matrix" not in df.columns:
        df["dest_for_matrix"] = "(unknown)"
    mat = df.pivot_table(
        index="grade_for_matrix",
        columns="dest_for_matrix",
        values="_vol",
        aggfunc="sum",
        fill_value=0.0,
    )
    cols = list(mat.columns)
    if "(unknown)" in cols:
        others = [c for c in cols if c != "(unknown)"]
        order = ["(unknown)"] + sorted(others, key=lambda c: mat[c].sum(), reverse=True)
        mat = mat[order]
    else:
        mat = mat[sorted(cols, key=lambda c: mat[c].sum(), reverse=True)]
    mat["_tot"] = mat.sum(axis=1)
    return mat.sort_values("_tot", ascending=False).drop(columns="_tot")


def unique_sorted(flows: pd.DataFrame, col: str) -> list[str]:
    if flows is None or flows.empty or col not in flows.columns:
        return []
    vals = flows[col].dropna().astype(str).str.strip()
    vals = vals[vals.ne("") & vals.str.lower().ne("nan")]
    return sorted(vals.unique().tolist())


def dim_column(dim_label: str) -> str:
    if dim_label not in DIM_COLUMNS:
        raise KeyError(f"Unknown dim {dim_label!r}. Choose from {list(DIM_COLUMNS)}")
    return DIM_COLUMNS[dim_label]


def stack_column(dim_label: str) -> str:
    """Back-compat alias for ``dim_column``."""
    return dim_column(dim_label)


def breakdowns_for(focus_dim: str) -> tuple[str, ...]:
    if focus_dim not in BREAKDOWNS_FOR_FOCUS:
        raise KeyError(
            f"Unknown focus {focus_dim!r}. Choose from {list(BREAKDOWNS_FOR_FOCUS)}"
        )
    return BREAKDOWNS_FOR_FOCUS[focus_dim]


def default_drill_breakdown(parent_breakdown: str) -> str:
    """Next-level stack axis after picking a category on ``parent_breakdown``."""
    if parent_breakdown not in DEFAULT_DRILL_BREAKDOWN:
        raise KeyError(
            f"No default drill for {parent_breakdown!r}. "
            f"Choose from {list(DEFAULT_DRILL_BREAKDOWN)}"
        )
    return DEFAULT_DRILL_BREAKDOWN[parent_breakdown]


def _apply_focus(
    flows: pd.DataFrame,
    *,
    focus_dim: str | None,
    focus_value: str | None,
) -> pd.DataFrame:
    """Keep rows matching focus_dim == focus_value (case-sensitive strip)."""
    if not focus_dim or focus_value is None or str(focus_value).strip() == "":
        return flows
    col = dim_column(focus_dim)
    if col not in flows.columns:
        return flows.iloc[0:0].copy()
    want = str(focus_value).strip()
    return flows.loc[flows[col].astype(str).str.strip().eq(want)].copy()


def loading_history_table(
    flows: pd.DataFrame,
    *,
    start: date,
    end: date,
    stack_by: str | None = None,
    breakdown: str | None = None,
    focus_dim: str | None = None,
    focus_value: str | None = None,
    drill_dim: str | None = None,
    drill_value: str | None = None,
    unit: str = "mbbl",
    time_grain: str = "W",
    status: list[str] | str | None = None,
    stack_values: list[str] | None = None,
    top_n: int = 12,
    date_col: str = "_axis_ts",
) -> pd.DataFrame:
    """
    Long table: period × breakdown category → volume (mbbl or kbd).

    Typical Excel pattern:
      focus_dim=\"destination country\", focus_value=\"South Korea\",
      breakdown=\"grade\"  (or country origin / origin terminal)

    Drill-down (optional): also keep ``drill_dim == drill_value``
    (e.g. parent stacked by country origin → pick UAE → restack by grade).

    ``stack_by`` is an alias for ``breakdown`` (older API).
    Categories beyond ``top_n`` by total volume are lumped as ``Other``.
    """
    if flows is None or flows.empty:
        return pd.DataFrame(columns=["period", "category", "volume"])

    breakdown = breakdown or stack_by
    if not breakdown:
        raise ValueError("Pass breakdown= (or stack_by=) from the allowed list")

    if focus_dim and breakdown == focus_dim:
        raise ValueError(
            f"breakdown {breakdown!r} cannot equal focus_dim — pick from {breakdowns_for(focus_dim)}"
        )
    if drill_dim and breakdown == drill_dim:
        raise ValueError(
            f"breakdown {breakdown!r} cannot equal drill_dim {drill_dim!r}"
        )
    # Parent view: breakdown must complement focus. Drill view may use any dim
    # except the two filters already applied.
    if focus_dim and not drill_dim and breakdown not in breakdowns_for(focus_dim):
        raise ValueError(
            f"For focus {focus_dim!r}, breakdown must be one of {breakdowns_for(focus_dim)}"
        )
    if breakdown not in DIM_COLUMNS:
        raise KeyError(f"Unknown breakdown {breakdown!r}. Choose from {list(DIM_COLUMNS)}")

    col = dim_column(breakdown)
    view = filter_flows(
        flows,
        start=start,
        end=end,
        status=status,
        date_col=date_col,
    )
    view = _apply_focus(view, focus_dim=focus_dim, focus_value=focus_value)
    view = _apply_focus(view, focus_dim=drill_dim, focus_value=drill_value)
    if view.empty or col not in view.columns:
        return pd.DataFrame(columns=["period", "category", "volume"])

    df = view.copy()
    df["category"] = (
        df[col].fillna("(blank)").astype(str).str.strip().replace({"": "(blank)", "nan": "(blank)"})
    )
    if stack_values:
        keep = {str(v).strip() for v in stack_values}
        df = df.loc[df["category"].isin(keep)].copy()
        if df.empty:
            return pd.DataFrame(columns=["period", "category", "volume"])

    df["_bbl"] = pd.to_numeric(df["volume_bbl"], errors="coerce").fillna(0.0)
    ts = pd.to_datetime(df[date_col] if date_col in df.columns else df["load_ts"], errors="coerce")
    grain = (time_grain or "W").upper()
    if grain not in {"D", "W", "M"}:
        raise ValueError(f"time_grain must be D|W|M, got {time_grain!r}")
    # Anchor each bin on period end (e.g. month-end) for chart x-axis / labels
    df["period"] = ts.dt.to_period(grain).dt.end_time.dt.normalize()

    if not stack_values and top_n and top_n > 0:
        totals = df.groupby("category")["_bbl"].sum().sort_values(ascending=False)
        keep_cats = set(totals.head(top_n).index)
        df.loc[~df["category"].isin(keep_cats), "category"] = "Other"

    g = (
        df.groupby(["period", "category"], as_index=False)["_bbl"]
        .sum()
        .rename(columns={"_bbl": "bbl"})
        .sort_values(["period", "bbl"], ascending=[True, False])
    )
    unit = (unit or "mbbl").lower()
    g["volume"] = _bbl_to_unit(g["bbl"], unit=unit, period=g["period"], grain=grain)
    return g.drop(columns=["bbl"])


def _bbl_to_unit(
    bbl: pd.Series,
    *,
    unit: str,
    period: pd.Series | None = None,
    grain: str = "M",
) -> pd.Series:
    unit = (unit or "mbbl").lower()
    if unit == "bbl":
        return bbl.astype(float)
    if unit == "mbbl":
        return bbl / 1e6
    if unit == "kbd":
        if period is None:
            raise ValueError("kbd requires period series")
        per = pd.to_datetime(period).dt.to_period(grain)
        days = (per.dt.end_time - per.dt.start_time).dt.days + 1
        return bbl / 1000.0 / days.clip(lower=1)
    raise ValueError(f"unit must be bbl|mbbl|kbd, got {unit!r}")


def loading_history_pivot(
    flows: pd.DataFrame,
    *,
    focus_dim: str,
    focus_value: str,
    breakdown: str,
    start: date,
    end: date,
    drill_dim: str | None = None,
    drill_value: str | None = None,
    unit: str = "mbbl",
    time_grain: str = "M",
    status: list[str] | str | None = None,
    top_n: int = 20,
    date_col: str = "_axis_ts",
) -> pd.DataFrame:
    """
    Wide period table like the Excel sheet: rows = breakdown, columns = periods.

    Includes a TOTAL row and TOTAL column.
    """
    hist = loading_history_table(
        flows,
        focus_dim=focus_dim,
        focus_value=focus_value,
        breakdown=breakdown,
        drill_dim=drill_dim,
        drill_value=drill_value,
        start=start,
        end=end,
        unit=unit,
        time_grain=time_grain,
        status=status,
        top_n=top_n,
        date_col=date_col,
    )
    if hist.empty:
        return hist
    wide = hist.pivot_table(
        index="category", columns="period", values="volume", aggfunc="sum", fill_value=0.0
    )
    # Sort rows by total volume
    wide["_tot"] = wide.sum(axis=1)
    wide = wide.sort_values("_tot", ascending=False)
    # Friendly period labels
    wide.columns = [
        c if c == "_tot" else pd.Timestamp(c).strftime("%b-%y") for c in wide.columns
    ]
    if "_tot" in wide.columns:
        wide = wide.rename(columns={"_tot": "TOTAL"})
    else:
        wide["TOTAL"] = wide.sum(axis=1)
    # Move TOTAL col first
    cols = ["TOTAL"] + [c for c in wide.columns if c != "TOTAL"]
    wide = wide[cols]
    wide.loc["TOTAL"] = wide.sum(axis=0)
    wide.index.name = breakdown
    return wide


def loading_hierarchy_pivot(
    flows: pd.DataFrame,
    *,
    focus_dim: str,
    focus_value: str,
    row_dim: str,
    drill_dim: str | None = None,
    start: date,
    end: date,
    unit: str = "bbl",
    time_grain: str = "M",
    status: list[str] | str | None = None,
    expand: str | list[str] | None = "all",
    top_n_parents: int = 20,
    top_n_children: int = 15,
    date_col: str = "_axis_ts",
) -> pd.DataFrame:
    """
    Excel-style hierarchical pivot: parent rows (+ optional child drill) × periods.

    Example (dest = China, row_dim = country origin, drill_dim = grade):
      MultiIndex rows (origin, grade-or-total) × month columns + TOTAL.

    ``expand``:
      - ``\"all\"`` — every parent expanded to children (plus parent TOTAL row)
      - ``\"parent\"`` / ``None`` — parent totals only (collapsed)
      - list/str — expand only those parent labels; others stay collapsed
    """
    drill_dim = drill_dim or default_drill_breakdown(row_dim)
    if row_dim == drill_dim:
        raise ValueError("row_dim and drill_dim must differ")
    if focus_dim in {row_dim, drill_dim}:
        raise ValueError("focus_dim must differ from row_dim and drill_dim")

    parent_col = dim_column(row_dim)
    child_col = dim_column(drill_dim)
    view = filter_flows(flows, start=start, end=end, status=status, date_col=date_col)
    view = _apply_focus(view, focus_dim=focus_dim, focus_value=focus_value)
    if view.empty:
        return pd.DataFrame()

    df = view.copy()
    df["_parent"] = (
        df[parent_col]
        .fillna("(blank)")
        .astype(str)
        .str.strip()
        .replace({"": "(blank)", "nan": "(blank)"})
    )
    df["_child"] = (
        df[child_col]
        .fillna("(blank)")
        .astype(str)
        .str.strip()
        .replace({"": "(blank)", "nan": "(blank)"})
    )
    df["_bbl"] = pd.to_numeric(df["volume_bbl"], errors="coerce").fillna(0.0)
    ts = pd.to_datetime(df[date_col] if date_col in df.columns else df["load_ts"], errors="coerce")
    grain = (time_grain or "M").upper()
    if grain not in {"D", "W", "M"}:
        raise ValueError(f"time_grain must be D|W|M, got {time_grain!r}")
    df["period"] = ts.dt.to_period(grain).dt.end_time.dt.normalize()

    # Top-N parents / children (lump remainder)
    if top_n_parents and top_n_parents > 0:
        p_tot = df.groupby("_parent")["_bbl"].sum().sort_values(ascending=False)
        keep_p = set(p_tot.head(top_n_parents).index)
        df.loc[~df["_parent"].isin(keep_p), "_parent"] = "Other"
    if top_n_children and top_n_children > 0:
        # per-parent top children; remainder → Other within that parent
        child_tot = (
            df.groupby(["_parent", "_child"], as_index=False)["_bbl"]
            .sum()
            .sort_values(["_parent", "_bbl"], ascending=[True, False])
        )
        child_tot["_rank"] = child_tot.groupby("_parent").cumcount() + 1
        keep_pairs = child_tot.loc[child_tot["_rank"] <= top_n_children, ["_parent", "_child"]]
        keep_pairs = keep_pairs.assign(_keep=True)
        df = df.merge(keep_pairs, on=["_parent", "_child"], how="left")
        df.loc[df["_keep"].isna(), "_child"] = "Other"
        df = df.drop(columns=["_keep"])

    detail = (
        df.groupby(["_parent", "_child", "period"], as_index=False)["_bbl"]
        .sum()
        .rename(columns={"_bbl": "bbl"})
    )
    parent_tot = (
        df.groupby(["_parent", "period"], as_index=False)["_bbl"]
        .sum()
        .rename(columns={"_bbl": "bbl"})
    )
    parent_tot["_child"] = "(total)"

    # Which parents show children
    if expand is None or expand == "parent":
        expand_set: set[str] = set()
    elif expand == "all":
        expand_set = set(detail["_parent"].unique())
    else:
        expand_set = {str(v).strip() for v in ([expand] if isinstance(expand, str) else expand)}

    parts = [parent_tot]
    if expand_set:
        parts.append(detail.loc[detail["_parent"].isin(expand_set)])
    long = pd.concat(parts, ignore_index=True)
    long["volume"] = _bbl_to_unit(long["bbl"], unit=unit, period=long["period"], grain=grain)

    wide = long.pivot_table(
        index=["_parent", "_child"],
        columns="period",
        values="volume",
        aggfunc="sum",
        fill_value=0.0,
    )
    if wide.empty:
        return wide

    # Sort parents by total volume; within parent: (total) first, then children by size
    parent_order = (
        parent_tot.groupby("_parent")["bbl"].sum().sort_values(ascending=False).index.tolist()
    )
    if "Other" in parent_order:
        parent_order = [p for p in parent_order if p != "Other"] + ["Other"]

    rows: list[tuple[str, str]] = []
    for p in parent_order:
        rows.append((p, "(total)"))
        if p in expand_set:
            kids = (
                detail.loc[detail["_parent"].eq(p)]
                .groupby("_child")["bbl"]
                .sum()
                .sort_values(ascending=False)
            )
            kid_order = [c for c in kids.index if c != "Other"]
            if "Other" in kids.index:
                kid_order.append("Other")
            for c in kid_order:
                rows.append((p, c))

    wide = wide.reindex(pd.MultiIndex.from_tuples(rows, names=[row_dim, drill_dim]), fill_value=0.0)
    wide["_tot"] = wide.sum(axis=1)
    wide.columns = [
        c if c == "_tot" else pd.Timestamp(c).strftime("%b-%y") for c in wide.columns
    ]
    wide = wide.rename(columns={"_tot": "TOTAL"})
    wide = wide[["TOTAL"] + [c for c in wide.columns if c != "TOTAL"]]

    # Grand total = sum of parent (total) rows only (avoid double-count children)
    parent_mask = wide.index.get_level_values(1) == "(total)"
    grand = wide.loc[parent_mask].sum(axis=0)
    wide.loc[("Grand Total", ""), :] = grand
    return wide
