"""Grade × destination matrix (Excel-like) and country summaries."""

from __future__ import annotations

import pandas as pd


def grade_dest_matrix(flows: pd.DataFrame, *, value: str = "mbbl") -> pd.DataFrame:
    """
    Wide pivot: rows = grade, columns = destination country (incl. collapsed ``(unknown)``).

    Units: million barrels when ``value='mbbl'``, raw barrels when ``value='bbl'``.
    """
    if flows is None or flows.empty:
        return pd.DataFrame()
    df = flows.copy()
    if "grade_for_matrix" not in df.columns:
        df["grade_for_matrix"] = "(unknown grade)"
    if "dest_for_matrix" not in df.columns:
        df["dest_for_matrix"] = "(unknown)"
    mat = df.pivot_table(
        index="grade_for_matrix",
        columns="dest_for_matrix",
        values="volume_bbl",
        aggfunc="sum",
        fill_value=0.0,
    )
    if value == "mbbl":
        mat = mat / 1e6
    elif value != "bbl":
        raise ValueError("value must be 'mbbl' or 'bbl'")
    # Put (unknown) first for desk scanning, then destinations by total volume.
    cols = list(mat.columns)
    if "(unknown)" in cols:
        others = [c for c in cols if c != "(unknown)"]
        order = ["(unknown)"] + sorted(others, key=lambda c: mat[c].sum(), reverse=True)
        mat = mat[order]
    else:
        mat = mat[sorted(cols, key=lambda c: mat[c].sum(), reverse=True)]
    mat["_tot"] = mat.sum(axis=1)
    mat = mat.sort_values("_tot", ascending=False).drop(columns="_tot")
    return mat


def destination_totals(flows: pd.DataFrame) -> pd.DataFrame:
    """Country rollup (mbbl / tankers / share) including collapsed unknown."""
    if flows is None or flows.empty:
        return pd.DataFrame()
    df = flows.copy()
    total = float(df["volume_bbl"].sum()) or 1.0
    return (
        df.groupby("dest_for_matrix", dropna=False)
        .agg(
            events=("imo", "size"),
            tankers=("imo", "nunique"),
            bbl=("volume_bbl", "sum"),
        )
        .assign(
            mbbl=lambda d: d["bbl"] / 1e6,
            share_pct=lambda d: 100.0 * d["bbl"] / total,
        )
        .sort_values("bbl", ascending=False)
    )


def grade_mix_for_dest(flows: pd.DataFrame, destination: str) -> pd.DataFrame:
    """Grade shares into one destination country (e.g. China Das vs Basrah)."""
    if flows is None or flows.empty:
        return pd.DataFrame()
    hit = flows.loc[flows["dest_for_matrix"].eq(destination)].copy()
    if hit.empty:
        return pd.DataFrame()
    total = float(hit["volume_bbl"].sum()) or 1.0
    return (
        hit.groupby("grade_for_matrix", dropna=False)
        .agg(events=("imo", "size"), bbl=("volume_bbl", "sum"))
        .assign(mbbl=lambda d: d["bbl"] / 1e6, share_pct=lambda d: 100.0 * d["bbl"] / total)
        .sort_values("bbl", ascending=False)
    )


def matrix_with_totals(mat: pd.DataFrame) -> pd.DataFrame:
    """
    Append row + column totals for desk paste into Excel.

    ``TOTAL`` column is placed **first** so it stays visible when pandas
    truncates wide destination matrices.
    """
    if mat is None or mat.empty:
        return mat
    out = mat.copy()
    # Row totals first (before adding the TOTAL row)
    row_tot = out.sum(axis=1)
    col_tot = out.sum(axis=0)
    out.insert(0, "TOTAL", row_tot)
    out.loc["TOTAL"] = [float(row_tot.sum()), *col_tot.tolist()]
    return out


def grade_dest_count_matrix(flows: pd.DataFrame) -> pd.DataFrame:
    """Same shape as ``grade_dest_matrix`` but cell = number of load events."""
    if flows is None or flows.empty:
        return pd.DataFrame()
    df = flows.copy()
    if "grade_for_matrix" not in df.columns:
        df["grade_for_matrix"] = "(unknown grade)"
    if "dest_for_matrix" not in df.columns:
        df["dest_for_matrix"] = "(unknown)"
    mat = df.pivot_table(
        index="grade_for_matrix",
        columns="dest_for_matrix",
        values="imo",
        aggfunc="size",
        fill_value=0,
    ).astype(int)
    cols = list(mat.columns)
    if "(unknown)" in cols:
        others = [c for c in cols if c != "(unknown)"]
        order = ["(unknown)"] + sorted(others, key=lambda c: mat[c].sum(), reverse=True)
        mat = mat[order]
    else:
        mat = mat[sorted(cols, key=lambda c: mat[c].sum(), reverse=True)]
    mat["_tot"] = mat.sum(axis=1)
    mat = mat.sort_values("_tot", ascending=False).drop(columns="_tot")
    return mat


def with_total_row(df: pd.DataFrame, sum_cols: list[str] | None = None) -> pd.DataFrame:
    """Append a TOTAL row summing numeric columns (or ``sum_cols`` if given)."""
    if df is None or df.empty:
        return df
    out = df.copy()
    if sum_cols is None:
        sum_cols = [c for c in out.columns if pd.api.types.is_numeric_dtype(out[c])]
    sum_set = set(sum_cols)
    # Build TOTAL row without NA dtype warnings
    tot_vals = {
        c: (float(out[c].sum()) if c in sum_set else ("" if not pd.api.types.is_numeric_dtype(out[c]) else 0.0))
        for c in out.columns
    }
    use_index_label = out.index.name is not None or not isinstance(out.index, pd.RangeIndex)
    if use_index_label and not isinstance(out.index, pd.RangeIndex):
        tot_series = pd.Series(
            {
                c: (float(out[c].sum()) if c in sum_set else float("nan"))
                for c in out.columns
            },
            name="TOTAL",
        )
        return pd.concat([out, tot_series.to_frame().T])
    # Flat / RangeIndex: label first non-sum column
    for c in out.columns:
        if c not in sum_set:
            tot_vals[c] = "TOTAL"
            break
    return pd.concat([out, pd.DataFrame([tot_vals])], ignore_index=True)
