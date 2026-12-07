"""Window A vs B deltas — spot destination / grade shifts."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from destinations.config import RunConfig
from destinations.filters import loading_history_table
from destinations.loadings import build_destination_flows
from destinations.matrix import destination_totals, grade_dest_matrix, grade_mix_for_dest


def compare_destination_mix(
    flows_a: pd.DataFrame,
    flows_b: pd.DataFrame,
    *,
    label_a: str = "A",
    label_b: str = "B",
) -> pd.DataFrame:
    """Δ mbbl and Δ share-of-window by destination country."""
    a = destination_totals(flows_a).rename(
        columns={"mbbl": f"mbbl_{label_a}", "share_pct": f"share_{label_a}"}
    )
    b = destination_totals(flows_b).rename(
        columns={"mbbl": f"mbbl_{label_b}", "share_pct": f"share_{label_b}"}
    )
    out = a[[f"mbbl_{label_a}", f"share_{label_a}"]].join(
        b[[f"mbbl_{label_b}", f"share_{label_b}"]], how="outer"
    )
    out = out.fillna(0.0)
    out["delta_mbbl"] = out[f"mbbl_{label_b}"] - out[f"mbbl_{label_a}"]
    out["delta_share_pp"] = out[f"share_{label_b}"] - out[f"share_{label_a}"]
    return out.sort_values("delta_mbbl", key=lambda s: s.abs(), ascending=False)


def compare_grade_dest(
    flows_a: pd.DataFrame,
    flows_b: pd.DataFrame,
) -> pd.DataFrame:
    """Long Δ table: grade × dest mbbl in A vs B (handy for China Das→Basrah)."""
    mat_a = grade_dest_matrix(flows_a, value="mbbl")
    mat_b = grade_dest_matrix(flows_b, value="mbbl")
    if mat_a.empty and mat_b.empty:
        return pd.DataFrame()
    long_a = mat_a.stack().rename("mbbl_a")
    long_b = mat_b.stack().rename("mbbl_b")
    out = pd.concat([long_a, long_b], axis=1).fillna(0.0).reset_index()
    out.columns = ["grade", "destination", "mbbl_a", "mbbl_b"]
    out["delta_mbbl"] = out["mbbl_b"] - out["mbbl_a"]
    return out.loc[out[["mbbl_a", "mbbl_b"]].sum(axis=1) > 0].sort_values(
        "delta_mbbl", key=lambda s: s.abs(), ascending=False
    )


def compare_grade_mix_for_dest(
    flows_a: pd.DataFrame,
    flows_b: pd.DataFrame,
    destination: str,
    *,
    label_a: str = "A",
    label_b: str = "B",
) -> pd.DataFrame:
    """Grade share into one buyer country across two windows."""
    a = grade_mix_for_dest(flows_a, destination).rename(
        columns={"mbbl": f"mbbl_{label_a}", "share_pct": f"share_{label_a}"}
    )
    b = grade_mix_for_dest(flows_b, destination).rename(
        columns={"mbbl": f"mbbl_{label_b}", "share_pct": f"share_{label_b}"}
    )
    keep_a = [f"mbbl_{label_a}", f"share_{label_a}"]
    keep_b = [f"mbbl_{label_b}", f"share_{label_b}"]
    out = a[keep_a].join(b[keep_b], how="outer").fillna(0.0)
    out["delta_mbbl"] = out[f"mbbl_{label_b}"] - out[f"mbbl_{label_a}"]
    out["delta_share_pp"] = out[f"share_{label_b}"] - out[f"share_{label_a}"]
    return out.sort_values("delta_share_pp", key=lambda s: s.abs(), ascending=False)


def split_halves(cfg: RunConfig) -> tuple[RunConfig, RunConfig, str, str]:
    """Split ``cfg`` window into first / second half (equal calendar days)."""
    end = cfg.resolved_end()
    days = (end - cfg.start).days
    mid = cfg.start + timedelta(days=max(days // 2, 1))
    cfg_a = RunConfig(
        origin_key=cfg.origin_key,
        start=cfg.start,
        end=mid - timedelta(days=1),
        product_key=cfg.product_key,
        date_axis=cfg.date_axis,
        book=cfg.book,
        forward_days=cfg.forward_days,
        refresh=cfg.refresh,
    )
    cfg_b = RunConfig(
        origin_key=cfg.origin_key,
        start=mid,
        end=end,
        product_key=cfg.product_key,
        date_axis=cfg.date_axis,
        book=cfg.book,
        forward_days=cfg.forward_days,
        refresh=False,  # reuse cache from first pull when possible
    )
    label_a = f"{cfg_a.start}→{cfg_a.resolved_end()}"
    label_b = f"{cfg_b.start}→{cfg_b.resolved_end()}"
    return cfg_a, cfg_b, label_a, label_b


def compare_halves(cfg: RunConfig) -> dict[str, pd.DataFrame]:
    """Pull once via halves and return dest-mix + grade×dest deltas."""
    cfg_a, cfg_b, label_a, label_b = split_halves(cfg)
    # Single wide pull then filter in-memory is cheaper; build each half from shared cache.
    flows_a = build_destination_flows(cfg_a)
    flows_b = build_destination_flows(cfg_b)
    return {
        "dest_mix": compare_destination_mix(flows_a, flows_b, label_a=label_a, label_b=label_b),
        "grade_dest": compare_grade_dest(flows_a, flows_b),
        "flows_a": flows_a,
        "flows_b": flows_b,
    }


def period_mix_history(
    flows: pd.DataFrame,
    *,
    mix_by: str,
    start: date,
    end: date,
    unit: str = "kbd",
    time_grain: str = "M",
    status: list[str] | str | None = None,
    focus_dim: str | None = None,
    focus_value: str | None = None,
    top_n: int = 12,
) -> pd.DataFrame:
    """
    Period × category volumes + share of period (for mix evolution charts).

    ``mix_by`` is a dim label (e.g. ``destination country``, ``grade``).
    """
    hist = loading_history_table(
        flows,
        breakdown=mix_by,
        focus_dim=focus_dim,
        focus_value=focus_value,
        start=start,
        end=end,
        unit=unit,
        time_grain=time_grain,
        status=status,
        top_n=top_n,
    )
    if hist.empty:
        return hist
    tot = hist.groupby("period")["volume"].transform("sum")
    out = hist.copy()
    out["share_pct"] = (out["volume"] / tot.replace(0, pd.NA) * 100.0).fillna(0.0)
    return out


def mix_shift_first_last(
    flows: pd.DataFrame,
    *,
    mix_by: str,
    start: date,
    end: date,
    unit: str = "kbd",
    time_grain: str = "M",
    status: list[str] | str | None = None,
    focus_dim: str | None = None,
    focus_value: str | None = None,
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Compare first vs last period in ``[start, end]`` for one mix dimension.

    Returns volume / share in baseline (first) and latest (last) plus deltas.
    Default grain ``M`` → first calendar month in window vs latest month.
    """
    hist = period_mix_history(
        flows,
        mix_by=mix_by,
        start=start,
        end=end,
        unit=unit,
        time_grain=time_grain,
        status=status,
        focus_dim=focus_dim,
        focus_value=focus_value,
        top_n=top_n,
    )
    if hist.empty:
        return pd.DataFrame()

    periods = sorted(hist["period"].unique())
    if len(periods) < 2:
        # Single period — still return levels, zeros for delta
        p0 = periods[0]
        a = hist.loc[hist["period"].eq(p0)].set_index("category")
        out = pd.DataFrame(
            {
                "volume_first": a["volume"],
                "share_first": a["share_pct"],
                "volume_last": a["volume"],
                "share_last": a["share_pct"],
            }
        )
        out["delta_volume"] = 0.0
        out["delta_share_pp"] = 0.0
        out.attrs["period_first"] = p0
        out.attrs["period_last"] = p0
        return out.sort_values("share_last", ascending=False)

    p_first, p_last = periods[0], periods[-1]
    a = hist.loc[hist["period"].eq(p_first)].set_index("category")[["volume", "share_pct"]]
    b = hist.loc[hist["period"].eq(p_last)].set_index("category")[["volume", "share_pct"]]
    a = a.rename(columns={"volume": "volume_first", "share_pct": "share_first"})
    b = b.rename(columns={"volume": "volume_last", "share_pct": "share_last"})
    out = a.join(b, how="outer").fillna(0.0)
    out["delta_volume"] = out["volume_last"] - out["volume_first"]
    out["delta_share_pp"] = out["share_last"] - out["share_first"]
    out.index.name = mix_by
    out.attrs["period_first"] = p_first
    out.attrs["period_last"] = p_last
    return out.sort_values("delta_share_pp", key=lambda s: s.abs(), ascending=False)


def top_mix_movers(
    shift: pd.DataFrame,
    *,
    n: int = 5,
    by: str = "delta_share_pp",
) -> list[str]:
    """Category labels with largest absolute shift (excludes Other / blank)."""
    if shift is None or shift.empty or by not in shift.columns:
        return []
    s = shift.copy()
    drop = {"Other", "(blank)", "(unknown)", ""}
    s = s.loc[~s.index.astype(str).isin(drop)]
    return s[by].abs().sort_values(ascending=False).head(n).index.astype(str).tolist()


def _period_col_label(ts, grain: str) -> str:
    t = pd.Timestamp(ts)
    g = (grain or "M").upper()
    if g == "M":
        return t.strftime("%b-%y")
    if g == "W":
        return t.strftime("%d-%b-%y")
    return t.strftime("%Y-%m-%d")


def period_mix_wide(
    flows: pd.DataFrame,
    *,
    mix_by: str = "destination country",
    start: date,
    end: date,
    unit: str = "kbd",
    time_grain: str = "M",
    status: list[str] | str | None = None,
    focus_dim: str | None = None,
    focus_value: str | None = None,
    top_n: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Wide evolution tables for top categories: ``(share_pct, volume)``.

    Rows = categories (sorted by latest-period volume), columns = periods.
    Includes a TOTAL row (share ≈ 100; volume = sum).
    """
    hist = period_mix_history(
        flows,
        mix_by=mix_by,
        start=start,
        end=end,
        unit=unit,
        time_grain=time_grain,
        status=status,
        focus_dim=focus_dim,
        focus_value=focus_value,
        top_n=top_n,
    )
    if hist.empty:
        empty = pd.DataFrame()
        return empty, empty

    order = (
        hist.groupby("category")["volume"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )
    # Keep Other last
    order = [c for c in order if c != "Other"] + (["Other"] if "Other" in order else [])

    share = hist.pivot_table(
        index="category", columns="period", values="share_pct", aggfunc="sum", fill_value=0.0
    ).reindex(order)
    vol = hist.pivot_table(
        index="category", columns="period", values="volume", aggfunc="sum", fill_value=0.0
    ).reindex(order)

    # Sort columns chronologically and label
    share = share.reindex(columns=sorted(share.columns))
    vol = vol.reindex(columns=sorted(vol.columns))
    labels = [_period_col_label(c, time_grain) for c in share.columns]
    share.columns = labels
    vol.columns = labels

    share.loc["TOTAL"] = share.sum(axis=0)
    vol.loc["TOTAL"] = vol.sum(axis=0)
    share.index.name = mix_by
    vol.index.name = mix_by
    return share, vol


def period_mix_mom(wide: pd.DataFrame) -> pd.DataFrame:
    """
    Period-over-period change of a wide mix table (column diff).

    For share tables this is Δ percentage points; for volume tables Δ unit.
    First period column is dropped (no prior). Keeps TOTAL row if present.
    """
    if wide is None or wide.empty or wide.shape[1] < 2:
        return pd.DataFrame()
    # Only numeric period columns
    mom = wide.diff(axis=1).iloc[:, 1:].copy()
    mom.index.name = wide.index.name
    return mom
