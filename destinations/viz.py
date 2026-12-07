"""Plotly charts for the destination matrix notebook."""

from __future__ import annotations

import pandas as pd

from destinations.matrix import destination_totals, grade_dest_matrix, grade_mix_for_dest
from destinations.unknowns import unknown_side_panel


def plot_grade_dest_heatmap(
    flows: pd.DataFrame,
    *,
    title: str | None = None,
    unit: str = "mbbl",
    start=None,
    end=None,
):
    """Grade × destination heatmap (mbbl or kbd)."""
    import plotly.graph_objects as go

    if unit == "kbd" and start is not None and end is not None:
        from destinations.filters import grade_dest_matrix_unit

        mat = grade_dest_matrix_unit(flows, unit="kbd", start=start, end=end)
        u = "kbd"
    else:
        mat = grade_dest_matrix(flows)
        u = "mbbl"
    if mat is None or mat.empty:
        return go.Figure()
    fig = go.Figure(
        go.Heatmap(
            z=mat.to_numpy(),
            x=list(mat.columns),
            y=list(mat.index),
            colorscale="Tealgrn",
            hovertemplate="grade=%{y}<br>dest=%{x}<br>%{z:.2f} " + u + "<extra></extra>",
            colorbar=dict(title=u),
        )
    )
    fig.update_layout(
        title=title or f"Grade × destination ({u})",
        height=max(360, 26 * len(mat) + 140),
        margin=dict(l=20, r=20, t=50, b=90),
        template="plotly_white",
        xaxis=dict(tickangle=-35),
    )
    return fig


def plot_destination_bars(flows: pd.DataFrame, *, title: str | None = None, top_n: int = 15):
    """Horizontal bars by destination country (mbbl)."""
    import plotly.graph_objects as go

    tot = destination_totals(flows)
    if tot is None or tot.empty:
        return go.Figure()
    df = tot.head(top_n).reset_index().rename(columns={"dest_for_matrix": "destination"})
    df = df.sort_values("mbbl", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df["mbbl"],
            y=df["destination"],
            orientation="h",
            marker_color="#1abc9c",
            hovertemplate="%{y}: %{x:.2f} mbbl<extra></extra>",
        )
    )
    fig.update_layout(
        title=title or "Outbound barrels by destination",
        xaxis_title="Million barrels",
        yaxis_title="",
        height=max(320, 28 * len(df) + 100),
        margin=dict(l=20, r=40, t=50, b=40),
        template="plotly_white",
    )
    return fig


def plot_unknown_panel(flows: pd.DataFrame, *, title: str | None = None):
    """Unknown-destination side panel as a bar chart."""
    import plotly.graph_objects as go

    unk = unknown_side_panel(flows)
    if unk is None or unk.empty:
        fig = go.Figure()
        fig.update_layout(title=title or "Unknown destinations (none)")
        return fig
    fig = go.Figure(
        go.Bar(
            x=unk["dest_status_detail"],
            y=unk["mbbl"],
            marker_color="#f39c12",
            text=unk["mbbl"].map(lambda v: f"{v:.1f}"),
            textposition="outside",
            hovertemplate="%{x}<br>%{y:.2f} mbbl<extra></extra>",
        )
    )
    fig.update_layout(
        title=title or "Unknown destinations — status breakdown",
        yaxis_title="Million barrels",
        xaxis_title="",
        height=360,
        margin=dict(l=40, r=20, t=50, b=80),
        template="plotly_white",
    )
    return fig


def plot_dest_source_mix(flows: pd.DataFrame, *, title: str | None = None):
    """How destinations were filled (trade / portcall / AIS / …)."""
    import plotly.graph_objects as go

    if flows is None or flows.empty or "dest_source" not in flows.columns:
        return go.Figure()
    g = (
        flows.groupby("dest_source", dropna=False)["volume_bbl"]
        .sum()
        .div(1e6)
        .sort_values(ascending=False)
        .reset_index(name="mbbl")
    )
    fig = go.Figure(
        go.Bar(
            x=g["dest_source"].astype(str),
            y=g["mbbl"],
            marker_color="#3498db",
            hovertemplate="%{x}: %{y:.2f} mbbl<extra></extra>",
        )
    )
    fig.update_layout(
        title=title or "Destination fill source (mbbl)",
        yaxis_title="Million barrels",
        height=340,
        margin=dict(l=40, r=20, t=50, b=60),
        template="plotly_white",
    )
    return fig


def plot_grade_mix_for_dest(
    flows: pd.DataFrame, destination: str, *, title: str | None = None, top_n: int = 12
):
    """Grade share into one buyer country."""
    import plotly.graph_objects as go

    mix = grade_mix_for_dest(flows, destination)
    if mix is None or mix.empty:
        fig = go.Figure()
        fig.update_layout(title=title or f"No barrels to {destination}")
        return fig
    df = mix.head(top_n).reset_index().rename(columns={"grade_for_matrix": "grade"})
    fig = go.Figure(
        go.Bar(
            x=df["grade"],
            y=df["mbbl"],
            marker_color="#9b59b6",
            hovertemplate="%{x}<br>%{y:.2f} mbbl (%{customdata:.0f}%)<extra></extra>",
            customdata=df["share_pct"],
        )
    )
    fig.update_layout(
        title=title or f"Grade mix → {destination}",
        yaxis_title="Million barrels",
        xaxis_tickangle=-30,
        height=380,
        margin=dict(l=40, r=20, t=50, b=100),
        template="plotly_white",
    )
    return fig


def plot_dest_delta_bars(
    delta: pd.DataFrame,
    *,
    title: str = "Destination mix Δ (B − A)",
    top_n: int = 15,
):
    """Compare window destination Δ mbbl."""
    import plotly.graph_objects as go

    if delta is None or delta.empty or "delta_mbbl" not in delta.columns:
        return go.Figure()
    df = delta.head(top_n).copy()
    if df.index.name or not isinstance(df.index, pd.RangeIndex):
        df = df.reset_index().rename(columns={"dest_for_matrix": "destination", "index": "destination"})
    if "destination" not in df.columns:
        df = df.rename(columns={df.columns[0]: "destination"})
    df = df.sort_values("delta_mbbl")
    colors = ["#e74c3c" if v < 0 else "#27ae60" for v in df["delta_mbbl"]]
    fig = go.Figure(
        go.Bar(
            x=df["delta_mbbl"],
            y=df["destination"].astype(str),
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}: %{x:+.2f} mbbl<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Δ mbbl",
        height=max(320, 28 * len(df) + 100),
        margin=dict(l=20, r=40, t=50, b=40),
        template="plotly_white",
    )
    return fig


def _history_category_order(hist: pd.DataFrame) -> list[str]:
    """Largest total first; Other last."""
    totals = hist.groupby("category")["volume"].sum().sort_values(ascending=False)
    cats = [c for c in totals.index if c != "Other"]
    if "Other" in totals.index:
        cats.append("Other")
    return cats


def plot_loading_history_stacked(
    flows: pd.DataFrame,
    *,
    start,
    end,
    stack_by: str | None = None,
    breakdown: str | None = None,
    focus_dim: str | None = None,
    focus_value: str | None = None,
    drill_dim: str | None = None,
    drill_value: str | None = None,
    unit: str = "mbbl",
    time_grain: str = "W",
    status=None,
    stack_values=None,
    top_n: int = 12,
    normalize: bool = False,
    title: str | None = None,
):
    """
    Stacked (or 100% stacked) area of loadings over time.

    Excel pattern: filter ``focus_dim == focus_value``, stack by ``breakdown``.
    Optional drill: also filter ``drill_dim == drill_value``.
    ``stack_by`` is an alias for ``breakdown`` (older API).
    ``normalize=True`` → 100% stacked area (share of period).
    """
    import plotly.express as px
    import plotly.graph_objects as go

    from destinations.filters import loading_history_table

    breakdown = breakdown or stack_by
    if not breakdown:
        raise ValueError("Pass breakdown= (or stack_by=)")

    hist = loading_history_table(
        flows,
        breakdown=breakdown,
        focus_dim=focus_dim,
        focus_value=focus_value,
        drill_dim=drill_dim,
        drill_value=drill_value,
        start=start,
        end=end,
        unit=unit,
        time_grain=time_grain,
        status=status,
        stack_values=stack_values,
        top_n=top_n,
    )
    if focus_dim and focus_value and drill_dim and drill_value:
        slice_lbl = f"{focus_value} · {drill_value}"
    elif focus_dim and focus_value:
        slice_lbl = str(focus_value)
    else:
        slice_lbl = f"all ({breakdown})"
    if hist is None or hist.empty:
        fig = go.Figure()
        fig.update_layout(title=title or f"No data — {slice_lbl} by {breakdown}")
        return fig

    cats = _history_category_order(hist)
    # Dense period × category grid so stacked areas don't drop to gaps
    periods = sorted(hist["period"].unique())
    full = (
        pd.MultiIndex.from_product([periods, cats], names=["period", "category"])
        .to_frame(index=False)
        .merge(hist, on=["period", "category"], how="left")
    )
    full["volume"] = full["volume"].fillna(0.0)

    y_title = "% of period" if normalize else unit
    grain_lbl = {"D": "daily", "W": "weekly", "M": "monthly"}.get(
        (time_grain or "W").upper(), time_grain
    )
    if focus_dim and focus_value:
        default_title = (
            f"{slice_lbl} — by {breakdown}"
            f"{' (100%)' if normalize else ''} · {grain_lbl}, {unit}"
        )
    else:
        default_title = (
            f"Loadings by {breakdown} — "
            f"{'100% ' if normalize else ''}stacked area ({grain_lbl}, {unit})"
        )

    fig = px.area(
        full,
        x="period",
        y="volume",
        color="category",
        category_orders={"category": cats},
        labels={"period": "", "volume": y_title, "category": breakdown},
        title=title or default_title,
    )
    layout_kw = dict(
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=""),
        height=420,
        margin=dict(l=40, r=20, t=80, b=40),
        yaxis_title=y_title,
        hovermode="x unified",
    )
    if normalize:
        layout_kw["yaxis_ticksuffix"] = "%"
        fig.update_traces(groupnorm="percent")
    fig.update_layout(**layout_kw)
    fig.update_traces(hovertemplate="%{fullData.name}: %{y:.2f}<extra></extra>", line=dict(width=0.5))
    return fig


def plot_focus_breakdown(
    flows: pd.DataFrame,
    *,
    focus_dim: str,
    focus_value: str,
    breakdown: str,
    start,
    end,
    drill_dim: str | None = None,
    drill_value: str | None = None,
    unit: str = "mbbl",
    time_grain: str = "M",
    status=None,
    stack_values=None,
    top_n: int = 12,
    show_pivot: bool = True,
):
    """
    Excel-style slice: one focus value × one breakdown.

    Optional ``drill_dim`` / ``drill_value`` narrows further (e.g. origin = UAE).

    Returns ``(pivot_table | None, absolute_fig, percent_fig)``.
    """
    from destinations.filters import loading_history_pivot

    slice_lbl = (
        f"{focus_value} · {drill_value}"
        if drill_dim and drill_value
        else str(focus_value)
    )
    abs_fig = plot_loading_history_stacked(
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
        stack_values=stack_values,
        top_n=top_n,
        normalize=False,
    )
    pct_fig = plot_loading_history_stacked(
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
        stack_values=stack_values,
        top_n=top_n,
        normalize=True,
        title=f"{slice_lbl} — share by {breakdown}",
    )
    pivot = None
    if show_pivot:
        pivot = loading_history_pivot(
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
        )
    return pivot, abs_fig, pct_fig


def plot_focus_drill(
    flows: pd.DataFrame,
    *,
    focus_dim: str,
    focus_value: str,
    parent_breakdown: str,
    drill_value: str,
    start,
    end,
    drill_breakdown: str | None = None,
    unit: str = "mbbl",
    time_grain: str = "M",
    status=None,
    stack_values=None,
    top_n: int = 12,
    show_pivot: bool = True,
):
    """
    §3c drill: keep parent focus, filter to one parent-breakdown category,
    restack by the next level (default grade).

    Example: China × country origin → drill_value=\"United Arab Emirates\" → by grade.
    """
    from destinations.filters import default_drill_breakdown

    br = drill_breakdown or default_drill_breakdown(parent_breakdown)
    return plot_focus_breakdown(
        flows,
        focus_dim=focus_dim,
        focus_value=focus_value,
        breakdown=br,
        drill_dim=parent_breakdown,
        drill_value=drill_value,
        start=start,
        end=end,
        unit=unit,
        time_grain=time_grain,
        status=status,
        stack_values=stack_values,
        top_n=top_n,
        show_pivot=show_pivot,
    )


def plot_loading_history_pair(
    flows: pd.DataFrame,
    *,
    start,
    end,
    stack_by: str | list[str] | None = None,
    breakdown: str | None = None,
    focus_dim: str | None = None,
    focus_value: str | None = None,
    unit: str = "mbbl",
    time_grain: str = "W",
    status=None,
    stack_values=None,
    top_n: int = 12,
):
    """
    Absolute + 100% stacked pair.

    Preferred: ``focus_dim`` + ``focus_value`` + ``breakdown`` (single pair).
    Legacy: ``stack_by`` as one label or a list (one pair per dim, no focus filter).
    """
    if focus_dim and focus_value and (breakdown or stack_by):
        br = breakdown or (stack_by if isinstance(stack_by, str) else stack_by[0])
        abs_fig = plot_loading_history_stacked(
            flows,
            focus_dim=focus_dim,
            focus_value=focus_value,
            breakdown=br,
            start=start,
            end=end,
            unit=unit,
            time_grain=time_grain,
            status=status,
            stack_values=stack_values,
            top_n=top_n,
            normalize=False,
        )
        pct_fig = plot_loading_history_stacked(
            flows,
            focus_dim=focus_dim,
            focus_value=focus_value,
            breakdown=br,
            start=start,
            end=end,
            unit=unit,
            time_grain=time_grain,
            status=status,
            stack_values=stack_values,
            top_n=top_n,
            normalize=True,
        )
        return [(br, abs_fig, pct_fig)]

    if isinstance(stack_by, str):
        dims = [stack_by]
    elif stack_by is not None:
        dims = list(stack_by)
    elif breakdown:
        dims = [breakdown]
    else:
        raise ValueError("Pass focus_dim/focus_value/breakdown or stack_by=")
    out: list[tuple[str, object, object]] = []
    for dim in dims:
        abs_fig = plot_loading_history_stacked(
            flows,
            stack_by=dim,
            start=start,
            end=end,
            unit=unit,
            time_grain=time_grain,
            status=status,
            stack_values=stack_values,
            top_n=top_n,
            normalize=False,
        )
        pct_fig = plot_loading_history_stacked(
            flows,
            stack_by=dim,
            start=start,
            end=end,
            unit=unit,
            time_grain=time_grain,
            status=status,
            stack_values=stack_values,
            top_n=top_n,
            normalize=True,
        )
        out.append((dim, abs_fig, pct_fig))
    return out


def plot_mix_shift_bars(
    shift: pd.DataFrame,
    *,
    value: str = "delta_share_pp",
    title: str | None = None,
    top_n: int = 15,
    unit_label: str = "pp",
):
    """
    Horizontal bars for first→last mix shift (from ``mix_shift_first_last``).

    ``value``: ``delta_share_pp`` or ``delta_volume``.
    """
    import plotly.graph_objects as go

    if shift is None or shift.empty or value not in shift.columns:
        return go.Figure()
    df = shift.copy()
    if not isinstance(df.index, pd.RangeIndex) or df.index.name:
        df = df.reset_index()
        cat_col = df.columns[0]
        df = df.rename(columns={cat_col: "category"})
    df = df.sort_values(value, key=lambda s: s.abs(), ascending=False).head(top_n)
    df = df.sort_values(value)
    colors = ["#e74c3c" if v < 0 else "#27ae60" for v in df[value]]
    fig = go.Figure(
        go.Bar(
            x=df[value],
            y=df["category"].astype(str),
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}: %{x:+.2f}<extra></extra>",
        )
    )
    p0 = shift.attrs.get("period_first")
    p1 = shift.attrs.get("period_last")
    default_title = title or (
        f"Mix shift ({pd.Timestamp(p0).strftime('%b-%y') if p0 is not None else 'first'}"
        f" → {pd.Timestamp(p1).strftime('%b-%y') if p1 is not None else 'last'})"
    )
    fig.update_layout(
        title=default_title,
        xaxis_title=f"Δ {unit_label}",
        height=max(320, 28 * len(df) + 100),
        margin=dict(l=20, r=40, t=50, b=40),
        template="plotly_white",
    )
    return fig
