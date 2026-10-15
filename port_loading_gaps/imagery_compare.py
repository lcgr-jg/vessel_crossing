"""Notebook-first helpers: S2 before/after pairs and Sentinel-1 VV retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml

from terminal_report import (
    DEFAULT_CACHE,
    DEFAULT_REGISTRY,
    _imagery_panel_cfgs,
    _parse_date,
    fetch_rgb_scene,
    search_scene_catalog,
)

EVALSCRIPT_S1_VV = """
//VERSION=3
function setup() {
  return {
    input: [{ bands: ["VV"], units: "LINEAR_POWER" }],
    output: { bands: 1, sampleType: "FLOAT32" }
  };
}
function evaluatePixel(sample) {
  return [10 * Math.log(sample.VV) / Math.LN10];
}
"""


@dataclass
class ClearSceneHit:
    scene_date: date
    cloud_cover: float | None
    rgb: np.ndarray


@dataclass
class ScenePair:
    """Latest clear S2 scene plus the previous clear pass for one panel."""

    aoi_key: str
    label: str
    latest: ClearSceneHit | None = None
    previous: ClearSceneHit | None = None
    note: str = ""


@dataclass
class S1SceneHit:
    scene_date: date
    vv_db: np.ndarray


@dataclass
class S1ScenePair:
    aoi_key: str
    label: str
    latest: S1SceneHit | None = None
    previous: S1SceneHit | None = None
    note: str = ""


@dataclass
class PanelAcquisitionCalendar:
    """S2 and S1 catalog hits for one imagery panel over a lookback window."""

    aoi_key: str
    label: str
    asof: date
    s2_lookback_days: int
    s1_lookback_days: int
    s2_clear_max_cloud: float
    s2_passes: list[dict[str, Any]]  # date, cloud_cover, clear
    s1_passes: list[dict[str, Any]]  # date
    note: str = ""


def load_terminal_imagery_panels(
    terminal_id: str,
    registry_path: Path | None = None,
) -> list[dict[str, Any]]:
    path = registry_path or DEFAULT_REGISTRY
    registry = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = registry["terminals"][terminal_id]
    imagery = cfg.get("imagery") or {}
    return _imagery_panel_cfgs(imagery)


def _fetch_clear_hit(
    panel_cfg: dict[str, Any],
    hit: dict[str, Any],
    *,
    env: dict[str, str],
    cache_dir: Path,
) -> ClearSceneHit | None:
    aoi_key = panel_cfg["aoi_key"]
    geojson = panel_cfg["geojson"]
    resolution_m = float(panel_cfg.get("resolution_m", 10))
    scene_date = _parse_date(hit["date"])
    scene_key = hit["date"] if isinstance(hit["date"], str) else scene_date.isoformat()
    rgb = fetch_rgb_scene(
        geojson,
        scene_key,
        env=env,
        aoi_key=aoi_key,
        resolution_m=resolution_m,
        cache_dir=cache_dir,
    )
    if rgb is None:
        return None
    return ClearSceneHit(
        scene_date=scene_date,
        cloud_cover=hit.get("cloud_cover"),
        rgb=rgb,
    )


def fetch_clear_scene_pair(
    panel_cfg: dict[str, Any],
    asof: date,
    *,
    env: dict[str, str],
    lookback_days: int = 45,
    max_cloud: float = 30,
    min_gap_days: int = 1,
    cache_dir: Path | None = None,
) -> ScenePair:
    """Return the two most recent clear S2 scenes (newest first in catalog)."""
    aoi_key = panel_cfg.get("aoi_key", "")
    label = str(panel_cfg.get("label") or aoi_key)
    geojson = panel_cfg.get("geojson")
    if not geojson:
        return ScenePair(aoi_key=aoi_key, label=label, note="Missing geojson.")

    cache_dir = cache_dir or DEFAULT_CACHE
    start = asof - timedelta(days=lookback_days)
    try:
        hits = search_scene_catalog(
            geojson, start, asof, env=env, max_cloud=max_cloud
        )
    except Exception as exc:  # noqa: BLE001
        return ScenePair(aoi_key=aoi_key, label=label, note=f"Catalog search failed: {exc}")

    if not hits:
        return ScenePair(
            aoi_key=aoi_key,
            label=label,
            note="No clear Sentinel-2 scenes in lookback.",
        )

    latest_hit = hits[0]
    latest = _fetch_clear_hit(panel_cfg, latest_hit, env=env, cache_dir=cache_dir)
    if latest is None:
        return ScenePair(
            aoi_key=aoi_key,
            label=label,
            note=f"Fetch failed for latest scene {latest_hit['date']}.",
        )

    previous = None
    latest_date = latest.scene_date
    for hit in hits[1:]:
        prev_date = _parse_date(hit["date"])
        if (latest_date - prev_date).days < min_gap_days:
            continue
        previous = _fetch_clear_hit(panel_cfg, hit, env=env, cache_dir=cache_dir)
        if previous is not None:
            break

    note = ""
    if previous is None:
        note = "Only one clear scene in lookback — no before/after pair."
    return ScenePair(
        aoi_key=aoi_key,
        label=label,
        latest=latest,
        previous=previous,
        note=note,
    )


def fetch_terminal_scene_pairs(
    terminal_id: str,
    asof: date,
    *,
    env: dict[str, str],
    lookback_days: int = 45,
    max_cloud: float = 30,
    min_gap_days: int = 1,
    registry_path: Path | None = None,
) -> list[ScenePair]:
    panels = load_terminal_imagery_panels(terminal_id, registry_path)
    return [
        fetch_clear_scene_pair(
            cfg,
            asof,
            env=env,
            lookback_days=lookback_days,
            max_cloud=max_cloud,
            min_gap_days=min_gap_days,
        )
        for cfg in panels
    ]


def _valid_rgb_mask(rgb: np.ndarray, black_thresh: int = 8) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return gray > black_thresh


def build_rgb_diff_overlay(
    before: np.ndarray,
    after: np.ndarray,
    *,
    diff_thresh: int = 25,
    use_adaptive: bool = True,
    diff_percentile: float = 92.0,
    alpha: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Highlight pixels that changed between two RGB scenes.

    Returns (overlay_rgb, change_mask_uint8). Red tint marks change on the after image.
    """
    if before.shape != after.shape:
        raise ValueError(f"Shape mismatch: {before.shape} vs {after.shape}")

    valid = _valid_rgb_mask(before) & _valid_rgb_mask(after)
    gray_b = cv2.cvtColor(before, cv2.COLOR_RGB2GRAY)
    gray_a = cv2.cvtColor(after, cv2.COLOR_RGB2GRAY)
    diff = cv2.absdiff(gray_a, gray_b)
    diff[~valid] = 0

    if use_adaptive:
        vals = diff[diff > 0]
        if len(vals) == 0:
            change = np.zeros(diff.shape, dtype=np.uint8)
        else:
            t = float(np.percentile(vals, diff_percentile))
            change = (diff >= t).astype(np.uint8) * 255
    else:
        _, change = cv2.threshold(diff, diff_thresh, 255, cv2.THRESH_BINARY)

    k = np.ones((3, 3), np.uint8)
    change = cv2.morphologyEx(change, cv2.MORPH_OPEN, k)
    change = cv2.morphologyEx(change, cv2.MORPH_CLOSE, k, iterations=1)

    overlay = after.astype(np.float32).copy()
    mask = change.astype(bool)
    overlay[mask, 0] = np.minimum(255, overlay[mask, 0] * (1 - alpha) + 255 * alpha)
    overlay[mask, 1] *= 1 - alpha
    overlay[mask, 2] *= 1 - alpha
    return overlay.astype(np.uint8), change


def plot_before_after_pair(
    pair: ScenePair,
    *,
    show_diff: bool = True,
    diff_params: dict[str, Any] | None = None,
    figsize: tuple[float, float] = (14, 5),
) -> plt.Figure | None:
    if pair.latest is None:
        return None
    if pair.previous is None:
        fig, ax = plt.subplots(figsize=(7, 5))
        cloud = (
            f" · cloud {pair.latest.cloud_cover:.0f}%"
            if pair.latest.cloud_cover is not None
            else ""
        )
        ax.imshow(pair.latest.rgb)
        ax.set_title(f"{pair.label} — {pair.latest.scene_date:%Y-%m-%d}{cloud}")
        ax.axis("off")
        fig.tight_layout()
        return fig

    diff_params = diff_params or {}
    overlay, _ = build_rgb_diff_overlay(pair.previous.rgb, pair.latest.rgb, **diff_params)

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    prev_cloud = (
        f" · {pair.previous.cloud_cover:.0f}%"
        if pair.previous.cloud_cover is not None
        else ""
    )
    latest_cloud = (
        f" · {pair.latest.cloud_cover:.0f}%"
        if pair.latest.cloud_cover is not None
        else ""
    )
    gap = (pair.latest.scene_date - pair.previous.scene_date).days

    axes[0].imshow(pair.previous.rgb)
    axes[0].set_title(f"Before {pair.previous.scene_date:%d-%m-%Y}{prev_cloud}")
    axes[0].axis("off")

    axes[1].imshow(pair.latest.rgb)
    axes[1].set_title(f"After {pair.latest.scene_date:%d-%m-%Y}{latest_cloud}")
    axes[1].axis("off")

    if show_diff:
        axes[2].imshow(overlay)
        axes[2].set_title(f"Change overlay ({gap}d gap)")
    else:
        axes[2].imshow(pair.latest.rgb)
        axes[2].set_title(f"After only ({gap}d gap)")
    axes[2].axis("off")

    fig.suptitle(pair.label, y=1.02, fontsize=12)
    fig.tight_layout()
    return fig


# --- Acquisition calendar ----------------------------------------------------


def search_s2_catalog_all(
    geojson: dict,
    start: date,
    end: date,
    *,
    env: dict[str, str],
) -> list[dict[str, Any]]:
    """All Sentinel-2 L2A passes newest-first: {date, cloud_cover, id}."""
    from sentinelhub import CRS, DataCollection, Geometry, SentinelHubCatalog

    config = _sh_config(env)
    if not config.sh_client_id or not config.sh_client_secret:
        return []

    geom = Geometry(geojson, CRS.WGS84)
    catalog = SentinelHubCatalog(config=config)
    search_iterator = catalog.search(
        DataCollection.SENTINEL2_L2A,
        geometry=geom,
        time=(start.isoformat(), end.isoformat()),
        fields={
            "include": ["id", "properties.datetime", "properties.eo:cloud_cover"],
            "exclude": [],
        },
    )
    by_date: dict[str, dict[str, Any]] = {}
    for r in search_iterator:
        d = r["properties"]["datetime"][:10]
        cloud = float(r["properties"].get("eo:cloud_cover", 100))
        prev = by_date.get(d)
        if prev is None or cloud < prev["cloud_cover"]:
            by_date[d] = {"date": d, "cloud_cover": cloud, "id": r["id"]}
    return sorted(by_date.values(), key=lambda x: x["date"], reverse=True)


def _gap_summary(dates: list[date]) -> str:
    if len(dates) < 2:
        return "n/a (fewer than 2 passes)"
    ordered = sorted(dates, reverse=True)
    gaps = [(ordered[i] - ordered[i + 1]).days for i in range(len(ordered) - 1)]
    gaps_sorted = sorted(gaps)
    mid = len(gaps_sorted) // 2
    if len(gaps_sorted) % 2:
        med = gaps_sorted[mid]
    else:
        med = (gaps_sorted[mid - 1] + gaps_sorted[mid]) / 2
    return f"min {min(gaps)}d · median {med:g}d · max {max(gaps)}d"


def fetch_panel_acquisition_calendar(
    panel_cfg: dict[str, Any],
    asof: date,
    *,
    env: dict[str, str],
    s2_lookback_days: int = 45,
    s1_lookback_days: int = 45,
    s2_clear_max_cloud: float = 30,
) -> PanelAcquisitionCalendar:
    aoi_key = panel_cfg.get("aoi_key", "")
    label = str(panel_cfg.get("label") or aoi_key)
    geojson = panel_cfg.get("geojson")
    if not geojson:
        return PanelAcquisitionCalendar(
            aoi_key=aoi_key,
            label=label,
            asof=asof,
            s2_lookback_days=s2_lookback_days,
            s1_lookback_days=s1_lookback_days,
            s2_clear_max_cloud=s2_clear_max_cloud,
            s2_passes=[],
            s1_passes=[],
            note="Missing geojson.",
        )

    s2_start = asof - timedelta(days=s2_lookback_days)
    s1_start = asof - timedelta(days=s1_lookback_days)
    note = ""
    try:
        s2_raw = search_s2_catalog_all(geojson, s2_start, asof, env=env)
    except Exception as exc:  # noqa: BLE001
        s2_raw = []
        note = f"S2 catalog failed: {exc}"
    try:
        s1_raw = search_s1_catalog(geojson, s1_start, asof, env=env)
    except Exception as exc:  # noqa: BLE001
        s1_raw = []
        note = (note + " " if note else "") + f"S1 catalog failed: {exc}"

    s2_passes = [
        {
            "date": h["date"],
            "cloud_cover": h.get("cloud_cover"),
            "clear": float(h.get("cloud_cover", 100)) < s2_clear_max_cloud,
        }
        for h in s2_raw
    ]
    s1_passes = [{"date": h["date"]} for h in s1_raw]
    return PanelAcquisitionCalendar(
        aoi_key=aoi_key,
        label=label,
        asof=asof,
        s2_lookback_days=s2_lookback_days,
        s1_lookback_days=s1_lookback_days,
        s2_clear_max_cloud=s2_clear_max_cloud,
        s2_passes=s2_passes,
        s1_passes=s1_passes,
        note=note.strip(),
    )


def fetch_terminal_acquisition_calendars(
    terminal_id: str,
    asof: date,
    *,
    env: dict[str, str],
    s2_lookback_days: int = 45,
    s1_lookback_days: int = 45,
    s2_clear_max_cloud: float = 30,
    registry_path: Path | None = None,
) -> list[PanelAcquisitionCalendar]:
    panels = load_terminal_imagery_panels(terminal_id, registry_path)
    return [
        fetch_panel_acquisition_calendar(
            cfg,
            asof,
            env=env,
            s2_lookback_days=s2_lookback_days,
            s1_lookback_days=s1_lookback_days,
            s2_clear_max_cloud=s2_clear_max_cloud,
        )
        for cfg in panels
    ]


def print_acquisition_calendar(cal: PanelAcquisitionCalendar) -> None:
    """Print a merged date table and gap summary for one panel."""
    s2_clear = [p for p in cal.s2_passes if p["clear"]]
    s2_dates = [_parse_date(p["date"]) for p in cal.s2_passes]
    s1_dates = [_parse_date(p["date"]) for p in cal.s1_passes]
    s2_clear_dates = [_parse_date(p["date"]) for p in s2_clear]

    print(f"\n{cal.label} ({cal.aoi_key})")
    print(
        f"  Window: S2 {cal.s2_lookback_days}d · S1 {cal.s1_lookback_days}d · "
        f"as-of {cal.asof:%Y-%m-%d}"
    )
    if cal.note:
        print(f"  Note: {cal.note}")
    print(
        f"  S2: {len(cal.s2_passes)} pass(es), "
        f"{len(s2_clear)} clear (<{cal.s2_clear_max_cloud:g}% cloud) · "
        f"gaps all: {_gap_summary(s2_dates)} · "
        f"gaps clear: {_gap_summary(s2_clear_dates)}"
    )
    print(f"  S1: {len(cal.s1_passes)} pass(es) · gaps: {_gap_summary(s1_dates)}")

    s2_by_date = {p["date"]: p for p in cal.s2_passes}
    s1_by_date = {p["date"] for p in cal.s1_passes}
    all_dates = sorted(set(s2_by_date) | s1_by_date, reverse=True)
    if not all_dates:
        print("  (no catalog hits)")
        return

    print(f"  {'Date':<12} {'S2 cloud':>10} {'S2':>6} {'S1':>6}")
    print(f"  {'-'*12} {'-'*10} {'-'*6} {'-'*6}")
    for d in all_dates:
        s2 = s2_by_date.get(d)
        if s2:
            cloud = s2.get("cloud_cover")
            cloud_s = f"{cloud:.0f}%" if cloud is not None else "?"
            flag = "clear" if s2["clear"] else "cloudy"
        else:
            cloud_s = "—"
            flag = "—"
        s1_flag = "pass" if d in s1_by_date else "—"
        print(f"  {d:<12} {cloud_s:>10} {flag:>6} {s1_flag:>6}")


def plot_acquisition_calendar(
    calendars: list[PanelAcquisitionCalendar],
    *,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure | None:
    """Timeline of S2 (color = cloud) and S1 passes per panel."""
    if not calendars:
        return None

    n = len(calendars)
    height = max(2.2 * n, 3.0)
    width = figsize[0] if figsize else 14
    fig, axes = plt.subplots(n, 1, figsize=(width, height), squeeze=False)

    for ax, cal in zip(axes[:, 0], calendars, strict=True):
        start = min(
            cal.asof - timedelta(days=max(cal.s2_lookback_days, cal.s1_lookback_days)),
            cal.asof,
        )
        ax.set_xlim(start, cal.asof + timedelta(days=0.5))
        ax.axvline(cal.asof, color="0.35", ls="--", lw=0.8, alpha=0.7)

        for p in cal.s2_passes:
            d = _parse_date(p["date"])
            cloud = float(p.get("cloud_cover") or 100)
            if p["clear"]:
                color, marker = "#2ca02c", "o"
            elif cloud < 60:
                color, marker = "#ff7f0e", "o"
            else:
                color, marker = "#d62728", "o"
            ax.scatter([d], [1.0], c=color, marker=marker, s=70, zorder=3)
            ax.annotate(
                f"{cloud:.0f}%",
                (d, 1.0),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=7,
                color=color,
            )

        for p in cal.s1_passes:
            d = _parse_date(p["date"])
            ax.scatter([d], [0.0], c="#1f77b4", marker="s", s=55, zorder=3)

        ax.set_yticks([0.0, 1.0])
        ax.set_yticklabels(["S1", "S2"])
        ax.set_ylim(-0.35, 1.45)
        ax.set_title(
            f"{cal.label} — S2 {len(cal.s2_passes)} pass / "
            f"{sum(1 for p in cal.s2_passes if p['clear'])} clear · "
            f"S1 {len(cal.s1_passes)} pass"
        )
        ax.grid(True, axis="x", alpha=0.25)
        ax.xaxis.set_major_locator(plt.MaxNLocator(8))
        fig.autofmt_xdate()

    fig.suptitle(
        "Acquisition calendar (S2 cloud % on pass; green = clear threshold)",
        y=1.01,
        fontsize=11,
    )
    fig.tight_layout()
    return fig


# --- Sentinel-1 --------------------------------------------------------------


def _sh_config(env: dict[str, str]):
    from terminal_report import _sh_config as _cfg

    return _cfg(env)


def search_s1_catalog(
    geojson: dict,
    start: date,
    end: date,
    *,
    env: dict[str, str],
) -> list[dict[str, Any]]:
    """Return S1 IW catalog hits newest-first: {date, id}."""
    from sentinelhub import CRS, DataCollection, Geometry, SentinelHubCatalog

    config = _sh_config(env)
    if not config.sh_client_id or not config.sh_client_secret:
        return []

    geom = Geometry(geojson, CRS.WGS84)
    catalog = SentinelHubCatalog(config=config)
    search_iterator = catalog.search(
        DataCollection.SENTINEL1_IW,
        geometry=geom,
        time=(start.isoformat(), end.isoformat()),
        fields={
            "include": ["id", "properties.datetime"],
            "exclude": [],
        },
    )
    by_date: dict[str, dict[str, Any]] = {}
    for r in search_iterator:
        d = r["properties"]["datetime"][:10]
        by_date.setdefault(d, {"date": d, "id": r["id"]})
    return sorted(by_date.values(), key=lambda x: x["date"], reverse=True)


def fetch_s1_vv_scene(
    geojson: dict,
    scene_date: str,
    *,
    env: dict[str, str],
    aoi_key: str,
    resolution_m: float = 10,
    cache_dir: Path | None = None,
    window_days: int = 1,
) -> np.ndarray | None:
    """Fetch Sentinel-1 IW VV backscatter (dB) for one acquisition day."""
    from sentinelhub import (
        CRS,
        DataCollection,
        Geometry,
        MimeType,
        SentinelHubRequest,
        bbox_to_dimensions,
    )

    config = _sh_config(env)
    if not config.sh_client_id or not config.sh_client_secret:
        return None

    cache_dir = cache_dir or DEFAULT_CACHE
    cache_path = cache_dir / "s1" / aoi_key / f"{scene_date}_vv_db.npy"
    if cache_path.exists():
        return np.load(cache_path)

    geom = Geometry(geojson, CRS.WGS84)
    size = bbox_to_dimensions(geom.bbox, resolution=resolution_m)
    s1 = DataCollection.SENTINEL1_IW.define_from("s1iw", service_url=config.sh_base_url)
    end_dt = datetime.strptime(scene_date, "%Y-%m-%d") + timedelta(days=window_days)
    end = end_dt.strftime("%Y-%m-%d")

    request = SentinelHubRequest(
        evalscript=EVALSCRIPT_S1_VV,
        input_data=[
            SentinelHubRequest.input_data(
                data_collection=s1,
                time_interval=(scene_date, end),
                mosaicking_order="mostRecent",
            )
        ],
        responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
        size=size,
        config=config,
        geometry=geom,
    )
    data = request.get_data()
    if not data:
        return None

    arr = np.asarray(data[0], dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if not np.isfinite(arr).any():
        return None

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    return arr


def fetch_s1_scene_pair(
    panel_cfg: dict[str, Any],
    asof: date,
    *,
    env: dict[str, str],
    lookback_days: int = 14,
    min_gap_days: int = 1,
    resolution_m: float | None = None,
    cache_dir: Path | None = None,
) -> S1ScenePair:
    aoi_key = panel_cfg.get("aoi_key", "")
    label = str(panel_cfg.get("label") or aoi_key)
    geojson = panel_cfg.get("geojson")
    if not geojson:
        return S1ScenePair(aoi_key=aoi_key, label=label, note="Missing geojson.")

    res = float(resolution_m or panel_cfg.get("resolution_m", 10))
    cache_dir = cache_dir or DEFAULT_CACHE
    start = asof - timedelta(days=lookback_days)
    try:
        hits = search_s1_catalog(geojson, start, asof, env=env)
    except Exception as exc:  # noqa: BLE001
        return S1ScenePair(aoi_key=aoi_key, label=label, note=f"S1 catalog failed: {exc}")

    if not hits:
        return S1ScenePair(
            aoi_key=aoi_key,
            label=label,
            note="No Sentinel-1 scenes in lookback.",
        )

    def _load(hit: dict[str, Any]) -> S1SceneHit | None:
        d = _parse_date(hit["date"])
        key = hit["date"] if isinstance(hit["date"], str) else d.isoformat()
        vv = fetch_s1_vv_scene(
            geojson,
            key,
            env=env,
            aoi_key=aoi_key,
            resolution_m=res,
            cache_dir=cache_dir,
        )
        if vv is None:
            return None
        return S1SceneHit(scene_date=d, vv_db=vv)

    latest = _load(hits[0])
    if latest is None:
        return S1ScenePair(
            aoi_key=aoi_key,
            label=label,
            note=f"S1 fetch failed for {hits[0]['date']}.",
        )

    previous = None
    for hit in hits[1:]:
        prev_date = _parse_date(hit["date"])
        if (latest.scene_date - prev_date).days < min_gap_days:
            continue
        previous = _load(hit)
        if previous is not None:
            break

    note = "" if previous else "Only one S1 scene in lookback."
    return S1ScenePair(
        aoi_key=aoi_key,
        label=label,
        latest=latest,
        previous=previous,
        note=note,
    )


def plot_s1_vv(
    vv_db: np.ndarray,
    *,
    title: str = "",
    detections: list[dict] | None = None,
    vmin: float = -25.0,
    vmax: float = 0.0,
    figsize: tuple[float, float] = (7, 5),
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize)
    finite = np.isfinite(vv_db)
    show = np.where(finite, vv_db, np.nan)
    im = ax.imshow(show, cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title(title or "Sentinel-1 VV (dB)")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, label="VV dB")

    if detections:
        for det in detections:
            cx, cy = det.get("centroid_xy") or (None, None)
            if cx is None:
                continue
            ax.plot(cx, cy, "r+", markersize=10)
            ax.annotate(
                det.get("size_class", "?"),
                (cx, cy),
                color="yellow",
                fontsize=8,
                xytext=(4, 4),
                textcoords="offset points",
            )
    fig.tight_layout()
    return fig


def plot_s1_before_after(
    pair: S1ScenePair,
    *,
    detect_vessels: bool = False,
    detect_params: dict[str, Any] | None = None,
    resolution_m: float = 10,
    figsize: tuple[float, float] = (14, 5),
) -> plt.Figure | None:
    if pair.latest is None:
        return None

    detect_params = detect_params or {}
    if pair.previous is None:
        dets = None
        if detect_vessels:
            from vessel_detect import detect_s1_vessels

            dets = detect_s1_vessels(pair.latest.vv_db, resolution_m, detect_params)
        return plot_s1_vv(
            pair.latest.vv_db,
            title=f"{pair.label} S1 {pair.latest.scene_date:%Y-%m-%d}",
            detections=dets,
            figsize=figsize,
        )

    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    gap = (pair.latest.scene_date - pair.previous.scene_date).days
    im = None
    for ax, hit, tag in (
        (axes[0], pair.previous, "Before"),
        (axes[1], pair.latest, "After"),
    ):
        show = np.where(np.isfinite(hit.vv_db), hit.vv_db, np.nan)
        im = ax.imshow(show, cmap="gray", vmin=-25, vmax=0)
        ax.set_title(f"{tag} {hit.scene_date:%d-%m-%Y}")
        ax.axis("off")
        if detect_vessels:
            from vessel_detect import detect_s1_vessels

            dets = detect_s1_vessels(hit.vv_db, resolution_m, detect_params)
            for det in dets:
                cx, cy = det["centroid_xy"]
                ax.plot(cx, cy, "r+", markersize=10)
    if im is not None:
        fig.colorbar(im, ax=axes[1], fraction=0.046, label="VV dB")
    fig.suptitle(f"{pair.label} — S1 ({gap}d gap)", y=1.02)
    return fig


# --- Hybrid S2/S1 film-strip timeline ----------------------------------------


@dataclass
class TimelineFrame:
    """One tile in a chronological S2/S1 reconstruction."""

    scene_date: date
    sensor: str  # "s2" | "s1"
    cloud_cover: float | None = None
    rgb: np.ndarray | None = None
    vv_db: np.ndarray | None = None
    note: str = ""


@dataclass
class HybridTimeline:
    aoi_key: str
    label: str
    asof: date
    lookback_days: int
    frames: list[TimelineFrame] = field(default_factory=list)
    note: str = ""


def _vv_to_display_rgb(
    vv_db: np.ndarray,
    *,
    vmin: float = -25.0,
    vmax: float = 0.0,
) -> np.ndarray:
    """Map S1 VV (dB) to an 8-bit RGB grayscale image for strip display."""
    finite = np.isfinite(vv_db)
    scaled = np.clip((vv_db - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    gray = np.where(finite, (scaled * 255).astype(np.uint8), 0)
    return np.stack([gray, gray, gray], axis=-1)


def plan_hybrid_frames(
    cal: PanelAcquisitionCalendar,
    *,
    s2_clear_max_cloud: float | None = None,
) -> list[tuple[date, str, float | None]]:
    """
    Decide which date/sensor tiles to show.

    Clear S2 wins on its day; S1 fills any other day that has an S1 pass.
    Returns chronological list of (date, sensor, cloud_or_none).
    """
    max_cloud = (
        s2_clear_max_cloud
        if s2_clear_max_cloud is not None
        else cal.s2_clear_max_cloud
    )
    s2_clear = {
        _parse_date(p["date"]): float(p.get("cloud_cover") or 100)
        for p in cal.s2_passes
        if p.get("clear") or float(p.get("cloud_cover") or 100) < max_cloud
    }
    s1_dates = {_parse_date(p["date"]) for p in cal.s1_passes}

    plan: list[tuple[date, str, float | None]] = []
    all_dates = sorted(set(s2_clear) | s1_dates)
    for d in all_dates:
        if d in s2_clear:
            plan.append((d, "s2", s2_clear[d]))
        elif d in s1_dates:
            plan.append((d, "s1", None))
    return plan


def fetch_hybrid_timeline(
    panel_cfg: dict[str, Any],
    asof: date,
    *,
    env: dict[str, str],
    lookback_days: int = 14,
    s2_clear_max_cloud: float = 30,
    resolution_m: float | None = None,
    cache_dir: Path | None = None,
) -> HybridTimeline:
    """
    Build a chronological film-strip: clear S2 RGB + S1 VV on gap days.

    Catalog search is cheap; each unique date still hits Process API once
    (cached under .cache/sentinel).
    """
    aoi_key = panel_cfg.get("aoi_key", "")
    label = str(panel_cfg.get("label") or aoi_key)
    geojson = panel_cfg.get("geojson")
    if not geojson:
        return HybridTimeline(
            aoi_key=aoi_key,
            label=label,
            asof=asof,
            lookback_days=lookback_days,
            note="Missing geojson.",
        )

    res = float(resolution_m or panel_cfg.get("resolution_m", 10))
    cache_dir = cache_dir or DEFAULT_CACHE
    cal = fetch_panel_acquisition_calendar(
        panel_cfg,
        asof,
        env=env,
        s2_lookback_days=lookback_days,
        s1_lookback_days=lookback_days,
        s2_clear_max_cloud=s2_clear_max_cloud,
    )
    plan = plan_hybrid_frames(cal, s2_clear_max_cloud=s2_clear_max_cloud)
    if not plan:
        return HybridTimeline(
            aoi_key=aoi_key,
            label=label,
            asof=asof,
            lookback_days=lookback_days,
            note=cal.note or "No S2/S1 passes in lookback.",
        )

    frames: list[TimelineFrame] = []
    for d, sensor, cloud in plan:
        key = d.isoformat()
        if sensor == "s2":
            rgb = fetch_rgb_scene(
                geojson,
                key,
                env=env,
                aoi_key=aoi_key,
                resolution_m=res,
                cache_dir=cache_dir,
            )
            if rgb is None:
                frames.append(
                    TimelineFrame(
                        scene_date=d,
                        sensor="s2",
                        cloud_cover=cloud,
                        note="S2 fetch failed",
                    )
                )
            else:
                frames.append(
                    TimelineFrame(
                        scene_date=d,
                        sensor="s2",
                        cloud_cover=cloud,
                        rgb=rgb,
                    )
                )
        else:
            vv = fetch_s1_vv_scene(
                geojson,
                key,
                env=env,
                aoi_key=aoi_key,
                resolution_m=res,
                cache_dir=cache_dir,
            )
            if vv is None:
                frames.append(
                    TimelineFrame(
                        scene_date=d,
                        sensor="s1",
                        note="S1 fetch failed",
                    )
                )
            else:
                frames.append(
                    TimelineFrame(scene_date=d, sensor="s1", vv_db=vv)
                )

    n_s2 = sum(1 for f in frames if f.sensor == "s2" and f.rgb is not None)
    n_s1 = sum(1 for f in frames if f.sensor == "s1" and f.vv_db is not None)
    note = cal.note
    if not note:
        note = f"{n_s2} clear S2 · {n_s1} S1 fill · {len(frames)} tiles"
    return HybridTimeline(
        aoi_key=aoi_key,
        label=label,
        asof=asof,
        lookback_days=lookback_days,
        frames=frames,
        note=note,
    )


def fetch_terminal_hybrid_timelines(
    terminal_id: str,
    asof: date,
    *,
    env: dict[str, str],
    lookback_days: int = 14,
    s2_clear_max_cloud: float = 30,
    registry_path: Path | None = None,
) -> list[HybridTimeline]:
    panels = load_terminal_imagery_panels(terminal_id, registry_path)
    return [
        fetch_hybrid_timeline(
            cfg,
            asof,
            env=env,
            lookback_days=lookback_days,
            s2_clear_max_cloud=s2_clear_max_cloud,
        )
        for cfg in panels
    ]


def _week_monday(d: date) -> date:
    """Monday of the calendar week containing d (ISO week start)."""
    return d - timedelta(days=d.weekday())


def _chunk_week_frames(
    frames: list[TimelineFrame],
    tiles_per_row: int,
) -> list[tuple[date, list[TimelineFrame]]]:
    """
    Group frames into Monday-start weeks, then split any week with more than
    tiles_per_row into consecutive chunks so each plot row stays ≤ that width.
    """
    by_week: dict[date, list[TimelineFrame]] = {}
    for fr in frames:
        by_week.setdefault(_week_monday(fr.scene_date), []).append(fr)

    rows: list[tuple[date, list[TimelineFrame]]] = []
    for week_start in sorted(by_week):
        week_frames = by_week[week_start]
        for i in range(0, len(week_frames), tiles_per_row):
            rows.append((week_start, week_frames[i : i + tiles_per_row]))
    return rows


def plot_hybrid_timeline(
    timeline: HybridTimeline,
    *,
    max_tiles: int = 16,
    tiles_per_row: int = 7,
    figsize: tuple[float, float] | None = None,
    s1_vmin: float = -25.0,
    s1_vmax: float = 0.0,
) -> plt.Figure | None:
    """
    Week-row film-strip: S2 RGB + S1 grayscale fills, oldest → newest.

    Max ``tiles_per_row`` (default 7 ≈ one week). Each week is its own row;
    column slots match the busiest week so tile size stays constant, and axes
    use ``set_box_aspect`` so images fill their boxes (no letterbox whitespace).
    """
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    usable = [
        f
        for f in timeline.frames
        if (f.sensor == "s2" and f.rgb is not None)
        or (f.sensor == "s1" and f.vv_db is not None)
    ]
    if not usable:
        return None

    # Prefer the most recent tiles if the strip would be too long.
    if len(usable) > max_tiles:
        usable = usable[-max_tiles:]

    rows = _chunk_week_frames(usable, tiles_per_row)
    n_rows = len(rows)
    max_n = max(len(week_frames) for _, week_frames in rows)

    def _frame_rgb(frame: TimelineFrame) -> np.ndarray:
        if frame.sensor == "s2" and frame.rgb is not None:
            return frame.rgb
        assert frame.vv_db is not None
        return _vv_to_display_rgb(frame.vv_db, vmin=s1_vmin, vmax=s1_vmax)

    # Size the figure from the first tile's aspect so row height matches the image
    # (avoids tall empty axes with a small image floating inside).
    sample = _frame_rgb(rows[0][1][0])
    img_h, img_w = sample.shape[:2]
    aspect = img_h / max(img_w, 1)
    tile_w = 4.2
    title_pad = 0.55  # room for the two-line date/sensor title
    tile_h = tile_w * aspect + title_pad
    label_w = 0.95  # left gutter for "Week of …"

    if figsize is None:
        width = label_w + tile_w * max_n
        height = tile_h * n_rows + 0.45
    else:
        width, height = figsize

    fig = plt.figure(figsize=(width, height))
    # Tight margins: whitespace was dominating the previous subplot grid.
    outer = GridSpec(
        n_rows,
        2,
        figure=fig,
        width_ratios=[label_w, tile_w * max_n],
        wspace=0.02,
        hspace=0.18,
        left=0.02,
        right=0.99,
        top=0.90,
        bottom=0.02,
    )

    for r, (week_start, week_frames) in enumerate(rows):
        # Label cell — text only, no reserved empty image axes on short weeks.
        ax_lab = fig.add_subplot(outer[r, 0])
        ax_lab.axis("off")
        ax_lab.text(
            1.0,
            0.45,
            f"Week of\n{week_start:%d %b}",
            transform=ax_lab.transAxes,
            ha="right",
            va="center",
            fontsize=10,
            fontweight="bold",
        )

        # Exactly max_n column slots; only create axes for real tiles (left-aligned).
        # Unused trailing slots stay empty figure space — they do not shrink siblings.
        inner = GridSpecFromSubplotSpec(
            1,
            max_n,
            subplot_spec=outer[r, 1],
            wspace=0.06,
        )
        for c, frame in enumerate(week_frames):
            ax = fig.add_subplot(inner[0, c])
            rgb = _frame_rgb(frame)
            ax.imshow(rgb)
            # Match axes box to image aspect so the green/blue border hugs the pixels.
            ax.set_box_aspect(rgb.shape[0] / max(rgb.shape[1], 1))

            if frame.sensor == "s2":
                cloud = (
                    f" · {frame.cloud_cover:.0f}%"
                    if frame.cloud_cover is not None
                    else ""
                )
                badge = f"S2{cloud}"
                title_color = "#1a7f37"
            else:
                badge = "S1"
                title_color = "#1f77b4"

            ax.set_title(
                f"{frame.scene_date:%d-%m}\n{badge}",
                fontsize=10,
                color=title_color,
                fontweight="bold",
                pad=4,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(title_color)
                spine.set_linewidth(2.0)

    fig.suptitle(
        f"{timeline.label} — hybrid timeline "
        f"(last {timeline.lookback_days}d · {timeline.note})",
        fontsize=12,
        y=0.98,
    )
    return fig
