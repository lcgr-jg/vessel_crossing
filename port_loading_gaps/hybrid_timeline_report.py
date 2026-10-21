r"""
hybrid_timeline_report.py  —  S2/S1 hybrid film-strips for all terminals
=======================================================================

Batches the notebook cell-5 hybrid timeline (clear Sentinel-2 + Sentinel-1
fills) across the email terminal list. Separate from email_report.py so the
existing ~20 MB loading report stays unchanged.

Usage
-----
  # Build and save without sending:
  .venv\Scripts\python.exe vessel_crossing\port_loading_gaps\hybrid_timeline_report.py --save-only

  # One terminal smoke test:
  .venv\Scripts\python.exe vessel_crossing\port_loading_gaps\hybrid_timeline_report.py --save-only --terminals al_basrah

  # Save + send:
  .venv\Scripts\python.exe vessel_crossing\port_loading_gaps\hybrid_timeline_report.py

Windows Task Scheduler (optional second job)
  Program : Coding\.venv\Scripts\python.exe
  Arguments: vessel_crossing\port_loading_gaps\hybrid_timeline_report.py
  Start in: Coding
"""
from __future__ import annotations

import argparse
import base64
import io
import logging
import sys
from datetime import date, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_HERE = Path(__file__).resolve().parent
_BASE = _HERE.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from imagery_compare import (  # noqa: E402
    fetch_terminal_hybrid_timelines,
    plot_hybrid_timeline,
)
from loading_gaps import parse_env  # noqa: E402
from terminal_report import load_registry  # noqa: E402

try:
    from sender import send_email

    _SENDER_AVAILABLE = True
except ImportError:
    _SENDER_AVAILABLE = False

# Match email_report.py / terminal_report.ipynb pack.
DEFAULT_TERMINALS = [
    "yanbu",
    "ras_tanura",
    "khafji",
    "das",
    "zirku",
    "umm_lulu",
    "mesaieed",
    "halul",
    "shaheen",
    "mina_al_ahmadi",
    "al_basrah",
    "kharg",
    "cpc",
]

RECIPIENTS = "luiscarlos.gaitan@jainglobal.com,abderrahmane.Mahoudi@jainglobal.com"
RECIPIENTS_CC: str | None = None
FROM_ADDRESS = "oil.research.desk@jainglobal.com"
_KAFKA_MB = 40

DEFAULT_LOOKBACK_DAYS = 7
DEFAULT_MAX_TILES = 45
DEFAULT_TILES_PER_ROW = 7
DEFAULT_S2_MAX_CLOUD = 30.0


def _silence_loggers() -> None:
    for name in ("matplotlib", "urllib3", "httpx", "confluent_kafka"):
        logging.getLogger(name).setLevel(logging.WARNING)


def _fig_to_base64(fig: plt.Figure, *, dpi: int = 110) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _parse_asof(value: str | None) -> date:
    if not value:
        return date.today()
    return date.fromisoformat(value)


def _cover_html(*, asof: date, n_terminals: int, n_panels: int, html_name: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Hybrid timelines — {asof:%Y-%m-%d}</title>
</head>
<body style="font-family:Calibri,Arial,sans-serif;color:#1a1a2e;font-size:13px;">
  <h1 style="font-size:16px;margin:0 0 8px 0;">Hybrid S2/S1 timelines — {asof:%d %b %Y}</h1>
  <p>Jain Global Research Desk &nbsp;|&nbsp; {n_terminals} terminal(s), {n_panels} panel(s).</p>
  <p>Open the attached <strong>{html_name}</strong> in a browser for the film-strips
     (clear Sentinel-2 with Sentinel-1 fills on gap days).</p>
  <p style="font-size:11px;color:#888;">
    Generated {datetime.now():%Y-%m-%d %H:%M}. Separate from the terminal loading report.
  </p>
</body></html>
"""


def build_hybrid_html(
    terminal_ids: list[str],
    *,
    asof: date,
    env: dict[str, str],
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    s2_max_cloud: float = DEFAULT_S2_MAX_CLOUD,
    max_tiles: int = DEFAULT_MAX_TILES,
    tiles_per_row: int = DEFAULT_TILES_PER_ROW,
) -> tuple[str, int]:
    """Return (html, n_panels_rendered)."""
    sections: list[str] = []
    n_panels = 0

    for tid in terminal_ids:
        print(f"  hybrid: {tid} …", flush=True)
        try:
            timelines = fetch_terminal_hybrid_timelines(
                tid,
                asof,
                env=env,
                lookback_days=lookback_days,
                s2_clear_max_cloud=s2_max_cloud,
            )
        except Exception as exc:  # noqa: BLE001 — keep batch going
            print(f"    FAIL {tid}: {exc}", flush=True)
            sections.append(
                f'<section style="margin:28px 0;padding:12px 14px;border:1px solid #fcc;'
                f'background:#fff8f8;border-radius:8px;">'
                f"<h2 style='margin:0 0 6px 0;font-size:16px;'>{tid}</h2>"
                f"<p style='color:#a00;margin:0;'>Fetch failed: {exc}</p></section>"
            )
            continue

        if not timelines:
            sections.append(
                f'<section style="margin:28px 0;"><h2>{tid}</h2>'
                f"<p style='color:#888;'>No imagery panels in registry.</p></section>"
            )
            continue

        blocks: list[str] = []
        for tl in timelines:
            print(f"    {tl.label}: {tl.note}", flush=True)
            fig = plot_hybrid_timeline(
                tl, max_tiles=max_tiles, tiles_per_row=tiles_per_row
            )
            if fig is None:
                blocks.append(
                    f"<p style='color:#888;'>{tl.label}: no displayable tiles "
                    f"({tl.note})</p>"
                )
                continue
            b64 = _fig_to_base64(fig)
            plt.close(fig)
            n_panels += 1
            blocks.append(
                f'<div style="margin:12px 0;">'
                f'<img style="max-width:100%;height:auto;border:1px solid #ddd;" '
                f'src="data:image/png;base64,{b64}" '
                f'alt="{tl.label} hybrid timeline"/>'
                f"</div>"
            )

        sections.append(
            f'<section style="margin:32px 0;padding-bottom:24px;'
            f'border-bottom:1px solid #e5e5e5;">'
            f'<h2 style="margin:0 0 8px 0;font-size:18px;">{tid}</h2>'
            f"{''.join(blocks)}</section>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Hybrid S2/S1 timelines — {asof:%Y-%m-%d}</title>
<style>
  body {{ font-family: Calibri, Arial, sans-serif; color: #1a1a2e;
         margin: 24px; background: #fafafa; }}
  h1 {{ font-size: 20px; margin: 0 0 4px 0; }}
  .meta {{ color: #666; font-size: 12px; margin-bottom: 28px; }}
</style>
</head>
<body>
  <h1>Hybrid S2/S1 timelines — {asof:%d %b %Y}</h1>
  <p class="meta">Clear Sentinel-2 with Sentinel-1 fills · last {lookback_days}d ·
     cloud≤{s2_max_cloud:.0f}% · {len(terminal_ids)} terminal(s) ·
     generated {datetime.now():%Y-%m-%d %H:%M}</p>
  {"".join(sections)}
</body></html>
"""
    return html, n_panels


def main(
    *,
    save_only: bool = False,
    asof: date | None = None,
    terminal_ids: list[str] | None = None,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    s2_max_cloud: float = DEFAULT_S2_MAX_CLOUD,
) -> None:
    _silence_loggers()
    asof = asof or date.today()
    registry = load_registry()
    ids = terminal_ids or list(registry.get("email_terminals") or DEFAULT_TERMINALS)

    env_path = _BASE / ".env"
    env = parse_env(env_path)
    # Sentinel Hub credentials live in the same .env; hybrid fetch will fail clearly if missing.
    if not env:
        raise SystemExit(f"Empty or missing env at {env_path}")

    print(
        f"Hybrid timelines — {asof}  terminals={ids}  lookback={lookback_days}d",
        flush=True,
    )
    html, n_panels = build_hybrid_html(
        ids,
        asof=asof,
        env=env,
        lookback_days=lookback_days,
        s2_max_cloud=s2_max_cloud,
    )

    reports_dir = _HERE / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / f"hybrid_timelines_{asof:%Y-%m-%d}.html"
    out_path.write_text(html, encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved: {out_path}  ({size_mb:.1f} MB, {n_panels} panel(s))", flush=True)

    if save_only:
        print("--save-only: skipping email send.", flush=True)
        return

    if not _SENDER_AVAILABLE:
        print("ERROR: sender.py not found next to hybrid_timeline_report.py.", flush=True)
        sys.exit(1)

    html_name = out_path.name
    body = _cover_html(
        asof=asof,
        n_terminals=len(ids),
        n_panels=n_panels,
        html_name=html_name,
    )
    subject = f"Hybrid S2/S1 timelines | {asof:%d %b %Y}"
    attachment = {
        "filename": html_name,
        "content": base64.b64encode(out_path.read_bytes()).decode("ascii"),
    }
    print(f"Sending to: {RECIPIENTS}  (HTML attached, {size_mb:.1f} MB)", flush=True)
    ok, detail = send_email(
        recipients=RECIPIENTS,
        subject=subject,
        body=body,
        from_address=FROM_ADDRESS,
        recipients_cc=RECIPIENTS_CC,
        attachment=attachment,
        mb_msg_size=_KAFKA_MB,
    )
    status = "OK" if ok else "FAIL"
    print(f"Send {status}  [{detail}]", flush=True)
    if not ok:
        sys.exit(1)
    print("Done.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid S2/S1 timeline email report")
    parser.add_argument(
        "--save-only",
        action="store_true",
        help="Build and save HTML under reports/ without sending.",
    )
    parser.add_argument(
        "--asof",
        default=None,
        help="Report date YYYY-MM-DD (default: today).",
    )
    parser.add_argument(
        "--terminals",
        default=None,
        help="Comma-separated terminal ids (default: email_terminals in YAML).",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS,
        help=f"Hybrid lookback window (default {DEFAULT_LOOKBACK_DAYS}).",
    )
    parser.add_argument(
        "--s2-max-cloud",
        type=float,
        default=DEFAULT_S2_MAX_CLOUD,
        help=f"Max S2 cloud %% for clear tiles (default {DEFAULT_S2_MAX_CLOUD}).",
    )
    args = parser.parse_args()
    ids = (
        [t.strip() for t in args.terminals.split(",") if t.strip()]
        if args.terminals
        else None
    )
    main(
        save_only=args.save_only,
        asof=_parse_asof(args.asof),
        terminal_ids=ids,
        lookback_days=args.lookback_days,
        s2_max_cloud=args.s2_max_cloud,
    )
