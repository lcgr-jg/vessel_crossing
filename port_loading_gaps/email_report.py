r"""
email_report.py  —  Terminal loading report (Kpler + Kayrros + Copernicus)
==========================================================================

Builds the same HTML as terminal_report.ipynb, saves it under reports/,
and emails it via Kafka. The full report is ~20 MB of embedded images, so
the mail body is a short note and the HTML goes as an attachment (inline
would blow the Kafka message cap and Outlook).

Usage
-----
  # Build and save without sending (first run / dry run):
  .venv\Scripts\python.exe vessel_crossing\port_loading_gaps\email_report.py --save-only

  # Save + send:
  .venv\Scripts\python.exe vessel_crossing\port_loading_gaps\email_report.py

  # Fast Kpler/Kayrros draft (skip Sentinel Hub Process API):
  .venv\Scripts\python.exe vessel_crossing\port_loading_gaps\email_report.py --save-only --no-satellite

Windows Task Scheduler
  Program : C:\...\Coding\.venv\Scripts\python.exe
  Arguments: C:\...\Coding\vessel_crossing\port_loading_gaps\email_report.py
  Start in: C:\...\Coding
  Trigger  : daily, after Kpler/Kayrros updates
"""
from __future__ import annotations

import argparse
import base64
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

from loading_gaps import parse_env  # noqa: E402
from terminal_report import build_report, load_registry, write_html  # noqa: E402

try:
    from sender import send_email

    _SENDER_AVAILABLE = True
except ImportError:
    _SENDER_AVAILABLE = False

# Same pack as terminal_report.ipynb. Override with email_terminals in terminals.yaml.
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

# Report HTML is ~20 MB; base64 attachment needs a Kafka ceiling above 15 MB.
_KAFKA_MB = 40


def _silence_loggers() -> None:
    for name in ("matplotlib", "urllib3", "httpx", "confluent_kafka"):
        logging.getLogger(name).setLevel(logging.WARNING)


def _close_sections(sections) -> None:
    for sec in sections:
        if sec.chart_fig is not None:
            plt.close(sec.chart_fig)
        if getattr(sec, "inventory_fig", None) is not None:
            plt.close(sec.inventory_fig)
        for panel in getattr(sec.satellite, "panels", []) or []:
            if panel.debug_fig is not None:
                plt.close(panel.debug_fig)


def _cover_html(*, asof: date, n_sections: int, html_name: str) -> str:
    """Short body so Outlook does not try to render 20 MB of satellite PNGs."""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Terminal loading report — {asof:%Y-%m-%d}</title>
</head>
<body style="font-family:Calibri,Arial,sans-serif;color:#1a1a2e;font-size:13px;">
  <h1 style="font-size:16px;margin:0 0 8px 0;">Terminal loading report — {asof:%d %b %Y}</h1>
  <p>Jain Global Research Desk &nbsp;|&nbsp; {n_sections} terminal section(s).</p>
  <p>Open the attached <strong>{html_name}</strong> in a browser for slates,
     occupancy charts, Kayrros vs Kpler inventory, and Copernicus scenes.</p>
  <p style="font-size:11px;color:#888;">
    Generated {datetime.now():%Y-%m-%d %H:%M}. Satellite auto-counts are not used.
  </p>
</body></html>
"""


def _parse_asof(value: str | None) -> date:
    if not value:
        return date.today()
    return date.fromisoformat(value)


def main(
    *,
    save_only: bool = False,
    fetch_satellite: bool = True,
    asof: date | None = None,
    terminal_ids: list[str] | None = None,
) -> None:
    _silence_loggers()
    asof = asof or date.today()
    registry = load_registry()
    ids = terminal_ids or list(registry.get("email_terminals") or DEFAULT_TERMINALS)

    env_path = _BASE / ".env"
    env = parse_env(env_path)
    email = env.get("KPLER_EMAIL") or env.get("EMAIL")
    password = env.get("KPLER_PASSWORD") or env.get("PASSWORD")
    if not email or not password:
        raise SystemExit(f"Missing KPLER_EMAIL/KPLER_PASSWORD in {env_path}")

    print(
        f"Terminal loading report — {asof}  terminals={ids}  sat={fetch_satellite}",
        flush=True,
    )
    sections = build_report(
        ids,
        asof=asof,
        email=email,
        password=password,
        env=env,
        fetch_satellite=fetch_satellite,
    )
    print(f"Built {len(sections)} section(s)", flush=True)

    reports_dir = _HERE / "reports"
    out_path = reports_dir / f"terminal_report_{asof:%Y-%m-%d}.html"
    write_html(sections, out_path)
    _close_sections(sections)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved: {out_path}  ({size_mb:.1f} MB)", flush=True)

    if save_only:
        print("--save-only: skipping email send.", flush=True)
        return

    if not _SENDER_AVAILABLE:
        print("ERROR: sender.py not found next to email_report.py.", flush=True)
        sys.exit(1)

    html_name = out_path.name
    body = _cover_html(asof=asof, n_sections=len(sections), html_name=html_name)
    subject = f"Terminal loading report | {asof:%d %b %Y}"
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
    parser = argparse.ArgumentParser(description="Terminal loading email report")
    parser.add_argument(
        "--save-only",
        action="store_true",
        help="Build and save HTML under reports/ without sending.",
    )
    parser.add_argument(
        "--no-satellite",
        action="store_true",
        help="Skip Copernicus Process API (Kpler + Kayrros only).",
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
    args = parser.parse_args()
    ids = (
        [t.strip() for t in args.terminals.split(",") if t.strip()]
        if args.terminals
        else None
    )
    main(
        save_only=args.save_only,
        fetch_satellite=not args.no_satellite,
        asof=_parse_asof(args.asof),
        terminal_ids=ids,
    )
