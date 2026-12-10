"""
summary_store.py - stored per-stock summaries (FR-011). Light module: no model imports,
so the dashboard can read stored summaries without loading Mellea.

A stored summary is summaries/<TICKER>_<run date>.json plus a .txt rendering of the same
content. It holds the sections, the validated overview, and provenance: model, temperature,
guidance version, and a hash of the facts supplied. Readers use the stored copy and never
regenerate it, so two views of one run are byte-identical.
"""

import json
from pathlib import Path

SUMMARY_DIR = Path(__file__).resolve().parent / "summaries"
NO_OVERVIEW = "No overview passed the checks."


def path_for(ticker: str, run_date: str) -> Path:
    return SUMMARY_DIR / f"{ticker}_{run_date}.json"


def render(summary: dict) -> str:
    """Plain-text form of a stored summary."""
    lines = [f"===== {summary['ticker']} SUMMARY ({summary['run_date']}) =====", "",
             "OVERVIEW (written by AI)", summary.get("overview") or NO_OVERVIEW]
    for title, text in summary["sections"].items():
        lines += ["", title.upper(), text]
    lines += ["", f"[model {summary['model']}, temperature {summary['temperature']}, guidance "
              f"{summary['guidance_version']}, facts hash {summary['facts_hash'][:12]}]"]
    return "\n".join(lines) + "\n"


def save(summary: dict) -> Path:
    SUMMARY_DIR.mkdir(exist_ok=True)
    p = path_for(summary["ticker"], summary["run_date"])
    p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    p.with_suffix(".txt").write_text(render(summary), encoding="utf-8")
    return p


def load(ticker: str, run_date: str) -> dict | None:
    p = path_for(ticker, run_date)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except (OSError, ValueError):
        return None
