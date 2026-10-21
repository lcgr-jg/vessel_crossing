"""Morning SoH desk charts + data prep (shared by soh_desk and soh_crossing_analysis)."""

from soh_morning.crossings import PeriodContext, load_enriched_crossings

# Lazy: importing report pulls loadings/Kpler; keep package import light for notebooks
# that only need crossings helpers.

def run_morning_summary(*args, **kwargs):
    from soh_morning.report import run_morning_summary as _run

    return _run(*args, **kwargs)


__all__ = ["PeriodContext", "load_enriched_crossings", "run_morning_summary"]
