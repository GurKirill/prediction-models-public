"""Shared row alignment, read provenance and known-checklist primitives."""

from collections.abc import Iterable

import pandas as pd

from .config import utc_series
from .pit import PITLoader, ReadAudit


def feature_keys(population: pd.DataFrame, cutoffs=None) -> pd.DataFrame:
    """Normalize row keys positionally and reject accidental duplicated examples."""
    if "org_id" not in population:
        raise ValueError("Population requires org_id")
    orgs = population.org_id.reset_index(drop=True)
    if orgs.isna().any():
        raise ValueError("Population org_id must be present")
    existing = (
        utc_series(population.cutoff_ts.reset_index(drop=True), midnight=True)
        if "cutoff_ts" in population
        else None
    )
    if cutoffs is None:
        if existing is None:
            raise ValueError("Supply cutoffs or include cutoff_ts in population")
        times = existing
    else:
        if pd.api.types.is_scalar(cutoffs):
            raise ValueError("Cutoffs must have the same length as population")
        times = utc_series(pd.Series(list(cutoffs), name="cutoff_ts"), midnight=True)
        if len(times) != len(orgs):
            raise ValueError("Cutoffs must have the same length as population")
        if existing is not None and not times.eq(existing).all():
            raise ValueError("Explicit cutoffs must match population cutoff_ts positionally")
    keys = pd.DataFrame({"org_id": orgs, "cutoff_ts": times})
    if keys.duplicated().any():
        raise ValueError("Population contains duplicate (org_id, cutoff_ts) rows")
    return keys


def audit_records(audits: Iterable[ReadAudit]) -> list[dict[str, object]]:
    """Serialize actual PIT reads for a JSON sidecar without pandas-specific types."""
    return [
        {
            "table": entry.table,
            "cutoff": entry.cutoff.isoformat(),
            "rows": entry.rows,
            "columns": list(entry.columns),
            "max_event_ts": entry.max_event_ts.isoformat()
            if entry.max_event_ts is not None
            else None,
            "max_ingested_ts": (
                entry.max_ingested_ts.isoformat() if entry.max_ingested_ts is not None else None
            ),
            "source_rows": entry.source_rows,
        }
        for entry in audits
    ]


def known_milestone_counts(
    loader: PITLoader, cutoff, org_ids: Iterable[str]
) -> tuple[pd.Series, ReadAudit]:
    """Count visible checklist steps by org, keeping completion separate from labels."""
    keys = pd.Index(list(org_ids), name="org_id")
    steps, audit = loader.read("onboarding_step_events", cutoff, org_ids=keys.tolist())
    return steps.groupby("org_id").size().reindex(keys, fill_value=0), audit
