"""Native feature replay on a single already-resolved, evaluable calibration cohort."""

from dataclasses import asdict, dataclass

import pandas as pd

from ._calibration_roles import _Scope, _GuardedReader, _guard, _summarize, _visible_content
from .dataset import _FEATURE_COLUMNS, _digest, _row_keys
from .pit import PITLoader


def _scopes(population, project):
    for cutoff, group in population.groupby("cutoff_ts", sort=True):
        orgs = tuple(sorted(group.org_id))
        for table in ("organizations", "subscription_events", "user_events", "activity_daily"):
            start = (
                group.signup_ts.min()
                if project == "activation" and table == "activity_daily"
                else None
            )
            yield _Scope(table, cutoff, start=start, orgs=orgs)
        if project == "activation":
            yield _Scope("onboarding_step_events", cutoff, start=group.signup_ts.min(), orgs=orgs)
        yield _Scope("plans", cutoff)
        yield _Scope("tracking_incidents", cutoff)


class _FeatureReader(PITLoader):
    """Expose only the callback's issued operations. Keep verification in the owner."""

    def __init__(self, guarded):
        self._guarded = guarded

    def read(self, *args, **kwargs):
        guard = self._guarded
        try:
            frame, audit = guard.read(*args, **kwargs)
            table = audit.table
            if table == "plans":
                _guard(frame.plan_id.is_unique and frame.valid_to.dropna().eq(audit.cutoff).all())
            if table == "tracking_incidents":
                _guard(
                    frame.incident_id.is_unique
                    and frame.loc[frame.resolution_announced_ts.isna(), "end_ts"].isna().all()
                )
            return frame, audit
        except Exception:
            guard.failed = True
            raise

    def has_table(self, *args, **kwargs):
        self._guarded.failed = True
        raise ValueError("Unissued feature schema request")

    def table_columns(self, *args, **kwargs):
        return self.has_table(*args, **kwargs)


@dataclass(frozen=True)
class FeatureCohort:
    x: pd.DataFrame
    labels: pd.DataFrame
    proof: dict


def build_cohort(role, access, contract, callback):
    labels = role.labels.loc[role.labels.label.notna()].reset_index(drop=True)
    keys = _row_keys(labels)
    pop = labels[["org_id", "cutoff_ts", "signup_ts"]].copy()
    pop.attrs = {}
    tables_allowed = set(dict(access.manifest.tables))

    def verify_table(reader, table):
        _guard(table in tables_allowed and reader.has_table(table))
        columns = reader.table_columns(table)
        _guard(len(set(columns)) == len(columns) and set(columns) == _FEATURE_COLUMNS[table])

    guarded = _GuardedReader(
        access.source,
        _scopes(pop, contract.project),
        project=contract.project,
        delay=pd.Timedelta(0),
        before_read=verify_table,
    )
    x = callback(pop, None, _FeatureReader(guarded), retry_days=access.cfg.retry_days)
    actual = guarded.finish(x.attrs.get("read_audits"))
    _guard(
        x.attrs.get("registry_digest") == contract.registry_digest
        and x.attrs.get("row_keys") == keys
        and len(x) == len(labels)
        and x.index.equals(labels.index)
    )
    contract.validate(x)
    batches = _summarize([("features", actual)])
    proof = dict(
        role=asdict(role.summary),
        registry=contract.registry_digest,
        cohort_id=_digest("row-keys-v1", keys),
        values_id=_visible_content(x),
        batches=[asdict(batch) for batch in batches],
    )
    proof["feature_id"] = _digest("calibration-features-v1", contract, proof)
    return FeatureCohort(x.copy(deep=True), labels.copy(deep=True), proof)
