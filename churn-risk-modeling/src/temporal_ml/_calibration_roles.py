"""Private feature-independent population and ordinary label resolution at one historical version."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from typing import Callable

import pandas as pd

from ._calibration_store import BatchSummary, RoleSummary, Window, bound_role_id
from .config import Config, as_utc
from .dataset import ScopedRead, TargetSpec, _FEATURE_COLUMNS, _digest, _row_keys
from .pit import PITLoader, ReadAudit
from .population import build_population
from .splits import _times


def _guard(ok):
    if not ok:
        raise ValueError("Calibration role authority or returned PIT evidence mismatch")


def _iso(ts):
    return None if ts is None or pd.isna(ts) else ts.isoformat()


def _visible_content(frame):
    # Hash logical values. A null in a wholly invisible row can promote an entire
    # integer source column to float without changing any visible value.
    parts = []
    for column, series in frame.items():
        values = series.astype(object).where(series.notna(), None)
        normalized = [int(v) if isinstance(v, float) and v.is_integer() else v for v in values]
        parts.append((column, _digest(normalized)))
    return _digest("support-visible-v1", len(frame), parts)


@dataclass(frozen=True)
class _Scope:
    table: str
    cutoff: pd.Timestamp
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    orgs: tuple[str, ...] | None = None


_CLOCKS = {
    "organizations": ("signup_ts", None),
    "plans": ("valid_from", "known_ts"),
    "user_events": ("event_ts", "ingested_ts"),
    "onboarding_step_events": ("completed_ts", "ingested_ts"),
    "subscription_events": ("event_ts", "ingested_ts"),
    "activity_daily": ("date", "ingested_ts"),
    "tracking_incidents": ("start_ts", "known_ts"),
}


def verify_schema(reader, project):
    required = {"organizations", "subscription_events"}
    if project == "activation":
        required.update(("activity_daily", "tracking_incidents"))
    for table in required:
        columns = reader.table_columns(table)
        names = set(columns)
        _guard(len(names) == len(columns))
        if table == "organizations":
            minimum = {"org_id", "signup_ts", "is_internal"}
            if project == "activation":
                minimum.add("mobile_tracking_enabled")
            _guard(minimum <= names <= _FEATURE_COLUMNS[table])
        else:
            _guard(names == _FEATURE_COLUMNS[table])


def _inspect(frame, audit: ReadAudit, scope: _Scope, activation):
    event, knowledge = _CLOCKS[scope.table]
    reviewed = _FEATURE_COLUMNS[scope.table]
    if scope.table == "organizations":
        _guard(set(frame.columns) <= reviewed)
    else:
        expected = reviewed - {"batch_id"} if scope.table == "activity_daily" else reviewed
        _guard(set(frame.columns) == expected)
    _guard(
        type(audit) is ReadAudit
        and audit.table == scope.table
        and audit.cutoff == scope.cutoff
        and audit.rows == len(frame)
        and audit.source_rows >= audit.rows
        and (scope.table == "activity_daily" or audit.source_rows == audit.rows)
        and bool(audit.rows) == bool(audit.source_rows)
        and audit.columns == tuple(frame.columns)
    )
    if scope.orgs is not None:
        _guard(frame.org_id.isin(scope.orgs).all())
    times = frame[event]
    _guard(
        times.notna().all()
        and times.lt(scope.cutoff).all()
        and (scope.start is None or times.ge(scope.start).all())
        and (scope.end is None or times.lt(scope.end).all())
        and _iso(times.max()) == _iso(audit.max_event_ts)
    )
    if knowledge:
        known = frame[knowledge]
        _guard(
            known.notna().all()
            and known.le(scope.cutoff).all()
            and _iso(known.max()) == _iso(audit.max_ingested_ts)
        )
    else:
        _guard(audit.max_ingested_ts is None)
    if scope.table == "tracking_incidents":
        _guard(
            frame.announced_ts.notna().all()
            and frame.announced_ts.le(scope.cutoff).all()
            and frame.resolution_announced_ts.dropna().le(scope.cutoff).all()
        )
    if scope.table == "organizations":
        # Own-cutoff proof below relies on the frozen one-row, signup-visible registry.
        _guard(
            set(frame.columns) <= _FEATURE_COLUMNS["organizations"]
            and {"org_id", "signup_ts", "is_internal"} <= set(frame.columns)
            and frame.org_id.is_unique
            and all(isinstance(x, str) and x.strip() for x in frame.org_id)
            and pd.api.types.is_bool_dtype(frame.is_internal)
            and frame.is_internal.notna().all()
        )
        if activation:
            _guard(
                "mobile_tracking_enabled" in frame
                and frame.mobile_tracking_enabled.dropna().isin([True, False]).all()
            )


class _GuardedReader(PITLoader):
    def __init__(
        self,
        source: Callable[[], PITLoader],
        scopes,
        *,
        project,
        delay,
        discovery: Window | None = None,
        before_read: Callable | None = None,
    ):
        self.source = source
        self.expected = deque(scopes)
        self.failed = False
        self.discovery = discovery
        self.before_read = before_read
        self.project = project
        self.delay = delay
        self.actual: list[tuple[ScopedRead, str]] = []

    def has_table(self, table):
        _guard(not self.failed)
        self.failed = True
        _guard(
            self.discovery is None
            and self.project == "activation"
            and table == "tracking_incidents"
            and self.expected
            and self.expected[0].table == table
        )
        result = self.source().has_table(table)
        _guard(result)
        self.failed = False
        return True

    def table_columns(self, table):
        self.failed = True
        raise ValueError("Role resolution cannot inspect unissued schema")

    def read(self, table, cutoff, *, start=None, end=None, org_ids=None):
        _guard(not self.failed)
        self.failed = True
        _guard(bool(self.expected))
        expected = self.expected[0]
        orgs = None if org_ids is None else tuple(sorted(org_ids))
        actual = _Scope(table, as_utc(cutoff, midnight=True), start, end, orgs)
        _guard(actual == expected)
        if self.discovery and table == "organizations" and self.project == "activation":
            actual = _Scope(
                table,
                actual.cutoff,
                as_utc(self.discovery.row_start),
                as_utc(self.discovery.row_end),
            )
        source = self.source()
        if self.before_read is not None:
            self.before_read(source, table)
        frame, audit = source.read(
            table, actual.cutoff, start=actual.start, end=actual.end, org_ids=orgs
        )
        _inspect(frame, audit, actual, self.project == "activation")
        self.expected.popleft()
        self.actual.append(
            (ScopedRead(audit, actual.start, actual.end, orgs), _visible_content(frame))
        )
        if self.discovery and table == "organizations":
            external = frame.loc[~frame.is_internal]
            if self.project == "activation":
                own = external.signup_ts + self.delay
                _guard(external.signup_ts.lt(own).all() and own.lt(actual.cutoff).all())
            else:
                own = pd.Series(actual.cutoff, index=external.index)
            for authority, group in external.groupby(own, sort=True):
                self.expected.append(
                    _Scope("subscription_events", authority, orgs=tuple(sorted(group.org_id)))
                )
        self.failed = False
        return frame, audit

    def finish(self, reported):
        _guard(
            not self.failed
            and not self.expected
            and tuple(r.audit for r, _ in self.actual) == reported
        )
        return self.actual


def _population(source, cfg, project, window):
    start, end = as_utc(window.row_start), as_utc(window.row_end)
    delay = pd.Timedelta(days=cfg.activation_days)
    activation = project == "activation"
    dates = [end + delay] if activation else pd.date_range(start, end, freq="MS", inclusive="left")
    pieces = []
    reads = []
    for date in dates:
        reader = _GuardedReader(
            source, [_Scope("organizations", date)], project=project, delay=delay, discovery=window
        )
        part = build_population(
            reader,
            date,
            project,
            cfg.activation_days,
            since=start + delay if activation else None,
            retry_days=cfg.retry_days,
        )
        reads.extend(reader.finish(part.attrs["read_audits"]))
        _guard(part.attrs["reason_counts"]["eligible"] == len(part))
        if activation:
            _guard(
                part.signup_ts.ge(start).all()
                and part.signup_ts.lt(end).all()
                and part.signup_ts.lt(part.cutoff_ts).all()
                and (part.signup_ts + delay).eq(part.cutoff_ts).all()
            )
        else:
            _guard(part.cutoff_ts.eq(date).all() and part.signup_ts.lt(part.cutoff_ts).all())
        part.attrs = {}
        pieces.append(part)
    result = (
        pd.concat(pieces, ignore_index=True)
        .sort_values(["cutoff_ts", "org_id"])
        .reset_index(drop=True)
    )
    _row_keys(result)
    return result, reads


def _label_scopes(mature, target, authority):
    if mature.empty:
        return []
    orgs = tuple(sorted(set(mature.org_id)))
    if target.project == "churn":
        end = mature.cutoff_ts.max() + pd.Timedelta(days=target.horizon + target.grace)
        return [_Scope("subscription_events", authority, mature.cutoff_ts.min(), end, orgs)]
    starts = mature.signup_ts + pd.Timedelta(days=target.outcome_start_day)
    end = starts.max() + pd.Timedelta(days=7 * target.outcome_weeks)
    scopes = [_Scope("activity_daily", authority, starts.min(), end, orgs)]
    if mature.mobile_tracking_enabled.fillna(False).any():
        scopes.append(_Scope("tracking_incidents", authority, end=end))
    return scopes


def _label_definition(target):
    if target.project == "churn":
        return ("churn", target.horizon, target.grace, target.lag)
    return (
        "activation",
        target.d,
        target.lag,
        target.outcome_start_day,
        target.outcome_weeks,
        target.min_active_weeks,
        target.exclude_incidents,
    )


def _max_clock(values):
    return _iso(max((v for v in values if v is not None), default=None))


def _summarize(reads):
    grouped = defaultdict(list)
    for stage, records in reads:
        for read, content_id in records:
            grouped[stage, read.audit.table].append((read, content_id))
    result = []
    for (stage, table), records in sorted(grouped.items()):
        audits = [r.audit for r, _ in records]
        result.append(
            BatchSummary(
                stage,
                table,
                len(records),
                sum(a.rows for a in audits),
                sum(a.source_rows for a in audits),
                min(a.cutoff for a in audits).isoformat(),
                max(a.cutoff for a in audits).isoformat(),
                _max_clock(a.max_event_ts for a in audits),
                _max_clock(a.max_ingested_ts for a in audits),
                _digest("support-batches-v1", records),
                True,
            )
        )
    return tuple(result)


@dataclass(frozen=True)
class _ResolvedRole:
    """Transient role content. Only the summary crosses the support boundary."""

    physical: pd.DataFrame
    labels: pd.DataFrame
    population_reads: tuple
    label_reads: tuple
    summary: RoleSummary


def resolve_role(
    source: Callable[[], PITLoader],
    cfg: Config,
    target: TargetSpec,
    window: Window,
    readiness,
    run_id: str,
) -> _ResolvedRole:
    project = target.project
    population, pop_reads = _population(source, cfg, project, window)
    keys = _row_keys(population)
    _, _, theoretical = _times(population, project, cfg)
    population["label_available_at"] = pd.Series(
        [max(t, readiness.get(k, t)) for k, t in zip(keys, theoretical, strict=True)],
        dtype="datetime64[ns, UTC]",
    )
    _, _, effective = _times(population, project, cfg)
    authority = as_utc(window.label_as_of)
    is_mature = effective.le(authority)
    mature = population.loc[is_mature].reset_index(drop=True)
    native_readiness = theoretical.loc[is_mature].reset_index(drop=True)
    reader = _GuardedReader(
        source, _label_scopes(mature, target, authority), project=project, delay=pd.Timedelta(0)
    )
    labels = target._resolve_labels(reader, mature, authority)
    label_reads = reader.finish(labels.attrs["label_audits"])
    definition = labels.attrs["label_definition"]
    _guard(
        definition == _label_definition(target)
        and _row_keys(labels) == _row_keys(mature)
        and labels.label_as_of.eq(authority).all()
        and labels.label_available_at.notna().all()
        and labels.label_available_at.reset_index(drop=True).eq(native_readiness).all()
    )
    labels["label_available_at"] = mature.label_available_at.array
    if project == "activation":
        _guard(labels.incident_excluded.notna().all())
        excluded = labels.incident_excluded.astype(bool)
    else:
        excluded = pd.Series(False, index=labels.index)
    _guard(labels.label.isna().eq(excluded).all() and labels.label.dropna().isin([0, 1]).all())
    evaluable = labels.loc[~excluded]
    positive = evaluable.loc[evaluable.label.eq(1)]
    if project == "churn":
        _guard(
            positive.lapse_event_id.notna().all()
            and evaluable.loc[evaluable.label.eq(0), "lapse_event_id"].isna().all()
        )
    batches = _summarize([("population", pop_reads), ("labels", label_reads)])
    content_id = _digest(
        "support-role-content-v1",
        window,
        target,
        definition,
        keys,
        _row_keys(mature),
        _row_keys(evaluable),
        _visible_content(population),
        _visible_content(labels),
        batches,
    )
    observed = dict(
        **asdict(window),
        physical=len(population),
        mature=len(mature),
        immature=len(population) - len(mature),
        incident=int(excluded.sum()),
        evaluable=len(evaluable),
        orgs=int(evaluable.org_id.nunique()),
        n0=len(evaluable) - len(positive),
        n1=len(positive),
        positive_orgs=int(positive.org_id.nunique()) if project == "churn" else None,
        lapse_events=int(positive.lapse_event_id.nunique()) if project == "churn" else None,
        max_effective_availability=_iso(mature.label_available_at.max()),
        batches=batches,
        content_id=content_id,
    )
    summary = RoleSummary(**observed, role_id=bound_role_id(run_id, observed))
    return _ResolvedRole(population, labels, tuple(pop_reads), tuple(label_reads), summary)
