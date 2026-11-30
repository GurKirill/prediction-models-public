"""Strict, aggregate-only, write-once records for registered calibration support."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import os
from pathlib import Path
import tempfile

import pandas as pd

from .config import as_utc
from .dataset import _digest, _sha
from .research_freeze import canonical, digest


@dataclass(frozen=True)
class Window:
    role: str
    row_start: str
    row_end: str
    label_as_of: str


@dataclass(frozen=True)
class BatchSummary:
    stage: str
    table: str
    batches: int
    rows: int
    source_rows: int
    min_cutoff: str
    max_cutoff: str
    max_event_ts: str | None
    max_ingested_ts: str | None
    scope_id: str
    authority_checked: bool


@dataclass(frozen=True)
class RoleSummary(Window):
    physical: int
    mature: int
    immature: int
    incident: int
    evaluable: int
    orgs: int
    n0: int
    n1: int
    positive_orgs: int | None
    lapse_events: int | None
    max_effective_availability: str | None
    content_id: str
    role_id: str
    batches: tuple[BatchSummary, ...]


@dataclass(frozen=True)
class CalibrationGate:
    sufficient: bool
    evidence_id: str


@dataclass(frozen=True)
class CalibrationSupportReport:
    schema: int
    run_id: str
    source_id: str
    a_policy_id: str | None
    min_orgs: int
    min_per_class: int
    roles: tuple[RoleSummary, ...]
    status: str
    reason: str
    evidence_id: str

    def gate(self) -> CalibrationGate:
        return CalibrationGate(self.status == "sufficient_calibration_support", self.evidence_id)


def _require(condition):
    if not condition:
        raise ValueError("Invalid registered aggregate support record")


def _clock(value, *, midnight=False):
    parsed = as_utc(value, midnight=midnight)
    _require(isinstance(value, str) and parsed.isoformat() == value)
    return parsed


def _counts(*values):
    _require(all(type(value) is int and value >= 0 for value in values))


def bound_role_id(run_id, summary):
    """Bind the complete public reduction together with its opaque visible-content digest."""
    observed = {key: value for key, value in summary.items() if key != "role_id"}
    return _digest("support-role-v2", run_id, observed)


def _validate_role(role, window, target):
    _require(all(getattr(role, f.name) == getattr(window, f.name) for f in fields(Window)))
    _counts(
        role.physical,
        role.mature,
        role.immature,
        role.incident,
        role.evaluable,
        role.orgs,
        role.n0,
        role.n1,
    )
    _require(
        role.physical == role.mature + role.immature
        and role.mature == role.evaluable + role.incident
        and role.evaluable == role.n0 + role.n1
        and role.orgs <= role.evaluable
        and bool(role.orgs) == bool(role.evaluable)
    )
    start, end, authority = (
        _clock(v, midnight=True) for v in (role.row_start, role.row_end, role.label_as_of)
    )
    _require((role.max_effective_availability is None) == (role.mature == 0))
    if role.mature:
        _require(_clock(role.max_effective_availability, midnight=True) <= authority)
    churn = target.project == "churn"
    if churn:
        _counts(role.positive_orgs, role.lapse_events)
        _require(
            role.incident == 0
            and role.positive_orgs <= role.lapse_events <= role.n1
            and role.positive_orgs <= role.orgs
            and bool(role.positive_orgs) == bool(role.n1)
        )
    else:
        _require(
            role.orgs == role.evaluable and role.positive_orgs is None and role.lapse_events is None
        )
    _sha(role.content_id)
    keys = [(b.stage, b.table) for b in role.batches]
    _require(keys == sorted(set(keys)))
    allowed = {("population", "organizations"), ("population", "subscription_events")}
    if role.mature:
        allowed.add(("labels", "subscription_events" if churn else "activity_daily"))
        if not churn:
            allowed.add(("labels", "tracking_incidents"))
    _require(set(keys) <= allowed and ("population", "organizations") in keys)
    if role.physical:
        _require(("population", "subscription_events") in keys)
    if role.mature:
        _require(("labels", "subscription_events" if churn else "activity_daily") in keys)
    if role.incident:
        _require(("labels", "tracking_incidents") in keys)
    delta = pd.Timedelta(days=target.d)
    months = pd.date_range(start, end, freq="MS", inclusive="left")
    for b in role.batches:
        _counts(b.batches, b.rows, b.source_rows)
        _require(
            b.batches >= 1
            and b.rows <= b.source_rows
            and bool(b.rows) == bool(b.source_rows)
            and b.authority_checked is True
        )
        _sha(b.scope_id)
        lo, hi = (_clock(s, midnight=True) for s in (b.min_cutoff, b.max_cutoff))
        _require(lo <= hi <= authority)
        if b.stage == "labels":
            _require(b.batches == 1 and lo == hi == authority)
        elif b.table == "organizations":
            _require(
                (b.batches, lo, hi)
                == (
                    (len(months), months[0], months[-1]) if churn else (1, end + delta, end + delta)
                )
            )
        elif churn:
            _require(lo in months and hi in months and b.batches <= len(months))
        else:
            _require(start + delta <= lo <= hi < end + delta and b.batches <= (end - start).days)
        _require((b.max_event_ts is None) == (b.rows == 0))
        _require((b.max_ingested_ts is None) == (b.rows == 0 or b.table == "organizations"))
        if b.table != "activity_daily":
            _require(b.rows == b.source_rows)
        if b.max_event_ts is not None:
            _require(_clock(b.max_event_ts) < hi)
        if b.max_ingested_ts is not None:
            _require(_clock(b.max_ingested_ts) <= hi)

    # Each eligible snapshot has its own discovery row and at least one visible
    # subscription event in the corresponding own-cutoff batch.
    rows = {(b.stage, b.table): b.rows for b in role.batches}
    _require(role.physical <= rows["population", "organizations"])
    _require(role.physical <= rows.get(("population", "subscription_events"), 0))
    if churn:
        # Repeated snapshots can share one observed lapse. Each distinct lapse needs a row.
        _require(role.lapse_events <= rows.get(("labels", "subscription_events"), 0))
        _require(role.evaluable <= role.orgs * len(months))
        _require(role.orgs <= role.n0 + role.positive_orgs)
    else:
        # One signup per org. Each positive needs a distinct returned row for each active week.
        _require(role.n1 * target.min_active_weeks <= rows.get(("labels", "activity_daily"), 0))
        _require(not role.incident or rows.get(("labels", "tracking_incidents"), 0) > 0)


def _outcome(roles):
    good = all(r.orgs >= 100 and r.n0 >= 20 and r.n1 >= 20 for r in roles)
    return (
        ("sufficient_calibration_support", "both_roles_meet_floors")
        if good
        else ("insufficient_calibration_support", "one_or_both_roles_below_floors")
    )


def make_report(run_id, source_id, policy_id, roles):
    status, reason = _outcome(roles)
    contents = dict(
        schema=1,
        run_id=run_id,
        source_id=source_id,
        a_policy_id=policy_id,
        min_orgs=100,
        min_per_class=20,
        roles=roles,
        status=status,
        reason=reason,
    )
    unsigned = {**contents, "roles": [asdict(r) for r in roles]}
    return CalibrationSupportReport(**contents, evidence_id=digest(unsigned))


def _exact_fields(record, kind):
    _require(type(record) is dict and set(record) == {f.name for f in fields(kind)})


def decode(raw, run_id, source_id, policy_id, windows, target):
    try:
        data = json.loads(raw)
        _exact_fields(data, CalibrationSupportReport)
        _require(canonical(data).encode() == raw)
        _require(
            data["run_id"] == run_id
            and data["source_id"] == source_id
            and data["a_policy_id"] == policy_id
        )
        _require(type(data["roles"]) is list and len(data["roles"]) == 2)
        roles = []
        for item, w in zip(data["roles"], windows, strict=True):
            _exact_fields(item, RoleSummary)
            _require(type(item["batches"]) is list)
            for batch in item["batches"]:
                _exact_fields(batch, BatchSummary)
            role = RoleSummary(
                **{**item, "batches": tuple(BatchSummary(**b) for b in item["batches"])}
            )
            _require(role.role_id == bound_role_id(run_id, item))
            _validate_role(role, w, target)
            roles.append(role)
        report = make_report(run_id, source_id, policy_id, tuple(roles))
        # Canonical byte comparison is type-sensitive (e.g. true versus 1) and binds the digest.
        _require(canonical(asdict(report)).encode() == raw)
        return report
    except (ValueError, TypeError, KeyError, OverflowError):
        pass
    raise ValueError("Invalid registered aggregate support record")


def _create_or_verify(path: Path, raw: bytes):
    """Publish complete fsynced bytes with an atomic, same-filesystem no-replace link."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = temp.name
        try:
            temp.write(raw)
            temp.flush()
            os.fsync(temp.fileno())
            try:
                os.link(name, path)
            except FileExistsError:
                if path.is_symlink() or path.read_bytes() != raw:
                    raise ValueError("Conflicting immutable support record") from None
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            os.unlink(name)


def existing(path: Path):
    if path.is_symlink():
        raise ValueError("Invalid registered aggregate support record")
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None
