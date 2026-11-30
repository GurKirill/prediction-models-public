"""The allowlisted point-in-time boundary for observable warehouse data."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import numpy as np
import pandas as pd

from .config import as_utc, utc_series


@dataclass(frozen=True)
class TableRule:
    key: tuple[str, ...]
    event: str
    knowledge: str | None = None
    optional_dates: tuple[str, ...] = ()


_TABLES = {
    "organizations": TableRule(("org_id",), "signup_ts"),
    "user_events": TableRule(("event_id",), "event_ts", "ingested_ts"),
    "subscription_events": TableRule(("event_id",), "event_ts", "ingested_ts"),
    "activity_daily": TableRule(
        ("org_id", "user_id", "date", "event_type", "platform", "batch_id"), "date", "ingested_ts"
    ),
    "onboarding_step_events": TableRule(("org_id", "step_code"), "completed_ts", "ingested_ts"),
    "plans": TableRule(("plan_id", "version_id"), "valid_from", "known_ts", ("valid_to",)),
    "tracking_incidents": TableRule(
        ("incident_id", "version_id"),
        "start_ts",
        "known_ts",
        ("end_ts", "resolution_announced_ts"),
    ),
}
PUBLIC_TABLES = frozenset(_TABLES)


@dataclass(frozen=True)
class ReadAudit:
    table: str
    cutoff: pd.Timestamp
    rows: int
    columns: tuple[str, ...]
    max_event_ts: pd.Timestamp | None
    max_ingested_ts: pd.Timestamp | None
    source_rows: int


def _deduplicate(frame: pd.DataFrame, key: tuple[str, ...]) -> pd.DataFrame:
    if not frame.duplicated(list(key)).any():
        return frame
    distinct = frame.drop_duplicates()
    if distinct.duplicated(list(key)).any():
        raise ValueError(f"Conflicting rows for warehouse key {key}")
    return distinct


def _maximum(frame, column):
    if column is None or frame.empty:
        return None
    return frame[column].max()


def _require_clock(frame: pd.DataFrame, column: str) -> None:
    if frame[column].isna().any():
        raise ValueError(f"Missing or invalid timestamp in {column}")


def _validate_rows(frame: pd.DataFrame, table: str, rule: TableRule) -> pd.DataFrame:
    if table in {"organizations", "activity_daily"}:
        clock = frame[rule.event]
        if clock.ne(clock.dt.normalize()).any():
            raise ValueError(f"Expected UTC midnight timestamps in {rule.event}")
    if frame[list(rule.key)].isna().any().any():
        raise ValueError(f"Missing warehouse key component in {table}")
    if rule.optional_dates:
        frame = frame.assign(
            **{column: utc_series(frame[column], nullable=True) for column in rule.optional_dates}
        )
    return _deduplicate(frame, rule.key)


def _activity_counts(frame: pd.DataFrame) -> pd.DataFrame:
    counts = frame.event_count
    if counts.empty:
        return frame
    if counts.isna().any():
        raise ValueError("Daily activity counts must be nonnegative and present")
    if pd.api.types.is_integer_dtype(counts.dtype):
        if counts.lt(0).any():
            raise ValueError("Daily activity counts must be nonnegative and present")
        return frame

    # An invisible payload may have promoted the entire source column's dtype.
    # Recover exact visible integers without accepting coerced strings or fractions.
    integers = []
    for value in counts:
        if isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)):
            count = int(value)
        elif isinstance(value, (float, np.floating)) and isfinite(value) and value % 1 == 0:
            count = int(value)
        else:
            raise ValueError("Daily activity counts must be integers")
        if count < 0:
            raise ValueError("Daily activity counts must be nonnegative and present")
        if count > np.iinfo(np.uint64).max:
            raise ValueError("Daily activity counts must be representable as integers")
        integers.append(count)
    return frame.assign(event_count=integers)


class PITLoader:
    """Read visible public data, returning both the frame and its provenance."""

    def __init__(self, tables: Mapping[str, pd.DataFrame]):
        self._tables = dict(tables)
        self._normalized: dict[str, pd.DataFrame] = {}
        self._org_positions: dict[str, dict] = {}

    def has_table(self, table: str) -> bool:
        return table in PUBLIC_TABLES and table in self._tables

    def table_columns(self, table: str) -> tuple[str, ...]:
        """Inspect a public table's column names without normalizing or visiting any rows."""
        if table not in PUBLIC_TABLES:
            raise PermissionError("Table is outside the point-in-time contract")
        if table not in self._tables:
            raise KeyError("Missing public table")
        return tuple(self._tables[table].columns)

    def _prepare(self, table: str, rule: TableRule) -> pd.DataFrame:
        if table in self._normalized:
            return self._normalized[table]
        frame = self._tables[table].copy()
        clocks = [rule.event]
        if rule.knowledge is not None:
            clocks.append(rule.knowledge)
        if table == "tracking_incidents":
            clocks.append("announced_ts")
        # Cache comparable clocks for repeated scoped reads. Invalid timestamps
        # stay marked until the row reaches the applicable visibility check.
        for column in clocks:
            frame[column] = pd.to_datetime(frame[column], utc=True, format="mixed", errors="coerce")
        self._normalized[table] = frame
        return frame

    def _scope(self, frame, table, org_ids):
        if org_ids is None:
            return frame
        if "org_id" not in frame:
            raise ValueError(f"Table {table!r} is not scoped to organizations")
        if len(org_ids) > 64:
            return frame.loc[frame.org_id.isin(org_ids)]
        if table not in self._org_positions:
            self._org_positions[table] = frame.groupby("org_id", sort=False, observed=True).indices
        positions = self._org_positions[table]
        matches = [positions[org] for org in set(org_ids) if org in positions]
        return frame.take(np.concatenate(matches)) if matches else frame.iloc[:0]

    def _available(self, table, rule, cutoff, org_ids):
        frame = self._scope(self._prepare(table, rule), table, org_ids)
        if rule.knowledge is not None:
            _require_clock(frame, rule.knowledge)
            frame = frame.loc[frame[rule.knowledge].le(cutoff)]
        if table == "tracking_incidents":
            _require_clock(frame, "announced_ts")
            frame = frame.loc[frame.announced_ts.le(cutoff)]
        _require_clock(frame, rule.event)
        if table != "tracking_incidents":
            frame = frame.loc[frame[rule.event].lt(cutoff)]
        return frame

    def read(
        self,
        table: str,
        cutoff,
        *,
        start=None,
        end=None,
        org_ids: Collection[str] | None = None,
    ) -> tuple[pd.DataFrame, ReadAudit]:
        """Read [start, end) occurrence bounds within knowledge available at cutoff."""
        if table not in PUBLIC_TABLES:
            raise PermissionError(f"Table {table!r} is outside the point-in-time contract")
        cutoff = as_utc(cutoff, midnight=True)
        lower = as_utc(start, midnight=True) if start is not None else None
        upper = as_utc(end, midnight=True) if end is not None else None
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("PIT start must be at or before end")
        rule = _TABLES[table]
        frame = self._available(table, rule, cutoff, org_ids)
        # A known revision can supersede an older version even when the selected
        # version is outside the requested occurrence window.
        if table == "plans":
            frame = self._plans(_validate_rows(frame, table, rule), cutoff)
        if table == "tracking_incidents":
            frame = self._incidents(_validate_rows(frame, table, rule), cutoff)
        if lower is not None:
            frame = frame.loc[frame[rule.event].ge(lower)]
        if upper is not None:
            frame = frame.loc[frame[rule.event].lt(upper)]
        if table == "activity_daily" and self.has_table("organizations"):
            # A missing organization cannot be classified as pre-signup activity.
            if org_ids is None and frame.org_id.isna().any():
                raise ValueError("Missing warehouse key component in activity_daily")
            organization_rule = _TABLES["organizations"]
            orgs = self._available("organizations", organization_rule, cutoff, org_ids)
            orgs = _validate_rows(orgs, "organizations", organization_rule)
            signup = frame.org_id.map(orgs.set_index("org_id").signup_ts)
            frame = frame.loc[frame.date.ge(signup)]
        if table not in {"plans", "tracking_incidents"}:
            frame = _validate_rows(frame, table, rule)
        source_rows = len(frame)
        max_event = _maximum(frame, rule.event)
        max_ingestion = _maximum(frame, rule.knowledge)
        if table == "activity_daily":
            dimensions = list(rule.key[:-1]) + ["feature_area"]
            frame = _activity_counts(frame)
            frame = frame.groupby(dimensions, as_index=False, dropna=False, sort=False).agg(
                event_count=("event_count", "sum"),
                ingested_ts=("ingested_ts", "max"),
            )
            order = dimensions
        else:
            order = list(rule.key)
        frame = frame.sort_values(order).reset_index(drop=True)
        audit = ReadAudit(
            table,
            cutoff,
            len(frame),
            tuple(frame.columns),
            max_event,
            max_ingestion,
            source_rows,
        )
        return frame, audit

    @staticmethod
    def _plans(frame, cutoff):
        ordered = frame.sort_values(["valid_from", "known_ts", "version_id"])
        effective = ordered.drop_duplicates(["plan_id", "valid_from"], keep="last")
        applicable = effective.loc[effective.valid_to.isna() | effective.valid_to.ge(cutoff)]
        served = applicable.drop_duplicates("plan_id", keep="last").copy()
        served["valid_to"] = served.valid_to.mask(served.valid_to.gt(cutoff))
        return served

    @staticmethod
    def _incidents(frame, cutoff):
        ordered = frame.sort_values(["known_ts", "version_id"])
        latest = ordered.drop_duplicates("incident_id", keep="last")
        served = latest.loc[latest.start_ts.lt(cutoff)].copy()
        resolved = served.resolution_announced_ts.le(cutoff)
        served["end_ts"] = served.end_ts.where(resolved)
        served["resolution_announced_ts"] = served.resolution_announced_ts.where(resolved)
        return served
