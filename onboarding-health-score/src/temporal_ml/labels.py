"""Reference outcomes from observable event histories and explicit extraction dates."""

from collections.abc import Iterable, Mapping
from typing import Protocol, cast

import numpy as np
import pandas as pd

from .config import as_utc, utc_series
from .pit import PITLoader, ReadAudit

_DAY = pd.Timedelta(days=1)


class _Lapse(Protocol):
    org_id: str
    event_id: str
    event_ts: pd.Timestamp
    lapse_reason: str | None


def _loader(tables: Mapping[str, pd.DataFrame] | PITLoader) -> PITLoader:
    return tables if isinstance(tables, PITLoader) else PITLoader(tables)


def _version(result, ready_at, label_as_of):
    cutoff = as_utc(label_as_of, midnight=True)
    result["label_available_at"] = ready_at
    result["label_as_of"] = cutoff
    return cutoff, ready_at.le(cutoff)


def _days(value, *, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value * _DAY


def churn_labels(
    tables: Mapping[str, pd.DataFrame] | PITLoader,
    population: pd.DataFrame,
    horizon: int,
    grace: int,
    label_as_of,
    *,
    lag_buffer: int = 3,
) -> pd.DataFrame:
    """Label supplied eligible snapshots and retain a qualifying lapse for auditing."""
    horizon_delta = _days(horizon, name="horizon", minimum=1)
    grace_delta = _days(grace, name="grace")
    lag_delta = _days(lag_buffer, name="lag_buffer")
    result = population.copy()
    result["cutoff_ts"] = utc_series(result.cutoff_ts, midnight=True)
    if result.cutoff_ts.dt.day.ne(1).any():
        raise ValueError("Churn snapshots must use the first day of a UTC month")
    ends = result.cutoff_ts + horizon_delta
    cutoff, mature = _version(result, ends + grace_delta + lag_delta, label_as_of)
    target = pd.array([pd.NA] * len(result), dtype="Int8")
    lapse_id = pd.array([pd.NA] * len(result), dtype="string")
    lapse_reason = pd.array([pd.NA] * len(result), dtype="string")
    audits: tuple[ReadAudit, ...] = ()
    if mature.any():
        eligible = result.loc[mature]
        events, audit = _loader(tables).read(
            "subscription_events",
            cutoff,
            start=eligible.cutoff_ts.min(),
            end=ends.loc[mature].max() + grace_delta,
            org_ids=eligible.org_id.unique(),
        )
        audits = (audit,)
        lapse_rows = events.loc[events.event_type.eq("lapsed")].sort_values(
            ["org_id", "event_ts", "event_id"],
        )
        returns = {
            str(org): group.event_ts.sort_values().array
            for org, group in events.loc[events.event_type.eq("reactivated")].groupby("org_id")
        }
        qualifying: dict[str, list[_Lapse]] = {}
        for row in cast(Iterable[_Lapse], lapse_rows.itertuples(index=False)):
            reactivations = returns.get(row.org_id)
            if reactivations is not None:
                next_return = reactivations.searchsorted(row.event_ts, side="right")
                if (
                    next_return < len(reactivations)
                    and reactivations[next_return] <= row.event_ts + grace_delta
                ):
                    continue
            qualifying.setdefault(row.org_id, []).append(row)
        organizations = result.org_id.array
        starts = result.cutoff_ts.array
        for pos in map(int, np.flatnonzero(mature.to_numpy())):
            org, start = organizations[pos], starts[pos]
            lapse = next(
                (
                    row
                    for row in qualifying.get(org, ())
                    if start <= row.event_ts < start + horizon_delta
                ),
                None,
            )
            target[pos] = int(lapse is not None)
            if lapse is not None:
                lapse_id[pos] = lapse.event_id
                lapse_reason[pos] = lapse.lapse_reason
    result["churned"] = target
    result["lapse_event_id"] = lapse_id
    result["lapse_reason"] = lapse_reason
    result["label"] = result.churned
    result.attrs["label_audits"] = audits
    result.attrs["label_definition"] = ("churn", horizon, grace, lag_buffer)
    return result


def _incident_days(incidents, start, end) -> set[pd.Timestamp]:
    covered: set[pd.Timestamp] = set()
    for row in incidents.itertuples(index=False):
        finish = end if pd.isna(row.end_ts) else row.end_ts
        first, last = max(start, row.start_ts), min(end, finish)
        if first < last:
            covered.update(pd.date_range(first.normalize(), last.ceil("D"), inclusive="left"))
    return covered


def activation_labels(
    tables: Mapping[str, pd.DataFrame] | PITLoader,
    population: pd.DataFrame,
    d: int,
    label_as_of,
    *,
    lag_buffer: int = 3,
    outcome_start_day: int = 28,
    outcome_weeks: int = 4,
    min_active_weeks: int = 3,
    exclude_incidents: bool = True,
) -> pd.DataFrame:
    """Label supplied signup population using distinct weeks of known core use."""
    prediction_delta = _days(d, name="d", minimum=1)
    lag_delta = _days(lag_buffer, name="lag_buffer")
    start_delta = _days(outcome_start_day, name="outcome_start_day")
    length = 7 * _days(outcome_weeks, name="outcome_weeks", minimum=1)
    _days(min_active_weeks, name="min_active_weeks", minimum=1)
    if prediction_delta > start_delta or min_active_weeks > outcome_weeks:
        raise ValueError("Inconsistent activation prediction or outcome windows")
    result = population.copy()
    result["signup_ts"] = utc_series(result.signup_ts, midnight=True)
    prediction = result.signup_ts + prediction_delta
    if (
        "cutoff_ts" in result
        and not prediction.eq(utc_series(result.cutoff_ts, midnight=True)).all()
    ):
        raise ValueError("Activation cutoff_ts must equal signup_ts plus d days")
    result["cutoff_ts"] = prediction
    starts = result.signup_ts + start_delta
    ends = starts + length
    cutoff, mature = _version(result, ends + lag_delta, label_as_of)
    target = pd.array([pd.NA] * len(result), dtype="Int8")
    active_weeks = pd.array([pd.NA] * len(result), dtype="Int64")
    incident_excluded = pd.array([pd.NA] * len(result), dtype="boolean")
    audits = []
    if mature.any():
        loader = _loader(tables)
        activity, audit = loader.read(
            "activity_daily",
            cutoff,
            start=starts.loc[mature].min(),
            end=ends.loc[mature].max(),
            org_ids=result.loc[mature, "org_id"].unique(),
        )
        audits.append(audit)
        core = activity.loc[
            activity.event_type.eq("attendance_recorded") & activity.event_count.gt(0)
        ]
        dates = {org: group.date.unique() for org, group in core.groupby("org_id")}
        if "mobile_tracking_enabled" in result:
            tracking = result.mobile_tracking_enabled
        elif (
            exclude_incidents
            and loader.has_table("tracking_incidents")
            and loader.has_table("organizations")
        ):
            orgs, audit = loader.read("organizations", cutoff, org_ids=result.org_id.unique())
            audits.append(audit)
            tracking = result.org_id.map(orgs.set_index("org_id").mobile_tracking_enabled)
        else:
            tracking = pd.Series(False, index=result.index)
        covered = set()
        if (
            exclude_incidents
            and tracking.loc[mature].fillna(False).any()
            and loader.has_table("tracking_incidents")
        ):
            incidents, audit = loader.read("tracking_incidents", cutoff, end=ends.loc[mature].max())
            audits.append(audit)
            covered = _incident_days(
                incidents.loc[incidents.platform.eq("mobile")],
                starts.loc[mature].min(),
                ends.loc[mature].max(),
            )
        week_width = 7 * _DAY
        for pos in map(int, np.flatnonzero(mature.to_numpy())):
            org = result.org_id.iloc[pos]
            start, end = starts.iloc[pos], ends.iloc[pos]
            weeks = {
                int((day - start) // week_width) for day in dates.get(org, ()) if start <= day < end
            }
            has_tracking = pd.notna(tracking.iloc[pos]) and bool(tracking.iloc[pos])
            excluded = has_tracking and any(
                sum(start + (week * 7 + day) * _DAY in covered for day in range(7)) >= 3
                for week in range(outcome_weeks)
            )
            active_weeks[pos] = len(weeks)
            incident_excluded[pos] = excluded
            if not excluded:
                target[pos] = int(len(weeks) >= min_active_weeks)
    result["activated"] = target
    result["active_outcome_weeks"] = active_weeks
    result["incident_excluded"] = incident_excluded
    result["label"] = result.activated
    result.attrs["label_audits"] = tuple(audits)
    result.attrs["label_definition"] = (
        "activation",
        d,
        lag_buffer,
        outcome_start_day,
        outcome_weeks,
        min_active_weeks,
        exclude_incidents,
    )
    return result
