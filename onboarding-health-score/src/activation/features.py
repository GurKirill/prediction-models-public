"""Build onboarding features as of each signup's scoring date."""

import hashlib
import json
from bisect import bisect_right
from collections import Counter
from collections.abc import Hashable, Iterable
from math import cos, log, pi, sin
from typing import cast

import numpy as np
import pandas as pd

from temporal_ml.config import utc_series
from temporal_ml.feature_primitives import feature_keys
from temporal_ml.lifecycle import roster_at, state_at
from temporal_ml.pit import PITLoader, ReadAudit

from .population import ACTIVATION_DAYS
from .registry import (
    CHECKLIST_COUNT_FEATURE,
    MILESTONES,
    ROLES,
    SIGNUP_CATEGORIES,
    diagnostic_registry,
    registry,
    registry_digest,
)

_DAY = pd.Timedelta(days=1)
_DIAGNOSTIC_NAMES = tuple(item.name for item in diagnostic_registry())
_DTYPES = {item.name: item.dtype for item in registry()}
_Values = dict[str, object]


def _staff_features(
    activity: pd.DataFrame, active: pd.DataFrame, membership: pd.DataFrame, d: int
) -> _Values:
    """For each event, use the role at the time. Check membership just before cutoff C."""
    role_counts = Counter(active.role)
    current = set(active.user_id)
    timelines: dict[Hashable, tuple[list[pd.Timestamp], list[str | None]]] = {}
    visible = membership.sort_values(["event_ts", "event_id"])
    for user, events in visible.groupby("user_id", sort=False):
        timelines[user] = (
            events.event_ts.tolist(),
            events.role_after.where(events.event_type.ne("deactivated"), None).tolist(),
        )

    counts: Counter[str] = Counter()
    active_member_events = unknown_actor_events = unknown_role_events = 0
    active_user_days = set()
    participating_members = set()
    for user, date, count in activity[["user_id", "date", "event_count"]].itertuples(
        index=False, name=None
    ):
        times, roles = timelines.get(user, ([], []))
        position = bisect_right(times, date) - 1
        if position < 0:
            unknown_actor_events += count
        role = roles[position] if position >= 0 else None
        if pd.isna(role):
            unknown_role_events += count
            continue
        counts[role] += count
        active_user_days.add((user, date))
        if user in current:
            active_member_events += count
            participating_members.add(user)

    members = len(current)
    participation = len(participating_members)
    return {
        "known_active_members": members,
        "active_member_denom_zero": members == 0,
        **{f"active_{role}_count": role_counts[role] for role in ROLES},
        **{f"active_{role}_fraction": _ratio(role_counts[role], members) for role in ROLES},
        "active_user_count": participation,
        "active_user_ratio": _ratio(participation, members),
        "active_user_days": len(active_user_days),
        "active_users_per_day": len(active_user_days) / d,
        "active_member_event_count": active_member_events,
        "events_per_active_member": _ratio(active_member_events, members),
        **{f"{role}_event_count": counts[role] for role in ROLES},
        "unknown_actor_event_count": unknown_actor_events,
        "unknown_actor_present": unknown_actor_events > 0,
        "unknown_role_event_count": unknown_role_events,
        "unknown_role_present": unknown_role_events > 0,
    }


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else np.nan


def _activity_features(activity: pd.DataFrame, signup: pd.Timestamp, d: int) -> _Values:
    days = np.zeros(d, dtype="float64")
    core_days = np.zeros(d, dtype="float64")
    areas: Counter[str] = Counter()
    for date, kind, area, count in activity[
        ["date", "event_type", "feature_area", "event_count"]
    ].itertuples(index=False, name=None):
        day = (date - signup).days
        days[day] += count
        if kind == "attendance_recorded":
            core_days[day] += count
        areas[area] += count

    used = np.flatnonzero(days)
    core = np.flatnonzero(core_days)
    total = float(days.sum())
    total_core = float(core_days.sum())
    earlier, recent = float(days[: d // 2].sum()), float(days[d // 2 :].sum())
    centered = np.arange(d, dtype="float64") - (d - 1) / 2
    last_third_size = (d + 2) // 3
    fractions = [count / total for count in areas.values()]
    return {
        "event_count": total,
        "active_days": len(used),
        "active_day_rate": len(used) / d,
        "events_per_day": total / d,
        "days_since_last_activity": d - used[-1] if used.size else d,
        "last_activity_censored": used.size == 0,
        "core_event_count": total_core,
        "core_active_days": len(core),
        "core_events_per_day": total_core / d,
        "days_to_first_core": core[0] if core.size else d,
        "first_core_censored": core.size == 0,
        "area_breadth": len(areas),
        "area_entropy": -sum(p * log(p) for p in fractions) if fractions else np.nan,
        "area_entropy_empty": not areas,
        "earlier_event_count": earlier,
        "recent_event_count": recent,
        "recent_minus_earlier_events": recent - earlier,
        "last_third_event_share": _ratio(float(days[-last_third_size:].sum()), total),
        "last_third_denom_zero": total == 0,
        "daily_event_trend": float(centered @ days / (centered @ centered)),
        "window_0_3_event_count": days[:3].sum(),
        "window_3_7_event_count": days[3:7].sum(),
        "window_7_d_event_count": days[7:].sum() if d > 7 else np.nan,
        "window_7_d_empty": d == 7,
    }


def _checklist_features(steps: pd.DataFrame, signup: pd.Timestamp, d: int) -> _Values:
    completed = {
        step: (at - signup).days
        for step, at in steps[["step_code", "completed_ts"]].itertuples(index=False, name=None)
        if at >= signup and step in MILESTONES
    }
    return {
        **{f"{step}_completed": step in completed for step in MILESTONES},
        CHECKLIST_COUNT_FEATURE: len(completed),
        "checklist_completion_fraction": len(completed) / len(MILESTONES),
        **{f"days_to_{step}": completed.get(step, d) for step in MILESTONES},
        **{f"{step}_censored": step not in completed for step in MILESTONES},
    }


def _incident_dates(
    incidents: pd.DataFrame, start: pd.Timestamp, cutoff: pd.Timestamp
) -> set[pd.Timestamp]:
    """Count each UTC date once if it overlaps a known outage tracked independently of the outcome."""
    covered: set[pd.Timestamp] = set()
    mobile = incidents.loc[incidents.platform.eq("mobile")]
    for begins, ends in mobile[["start_ts", "end_ts"]].itertuples(index=False, name=None):
        first = max(start, begins)
        last = cutoff if pd.isna(ends) else min(cutoff, ends)
        if first < last:
            covered.update(pd.date_range(first.normalize(), last.ceil("D"), inclusive="left"))
    return covered


def _mobile_features(
    activity: pd.DataFrame,
    tracking: bool | None,
    incident_dates: set[pd.Timestamp],
    signup: pd.Timestamp,
    d: int,
) -> _Values:
    covered = {day for day in incident_dates if day >= signup}
    days = d - len(covered) if tracking else np.nan
    observed = days > 0
    positive_mobile = activity.platform.eq("mobile") & ~activity.date.isin(covered)
    count = float(activity.loc[positive_mobile, "event_count"].sum()) if observed else np.nan
    return {
        "mobile_tracking_enabled": tracking if tracking is not None else np.nan,
        "mobile_tracking_missing": tracking is None,
        "mobile_incident_days": len(covered),
        "mobile_observable_days": days,
        "mobile_event_count": count,
        "mobile_events_per_observable_day": _ratio(count, days),
        "mobile_activity_missing": not observed,
    }


def _plan_features(catalogue: pd.DataFrame, plan: str | None, minimum: float) -> _Values:
    price = seats = np.nan
    tier: object = pd.NA
    has_version = plan is not None and plan in catalogue.index
    if has_version and plan is not None:
        known = catalogue.loc[[plan]].iloc[0]
        tier = known["tier"]
        price = known["price"] if pd.notna(known["price"]) else np.nan
        seats = known["seat_limit"] if pd.notna(known["seat_limit"]) else np.nan
    return {
        "plan_tier": tier,
        "plan_price": price,
        "plan_seat_limit": seats,
        "plan_price_vs_catalog_min": _ratio(price, minimum),
        "plan_version_missing": not has_version,
        "plan_catalog_min_missing": not minimum > 0,
    }


def _build_cutoff(
    keys: pd.DataFrame, cutoff: pd.Timestamp, loader: PITLoader, retry_days: int
) -> tuple[dict[int, _Values], list[ReadAudit]]:
    org_ids = keys.org_id.tolist()
    orgs, audit = loader.read("organizations", cutoff, org_ids=org_ids)
    audits = [audit]
    ordered = orgs.set_index("org_id").reindex(org_ids)
    if ordered.signup_ts.isna().any():
        raise ValueError("Feature organization is unavailable at its cutoff")
    signup = utc_series(ordered.signup_ts, midnight=True)
    ages = (cutoff - signup).dt.days
    if not ages.isin(ACTIVATION_DAYS).all():
        raise ValueError("Activation cutoff must equal signup plus 7 or 14 days")
    if "signup_ts" in keys and keys.signup_ts.tolist() != signup.tolist():
        raise ValueError("Population signup_ts must agree with the immutable PIT signup_ts")
    start = signup.min()

    scoped = {}
    for table in ("subscription_events", "user_events", "activity_daily", "onboarding_step_events"):
        lower = start if table in {"activity_daily", "onboarding_step_events"} else None
        scoped[table], audit = loader.read(table, cutoff, start=lower, org_ids=org_ids)
        audits.append(audit)
    plans, audit = loader.read("plans", cutoff)
    audits.append(audit)
    incidents, audit = loader.read("tracking_incidents", cutoff)
    audits.append(audit)

    standing = state_at(scoped["subscription_events"], cutoff, retry_days=retry_days)
    known_plans = standing.set_index("org_id").plan_id
    catalogue = plans.set_index("plan_id")
    minimum = catalogue.price.min()
    minimum = float(minimum) if pd.notna(minimum) else np.nan
    incident_dates = _incident_dates(incidents, start, cutoff)
    memberships = scoped["user_events"]
    roster = roster_at(memberships, cutoff)
    active = roster.loc[roster.active.eq(True)]
    activity = scoped["activity_daily"]
    activity = activity.loc[activity.event_count.gt(0)]
    steps = scoped["onboarding_step_events"]
    grouped = [
        (dict(tuple(source.groupby("org_id", sort=False, observed=True))), source.iloc[:0])
        for source in (activity, active, memberships, steps)
    ]
    angle = 2 * pi * (cutoff.day_of_year - 1) / (366 if cutoff.is_leap_year else 365)
    values = {}
    for position, org, d in zip(keys.index, org_ids, ages, strict=True):
        observed, active_members, staff, checklist = (
            indexed.get(org, empty) for indexed, empty in grouped
        )
        context = ordered.loc[org]
        registered = signup.loc[org]
        team_size = context.declared_team_size
        tracking = context.mobile_tracking_enabled
        values[position] = {
            **{name: context[name] for name in SIGNUP_CATEGORIES},
            "declared_team_size": team_size if pd.notna(team_size) else np.nan,
            "declared_team_size_missing": pd.isna(team_size),
            **_plan_features(catalogue, known_plans.get(org), minimum),
            **_activity_features(observed, registered, d),
            **_staff_features(observed, active_members, staff, d),
            **_checklist_features(checklist, registered, d),
            **_mobile_features(
                observed,
                bool(tracking) if pd.notna(tracking) else None,
                incident_dates,
                registered,
                d,
            ),
            "cutoff_day_of_year_sin": sin(angle),
            "cutoff_day_of_year_cos": cos(angle),
        }
    return values, audits


def build_features(
    population: pd.DataFrame,
    cutoffs: Iterable[object] | None,
    loader: PITLoader,
    *,
    retry_days: int = 7,
) -> pd.DataFrame:
    """Return ordered feature values, preserving the input row index and order.

    Supply cutoffs positionally or use population.cutoff_ts with None. The
    row_keys, read_audits and registry_digest attrs are separate metadata.
    Persist row_keys in a positional sidecar and use
    temporal_ml.feature_primitives.audit_records to serialize the audits.
    """
    if type(retry_days) is not int or retry_days < 1:
        raise ValueError("retry_days must be a positive integer")
    keys = feature_keys(population, cutoffs)
    if "signup_ts" in population:
        keys["signup_ts"] = utc_series(population.signup_ts.reset_index(drop=True), midnight=True)
    values: dict[int, _Values] = {}
    audits: list[ReadAudit] = []
    for cutoff, group in keys.groupby("cutoff_ts", sort=True):
        built, reads = _build_cutoff(group, cast(pd.Timestamp, cutoff), loader, retry_days)
        values.update(built)
        audits.extend(reads)
    result = pd.DataFrame(
        [values[position] for position in keys.index],
        columns=list(_DTYPES),
        index=population.index.copy(),
    ).astype(_DTYPES)
    result.attrs.update(
        row_keys=tuple(
            (org, cutoff.isoformat())
            for org, cutoff in keys[["org_id", "cutoff_ts"]].itertuples(index=False, name=None)
        ),
        read_audits=tuple(audits),
        registry_digest=registry_digest(),
    )
    return result


def _null_uniform(seed: int, name: str, org: str, cutoff: str | None = None) -> float:
    encoded = json.dumps((seed, name, org, cutoff), separators=(",", ":")).encode()
    key = int.from_bytes(hashlib.blake2b(encoded, digest_size=8).digest(), "big")
    return (key >> 11) / (1 << 53)


def build_diagnostic_nulls(population: pd.DataFrame, *, seed: int) -> pd.DataFrame:
    """Generate reproducible diagnostic features for research runs that request them."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Diagnostic seed must be a nonnegative integer")
    keys = feature_keys(population)
    names = _DIAGNOSTIC_NAMES
    return pd.DataFrame(
        [
            (
                _null_uniform(seed, names[0], str(org)),
                _null_uniform(seed, names[1], str(org), cutoff.isoformat()),
            )
            for org, cutoff in keys.itertuples(index=False, name=None)
        ],
        columns=list(names),
        index=population.index.copy(),
        dtype="float64",
    )
