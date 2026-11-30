"""Build churn features using only data available at each scoring cutoff."""

import hashlib
import json

import numpy as np
import pandas as pd

from temporal_ml.feature_primitives import feature_keys
from temporal_ml.lifecycle import roster_at, state_at
from temporal_ml.pit import PITLoader, ReadAudit

from .registry import ROLES, WINDOWS, diagnostic_registry, registry, registry_digest


_CORE_EVENT = "attendance_recorded"
_SCOPED_TABLES = ("organizations", "subscription_events", "user_events", "activity_daily")
_DAY = pd.Timedelta(days=1)


def _counts(rows: pd.DataFrame, orgs: pd.Index, column: str = "event_count") -> pd.Series:
    return rows.groupby("org_id", sort=False)[column].sum().reindex(orgs, fill_value=0)


def _unique(rows: pd.DataFrame, orgs: pd.Index, column: str) -> pd.Series:
    return rows.groupby("org_id", sort=False)[column].nunique().reindex(orgs, fill_value=0)


def _divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator.div(denominator.where(denominator.gt(0)))


def _subscriptions(events, plans, orgs, cutoff, retry_days):
    standing = state_at(events, cutoff, retry_days=retry_days).set_index("org_id").reindex(orgs)
    catalogue = plans.set_index("plan_id")
    plan = standing.plan_id
    prices = plan.map(catalogue.price)
    min_price = catalogue.price.min()
    prior = (
        events.groupby(["org_id", "event_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=orgs, fill_value=0)
    )
    return {
        "plan_tier": plan.map(catalogue.tier),
        "plan_price": prices,
        "plan_seat_limit": plan.map(catalogue.seat_limit),
        "plan_price_vs_catalog_min": prices / min_price
        if pd.notna(min_price) and min_price > 0
        else np.nan,
        "plan_version_missing": ~plan.isin(catalogue.index),
        "subscription_tenure_days": (cutoff - standing.first_subscription_ts) / _DAY,
        "latest_activation_age_days": (cutoff - standing.latest_activation_ts) / _DAY,
        "days_to_next_billing": (standing.next_billing_ts - cutoff) / _DAY,
        "renewed_cycles": standing.renewed_cycles,
        "prior_autorenew_toggles": prior.get("autorenew_off", 0) + prior.get("autorenew_on", 0),
        "prior_payment_failures": prior.get("payment_failed", 0),
        "prior_payment_recoveries": prior.get("payment_recovered", 0),
        "prior_lapses": prior.get("lapsed", 0),
        "prior_reactivations": prior.get("reactivated", 0),
        "prior_plan_changes": prior.get("plan_changed", 0),
    }


def _staff(events, orgs, cutoff):
    roster = roster_at(events, cutoff)
    active = roster.loc[roster.active.eq(True)]
    present = _unique(roster, orgs, "user_id")
    known_active = _unique(active, orgs, "user_id")
    role_counts = (
        active.groupby(["org_id", "role"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=orgs, columns=list(ROLES), fill_value=0)
    )

    # Replay each visible role transition within a membership, as the roster helper does.
    ordered = events.sort_values(["event_ts", "event_id"])
    identities = ["org_id", "user_id"]
    deactivated = ordered.event_type.eq("deactivated")
    last_role = (
        ordered.role_after.mask(deactivated)
        .groupby([ordered.org_id, ordered.user_id], sort=False)
        .ffill()
    )
    previous_role = (
        ordered.assign(last_role=last_role).groupby(identities, sort=False).last_role.shift()
    )
    departures = ordered.loc[deactivated & previous_role.eq("owner")]
    latest_departure = roster.groupby("org_id").last_owner_departure_ts.max().reindex(orgs)
    values = {
        "known_members": present,
        "known_active_members": known_active,
        "active_member_denom_zero": known_active.eq(0),
        "known_members_active_fraction": _divide(known_active, present),
        "owner_departures": departures.groupby("org_id").size().reindex(orgs, fill_value=0),
        "days_since_owner_departure": (cutoff - latest_departure) / _DAY,
        "owner_departure_seen": latest_departure.notna(),
    }
    for role in ROLES:
        values[f"active_{role}_count"] = role_counts[role]
        values[f"active_{role}_fraction"] = _divide(role_counts[role], known_active)
    return values, active


def _attribute_activity(activity, user_events, active_members):
    """Find the role at the start of each day using changes known at cutoff C."""
    identities = ["org_id", "user_id"]
    activity = activity.loc[activity.event_count.gt(0)].copy()
    activity["is_current_member"] = pd.MultiIndex.from_frame(activity[identities]).isin(
        pd.MultiIndex.from_frame(active_members[identities])
    )
    if activity.empty or user_events.empty:
        return activity.assign(actor_known=False, active_role=pd.NA)

    # Every active transition carries a role; a visible deactivation carries no active role.
    timeline = user_events[[*identities, "event_ts", "event_id"]].assign(
        actor_known=True,
        active_role=user_events.role_after.mask(user_events.event_type.eq("deactivated")),
    )
    # PIT accepts UTC datetimes from different warehouse storage precisions.
    utc_ns = "datetime64[ns, UTC]"
    timeline["event_ts"] = timeline.event_ts.astype(utc_ns)
    activity["date"] = activity.date.astype(utc_ns)
    matched = pd.merge_asof(
        activity.sort_values("date"),
        timeline.sort_values(["event_ts", "event_id"]),
        left_on="date",
        right_on="event_ts",
        by=identities,
        direction="backward",
    )
    return matched.assign(actor_known=matched.actor_known.eq(True))


def _recency_and_lifetime(activity, orgs, signup, cutoff):
    days_observed = (cutoff - signup) / _DAY
    values = {}
    kinds = {
        "any": activity,
        "core": activity.loc[activity.event_type.eq(_CORE_EVENT)],
        "owner": activity.loc[activity.active_role.eq("owner")],
    }
    for kind, rows in kinds.items():
        latest = rows.groupby("org_id", sort=False).date.max().reindex(orgs)
        values[f"days_since_{kind}_activity"] = ((cutoff - latest) / _DAY).fillna(days_observed)
        values[f"{kind}_activity_recency_censored"] = latest.isna()

    week = ((activity.date - activity.org_id.map(signup)).dt.days // 7).rename("week")
    weekly_counts = activity.groupby(["org_id", week], sort=False).event_count.sum()
    active_days = _unique(activity, orgs, "date")
    values.update(
        lifetime_events=_counts(activity, orgs),
        lifetime_active_days=active_days,
        lifetime_active_day_share=_divide(active_days, days_observed),
        lifetime_peak_signup_week_events=weekly_counts.groupby(level=0)
        .max()
        .reindex(orgs, fill_value=0),
    )
    return values


def _window_activity(activity, orgs, cutoff, age, active_members):
    values = {f"short_history_{days}d": ~age.ge(days) for days in (7, 28, 30, 60, 90, 180)}
    for days in WINDOWS:
        recent = activity.loc[activity.date.ge(cutoff - days * _DAY)]
        available = age.ge(days)
        active_days = _unique(recent, orgs, "date")
        member_activity = recent.loc[recent.is_current_member]
        member_events = _counts(member_activity, orgs)
        engaged_members = _unique(member_activity, orgs, "user_id")
        values.update(
            {
                f"events_{days}d": _counts(recent, orgs).where(available),
                f"active_days_{days}d": active_days.where(available),
                f"active_day_rate_{days}d": (active_days / days).where(available),
                f"active_member_events_{days}d": member_events.where(available),
                f"events_per_active_member_{days}d": _divide(member_events, active_members).where(
                    available
                ),
                f"active_member_fraction_{days}d": _divide(engaged_members, active_members).where(
                    available
                ),
            }
        )
    return values


def _area_counts(rows, orgs):
    return (
        rows.groupby(["org_id", "feature_area"], sort=False)
        .event_count.sum()
        .unstack(fill_value=0)
        .reindex(orgs, fill_value=0)
    )


def _change_and_areas(activity, recent, orgs, cutoff, age):
    start_30 = cutoff - 30 * _DAY
    previous = activity.loc[activity.date.ge(cutoff - 60 * _DAY) & activity.date.lt(start_30)]
    previous_events = _counts(previous, orgs)
    recent_events = _counts(recent, orgs)
    areas = _area_counts(recent, orgs)
    previous_areas, now_areas = _area_counts(previous, orgs).align(
        areas, join="outer", axis=1, fill_value=0
    )
    probability = areas.div(recent_events.where(recent_events.gt(0)), axis=0)
    positive = probability.where(probability.gt(0))
    entropy = -(positive * np.log(positive)).sum(axis=1, min_count=1)

    last_28 = recent.loc[recent.date.ge(cutoff - 28 * _DAY)]
    week = ((28 - (cutoff - last_28.date).dt.days) // 7).rename("week")
    totals = (
        last_28.groupby(["org_id", week], sort=False)
        .event_count.sum()
        .unstack(fill_value=0)
        .reindex(index=orgs, columns=[0, 1, 2, 3], fill_value=0)
    )
    mean = totals.mean(axis=1)
    # Least-squares slope for week indices 0, 1, 2, 3, oldest to newest.
    weekly_slope = totals.dot(np.array([-1.5, -0.5, 0.5, 1.5])) / 5
    available_28, available_30, available_60 = age.ge(28), age.ge(30), age.ge(60)
    return {
        "previous_events_30d": previous_events.where(available_60),
        "event_change_30d": _divide(recent_events - previous_events, previous_events).where(
            available_60
        ),
        "event_change_denom_zero_30d": previous_events.eq(0).where(available_60),
        "weekly_event_slope_28d": weekly_slope.where(available_28),
        "weekly_event_cv_28d": _divide(totals.std(axis=1, ddof=0), mean).where(available_28),
        "weekly_event_cv_zero_mean_28d": mean.eq(0).where(available_28),
        "area_breadth_30d": areas.gt(0).sum(axis=1).where(available_30),
        "area_entropy_30d": entropy.where(available_30),
        "area_entropy_empty_30d": recent_events.eq(0).where(available_30),
        "lost_areas_30d": (previous_areas.gt(0) & now_areas.eq(0)).sum(axis=1).where(available_60),
    }


def _event_ratios(recent, orgs, available):
    counts = (
        recent.groupby(["org_id", "event_type"])
        .event_count.sum()
        .unstack(fill_value=0)
        .reindex(
            index=orgs,
            columns=["booking_cancelled", "booking_received", "no_show_marked", _CORE_EVENT],
            fill_value=0,
        )
    )
    values = {}
    for name, numerator, denominator in (
        ("booking_cancellation", "booking_cancelled", "booking_received"),
        ("no_show", "no_show_marked", _CORE_EVENT),
    ):
        ratio = _divide(counts[numerator], counts[denominator])
        values[f"{name}_rate_30d"] = ratio.where(available)
        values[f"{name}_denom_zero_30d"] = counts[denominator].eq(0).where(available)
        values[f"{name}_above_one_30d"] = ratio.gt(1).where(available)
    return values


def _mobile_overlap_days(incidents, cutoff):
    """Measure the union of announced mobile incident time over the trailing 30 days."""
    start = cutoff - 30 * _DAY
    mobile = incidents.loc[incidents.platform.eq("mobile")].sort_values("start_ts")
    overlap = pd.Timedelta(0)
    previous_end = start
    for incident in mobile.itertuples(index=False):
        left = max(start, previous_end, incident.start_ts)
        right = cutoff if pd.isna(incident.end_ts) else min(cutoff, incident.end_ts)
        if left < right:
            overlap += right - left
            previous_end = right
    return overlap / _DAY


def _availability(organizations, recent, incidents, orgs, cutoff, age):
    mobile = organizations.mobile_tracking_enabled.astype("Float64")
    full_window = age.ge(30)
    incident_days = _mobile_overlap_days(incidents, cutoff)
    unknown_actors = _counts(recent.loc[~recent.actor_known], orgs)
    unknown_roles = _counts(recent.loc[recent.active_role.isna()], orgs)
    return {
        "unknown_actor_events_30d": unknown_actors.where(full_window),
        "unknown_actor_present_30d": unknown_actors.gt(0).where(full_window),
        "unknown_role_events_30d": unknown_roles.where(full_window),
        "unknown_role_present_30d": unknown_roles.gt(0).where(full_window),
        "mobile_tracking_enabled": mobile,
        "mobile_tracking_missing": mobile.isna(),
        "mobile_incident_days_30d": pd.Series(incident_days, index=orgs).where(full_window),
        "mobile_incident_exposed_30d": (mobile * (incident_days > 0)).where(full_window),
    }


def _build_cutoff(keys, cutoff, loader, retry_days) -> tuple[pd.DataFrame, list[ReadAudit]]:
    orgs = pd.Index(keys.org_id, name="org_id")
    sources: dict[str, pd.DataFrame] = {}
    audits: list[ReadAudit] = []
    for table in (*_SCOPED_TABLES, "plans", "tracking_incidents"):
        org_ids = orgs.tolist() if table in _SCOPED_TABLES else None
        sources[table], audit = loader.read(table, cutoff, org_ids=org_ids)
        audits.append(audit)

    signup = sources["organizations"].set_index("org_id").reindex(orgs)
    if signup.signup_ts.isna().any():
        raise ValueError("Feature population includes an organization unavailable at its cutoff")
    values = {
        name: signup[name] for name in ("venue_type", "discipline", "region", "acquisition_channel")
    }
    values.update(
        signup_age_days=(cutoff - signup.signup_ts) / _DAY,
        declared_team_size=signup.declared_team_size.astype("Float64"),
        declared_team_size_missing=signup.declared_team_size.isna(),
    )
    lifecycle = _subscriptions(
        sources["subscription_events"], sources["plans"], orgs, cutoff, retry_days
    )
    age = lifecycle["latest_activation_age_days"]
    staff, active_members = _staff(sources["user_events"], orgs, cutoff)
    activity = _attribute_activity(
        sources["activity_daily"], sources["user_events"], active_members
    )
    recent = activity.loc[activity.date.ge(cutoff - 30 * _DAY)]
    angle = 2 * np.pi * (cutoff.month - 1) / 12

    values.update(lifecycle)
    values.update(staff)
    values.update(_recency_and_lifetime(activity, orgs, signup.signup_ts, cutoff))
    values.update(_window_activity(activity, orgs, cutoff, age, staff["known_active_members"]))
    values.update(_change_and_areas(activity, recent, orgs, cutoff, age))
    values.update(_event_ratios(recent, orgs, age.ge(30)))
    values.update(_availability(signup, recent, sources["tracking_incidents"], orgs, cutoff, age))
    values.update(cutoff_month_sin=np.sin(angle), cutoff_month_cos=np.cos(angle))
    result = pd.DataFrame(values, index=orgs)
    result.index = keys.index
    return result, audits


def build_features(
    population: pd.DataFrame,
    cutoffs,
    loader: PITLoader,
    *,
    retry_days: int = 7,
) -> pd.DataFrame:
    """Build ordered model inputs. Row keys and actual PIT audits live in attrs.

    Cutoffs are positional, or None to use the population's cutoff_ts. The input
    index and row order survive even when index labels repeat. A later execution
    date has no role in feature availability.
    """
    if type(retry_days) is not int or retry_days < 1:
        raise ValueError("retry_days must be a positive integer")
    keys = feature_keys(population, cutoffs)
    definitions = registry()
    dtypes = {item.name: item.dtype for item in definitions}
    parts, audits = [], []
    for cutoff, group in keys.groupby("cutoff_ts", sort=True):
        built, reads = _build_cutoff(group, cutoff, loader, retry_days)
        parts.append(built)
        audits.extend(reads)
    if parts:
        values = pd.concat(parts).reindex(keys.index)
        result = values[list(dtypes)].astype(dtypes)
    else:
        result = pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in dtypes.items()})
    result.index = population.index.copy()
    result.attrs.update(
        row_keys=tuple(
            (org, at.isoformat()) for org, at in keys.itertuples(index=False, name=None)
        ),
        read_audits=tuple(audits),
        registry_digest=registry_digest(),
    )
    return result


def _null_uniform(seed: int, name: str, org, cutoff: str | None = None) -> float:
    key = json.dumps((seed, name, org, cutoff), separators=(",", ":")).encode()
    value = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
    return (value >> 11) / (1 << 53)


def build_diagnostic_nulls(population: pd.DataFrame, *, seed: int) -> pd.DataFrame:
    """Generate reproducible diagnostic noise keyed by row."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Diagnostic seed must be a nonnegative integer")
    keys = feature_keys(population)
    names = [item.name for item in diagnostic_registry()]
    rows = [
        (
            _null_uniform(seed, names[0], str(org)),
            _null_uniform(seed, names[1], str(org), at.isoformat()),
        )
        for org, at in keys.itertuples(index=False, name=None)
    ]
    return pd.DataFrame(rows, columns=names, index=population.index, dtype="float64")
