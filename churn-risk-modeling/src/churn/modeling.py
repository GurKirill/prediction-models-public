"""Define the feature order and preprocessing rules used by churn models."""

from typing import Literal

from temporal_ml.preprocessing import Constraint, FeatureContract

from .registry import (
    BASELINE_ROLES,
    ROLES,
    VENUE_NORM_INPUTS,
    WINDOWS,
    diagnostic_registry,
    registry,
    registry_digest,
)

Variant = Literal["production", "no_calendar", "no_availability", "diagnostic"]


def churn_contract(variant: Variant = "production") -> FeatureContract:
    if variant not in ("production", "no_calendar", "no_availability", "diagnostic"):
        raise ValueError("Unknown churn feature subset")
    exclude = {"no_calendar": "calendar", "no_availability": "availability"}.get(variant)
    definitions = tuple(f for f in registry() if f.family != exclude)
    if variant == "diagnostic":
        definitions += diagnostic_registry()
    columns = tuple(f.name for f in definitions)
    cat = tuple(f.name for f in definitions if f.dtype == "string")
    counts = {
        "declared_team_size",
        "plan_seat_limit",
        "renewed_cycles",
        "prior_autorenew_toggles",
        "prior_payment_failures",
        "prior_payment_recoveries",
        "prior_lapses",
        "prior_reactivations",
        "prior_plan_changes",
        "previous_events_30d",
        "area_breadth_30d",
        "lost_areas_30d",
        "known_members",
        "known_active_members",
        "owner_departures",
        "lifetime_events",
        "lifetime_active_days",
        "lifetime_peak_signup_week_events",
        "unknown_actor_events_30d",
        "unknown_role_events_30d",
    }
    binary = {
        "declared_team_size_missing",
        "plan_version_missing",
        "event_change_denom_zero_30d",
        "weekly_event_cv_zero_mean_28d",
        "area_entropy_empty_30d",
        "active_member_denom_zero",
        "owner_departure_seen",
        "unknown_actor_present_30d",
        "unknown_role_present_30d",
        "mobile_tracking_enabled",
        "mobile_tracking_missing",
        "mobile_incident_exposed_30d",
    }
    signed = {
        "days_to_next_billing",
        "event_change_30d",
        "weekly_event_slope_28d",
        "cutoff_month_sin",
        "cutoff_month_cos",
    }
    rules = [
        Constraint("missing_flag", ("declared_team_size_missing", "declared_team_size")),
        Constraint("missing_flag", ("mobile_tracking_missing", "mobile_tracking_enabled")),
        Constraint("le", ("known_active_members", "known_members")),
        Constraint("zero_flag", ("active_member_denom_zero", "known_active_members")),
        Constraint("positive_flag", ("owner_departure_seen", "owner_departures")),
        Constraint(
            "ratio", ("known_members_active_fraction", "known_active_members", "known_members")
        ),
        Constraint(
            "ratio", ("lifetime_active_day_share", "lifetime_active_days", "signup_age_days")
        ),
        Constraint("le", ("lifetime_active_days", "lifetime_events")),
        Constraint("le", ("lifetime_peak_signup_week_events", "lifetime_events")),
        Constraint("bounded", ("area_breadth_30d",), 7),
        Constraint("bounded", ("mobile_incident_days_30d",), 30),
        Constraint("zero_flag", ("event_change_denom_zero_30d", "previous_events_30d")),
        Constraint("missing_flag", ("event_change_denom_zero_30d", "event_change_30d")),
        Constraint("missing_flag", ("weekly_event_cv_zero_mean_28d", "weekly_event_cv_28d")),
        Constraint("missing_flag", ("area_entropy_empty_30d", "area_entropy_30d")),
        Constraint("unit_circle", ("cutoff_month_sin", "cutoff_month_cos")),
        Constraint("sum_le", ("known_active_members", *(f"active_{role}_count" for role in ROLES))),
    ]
    rules.extend(
        [
            Constraint("le", ("latest_activation_age_days", "subscription_tenure_days")),
            Constraint("le", ("subscription_tenure_days", "signup_age_days")),
            Constraint("le", ("days_since_any_activity", "days_since_core_activity")),
            Constraint("le", ("days_since_any_activity", "days_since_owner_activity")),
            Constraint("le", ("any_activity_recency_censored", "core_activity_recency_censored")),
            Constraint("le", ("any_activity_recency_censored", "owner_activity_recency_censored")),
            Constraint("le", ("unknown_actor_events_30d", "unknown_role_events_30d")),
            Constraint("le", ("unknown_role_events_30d", "events_30d")),
            Constraint("le", ("area_breadth_30d", "events_30d")),
            Constraint("zero_flag", ("area_entropy_empty_30d", "events_30d")),
            Constraint("present_flag", ("owner_departure_seen", "days_since_owner_departure")),
            Constraint(
                "relative_change", ("event_change_30d", "events_30d", "previous_events_30d")
            ),
            Constraint(
                "incident",
                (
                    "mobile_incident_exposed_30d",
                    "mobile_tracking_enabled",
                    "mobile_incident_days_30d",
                ),
            ),
            Constraint("missing_flag", ("plan_version_missing", "plan_price")),
            Constraint("missing_flag", ("plan_version_missing", "plan_seat_limit")),
            Constraint("missing_flag", ("plan_version_missing", "plan_tier")),
            Constraint("catalog_ratio", ("plan_price_vs_catalog_min", "plan_price")),
            Constraint("positive", ("plan_price",)),
            Constraint("positive", ("plan_seat_limit",)),
        ]
    )
    required = {
        "signup_age_days",
        "declared_team_size_missing",
        "plan_version_missing",
        "prior_autorenew_toggles",
        "prior_payment_failures",
        "prior_payment_recoveries",
        "prior_lapses",
        "prior_reactivations",
        "prior_plan_changes",
        "known_members",
        "known_active_members",
        "active_member_denom_zero",
        "owner_departures",
        "owner_departure_seen",
        "lifetime_events",
        "lifetime_active_days",
        "lifetime_peak_signup_week_events",
        "mobile_tracking_missing",
        "cutoff_month_sin",
        "cutoff_month_cos",
        *(f"active_{r}_count" for r in ROLES),
    }
    for kind in ("any", "core", "owner"):
        flag = f"{kind}_activity_recency_censored"
        binary.add(flag)
        required.update((flag, f"days_since_{kind}_activity"))
        rules.append(Constraint("le", (f"days_since_{kind}_activity", "signup_age_days")))
        rules.append(
            Constraint("equal_if_flag", (flag, f"days_since_{kind}_activity", "signup_age_days"))
        )
    for days in (7, 28, 30, 60, 90, 180):
        binary.add(f"short_history_{days}d")
        rules.append(
            Constraint("age_short", (f"short_history_{days}d", "latest_activation_age_days"), days)
        )
    for days in WINDOWS:
        names = [f"{stem}_{days}d" for stem in ("events", "active_days", "active_member_events")]
        counts.update(names)
        events, active, member = names
        rate, per, fraction = [
            f"{stem}_{days}d"
            for stem in ("active_day_rate", "events_per_active_member", "active_member_fraction")
        ]
        for n in (*names, rate):
            rules.append(Constraint("window_value", (n, "latest_activation_age_days"), days))
        for n in (per, fraction):
            rules.append(
                Constraint(
                    "window_denominator",
                    (n, "latest_activation_age_days", "known_active_members"),
                    days,
                )
            )
        rules.extend(
            [
                Constraint("le", (member, events)),
                Constraint("le", (active, events)),
                Constraint("bounded", (active,), days),
                Constraint("bounded", (rate,), 1),
                Constraint("scaled", (rate, active), days),
                Constraint("bounded", (fraction,), 1),
                Constraint("ratio", (per, member, "known_active_members")),
            ]
        )
    for early, late in zip(WINDOWS[:-1], WINDOWS[1:], strict=True):
        for stem in ("events", "active_days", "active_member_events"):
            rules.append(Constraint("le", (f"{stem}_{early}d", f"{stem}_{late}d")))
    for days, group in {
        28: ("weekly_event_slope_28d", "weekly_event_cv_28d", "weekly_event_cv_zero_mean_28d"),
        30: (
            "area_breadth_30d",
            "area_entropy_30d",
            "area_entropy_empty_30d",
            "unknown_actor_events_30d",
            "unknown_actor_present_30d",
            "unknown_role_events_30d",
            "unknown_role_present_30d",
            "mobile_incident_days_30d",
            "mobile_incident_exposed_30d",
            *(
                f"{prefix}_{suffix}_30d"
                for prefix in ("booking_cancellation", "no_show")
                for suffix in ("rate", "denom_zero", "above_one")
            ),
        ),
        60: (
            "previous_events_30d",
            "event_change_30d",
            "event_change_denom_zero_30d",
            "lost_areas_30d",
        ),
    }.items():
        optional = {
            "weekly_event_cv_28d",
            "area_entropy_30d",
            "mobile_incident_exposed_30d",
            "booking_cancellation_rate_30d",
            "no_show_rate_30d",
            "event_change_30d",
        }
        for n in group:
            relation: Literal["window_optional", "window_value"] = (
                "window_optional" if n in optional else "window_value"
            )
            rules.append(Constraint(relation, (n, "latest_activation_age_days"), days))
    rules.extend(Constraint("required", (n,)) for n in sorted(required))
    for role in ROLES:
        n = f"active_{role}_count"
        counts.add(n)
        rules.append(Constraint("ratio", (f"active_{role}_fraction", n, "known_active_members")))
    for who in ("actor", "role"):
        rules.append(
            Constraint("positive_flag", (f"unknown_{who}_present_30d", f"unknown_{who}_events_30d"))
        )
    for prefix in ("booking_cancellation", "no_show"):
        flag = f"{prefix}_denom_zero_30d"
        above = f"{prefix}_above_one_30d"
        binary.update((flag, above))
        rules.extend(
            [
                Constraint("above_one", (above, f"{prefix}_rate_30d")),
                Constraint("missing_flag", (flag, f"{prefix}_rate_30d")),
            ]
        )

    def ordered(names):
        return tuple(n for n in columns if n in names)

    return FeatureContract(
        project="churn",
        registry_digest=registry_digest(),
        columns=columns,
        categorical=cat,
        counts=ordered(counts),
        binary=ordered(binary),
        signed=ordered(signed),
        nonnegative=ordered(set(columns) - set(cat) - signed),
        baseline=dict(BASELINE_ROLES),
        venue_group=VENUE_NORM_INPUTS["group"][0],
        venue_measures=VENUE_NORM_INPUTS["measures"],
        constraints=tuple(r for r in rules if set(r.columns) <= set(columns)),
        variant=variant,
    )
