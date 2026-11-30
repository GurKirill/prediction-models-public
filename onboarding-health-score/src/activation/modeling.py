"""Define which onboarding features the shared recipes receive and in what order."""

from collections.abc import Collection
from typing import Literal

from temporal_ml.preprocessing import Constraint, FeatureContract

from .population import ACTIVATION_DAYS
from .registry import (
    CHECKLIST_COUNT_FEATURE,
    MILESTONES,
    ROLES,
    VENUE_NORM_INPUTS,
    diagnostic_registry,
    registry,
    registry_digest,
)

Variant = Literal["production", "no_calendar", "no_tracking", "diagnostic"]

_CALENDAR = ("cutoff_day_of_year_sin", "cutoff_day_of_year_cos")
_TRACKING = ("mobile_tracking_enabled", "mobile_tracking_missing")
_SIGNED = ("recent_minus_earlier_events", "daily_event_trend", *_CALENDAR)
_ROLE_COUNTS = tuple(f"active_{r}_count" for r in ROLES)
_ROLE_FRACTIONS = tuple(f"active_{r}_fraction" for r in ROLES)
_ROLE_EVENTS = tuple(f"{r}_event_count" for r in ROLES)
_COMPLETED = tuple(f"{step}_completed" for step in MILESTONES)
_CENSORED = tuple(f"{step}_censored" for step in MILESTONES)
_DELAYS = tuple(f"days_to_{step}" for step in MILESTONES)
_WINDOWS = ("window_0_3_event_count", "window_3_7_event_count", "window_7_d_event_count")

_COUNTS = (
    "declared_team_size",
    "plan_seat_limit",
    "event_count",
    "active_days",
    "core_event_count",
    "core_active_days",
    "known_active_members",
    *_ROLE_COUNTS,
    "active_user_count",
    "active_user_days",
    "active_member_event_count",
    *_ROLE_EVENTS,
    "unknown_actor_event_count",
    "unknown_role_event_count",
    "area_breadth",
    CHECKLIST_COUNT_FEATURE,
    "earlier_event_count",
    "recent_event_count",
    *_WINDOWS,
    "mobile_incident_days",
    "mobile_observable_days",
    "mobile_event_count",
)
_BINARY = (
    "declared_team_size_missing",
    "plan_version_missing",
    "plan_catalog_min_missing",
    "last_activity_censored",
    "first_core_censored",
    "active_member_denom_zero",
    "unknown_actor_present",
    "unknown_role_present",
    "area_entropy_empty",
    *_COMPLETED,
    *_CENSORED,
    "last_third_denom_zero",
    "window_7_d_empty",
    *_TRACKING,
    "mobile_activity_missing",
)
# Each optional numeric has a more specific presence rule below.
_OPTIONAL = {
    "declared_team_size",
    "plan_price",
    "plan_seat_limit",
    "plan_price_vs_catalog_min",
    *_ROLE_FRACTIONS,
    "active_user_ratio",
    "events_per_active_member",
    "area_entropy",
    "last_third_event_share",
    _WINDOWS[2],
    "mobile_tracking_enabled",
    "mobile_observable_days",
    "mobile_event_count",
    "mobile_events_per_observable_day",
}


def _dependencies(d: int) -> list[Constraint]:
    rules = [
        Constraint("missing_flag", ("declared_team_size_missing", "declared_team_size")),
        Constraint("positive", ("declared_team_size",)),
        *(
            Constraint("missing_flag", ("plan_version_missing", n))
            for n in ("plan_tier", "plan_price", "plan_seat_limit")
        ),
        *(Constraint("positive", (n,)) for n in ("plan_price", "plan_seat_limit")),
        Constraint("le", ("plan_catalog_min_missing", "plan_version_missing")),
        Constraint("catalog_ratio", ("plan_price_vs_catalog_min", "plan_price")),
        Constraint("short_window", ("plan_catalog_min_missing", "plan_price_vs_catalog_min")),
        *(
            Constraint("scaled", pair, d)
            for pair in (
                ("events_per_day", "event_count"),
                ("core_events_per_day", "core_event_count"),
                ("active_day_rate", "active_days"),
                ("active_users_per_day", "active_user_days"),
            )
        ),
        *(
            Constraint("bounded", (n,), d)
            for n in (
                "active_days",
                "core_active_days",
                "days_since_last_activity",
                "days_to_first_core",
                *_DELAYS,
                "mobile_incident_days",
                "mobile_observable_days",
            )
        ),
        Constraint("positive", ("days_since_last_activity",)),
        *(
            Constraint("le", pair)
            for pair in (
                ("active_days", "event_count"),
                ("core_active_days", "core_event_count"),
                ("core_active_days", "active_days"),
                ("core_event_count", "event_count"),
                ("area_breadth", "event_count"),
                ("active_user_count", "known_active_members"),
                ("active_user_count", "active_user_days"),
                ("active_user_count", "active_member_event_count"),
                ("unknown_actor_event_count", "unknown_role_event_count"),
                ("mobile_event_count", "event_count"),
            )
        ),
        *(
            Constraint("zero_flag", (flag, value))
            for flag, value in (
                ("last_activity_censored", "event_count"),
                ("last_activity_censored", "active_days"),
                ("first_core_censored", "core_event_count"),
                ("first_core_censored", "core_active_days"),
                ("active_member_denom_zero", "known_active_members"),
                ("area_entropy_empty", "event_count"),
                ("area_entropy_empty", "area_breadth"),
                ("last_third_denom_zero", "event_count"),
            )
        ),
        Constraint("value_if_flag", ("last_activity_censored", "days_since_last_activity"), d),
        Constraint("value_if_flag", ("last_activity_censored", "daily_event_trend"), 0),
        Constraint("at_limit_flag", ("first_core_censored", "days_to_first_core"), d),
        Constraint("sum_eq", ("event_count", "earlier_event_count", "recent_event_count")),
        Constraint(
            "sum_eq", ("recent_event_count", "earlier_event_count", "recent_minus_earlier_events")
        ),
        Constraint("sum_constant", ("window_7_d_empty",), int(d == 7)),
        Constraint("absent" if d == 7 else "required", (_WINDOWS[2],)),
        Constraint("missing_flag", ("window_7_d_empty", _WINDOWS[2])),
        Constraint("sum_eq", ("event_count", *(_WINDOWS[:2] if d == 7 else _WINDOWS))),
        Constraint("sum_eq", ("earlier_event_count", *(_WINDOWS[:1] if d == 7 else _WINDOWS[:2]))),
        Constraint("sum_eq", ("recent_event_count", _WINDOWS[1] if d == 7 else _WINDOWS[2])),
        Constraint("missing_flag", ("last_third_denom_zero", "last_third_event_share")),
        Constraint("bounded", ("last_third_event_share",), 1),
        Constraint("sum_eq", ("known_active_members", *_ROLE_COUNTS)),
        Constraint("sum_eq", ("event_count", *_ROLE_EVENTS, "unknown_role_event_count")),
        *(
            Constraint("sum_le", ("event_count", n, "unknown_role_event_count"))
            for n in ("active_member_event_count", "active_user_days")
        ),
        Constraint("value_if_flag", ("active_member_denom_zero", "active_member_event_count"), 0),
        Constraint("same_positive", ("active_user_count", "active_member_event_count")),
        *(
            Constraint("ratio", (fraction, count, "known_active_members"))
            for fraction, count in zip(_ROLE_FRACTIONS, _ROLE_COUNTS, strict=True)
        ),
        Constraint("ratio", ("active_user_ratio", "active_user_count", "known_active_members")),
        Constraint(
            "ratio",
            ("events_per_active_member", "active_member_event_count", "known_active_members"),
        ),
        *(
            Constraint("positive_flag", (f"unknown_{kind}_present", f"unknown_{kind}_event_count"))
            for kind in ("actor", "role")
        ),
        Constraint("missing_flag", ("area_entropy_empty", "area_entropy")),
        Constraint("log_upper", ("area_entropy", "area_breadth")),
        Constraint("sum_eq", (CHECKLIST_COUNT_FEATURE, *_COMPLETED)),
        Constraint(
            "scaled", ("checklist_completion_fraction", CHECKLIST_COUNT_FEATURE), len(MILESTONES)
        ),
        Constraint("bounded", (CHECKLIST_COUNT_FEATURE,), len(MILESTONES)),
        *(Constraint("sum_constant", pair, 1) for pair in zip(_COMPLETED, _CENSORED, strict=True)),
        *(Constraint("age_short", pair, d) for pair in zip(_COMPLETED, _DELAYS, strict=True)),
        Constraint("missing_flag", ("mobile_tracking_missing", "mobile_tracking_enabled")),
        Constraint("window_value", ("mobile_observable_days", "mobile_tracking_enabled"), 1),
        Constraint("sum_constant", ("mobile_observable_days", "mobile_incident_days"), d),
        Constraint("not_positive_flag", ("mobile_activity_missing", "mobile_observable_days")),
        Constraint("missing_flag", ("mobile_activity_missing", "mobile_event_count")),
        Constraint(
            "ratio",
            ("mobile_events_per_observable_day", "mobile_event_count", "mobile_observable_days"),
        ),
        Constraint("unit_circle", _CALENDAR),
        *(Constraint("bounded", (f.name,), 1) for f in diagnostic_registry()),
    ]
    return rules


def activation_contract(
    d: int = 14,
    variant: Variant = "production",
    *,
    columns: Collection[str] | None = None,
) -> FeatureContract:
    """Return the local registry in source order, optionally restricted within its named variant."""
    if type(d) is not int or d not in ACTIVATION_DAYS:
        raise ValueError("Activation d must be 7 or 14 days")
    if variant not in ("production", "no_calendar", "no_tracking", "diagnostic"):
        raise ValueError("Unknown activation contract variant")
    definitions = registry() + (diagnostic_registry() if variant == "diagnostic" else ())
    excluded = {"no_calendar": _CALENDAR, "no_tracking": _TRACKING}.get(variant, ())
    available = tuple(f.name for f in definitions if f.name not in excluded)
    selected = set(available if columns is None else columns)
    if (
        not selected
        or not selected <= set(available)
        or (columns is not None and len(selected) != len(columns))
    ):
        raise ValueError("Expected a nonempty, duplicate-free subset of the variant registry")
    ordered = tuple(n for n in available if n in selected)
    categorical = tuple(f.name for f in definitions if f.dtype == "string" and f.name in selected)
    numeric = tuple(n for n in ordered if n not in categorical)
    group = VENUE_NORM_INPUTS["group"][0]
    required = [Constraint("required", (n,)) for n in numeric if n not in _OPTIONAL]
    rules = [rule for rule in _dependencies(d) if selected.issuperset(rule.columns)]
    return FeatureContract(
        project="activation",
        registry_digest=registry_digest(),
        columns=ordered,
        categorical=categorical,
        counts=tuple(n for n in numeric if n in _COUNTS),
        binary=tuple(n for n in numeric if n in _BINARY),
        signed=tuple(n for n in numeric if n in _SIGNED),
        nonnegative=tuple(n for n in numeric if n not in _SIGNED),
        venue_group=group if group in selected else None,
        venue_measures=tuple(
            n for n in VENUE_NORM_INPUTS["measures"] if group in selected and n in selected
        ),
        baseline={"checklist": CHECKLIST_COUNT_FEATURE}
        if CHECKLIST_COUNT_FEATURE in selected
        else {},
        constraints=tuple(required + rules),
        variant=f"{variant}:d{d}",
    )
