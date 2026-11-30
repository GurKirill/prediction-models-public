"""Ordered onboarding feature schema and separate diagnostic definitions."""

import hashlib
import json
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Literal

ROLES = ("owner", "manager", "instructor", "front_desk")
MILESTONES = ("studio_configured", "first_timetable", "first_booking", "first_attendance")
SIGNUP_CATEGORIES = ("venue_type", "discipline", "region", "acquisition_channel")
CHECKLIST_COUNT_FEATURE = "checklist_count"
VENUE_NORM_INPUTS = MappingProxyType(
    {
        "group": ("venue_type",),
        "measures": ("events_per_day", "active_day_rate", "core_events_per_day", "area_breadth"),
    }
)
CATEGORY_POLICY = (
    "Preserve the source string and pandas.NA. Fit a vocabulary only on training rows. "
    "Map unseen nonmissing strings and missing inputs to distinct fitted buckets."
)
VENUE_NORM_FALLBACK = "Use the pooled frozen training reference for missing or unseen venues."

_DTYPE = Literal["float64", "string"]
_SIGNUP = ("organizations",)
_ACTIVITY = ("organizations", "activity_daily")
_ROSTER = ("user_events",)
_ATTRIBUTION = (*_ACTIVITY, "user_events")
_STEPS = ("organizations", "onboarding_step_events")
_PLAN = ("subscription_events", "plans")
_INCIDENTS = ("organizations", "tracking_incidents")
_TIME_COLUMNS = {
    "organizations": ("signup_ts",),
    "activity_daily": ("date", "ingested_ts"),
    "user_events": ("event_ts", "ingested_ts"),
    "onboarding_step_events": ("completed_ts", "ingested_ts"),
    "subscription_events": ("event_ts", "ingested_ts"),
    "plans": ("valid_from", "valid_to", "known_ts"),
    "tracking_incidents": (
        "start_ts",
        "end_ts",
        "announced_ts",
        "known_ts",
        "resolution_announced_ts",
    ),
}
_OBSERVATION = "[signup, cutoff)"
_DEFINED = "Defined for every input row."
_COUNT = "Zero when no matching positive activity is known."
_NO_ROSTER = "NaN when there are zero known active members at cutoff."


@dataclass(frozen=True)
class FeatureDefinition:
    name: str
    dtype: _DTYPE
    family: str
    source_tables: tuple[str, ...]
    time_columns: tuple[tuple[str, str], ...]
    window: str
    missing: str
    role: Literal["production", "diagnostic"] = "production"


def _define(
    family: str,
    tables: tuple[str, ...],
    window: str,
    columns: dict[str, str],
    *,
    dtype: _DTYPE = "float64",
) -> tuple[FeatureDefinition, ...]:
    times = tuple((table, column) for table in tables for column in _TIME_COLUMNS[table])
    return tuple(
        FeatureDefinition(
            name, dtype, family, tables, times or (("row_metadata", "cutoff_ts"),), window, missing
        )
        for name, missing in columns.items()
    )


_REGISTRY = (
    *_define(
        "signup",
        _SIGNUP,
        "at signup",
        dict.fromkeys(SIGNUP_CATEGORIES, CATEGORY_POLICY),
        dtype="string",
    ),
    *_define(
        "signup",
        _SIGNUP,
        "at signup",
        {
            "declared_team_size": "NaN when the team size was not declared.",
            "declared_team_size_missing": "One when the declared team size is missing.",
        },
    ),
    *_define(
        "plan",
        _PLAN,
        "effective and known immediately before cutoff",
        {"plan_tier": CATEGORY_POLICY},
        dtype="string",
    ),
    *_define(
        "plan",
        _PLAN,
        "effective and known immediately before cutoff",
        {
            "plan_price": "NaN without a known applicable plan price.",
            "plan_seat_limit": "NaN without a known applicable seat limit.",
            "plan_price_vs_catalog_min": "NaN with unknown plan price or no positive catalogue minimum.",
            "plan_version_missing": "One when no effective version for the known plan is available.",
            "plan_catalog_min_missing": "One when the catalogue minimum is unknown or nonpositive.",
        },
    ),
    *_define(
        "activity",
        _ACTIVITY,
        _OBSERVATION,
        {
            **dict.fromkeys(
                ("event_count", "active_days", "active_day_rate", "events_per_day"), _COUNT
            ),
            "days_since_last_activity": "Censored at d days if there is no known positive activity.",
            "last_activity_censored": "One when there is no known positive activity.",
        },
    ),
    *_define(
        "core",
        _ACTIVITY,
        _OBSERVATION,
        {
            **dict.fromkeys(
                ("core_event_count", "core_active_days", "core_events_per_day"), _COUNT
            ),
            "days_to_first_core": "Censored at d days if there is no positive attendance record.",
            "first_core_censored": "One when there is no positive attendance record.",
        },
    ),
    *_define(
        "roster",
        _ROSTER,
        "known active immediately before cutoff",
        {
            "known_active_members": "Zero when there are no known active members.",
            "active_member_denom_zero": "One when there are no known active members.",
            **{
                f"active_{role}_count": "Zero when no known active member has this role."
                for role in ROLES
            },
            **{f"active_{role}_fraction": _NO_ROSTER for role in ROLES},
        },
    ),
    *_define(
        "staff_activity",
        _ATTRIBUTION,
        f"{_OBSERVATION} using roles at occurrence as known by cutoff",
        {
            "active_user_count": "Zero when no currently active member had known active use.",
            "active_user_ratio": _NO_ROSTER,
            "active_user_days": "Zero when no actor active at occurrence had known positive use.",
            "active_users_per_day": "Zero when no actor active at occurrence had known positive use.",
            "active_member_event_count": "Zero when no currently active member had known active use.",
            "events_per_active_member": _NO_ROSTER,
            **{f"{role}_event_count": _COUNT for role in ROLES},
            "unknown_actor_event_count": _COUNT,
            "unknown_actor_present": "One when positive use predates known membership.",
            "unknown_role_event_count": _COUNT,
            "unknown_role_present": "One when positive use has no known active role at occurrence.",
        },
    ),
    *_define(
        "areas",
        _ACTIVITY,
        _OBSERVATION,
        {
            "area_breadth": "Zero when no feature area has known positive use.",
            "area_entropy": "NaN when no feature area has known positive use.",
            "area_entropy_empty": "One when no feature area has known positive use.",
        },
    ),
    *_define(
        "checklist",
        _STEPS,
        _OBSERVATION,
        {
            **{f"{step}_completed": "Zero when completion is unavailable." for step in MILESTONES},
            CHECKLIST_COUNT_FEATURE: "Zero when no named step completion is available.",
            "checklist_completion_fraction": "Zero when no named step completion is available.",
            **{
                f"days_to_{step}": "Censored at d days if completion is unavailable."
                for step in MILESTONES
            },
            **{f"{step}_censored": "One when completion is unavailable." for step in MILESTONES},
        },
    ),
    *_define(
        "change",
        _ACTIVITY,
        "signup age [0, floor(d/2)) and [floor(d/2), d)",
        dict.fromkeys(
            ("earlier_event_count", "recent_event_count", "recent_minus_earlier_events"), _COUNT
        ),
    ),
    *_define(
        "change",
        _ACTIVITY,
        "signup age [d-ceil(d/3), d), compared with [0,d)",
        {
            "last_third_event_share": "NaN when total known activity is zero.",
            "last_third_denom_zero": "One when total known activity is zero.",
        },
    ),
    *_define(
        "change",
        _ACTIVITY,
        "daily OLS slope over signup ages [0,d)",
        {"daily_event_trend": "Zero for a constant daily event count, including an empty history."},
    ),
    *_define("subwindows", _ACTIVITY, "signup age [0,3)", {"window_0_3_event_count": _COUNT}),
    *_define("subwindows", _ACTIVITY, "signup age [3,7)", {"window_3_7_event_count": _COUNT}),
    *_define(
        "subwindows",
        _ACTIVITY,
        "signup age [7,d)",
        {
            "window_7_d_event_count": "NaN at d=7. Zero if d=14 and no positive use is known.",
            "window_7_d_empty": "One when d=7 and the interval has no observation days.",
        },
    ),
    *_define(
        "mobile",
        _SIGNUP,
        "at signup",
        {
            "mobile_tracking_enabled": "NaN when the signup tracking setting is unknown.",
            "mobile_tracking_missing": "One when the signup tracking setting is unknown.",
        },
    ),
    *_define(
        "mobile",
        _INCIDENTS,
        f"{_OBSERVATION} over the union of UTC dates touched by known mobile outages",
        {
            "mobile_incident_days": "Zero when no announced mobile outage overlaps.",
            "mobile_observable_days": "NaN when signup tracking is off or unknown.",
        },
    ),
    *_define(
        "mobile",
        (*_INCIDENTS, "activity_daily"),
        f"{_OBSERVATION} on days without known mobile incident coverage",
        {
            "mobile_event_count": "NaN without tracking or observable days. Zero for observed absence.",
            "mobile_events_per_observable_day": "NaN without tracking or observable days.",
            "mobile_activity_missing": "One when signup tracking is off, unknown or all days are covered.",
        },
    ),
    *_define(
        "calendar",
        (),
        "cutoff day of year, scaled by length of UTC calendar year",
        dict.fromkeys(("cutoff_day_of_year_sin", "cutoff_day_of_year_cos"), _DEFINED),
    ),
)

_DIAGNOSTICS = (
    FeatureDefinition(
        "null_org",
        "float64",
        "planted_null",
        (),
        (),
        "seed and stable row org key",
        _DEFINED,
        "diagnostic",
    ),
    FeatureDefinition(
        "null_org_time",
        "float64",
        "planted_null",
        (),
        (("row_metadata", "cutoff_ts"),),
        "seed, stable row org key and cutoff",
        _DEFINED,
        "diagnostic",
    ),
)


def registry() -> tuple[FeatureDefinition, ...]:
    """Return deployable feature definitions in column order."""
    return _REGISTRY


def diagnostic_registry() -> tuple[FeatureDefinition, ...]:
    """Return the diagnostic controls, which aren't model inputs."""
    return _DIAGNOSTICS


def numeric_feature_names() -> tuple[str, ...]:
    return tuple(item.name for item in registry() if item.dtype == "float64")


def categorical_feature_names() -> tuple[str, ...]:
    return tuple(item.name for item in registry() if item.dtype == "string")


def registry_digest() -> str:
    """Return SHA-256 of the ordered schema and model-input policies."""
    contract = {
        "definitions": [asdict(item) for item in registry()],
        "checklist_count_feature": CHECKLIST_COUNT_FEATURE,
        "category_policy": CATEGORY_POLICY,
        "venue_norm_inputs": dict(VENUE_NORM_INPUTS),
        "venue_norm_fallback": VENUE_NORM_FALLBACK,
    }
    return hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
