"""Feature definitions for serving churn scores, plus a separate diagnostic schema."""

from dataclasses import asdict, dataclass
import hashlib
import json
from types import MappingProxyType
from typing import Literal


@dataclass(frozen=True)
class FeatureDefinition:
    name: str
    dtype: Literal["float64", "string"]
    family: str
    source_tables: tuple[str, ...]
    time_columns: tuple[tuple[str, str], ...]
    window: str
    missing: str
    role: Literal["production", "diagnostic"] = "production"


WINDOWS = (7, 30, 90, 180)
ROLES = ("owner", "manager", "instructor", "front_desk")
BASELINE_ROLES = MappingProxyType(
    {
        "recency": "days_since_core_activity",
        "breadth": "area_breadth_30d",
        "activity_change": "event_change_30d",
        "past_payment_trouble": "prior_payment_failures",
    }
)
VENUE_NORM_INPUTS = MappingProxyType(
    {
        "group": ("venue_type",),
        "measures": (
            "events_30d",
            "active_day_rate_30d",
            "events_per_active_member_30d",
            "area_breadth_30d",
            "plan_price",
        ),
    }
)
CATEGORY_POLICY = (
    "Preserve known categories as strings and missing values as pandas.NA. "
    "Fit the category vocabulary on training rows. Map unseen nonmissing categories "
    "to a reserved unknown bucket distinct from the missing bucket in fitted preprocessing."
)
VENUE_NORM_FALLBACK = "Use the frozen pooled training reference for missing or unseen venues."

_TIME = {
    "organizations": ("signup_ts",),
    "activity_daily": ("date", "ingested_ts"),
    "user_events": ("event_ts", "ingested_ts"),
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
_SIGNUP = ("organizations",)
_SUB = ("subscription_events",)
_PLAN = (*_SUB, "plans")
_ACT = ("activity_daily", *_SIGNUP)
_ROSTER = ("user_events",)
_ATTRIBUTED = (*_ACT, *_ROSTER)
_TRACK = (*_SIGNUP, *_SUB, "tracking_incidents")
_ZERO_COUNT = "Zero when no matching known event appears in the observation window."
_NO_MISSING = "Defined for every eligible row."


def _definitions(
    family: str,
    tables: tuple[str, ...],
    window: str,
    columns: dict[str, str],
    *,
    dtype: Literal["float64", "string"] = "float64",
) -> tuple[FeatureDefinition, ...]:
    time = tuple((table, column) for table in tables for column in _TIME[table])
    if not tables:
        time = (("row_metadata", "cutoff_ts"),)
    return tuple(
        FeatureDefinition(name, dtype, family, tables, time, window, missing)
        for name, missing in columns.items()
    )


def _production_registry() -> tuple[FeatureDefinition, ...]:
    result = [
        *_definitions(
            "organization",
            _SIGNUP,
            "as declared at signup",
            dict.fromkeys(
                ("venue_type", "discipline", "region", "acquisition_channel"), CATEGORY_POLICY
            ),
            dtype="string",
        ),
        *_definitions(
            "organization",
            _SIGNUP,
            "as declared at signup",
            {
                "signup_age_days": _NO_MISSING,
                "declared_team_size": "NaN if no signup team size was declared.",
                "declared_team_size_missing": "One when signup team size is missing.",
            },
        ),
        *_definitions(
            "subscription",
            _PLAN,
            "effective and known at cutoff",
            {"plan_tier": CATEGORY_POLICY},
            dtype="string",
        ),
        *_definitions(
            "subscription",
            _PLAN,
            "effective and known at cutoff",
            {
                "plan_price": "NaN if no effective known version for the known plan.",
                "plan_seat_limit": "NaN if no effective known version for the known plan.",
                "plan_price_vs_catalog_min": "NaN if plan price or the PIT catalogue minimum is unknown.",
                "plan_version_missing": "One when the known plan has no applicable known version.",
            },
        ),
        *_definitions(
            "subscription",
            _SUB,
            "strictly before cutoff, as known",
            {
                "subscription_tenure_days": "NaN without a known first subscription.",
                "latest_activation_age_days": "NaN without a known start or reactivation.",
                "days_to_next_billing": "NaN without a known next bill; zero if due at cutoff.",
                "renewed_cycles": "NaN without any known subscription; counts renewals and recoveries.",
                "prior_autorenew_toggles": _ZERO_COUNT,
                "prior_payment_failures": _ZERO_COUNT,
                "prior_payment_recoveries": _ZERO_COUNT,
                "prior_lapses": _ZERO_COUNT,
                "prior_reactivations": _ZERO_COUNT,
                "prior_plan_changes": _ZERO_COUNT,
            },
        ),
    ]
    for kind in ("any", "core", "owner"):
        result.extend(
            _definitions(
                "recency",
                _ATTRIBUTED if kind == "owner" else _ACT,
                "lifetime since signup; role at activity occurrence known by cutoff"
                if kind == "owner"
                else "lifetime since signup",
                {
                    f"days_since_{kind}_activity": "Days since last known positive activity, or time since signup if censored.",
                    f"{kind}_activity_recency_censored": "One when no matching activity was observed.",
                },
            )
        )
    for days in (7, 28, 30, 60, 90, 180):
        result.extend(
            _definitions(
                "availability",
                _SUB,
                f"trailing {days} days",
                {f"short_history_{days}d": "One if latest-activation age is unknown or shorter."},
            )
        )
    for days in WINDOWS:
        short = f"NaN when short_history_{days}d is one. "
        result.extend(
            _definitions(
                "activity",
                (*_ACT, *_SUB),
                f"[cutoff - {days}d, cutoff)",
                dict.fromkeys(
                    (f"events_{days}d", f"active_days_{days}d", f"active_day_rate_{days}d"),
                    short + _ZERO_COUNT,
                ),
            )
        )
        result.extend(
            _definitions(
                "staff_activity",
                (*_ATTRIBUTED, *_SUB),
                f"[cutoff - {days}d, cutoff)",
                {
                    f"active_member_events_{days}d": short + _ZERO_COUNT,
                    f"events_per_active_member_{days}d": short
                    + "NaN if there are zero known, currently active members.",
                    f"active_member_fraction_{days}d": short
                    + "NaN if there are zero known, currently active members.",
                },
            )
        )
    result.extend(
        _definitions(
            "change",
            (*_ACT, *_SUB),
            "current and previous nonoverlapping 30-day windows",
            {
                "previous_events_30d": "NaN if latest-activation history is shorter than 60 days.",
                "event_change_30d": "NaN with fewer than 60 history days or zero previous events.",
                "event_change_denom_zero_30d": "NaN with fewer than 60 history days.",
            },
        )
    )
    result.extend(
        _definitions(
            "change",
            (*_ACT, *_SUB),
            "four whole successive weeks immediately before cutoff",
            {
                "weekly_event_slope_28d": "NaN with fewer than 28 history days.",
                "weekly_event_cv_28d": "NaN with fewer than 28 history days or zero monthly-week mean.",
                "weekly_event_cv_zero_mean_28d": "NaN with fewer than 28 history days.",
            },
        )
    )
    result.extend(
        _definitions(
            "areas",
            (*_ACT, *_SUB),
            "trailing 30 days (+ previous 30 for lost areas)",
            {
                "area_breadth_30d": "NaN with fewer than 30 history days; zero with no events.",
                "area_entropy_30d": "NaN with fewer than 30 history days or zero positive events.",
                "area_entropy_empty_30d": "NaN with fewer than 30 history days.",
                "lost_areas_30d": "NaN with fewer than 60 history days; zero with no prior used area.",
            },
        )
    )
    result.extend(
        _definitions(
            "staff",
            _ROSTER,
            "current known membership and lifetime departures",
            {
                "known_members": "Zero if no member is known.",
                "known_active_members": "Zero if no active member is known.",
                "active_member_denom_zero": "One if no active member is known.",
                "known_members_active_fraction": "NaN if no member is known.",
                **{
                    f"active_{role}_count": "Zero if no active member has this known role."
                    for role in ROLES
                },
                **{
                    f"active_{role}_fraction": "NaN if no active member is known." for role in ROLES
                },
                "owner_departures": "Zero when no owner deactivation is visible.",
                "days_since_owner_departure": "NaN when no owner deactivation is visible.",
                "owner_departure_seen": "One if an owner deactivation is visible.",
            },
        )
    )
    result.extend(
        _definitions(
            "lifetime",
            _ACT,
            "from signup through the cutoff, including previous spells",
            {
                "lifetime_events": _ZERO_COUNT,
                "lifetime_active_days": _ZERO_COUNT,
                "lifetime_peak_signup_week_events": _ZERO_COUNT,
                "lifetime_active_day_share": "NaN if the organization has zero observable signup days.",
            },
        )
    )
    result.extend(
        _definitions(
            "availability",
            (*_ATTRIBUTED, *_SUB),
            "trailing 30 days",
            {
                "unknown_actor_events_30d": "NaN with fewer than 30 history days.",
                "unknown_actor_present_30d": "NaN with fewer than 30 history days.",
                "unknown_role_events_30d": "NaN with fewer than 30 history days.",
                "unknown_role_present_30d": "NaN with fewer than 30 history days.",
            },
        )
    )
    result.extend(
        _definitions(
            "availability",
            _SIGNUP,
            "as recorded at signup",
            {
                "mobile_tracking_enabled": "NaN if signup tracking status is absent.",
                "mobile_tracking_missing": "One if signup tracking status is absent.",
            },
        )
    )
    result.extend(
        _definitions(
            "availability",
            _TRACK,
            "announced incident overlap within previous 30 days",
            {
                "mobile_incident_days_30d": "NaN with fewer than 30 history days.",
                "mobile_incident_exposed_30d": "NaN with short history or unknown mobile tracking.",
            },
        )
    )
    for family in ("booking_cancellation", "no_show"):
        result.extend(
            _definitions(
                "event_ratios",
                (*_ACT, *_SUB),
                "trailing 30 days",
                {
                    f"{family}_rate_30d": "NaN with short history or zero denominator; never clipped.",
                    f"{family}_denom_zero_30d": "NaN with fewer than 30 history days.",
                    f"{family}_above_one_30d": "NaN with short history; zero if undefined from zero denom.",
                },
            )
        )
    result.extend(
        _definitions(
            "calendar",
            (),
            "cutoff month encoded cyclically",
            {"cutoff_month_sin": _NO_MISSING, "cutoff_month_cos": _NO_MISSING},
        )
    )
    return tuple(result)


_REGISTRY = _production_registry()
_DIAGNOSTIC_REGISTRY = tuple(
    FeatureDefinition(name, "float64", "planted_null", (), time, window, _NO_MISSING, "diagnostic")
    for name, time, window in (
        ("null_org", (), "stable organization key"),
        ("null_org_time", (("row_metadata", "cutoff_ts"),), "organization and cutoff key"),
    )
)


def registry() -> tuple[FeatureDefinition, ...]:
    """Return the serving schema in the same column order the model takes."""
    return _REGISTRY


def diagnostic_registry() -> tuple[FeatureDefinition, ...]:
    """Return the diagnostic controls, which stay out of the model inputs."""
    return _DIAGNOSTIC_REGISTRY


def numeric_feature_names() -> tuple[str, ...]:
    return tuple(item.name for item in _REGISTRY if item.dtype == "float64")


def categorical_feature_names() -> tuple[str, ...]:
    return tuple(item.name for item in _REGISTRY if item.dtype == "string")


def registry_digest() -> str:
    """Hash the ordered schema plus preprocessing and baseline input policies."""
    contract = {
        "definitions": [asdict(item) for item in _REGISTRY],
        "baseline_roles": dict(BASELINE_ROLES),
        "category_policy": CATEGORY_POLICY,
        "venue_norm_inputs": dict(VENUE_NORM_INPUTS),
        "venue_norm_fallback": VENUE_NORM_FALLBACK,
    }
    return hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
