"""Hand-built records for testing where the onboarding worker gets its input."""

import pandas as pd

from .registry import MILESTONES


def _table(schema: dict[str, str], rows=()) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(schema)).astype(schema)


def hand_tables() -> dict[str, pd.DataFrame]:
    """Repeat five hand-built onboarding histories in every DEV signup month."""
    utc = "datetime64[ns, UTC]"
    months = pd.date_range("2021-02-01", periods=14, freq="MS", tz="UTC")
    organizations, subscriptions, roster, steps, activity = [], [], [], [], []
    # Index by completed checklist steps and count attendance in days after signup.
    # Include positive outcomes with zero or two completed steps.
    outcomes = ((28, 35, 42, 49), (28, 35), (28, 42, 49), (55,), ())
    linked = (
        ("class_scheduled", "timetable"),
        ("booking_received", "bookings"),
        ("attendance_recorded", "attendance"),
    )
    for month, signup in enumerate(months):
        for completed, outcome in enumerate(outcomes):
            org = f"activation-fixture-{month:02d}-{completed}"
            user = f"{org}-owner"
            tracking = completed in (0, 4)
            organizations.append((org, signup, "shared", "mixed", "north", "direct", 3, False, tracking))
            subscriptions.append((f"{org}-start", org, "started", "basic", None, signup, signup))
            roster.append((f"{user}-create", org, user, "created", "owner", signup, signup))

            def add_activity(offset: int, kind: str, area: str, platform: str = "web") -> None:
                day = signup + pd.Timedelta(days=offset)
                activity.append((org, user, day, kind, platform, "0", area, 1, day))

            add_activity(5, "message_sent", "messaging")
            if completed == 0:
                add_activity(6, "report_viewed", "reports", "mobile")
            for i, step in enumerate(MILESTONES[:completed]):
                offset = i + 1
                day = signup + pd.Timedelta(days=offset)
                steps.append((org, step, day, day))
                if i:
                    add_activity(offset, *linked[i - 1])
            # Put events on both sides of the start and end of the outcome window.
            for offset in (27, *outcome, 56):
                add_activity(offset, "attendance_recorded", "attendance")

    plan_start = pd.Timestamp("2021-01-01", tz="UTC")
    return {
        "organizations": _table(
            {
                "org_id": "string", "signup_ts": utc, "venue_type": "string",
                "discipline": "string", "region": "string", "acquisition_channel": "string",
                "declared_team_size": "int64", "is_internal": "bool", "mobile_tracking_enabled": "bool",
            },
            organizations,
        ),
        "subscription_events": _table(
            {
                "event_id": "string", "org_id": "string", "event_type": "string",
                "plan_id": "string", "lapse_reason": "string", "event_ts": utc, "ingested_ts": utc,
            },
            subscriptions,
        ),
        "user_events": _table(
            {
                "event_id": "string", "org_id": "string", "user_id": "string", "event_type": "string",
                "role_after": "string", "event_ts": utc, "ingested_ts": utc,
            },
            roster,
        ),
        "activity_daily": _table(
            {
                "org_id": "string", "user_id": "string", "date": utc, "event_type": "string",
                "platform": "string", "batch_id": "string", "feature_area": "string",
                "event_count": "int64", "ingested_ts": utc,
            },
            activity,
        ),
        "onboarding_step_events": _table(
            {"org_id": "string", "step_code": "string", "completed_ts": utc, "ingested_ts": utc},
            steps,
        ),
        "plans": _table(
            {
                "plan_id": "string", "version_id": "int64", "tier": "string", "price": "float64",
                "seat_limit": "int64", "valid_from": utc, "valid_to": utc, "known_ts": utc,
            },
            [("basic", 1, "basic", 10.0, 3, plan_start, None, plan_start)],
        ),
        "tracking_incidents": _table(
            {
                "incident_id": "string", "version_id": "int64", "platform": "string",
                "start_ts": utc, "end_ts": utc, "announced_ts": utc, "known_ts": utc,
                "resolution_announced_ts": utc,
            }
        ),
    }
