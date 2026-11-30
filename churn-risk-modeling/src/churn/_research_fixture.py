"""Hand-built records for testing where the churn worker gets its input."""

import pandas as pd


def hand_tables() -> dict[str, pd.DataFrame]:
    signup = pd.Timestamp("2020-01-13", tz="UTC")
    months = pd.date_range("2021-01-01", periods=24, freq="MS", tz="UTC")
    orgs, subscriptions = [], []
    for i in range(24):
        org = f"fixture-{i}"
        orgs.append((org, signup, "shared", "mixed", "north", "direct", 3, False, False))
        events = [("started", signup)]
        for day in months[i % 8 :: 8] + pd.Timedelta(days=12):
            events.extend(
                [
                    ("autorenew_off", day - pd.Timedelta(days=1)),
                    ("lapsed", day),
                    ("reactivated", day + pd.DateOffset(months=1)),
                ]
            )
        for j, (kind, day) in enumerate(events):
            subscriptions.append((f"{org}-{j}", org, kind, "plan", "voluntary", day, day))

    def table(columns, rows=()):
        return pd.DataFrame(rows, columns=columns.split())

    return {
        "organizations": table(
            "org_id signup_ts venue_type discipline region acquisition_channel "
            "declared_team_size is_internal mobile_tracking_enabled",
            orgs,
        ),
        "subscription_events": table(
            "event_id org_id event_type plan_id lapse_reason event_ts ingested_ts", subscriptions
        ),
        "activity_daily": table(
            "org_id user_id date event_type platform batch_id feature_area event_count ingested_ts"
        ),
        "user_events": table("event_id org_id user_id event_type role_after event_ts ingested_ts"),
        "plans": table(
            "plan_id version_id tier price seat_limit valid_from valid_to known_ts",
            [("plan", "0", "entry", 10, 3, signup, None, signup)],
        ),
        "tracking_incidents": table(
            "incident_id version_id platform start_ts end_ts announced_ts "
            "known_ts resolution_announced_ts"
        ),
    }
