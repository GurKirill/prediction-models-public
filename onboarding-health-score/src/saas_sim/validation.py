"""Full-source warehouse validation, independent of the as-known PIT reader."""

import numpy as np
import pandas as pd

from temporal_ml.lifecycle import roster_at, state_at

from .config import resolve
from .engine import AREAS, EVENTS, STEPS, SUBS

SCHEMA = {
    "organizations": "org_id signup_ts venue_type discipline region acquisition_channel declared_team_size is_internal mobile_tracking_enabled",
    "plans": "plan_id version_id tier price seat_limit valid_from valid_to known_ts",
    "user_events": "event_id org_id user_id event_type role_after event_ts ingested_ts",
    "subscription_events": "event_id org_id event_type plan_id lapse_reason event_ts ingested_ts",
    "activity_daily": "org_id user_id date event_type platform batch_id feature_area event_count ingested_ts",
    "onboarding_step_events": "org_id step_code completed_ts ingested_ts",
    "tracking_incidents": "incident_id version_id platform start_ts end_ts announced_ts known_ts resolution_announced_ts",
    "org_profile_current": "org_id lifetime_event_count active_members last_activity_ts",
}
DATE = {
    "activity_daily": "date",
    "user_events": "event_ts",
    "subscription_events": "event_ts",
    "onboarding_step_events": "completed_ts",
}
KEYS = {
    "organizations": ["org_id"],
    "plans": ["plan_id", "version_id"],
    "user_events": ["event_id"],
    "subscription_events": ["event_id"],
    "activity_daily": ["org_id", "user_id", "date", "event_type", "platform", "batch_id"],
    "onboarding_step_events": ["org_id", "step_code"],
    "tracking_incidents": ["incident_id", "version_id"],
    "org_profile_current": ["org_id"],
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_warehouse(tables, config):
    cfg = resolve(config)
    _require(set(tables) == set(SCHEMA), "Expected exactly the eight observable warehouse tables")
    org = tables["organizations"]
    for flag in ("is_internal", "mobile_tracking_enabled"):
        _require(
            pd.api.types.is_bool_dtype(org[flag]) and org[flag].notna().all(),
            f"Invalid boolean {flag}",
        )
    for column, allowed in {
        "venue_type": ("single_room", "shared", "multi_room"),
        "discipline": ("dance", "movement", "strength", "mixed"),
        "region": ("north", "east", "south", "west"),
        "acquisition_channel": ("direct", "referral", "partner"),
    }.items():
        _require(org[column].isin(allowed).all(), f"Unknown organization category in {column}")
    signup = org.set_index("org_id").signup_ts
    maxlag = 0
    for name, columns in SCHEMA.items():
        f = tables[name]
        _require(set(f) == set(columns.split()), f"Invalid observable schema for {name}")
        for c in f:
            if c.endswith("_ts") or c in {"date", "valid_from", "valid_to"}:
                _require(str(f[c].dt.tz) == "UTC", f"Expected UTC {name}.{c}")
        keys = KEYS[name]
        _require(not f[keys].isna().any().any(), f"Missing {name} key")
        dup = f.duplicated(keys, keep=False)
        if dup.any():
            _require(
                name == "activity_daily"
                and not f.loc[dup].drop_duplicates().duplicated(keys).any(),
                f"Conflicting or illegal duplicate key in {name}",
            )
        if "org_id" in f:
            _require(f.org_id.isin(signup.index).all(), "Unknown organization")
        if name in DATE:
            t = f[DATE[name]]
            _require(
                t.notna().all() and f.ingested_ts.notna().all() and (f.ingested_ts >= t).all(),
                f"Invalid occurrence/arrival in {name}",
            )
            _require((t == t.dt.normalize()).all(), "Daily source occurrence must be UTC midnight")
            if name != "activity_daily":
                _require((t >= f.org_id.map(signup)).all(), "Pre-signup lifecycle event")
            maxlag += int((f.ingested_ts - t > pd.Timedelta(days=7)).sum())
    _require(org.signup_ts.eq(org.signup_ts.dt.normalize()).all(), "Signup must be UTC midnight")
    _require(
        org.signup_ts.between(cfg.history_start, cfg.history_end, inclusive="left").all(),
        "Signup outside history",
    )
    _require(org.declared_team_size.dropna().gt(0).all(), "Invalid declared team size")
    sub = tables["subscription_events"]
    member = tables["user_events"]
    activity = tables["activity_daily"]
    plans = tables["plans"]
    inc = tables["tracking_incidents"]
    for name, key, frame in [("subscription", "org_id", sub), ("roster", "user_id", member)]:
        f = frame.assign(
            priority=frame.event_type.map({e: i for i, e in enumerate(SUBS)}).fillna(0)
        )
        f = f.sort_values([key, "event_ts", "priority", "event_id"])
        _require(
            not f.groupby(key).ingested_ts.diff().lt(pd.Timedelta(0)).any(),
            f"Noncausal {name} ingestion order",
        )
    _require(
        plans.plan_id.isin(["basic", "studio", "network"]).all()
        and plans.tier.isin(["basic", "studio", "network"]).all(),
        "Unknown plan category",
    )
    _require(sub.plan_id.isin(plans.plan_id).all(), "Unknown subscription plan")
    latest = max(cfg.history_end, sub.ingested_ts.max(), member.ingested_ts.max()) + pd.Timedelta(
        days=1
    )
    state_at(sub, latest, retry_days=cfg.retry_days)
    roster_at(member, latest)
    _require(activity.user_id.isin(member.user_id).all(), "Activity for unknown member")
    home = member.drop_duplicates("user_id").set_index("user_id").org_id
    _require(activity.user_id.map(home).equals(activity.org_id), "Cross-organization activity")
    _require(
        activity.event_type.isin(EVENTS).all()
        and activity.platform.isin(["web", "mobile"]).all()
        and activity.event_type.map(dict(zip(EVENTS, AREAS))).eq(activity.feature_area).all(),
        "Unknown activity category",
    )
    _require(
        pd.api.types.is_integer_dtype(activity.event_count)
        and activity.event_count.notna().all()
        and activity.event_count.ge(0).all(),
        "Invalid daily count",
    )
    signup_days = activity.org_id.map(signup)
    skew = activity.date.lt(signup_days)
    _require(
        activity.loc[skew, "date"].eq(signup_days[skew] - pd.Timedelta(days=1)).all()
        and activity.loc[skew, "batch_id"].eq(7).all()
        and activity.loc[skew, "event_type"].eq("class_scheduled").all(),
        "Unconfigured pre-signup defect",
    )
    # Occurrence eligibility is physical. Independently arriving activity may be
    # served before its member creation is known to the warehouse.
    physical = activity.loc[~skew, ["user_id", "date"]].drop_duplicates().sort_values("date")
    history = member.loc[:, ["user_id", "event_ts", "event_type"]].sort_values("event_ts")
    membership = pd.merge_asof(physical, history, by="user_id", left_on="date", right_on="event_ts")
    _require(
        membership.event_type.notna().all() and membership.event_type.ne("deactivated").all(),
        "Activity before membership creation or during inactive membership",
    )
    _require(
        pd.api.types.is_numeric_dtype(plans.price)
        and plans.price.notna().all()
        and np.isfinite(plans.price).all()
        and plans.price.gt(0).all()
        and pd.api.types.is_integer_dtype(plans.seat_limit)
        and plans.seat_limit.notna().all()
        and plans.seat_limit.gt(0).all(),
        "Invalid plan price or seat limit",
    )
    _require(
        plans.valid_from.notna().all()
        and plans.known_ts.notna().all()
        and (plans.valid_to.isna() | plans.valid_to.gt(plans.valid_from)).all(),
        "Invalid plan effective interval",
    )
    clean = activity.drop_duplicates()
    ratios = (
        clean.loc[clean.event_type.isin(EVENTS[1:5])]
        .groupby(["org_id", "date", "event_type"])
        .event_count.sum()
        .unstack(fill_value=0)
        .reindex(columns=list(EVENTS[1:5]), fill_value=0)
    )
    _require(
        (ratios.booking_cancelled <= ratios.booking_received).all()
        and (ratios.no_show_marked <= ratios.attendance_recorded).all(),
        "Inconsistent complete-day counts",
    )
    steps = tables["onboarding_step_events"]
    _require(steps.step_code.isin(STEPS).all(), "Unknown checklist step")
    prev = None
    for i, code in enumerate(STEPS):
        part = steps.loc[steps.step_code.eq(code)].set_index("org_id")
        if prev is not None:
            pred = prev.reindex(part.index)
            _require(
                (part.completed_ts >= pred.completed_ts).all()
                and (part.ingested_ts >= pred.ingested_ts).all(),
                "Missing checklist prerequisite",
            )
            linked = (
                clean.loc[
                    clean.event_type.eq(EVENTS[(0, 1, 3)[i - 1]]) & clean.event_count.gt(0),
                    ["org_id", "date", "ingested_ts"],
                ]
                .groupby(["org_id", "date"])
                .ingested_ts.min()
            )
            left = pd.MultiIndex.from_arrays([part.index, part.completed_ts])
            _require(
                (linked.reindex(left).to_numpy() <= part.ingested_ts.to_numpy()).all(),
                "Missing or late linked checklist event",
            )
        prev = part
    for f, key in [(plans, "plan_id"), (inc, "incident_id")]:
        ordered = f.sort_values([key, "version_id"])
        _require(
            pd.api.types.is_integer_dtype(f.version_id)
            and f.version_id.gt(0).all()
            and f.known_ts.notna().all(),
            "Invalid metadata version or knowledge time",
        )
        _require(
            not ordered.groupby(key).known_ts.diff().le(pd.Timedelta(0)).any(),
            "Metadata versions need increasing knowledge times",
        )
    _require(
        inc[["start_ts", "announced_ts", "known_ts"]].notna().all().all()
        and inc.platform.eq("mobile").all()
        and inc.end_ts.isna().eq(inc.resolution_announced_ts.isna()).all()
        and (
            inc.resolution_announced_ts.isna() | inc.resolution_announced_ts.le(inc.known_ts)
        ).all()
        and (inc.announced_ts >= inc.start_ts).all()
        and (inc.known_ts >= inc.announced_ts).all()
        and (inc.end_ts.isna() | (inc.end_ts > inc.start_ts)).all()
        and (
            inc.resolution_announced_ts.isna() | (inc.resolution_announced_ts >= inc.end_ts)
        ).all(),
        "Invalid incident chronology",
    )
    return dict(
        missing_size=int(org.declared_team_size.isna().sum()),
        mobile_opt_out=int((~org.mobile_tracking_enabled).sum()),
        internal=int(org.is_internal.sum()),
        long_lag=maxlag,
        exact_duplicate=int(len(activity) - len(clean)),
        pre_signup=int(skew.sum()),
        delayed_incident=int(inc.loc[inc.announced_ts.gt(inc.start_ts), "incident_id"].nunique()),
        plan_revisions=int(plans.duplicated("plan_id").sum()),
        delta_batches=int(clean.duplicated(KEYS["activity_daily"][:-1]).sum()),
    )
