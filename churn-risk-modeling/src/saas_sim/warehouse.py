"""Column-oriented event materialization; sparse masks become compact integer records."""

from collections import defaultdict

import numpy as np
import pandas as pd

from .engine import AREAS, EVENTS, ROLES, STEPS, SUBS, USERS, Calendar

MEMBER_FIELDS = ("id", "day", "slot", "kind", "role", "arrival")
SUB_FIELDS = ("id", "day", "kind", "reason", "arrival", "plan", "lapse_cause")
ACT_FIELDS = ("id", "day", "slot", "kind", "mobile", "batch", "count", "arrival")
STEP_FIELDS = ("id", "day", "kind", "arrival")
PLANS = ("basic", "studio", "network")


class Records:
    def __init__(self):
        self.blocks = defaultdict(list)

    def append(self, name, mask, *columns):
        if not np.any(mask):
            return
        self.blocks[name].append(
            np.column_stack([np.broadcast_to(x, mask.shape)[mask] for x in columns]).astype(
                "int32", copy=False
            )
        )

    def frame(self, name, columns):
        data = self.blocks.pop(name, [])
        return pd.DataFrame(
            np.concatenate(data) if data else np.empty((0, len(columns)), dtype="int32"),
            columns=columns,
        )

    def day(self, ids, day, out):
        for i, (count, arrival) in enumerate(zip(out.counts, out.arrival, strict=True)):
            positive = count > 0
            split = out.split & (count >= 2)
            self.append(
                "act", positive, ids, day, out.user, i, out.mobile, 0, count - split, arrival
            )
            self.append(
                "act",
                positive & out.duplicate,
                ids,
                day,
                out.user,
                i,
                out.mobile,
                0,
                count - split,
                arrival,
            )
            self.append("act", split, ids, day, out.user, i, out.mobile, 1, 1, arrival + 1)
        for mask, slot, kind, role, arr in out.members:
            self.append("user", mask, ids, day, slot, USERS.index(kind), role, arr)
        for mask, kind, reason, arr, plan in out.subs:
            self.append("sub", mask, ids, day, SUBS.index(kind), reason, arr, plan, out.lapse_cause)
        for mask, kind, arr in out.steps:
            self.append("step", mask, ids, day, kind, arr)
        self.append("core", out.true_core > 0, ids, day, out.true_core)

    def witnesses(self, s, day):
        # Tagged extra timetable batches and a pre-signup clock-skew emission.
        ids = s["id"]
        start = s["signup"] == day
        skew = start & s["skew"]
        self.append("act", skew, ids, day - 1, 0, 0, 0, 7, 1, day + 5)
        witness = start & (ids == 0)
        for batch, arrival in [(5, day + 13), (5, day + 13), (6, day + 15)]:
            self.append("act", witness, ids, day, 0, 0, 0, batch, 1, arrival)
        s["lifetime"] += 2 * witness
        s["last_activity"] = np.where(witness, day, s["last_activity"])


def org_codes(ids):
    return np.array([f"org-{i:06d}" for i in ids], dtype=object)


def timestamp(config, days):
    return config.history_start + pd.to_timedelta(days, unit="D")


def lookup(enum, codes):
    return np.asarray(enum, dtype=object)[np.asarray(codes, dtype=int)]


def metadata(cfg, cal):
    p = cfg.simulation
    plan_rows = []
    for i, name in enumerate(PLANS):
        for v, day in enumerate([-1, cal.price], 1):
            plan_rows.append(
                (
                    name,
                    v,
                    name,
                    round(p["plan_prices"][i] * (1 if v == 1 else p["plan_price_multiplier"]), 2),
                    p["plan_seats"][i],
                    timestamp(cfg, day),
                    pd.NaT,
                    timestamp(cfg, day),
                )
            )
    plans = pd.DataFrame(
        plan_rows,
        columns=[
            "plan_id",
            "version_id",
            "tier",
            "price",
            "seat_limit",
            "valid_from",
            "valid_to",
            "known_ts",
        ],
    )
    incidents = []
    for incident, start in enumerate(
        range(p["incident_start_day"], cal.days, p["incident_interval"])
    ):
        end = start + p["incident_duration"]
        a = start + p["incident_announcement_lag"]
        for v, known in [(1, a), (2, end + p["incident_resolution_lag"])]:
            incidents.append(
                (
                    f"mobile-{incident}",
                    v,
                    "mobile",
                    timestamp(cfg, start),
                    timestamp(cfg, end) if v == 2 else pd.NaT,
                    timestamp(cfg, a),
                    timestamp(cfg, known),
                    timestamp(cfg, known) if v == 2 else pd.NaT,
                )
            )
    inc = pd.DataFrame(
        incidents,
        columns=[
            "incident_id",
            "version_id",
            "platform",
            "start_ts",
            "end_ts",
            "announced_ts",
            "known_ts",
            "resolution_announced_ts",
        ],
    )
    for frame in [plans, inc]:
        for col in frame:
            if str(col).endswith("_ts") or col in ("valid_from", "valid_to"):
                frame[col] = pd.to_datetime(frame[col], utc=True)
    return {"plans": plans, "tracking_incidents": inc}


def materialize(records, s, cfg, *, lane_ids=None):
    ids = s["id"]
    local = np.arange(len(ids)) if lane_ids is None else lane_ids
    labels = org_codes(ids) if lane_ids is None else org_codes(local)

    # Records contain lane positions; label strings are built once per organization.
    def table(name, columns, sort):
        f = records.frame(name, columns).sort_values(sort, kind="stable").reset_index(drop=True)
        f["org_id"] = labels[f.id]
        if "slot" in f:
            members = np.array(
                [[f"{label}-u{i}" for i in range(3)] for label in labels], dtype=object
            )
            f["user_id"] = members[f.id, f.slot]
        return f

    orgs = pd.DataFrame(
        dict(
            org_id=labels,
            signup_ts=timestamp(cfg, s["signup"]),
            venue_type=lookup(["single_room", "shared", "multi_room"], s["venue"]),
            discipline=lookup(["dance", "movement", "strength", "mixed"], s["discipline"]),
            region=lookup(["north", "east", "south", "west"], s["region"]),
            acquisition_channel=lookup(["direct", "referral", "partner"], s["channel"]),
            declared_team_size=pd.array(np.where(s["missing"], np.nan, s["team"]), dtype="Int16"),
            is_internal=s["internal"],
            mobile_tracking_enabled=s["tracking"],
        )
    )
    act = table("act", ACT_FIELDS, ["id", "day", "slot", "kind", "mobile", "batch"])
    activity = pd.DataFrame(
        dict(
            org_id=act.org_id,
            user_id=act.user_id,
            date=timestamp(cfg, act.day),
            event_type=lookup(EVENTS, act.kind),
            platform=lookup(["web", "mobile"], act.mobile),
            batch_id=act.batch,
            feature_area=lookup(AREAS, act.kind),
            event_count=act["count"],
            ingested_ts=timestamp(cfg, act.arrival),
        )
    )
    sub = table("sub", SUB_FIELDS, ["id", "day", "kind"])

    def eid(f, prefix):
        return prefix + "-" + f.org_id + "-" + f.day.astype(str) + "-" + f.kind.astype(str)

    subscription = pd.DataFrame(
        dict(
            event_id=eid(sub, "s"),
            org_id=sub.org_id,
            event_type=lookup(SUBS, sub.kind),
            plan_id=lookup(PLANS, sub.plan),
            lapse_reason=lookup([None, "voluntary", "payment"], sub.reason),
            event_ts=timestamp(cfg, sub.day),
            ingested_ts=timestamp(cfg, sub.arrival),
        )
    )
    user = table("user", MEMBER_FIELDS, ["id", "day", "slot", "kind"])
    member = pd.DataFrame(
        dict(
            event_id=eid(user, "u") + "-" + user.slot.astype(str),
            org_id=user.org_id,
            user_id=user.user_id,
            event_type=lookup(USERS, user.kind),
            role_after=lookup((*ROLES, None), user.role),
            event_ts=timestamp(cfg, user.day),
            ingested_ts=timestamp(cfg, user.arrival),
        )
    )
    st = table("step", STEP_FIELDS, ["id", "day", "kind"])
    steps = pd.DataFrame(
        dict(
            org_id=st.org_id,
            step_code=lookup(STEPS, st.kind),
            completed_ts=timestamp(cfg, st.day),
            ingested_ts=timestamp(cfg, st.arrival),
        )
    )
    profile = pd.DataFrame(
        dict(
            org_id=labels,
            lifetime_event_count=s["lifetime"],
            active_members=s["owner_member"].astype(int) + (s["employee"] == 1) + s["extra"],
            last_activity_ts=timestamp(cfg, s["last_activity"]).where(s["last_activity"] >= 0),
        )
    )
    lapses = sub.loc[sub.reason.ne(0), ["id", "day", "reason", "lapse_cause"]].copy()
    lapses["closure"] = lapses.lapse_cause.ne(0)
    lapses["mechanism"] = lookup(
        [
            "ordinary",
            "closure_initiated_nonrenewal",
            "closure_blocked_reversal",
            "closure_blocked_recovery",
        ],
        lapses.lapse_cause,
    )
    return (
        {
            "organizations": orgs,
            "activity_daily": activity,
            "subscription_events": subscription,
            "user_events": member,
            "onboarding_step_events": steps,
            "org_profile_current": profile,
            **metadata(cfg, Calendar(cfg)),
        },
        {
            "core": records.frame("core", ("id", "day", "true_core")),
            "lapses": lapses,
        },
    )
