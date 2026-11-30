"""Replay observable subscription and roster changes strictly before a cutoff."""

from collections.abc import Iterable
from typing import Protocol, cast

import pandas as pd

from .config import as_utc
from .pit import PITLoader

_ACTIVE_STATES: set[str | None] = {"ACTIVE", "ACTIVE_NO_RENEW", "RETRY"}
_ORDER = {
    "started": 0,
    "autorenew_off": 1,
    "autorenew_on": 1,
    "plan_changed": 2,
    "renewed": 3,
    "payment_failed": 3,
    "payment_recovered": 3,
    "lapsed": 4,
    "reactivated": 5,
}
_ALLOWED_FROM: dict[str, set[str | None]] = {
    "started": {None},
    "autorenew_off": {"ACTIVE"},
    "autorenew_on": {"ACTIVE_NO_RENEW"},
    "renewed": {"ACTIVE"},
    "payment_failed": {"ACTIVE"},
    "payment_recovered": {"RETRY"},
    "lapsed": {"ACTIVE_NO_RENEW", "RETRY"},
    "reactivated": {"LAPSED"},
    "plan_changed": _ACTIVE_STATES,
}
_BILLING_EVENTS = {"renewed", "payment_failed"}
_STATE_AFTER = {
    "started": "ACTIVE",
    "autorenew_on": "ACTIVE",
    "renewed": "ACTIVE",
    "payment_recovered": "ACTIVE",
    "reactivated": "ACTIVE",
    "autorenew_off": "ACTIVE_NO_RENEW",
    "payment_failed": "RETRY",
    "lapsed": "LAPSED",
}
_STATE_COLUMNS = [
    "org_id",
    "state",
    "paid_access",
    "first_subscription_ts",
    "latest_activation_ts",
    "billing_anchor_ts",
    "next_billing_ts",
    "retry_deadline",
    "plan_id",
    "renewed_cycles",
    "last_lapse_ts",
    "lapse_reason",
]
_ROSTER_COLUMNS = ["org_id", "user_id", "role", "active", "last_owner_departure_ts"]


class _SubscriptionEvent(Protocol):
    event_type: str
    event_ts: pd.Timestamp
    plan_id: str | None
    lapse_reason: str | None


def billing_date(anchor, months: int) -> pd.Timestamp:
    """The monthly anniversary, clamped against the original anchor day."""
    return as_utc(anchor) + pd.DateOffset(months=months)


def _months_since(anchor, at):
    return 12 * (at.year - anchor.year) + at.month - anchor.month


def _is_billing_date(anchor, at):
    if anchor is None:
        return False
    months = _months_since(anchor, at)
    return months >= 1 and billing_date(anchor, months) == at


def _next_billing(anchor, cutoff):
    months = max(1, _months_since(anchor, cutoff))
    candidate = billing_date(anchor, months)
    return candidate if candidate >= cutoff else billing_date(anchor, months + 1)


def state_at(events: pd.DataFrame, cutoff, *, retry_days: int = 7) -> pd.DataFrame:
    """Replay each organization's known causal prefix into a subscription snapshot."""
    cutoff = as_utc(cutoff, midnight=True)
    if type(retry_days) is not int or retry_days < 1:
        raise ValueError("retry_days must be a positive integer")
    visible, _ = PITLoader({"subscription_events": events}).read("subscription_events", cutoff)
    visible = visible.assign(priority=visible.event_type.map(_ORDER))
    if visible.priority.isna().any():
        raise ValueError("Unrecognized subscription event type")
    if visible.duplicated(["org_id", "event_ts", "priority"]).any():
        raise ValueError("Conflicting simultaneous subscription transitions")
    visible = visible.sort_values(["org_id", "event_ts", "priority", "event_id"])
    rows = []
    for org, history in visible.groupby("org_id", sort=False):
        state: str | None = None
        first = anchor = last_lapse = None
        retry: pd.Timestamp | None = None
        plan = lapse_reason = None
        renewed = 0
        for row in cast(Iterable[_SubscriptionEvent], history.itertuples(index=False)):
            kind, at = row.event_type, row.event_ts
            if state not in _ALLOWED_FROM[kind]:
                raise ValueError(
                    f"Invalid or incomplete subscription history for {org} at {at}: {state} → {kind}",
                )
            if kind in _BILLING_EVENTS and not _is_billing_date(anchor, at):
                raise ValueError(f"{kind} is outside the billing date for {org} at {at}")
            if kind == "started":
                first = at
            if kind in {"started", "reactivated"}:
                anchor = at
            if kind in {"started", "reactivated", "plan_changed", "renewed"} and pd.notna(
                row.plan_id
            ):
                plan = row.plan_id
            if kind == "payment_failed":
                retry = at + pd.Timedelta(days=retry_days)
            if kind == "payment_recovered":
                if retry is None or at > retry:
                    raise ValueError(f"Payment recovery follows the retry deadline for {org}")
                retry = None
            if kind in {"renewed", "payment_recovered"}:
                renewed += 1
            if kind == "lapsed":
                reason = row.lapse_reason
                if reason not in {"voluntary", "payment"}:
                    raise ValueError(
                        f"Unknown observable lapse reason for {org} at {at}: {reason!r}"
                    )
                if reason == "voluntary" and (
                    state != "ACTIVE_NO_RENEW" or not _is_billing_date(anchor, at)
                ):
                    raise ValueError(f"Voluntary lapse requires non-renewal at billing for {org}")
                if reason == "payment" and (state != "RETRY" or retry != at):
                    raise ValueError(
                        f"Payment lapse requires an unresolved retry deadline for {org}"
                    )
                last_lapse, lapse_reason, retry = at, reason, None
            state = _STATE_AFTER.get(kind, state)
        paid = state in _ACTIVE_STATES
        next_billing = _next_billing(anchor, cutoff) if paid else None
        rows.append(
            (
                org,
                state,
                paid,
                first,
                anchor,
                anchor,
                next_billing,
                retry,
                plan,
                renewed,
                last_lapse,
                lapse_reason,
            )
        )
    result = pd.DataFrame(rows, columns=_STATE_COLUMNS)
    for column in (
        "first_subscription_ts",
        "latest_activation_ts",
        "billing_anchor_ts",
        "next_billing_ts",
        "retry_deadline",
        "last_lapse_ts",
    ):
        result[column] = pd.to_datetime(result[column], utc=True)
    return result


def roster_at(events: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Reconstruct known memberships and observed owner-departure timestamps."""
    visible, _ = PITLoader({"user_events": events}).read("user_events", cutoff)
    if visible.groupby("user_id").org_id.nunique().gt(1).any():
        raise ValueError("A membership belongs to exactly one organization")
    ordered = visible.sort_values(["user_id", "event_ts", "event_id"])
    memberships = []
    for (org, user), history in ordered.groupby(["org_id", "user_id"], sort=True):
        active = role = departure = None
        for row in history.itertuples(index=False):
            kind = row.event_type
            if kind == "created" and active is None:
                active, role = True, row.role_after
            elif kind == "role_changed" and active is True:
                role = row.role_after
            elif kind == "deactivated" and active is True:
                if role == "owner":
                    departure = row.event_ts
                active = False
            elif kind == "reactivated" and active is False:
                active, role = True, row.role_after
            else:
                raise ValueError(f"Invalid or incomplete membership history for {user}: {kind}")
            if role not in {"owner", "manager", "instructor", "front_desk"}:
                raise ValueError(f"Invalid membership role {role!r}")
        memberships.append((org, user, role, active, departure))
    result = pd.DataFrame(memberships, columns=_ROSTER_COLUMNS)
    result["last_owner_departure_ts"] = pd.to_datetime(result.last_owner_departure_ts, utc=True)
    return result
