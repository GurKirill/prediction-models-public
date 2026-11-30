"""Build prediction populations from subscription events known at each decision."""

import pandas as pd

from .config import as_utc
from .lifecycle import state_at
from .pit import PITLoader, ReadAudit


CHURN_MIN_AGE_DAYS = 60
REASONS = (
    "eligible",
    "internal",
    "active_no_renew",
    "retry",
    "inactive",
    "no_known_subscription",
    "too_young",
)
_CONTEXT = ("state", "first_subscription_ts", "latest_activation_ts", "next_billing_ts", "plan_id")


def build_population(
    loader: PITLoader,
    as_of,
    project: str = "churn",
    d: int = 14,
    since=None,
    training: bool = False,
    *,
    retry_days: int = 7,
) -> pd.DataFrame:
    """Return eligible rows and mutually exclusive candidate counts.

    Churn uses one monthly UTC midnight. Activation uses each signup plus d in
    the half-open interval [since, as_of). Label maturity is a separate stage,
    so eligibility remains the same for either value of training.
    """
    cutoff = as_utc(as_of, midnight=True)
    if project not in {"churn", "activation"}:
        raise ValueError(f"Unknown population project {project!r}")
    if project == "churn" and cutoff.day != 1:
        raise ValueError("Churn requires the first day of a UTC month")
    if project == "activation" and (type(d) is not int or d < 1):
        raise ValueError("Activation d must be a positive integer")
    if type(retry_days) is not int or retry_days < 1:
        raise ValueError("retry_days must be a positive integer")
    lower = as_utc(since, midnight=True) if project == "activation" and since is not None else None
    if lower is not None and lower > cutoff:
        raise ValueError("Population since must be at or before as_of")

    organizations, audit = loader.read("organizations", cutoff)
    audits: list[ReadAudit] = [audit]
    candidates = organizations.assign(cutoff_ts=cutoff)
    if project == "activation":
        activation_cutoffs = candidates.signup_ts + pd.Timedelta(days=d)
        in_interval = activation_cutoffs.lt(cutoff)
        if lower is not None:
            in_interval &= activation_cutoffs.ge(lower)
        candidates = candidates.loc[in_interval].assign(
            cutoff_ts=activation_cutoffs.loc[in_interval]
        )

    counts = dict.fromkeys(REASONS, 0)
    counts["internal"] = int(candidates.is_internal.sum())
    external = candidates.loc[~candidates.is_internal]
    eligible_parts = []
    for group_cutoff, orgs in external.groupby("cutoff_ts", sort=True):
        own_cutoff = as_utc(group_cutoff, midnight=True)
        events, audit = loader.read("subscription_events", own_cutoff, org_ids=orgs.org_id.tolist())
        audits.append(audit)
        standing = state_at(events, own_cutoff, retry_days=retry_days)
        snapshot = orgs.merge(
            standing[["org_id", *_CONTEXT]], on="org_id", how="left", validate="one_to_one"
        )
        status = snapshot.state.map(
            {
                "ACTIVE": "eligible",
                "ACTIVE_NO_RENEW": "active_no_renew",
                "RETRY": "retry",
                "LAPSED": "inactive",
            }
        ).fillna("no_known_subscription")
        if project == "churn":
            elapsed = own_cutoff - snapshot.latest_activation_ts
            too_young = status.eq("eligible") & elapsed.lt(pd.Timedelta(days=CHURN_MIN_AGE_DAYS))
            status = status.mask(too_young, "too_young")
        for reason, count in status.value_counts().items():
            counts[str(reason)] += int(count)
        eligible_parts.append(snapshot.loc[status.eq("eligible")])

    if eligible_parts:
        result = pd.concat(eligible_parts, ignore_index=True)
    else:
        result = external.assign(
            state=pd.Series(dtype="string"),
            first_subscription_ts=pd.Series(dtype="datetime64[ns, UTC]"),
            latest_activation_ts=pd.Series(dtype="datetime64[ns, UTC]"),
            next_billing_ts=pd.Series(dtype="datetime64[ns, UTC]"),
            plan_id=pd.Series(dtype="string"),
        )
    result = result.sort_values(["cutoff_ts", "org_id"]).reset_index(drop=True)
    result = result.astype({"state": "string", "plan_id": "string"})
    result.attrs.update(
        candidate_count=len(candidates), reason_counts=counts, read_audits=tuple(audits)
    )
    return result
