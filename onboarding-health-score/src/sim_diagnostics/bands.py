"""Development-only generator controls using observed outcomes and explicit denominators."""

import numpy as np
import pandas as pd

from saas_sim.config import resolve
from saas_sim.engine import SUBS
from saas_sim.warehouse import org_codes
from temporal_ml.io import read_warehouse
from temporal_ml.labels import activation_labels, churn_labels
from temporal_ml.lifecycle import _STATE_AFTER
from temporal_ml.splits import make_role_splits

BANDS = {
    "activation_rate": (0.25, 0.45),
    "churn_rate": (0.04, 0.10),
    "closure_share": (0.15, 0.35),
    "seasonal_ratio": (1.3, 2.5),
    "empty_week_high_engagement": (0.10, 0.40),
    "enabled_noise": (0.0, 0.03),
    "oracle_auc": (0.75, 0.90),
}


def evaluate_bands(observations):
    """Every count pair is retained. Zero denominators are explicitly undefined."""
    result = {}
    for name, evidence in observations.items():
        low, high = BANDS[name]
        if name == "oracle_auc":
            estimate, interval = (
                (evidence.get("estimate"), evidence.get("interval"))
                if isinstance(evidence, dict)
                else (None, None)
            )
            valid = (
                estimate is not None
                and interval is not None
                and len(interval) == 2
                and np.isfinite([estimate, *interval]).all()
                and interval[0] <= interval[1]
            )
            status = (
                "undefined"
                if not valid or interval is None
                else ("pass" if low <= interval[0] <= interval[1] <= high else "fail")
            )
            result[name] = dict(
                estimate=estimate, interval=interval, lower=low, upper=high, status=status
            )
            continue
        numerator, denominator = evidence
        value = float(numerator / denominator) if denominator else None
        good = value is not None and low <= value <= high
        if name == "enabled_noise" and value == high:
            good = False
        zero_intensity = name == "seasonal_ratio" and denominator == 0 and numerator > 0
        result[name] = dict(
            numerator=numerator,
            denominator=denominator,
            value=value,
            lower=low,
            upper=high,
            status="fail"
            if zero_intensity
            else ("undefined" if value is None else ("pass" if good else "fail")),
        )
    return result


def development_rows(warehouse_root, config, project):
    """Use each candidate row's own visible standing/activation anchor and dev role."""
    cfg = resolve(config)
    tables = read_warehouse(warehouse_root, ["organizations", "subscription_events"])
    org = tables["organizations"].copy()
    if project == "activation":
        org["cutoff_ts"] = org.signup_ts + pd.Timedelta(days=cfg.activation_days)
        rows = org
    elif project == "churn":
        dates = pd.date_range(cfg.history_start, cfg.history_end, inclusive="left", freq="MS")
        rows = org.merge(pd.DataFrame({"cutoff_ts": dates}), how="cross")
    else:
        raise ValueError("Unknown diagnostic target")
    block = make_role_splits(rows, cfg, project)["development"]
    rows = rows.iloc[list(block.indices)].reset_index(drop=True)
    role_count = len(rows)
    internal_count = int(rows.is_internal.sum())
    rows = rows.loc[~rows.is_internal].reset_index(drop=True)
    rows["_row"] = np.arange(len(rows))
    sub = tables["subscription_events"]
    sub = sub.loc[sub.event_ts.lt(block.label_as_of) & sub.ingested_ts.le(block.label_as_of)].copy()
    sub["state"] = sub.event_type.map(_STATE_AFTER)
    sub["order"] = sub.event_type.map({e: i for i, e in enumerate(SUBS)})
    sub = sub.sort_values(["org_id", "event_ts", "order", "event_id"])
    parts = []
    for start in range(0, len(rows), 10000):
        r = rows.iloc[start : start + 10000]
        joined = r[["_row", "org_id", "cutoff_ts"]].merge(sub, on="org_id")
        seen = joined.loc[
            joined.event_ts.lt(joined.cutoff_ts) & joined.ingested_ts.le(joined.cutoff_ts)
        ]
        known = seen.dropna(subset=["state"]).drop_duplicates("_row", keep="last").set_index("_row")
        eligible_mask = r._row.map(known.state).eq("ACTIVE")
        if project == "churn":
            anchors = (
                seen.loc[seen.event_type.isin(["started", "reactivated"])]
                .groupby("_row")
                .event_ts.max()
            )
            eligible_mask &= (r.cutoff_ts - r._row.map(anchors)).dt.days.ge(60)
        parts.append(r.loc[eligible_mask])
    eligible = (
        pd.concat(parts, ignore_index=True).drop(columns="_row")
        if parts
        else rows.drop(columns="_row")
    )
    if project == "activation":
        more = read_warehouse(warehouse_root, ["activity_daily", "tracking_incidents"])
        tables.update(more)
        result = activation_labels(
            tables,
            eligible,
            cfg.activation_days,
            block.label_as_of,
            lag_buffer=cfg.label_lag_days,
            outcome_start_day=cfg.activation_outcome_start_day,
            outcome_weeks=cfg.activation_outcome_weeks,
            min_active_weeks=cfg.activation_min_weeks,
        )
    else:
        result = churn_labels(
            tables,
            eligible,
            cfg.churn_horizon_days,
            cfg.churn_grace_days,
            block.label_as_of,
            lag_buffer=cfg.label_lag_days,
        )
    result.attrs["diagnostic_population"] = dict(
        role_mature_rows=role_count,
        internal_excluded=internal_count,
        status_or_tenure_excluded=len(rows) - len(eligible),
        mature_eligible=len(eligible),
    )
    return result, block


def _seasonality(warehouse_root, cfg, block):
    """Max/min month-of-year observed event intensity per paid org-day after warmup."""
    t = read_warehouse(warehouse_root, ["activity_daily", "subscription_events", "organizations"])
    org = t["organizations"].loc[lambda f: ~f.is_internal].set_index("org_id")
    activity = t["activity_daily"]
    start = max(block.row_start, cfg.history_start + pd.DateOffset(months=3))
    end = block.row_end
    act = activity.loc[
        activity.date.between(start, end, inclusive="left")
        & activity.ingested_ts.le(block.label_as_of)
        & activity.org_id.isin(org.index)
    ]
    act = act.loc[act.date.ge(act.org_id.map(org.signup_ts))].drop_duplicates()
    totals = act.groupby(act.date.dt.month).event_count.sum()
    sub = t["subscription_events"]
    events = sub.loc[
        sub.org_id.isin(org.index)
        & sub.event_ts.lt(end)
        & sub.ingested_ts.le(block.label_as_of)
        & sub.event_type.isin(["started", "lapsed", "reactivated"])
    ].sort_values(["org_id", "event_ts"])
    boundary = events.event_ts + pd.to_timedelta(
        events.event_type.ne("started").astype(int), unit="D"
    )
    next_event = boundary.groupby(events.org_id).shift(-1).fillna(end)
    paid = events.event_type.ne("lapsed")
    exposure_days = np.zeros(12)
    for month in pd.date_range(start, end, inclusive="left", freq="MS"):
        until = min(end, month + pd.DateOffset(months=1))
        days = (
            next_event.where(next_event.lt(until), until)
            - boundary.where(boundary.gt(month), month)
        ).dt.days.clip(lower=0)
        exposure_days[month.month - 1] += float(days.loc[paid].sum())
    exposure = pd.Series(exposure_days, index=range(1, 13))
    rates = totals.reindex(exposure.index, fill_value=0) / exposure.replace(0, np.nan)
    return (
        float(rates.max()),
        float(rates.min()),
        {
            str(m): {
                "events": int(totals.get(m, 0)),
                "paid_org_days": int(exposure[m]),
                "rate": None if pd.isna(rates.get(m)) else float(rates[m]),
            }
            for m in exposure.index
        },
    )


def qualifying_lapse_events(events, windows, horizon, grace):
    """Every distinct true lapse in an eligible horizon, suppressing all in-grace returns."""
    lapse = events.loc[
        events.event_type.eq("lapsed"), ["org_id", "event_id", "event_ts"]
    ].sort_values("event_ts")
    returns = (
        events.loc[events.event_type.eq("reactivated"), ["org_id", "event_ts"]]
        .rename(columns={"event_ts": "return_ts"})
        .sort_values("return_ts")
    )
    linked = pd.merge_asof(
        lapse,
        returns,
        by="org_id",
        left_on="event_ts",
        right_on="return_ts",
        direction="forward",
        allow_exact_matches=False,
    )
    no_return = linked.return_ts.isna() | linked.return_ts.gt(
        linked.event_ts + pd.Timedelta(days=grace)
    )
    risk = linked.loc[no_return].merge(windows[["org_id", "cutoff_ts"]], on="org_id")
    in_window = risk.event_ts.ge(risk.cutoff_ts) & risk.event_ts.lt(
        risk.cutoff_ts + pd.Timedelta(days=horizon)
    )
    return (
        risk.loc[in_window, list(lapse.columns)].drop_duplicates("event_id").sort_values("event_ts")
    )


def development_bands(warehouse_root, truth_root, config):
    from pathlib import Path
    from .oracle import load_checkpoints, replay

    private = Path(truth_root)
    cfg = resolve(config)
    act, ablock = development_rows(warehouse_root, cfg, "activation")
    churn, cblock = development_rows(warehouse_root, cfg, "churn")
    cohort = act.reset_index(drop=True)
    retained = cohort.label.notna().to_numpy()
    observed = cohort.label.loc[retained].to_numpy(dtype=int)
    checkpoint = load_checkpoints(private, cohort, cfg)
    states = checkpoint.state
    mean_engagement = replay(checkpoint, "activation", [0], cfg).outcome_mean_engagement
    # Core truth stores occurrences independent of observability and has no target column.
    core = pd.read_parquet(
        private / "core.parquet",
        filters=[("day", "<", (ablock.label_as_of - cfg.history_start).days)],
    )
    f = states[["id", "row_id", "signup"]].merge(core, on="id")
    f["week"] = (f.day - f.signup - cfg.activation_outcome_start_day) // 7
    active = (
        f.loc[f.week.between(0, cfg.activation_outcome_weeks - 1)].groupby("row_id").week.nunique()
    )
    weeks = active.reindex(range(len(states)), fill_value=0).to_numpy()
    enabled = cohort.mobile_tracking_enabled.to_numpy()[retained]
    noise = (weeks[retained] >= cfg.activation_min_weeks) != observed
    high = mean_engagement.to_numpy() > mean_engagement.median()
    high_at_cutoff = retained & (
        states.engagement.to_numpy() > states.engagement.loc[retained].median()
    )
    high_retained = retained & (mean_engagement.to_numpy() > mean_engagement.loc[retained].median())
    subs = read_warehouse(warehouse_root, ["subscription_events"])["subscription_events"]
    timely = subs.loc[subs.event_ts.lt(cblock.label_as_of)].copy()
    timely["ingested_ts"] = timely.event_ts
    true_churn = churn_labels(
        {"subscription_events": timely},
        churn[["org_id", "cutoff_ts"]],
        cfg.churn_horizon_days,
        cfg.churn_grace_days,
        cblock.label_as_of,
        lag_buffer=cfg.label_lag_days,
    )
    qualifying = qualifying_lapse_events(
        timely, churn, cfg.churn_horizon_days, cfg.churn_grace_days
    )
    qualifying["day"] = (qualifying.event_ts - cfg.history_start).dt.days
    truth_lapses = pd.read_parquet(
        private / "lapses.parquet",
        filters=[("day", "<", (cblock.label_as_of - cfg.history_start).days)],
    )
    truth_lapses["org_id"] = org_codes(truth_lapses.id)
    qualifying = qualifying.merge(truth_lapses, on=["org_id", "day"], validate="one_to_one")
    maximum, minimum, monthly = _seasonality(warehouse_root, cfg, cblock)
    result = evaluate_bands(
        dict(
            activation_rate=(int(observed.sum()), len(observed)),
            churn_rate=(int(churn.label.sum()), int(churn.label.count())),
            closure_share=(int(qualifying.closure.sum()), len(qualifying)),
            seasonal_ratio=(maximum, minimum),
            empty_week_high_engagement=(
                int(((weeks < cfg.activation_outcome_weeks) & high).sum()),
                int(high.sum()),
            ),
            enabled_noise=(int((noise & enabled).sum()), int(enabled.sum())),
        )
    )
    return {
        "bands": result,
        "monthly": monthly,
        "activation_label_as_of": ablock.label_as_of.isoformat(),
        "churn_label_as_of": cblock.label_as_of.isoformat(),
        "activation_incident_excluded": int(act.incident_excluded.sum()),
        "outcome_window_days_since_signup": [
            cfg.activation_outcome_start_day,
            cfg.activation_outcome_start_day + 7 * cfg.activation_outcome_weeks,
        ],
        "closure_mechanisms": {
            str(k): int(v) for k, v in qualifying.mechanism.value_counts().items()
        },
        "engagement_stratum": "strictly above cohort median of true mean daily engagement over the outcome window",
        "engagement_cohort": {
            **act.attrs["diagnostic_population"],
            "median": float(mean_engagement.median()),
            "ties_at_median": int(mean_engagement.eq(mean_engagement.median()).sum()),
            "incident_excluded_rows_included": int(act.incident_excluded.sum()),
        },
        "empty_week_above_median_outcome_engagement_retained_labels": {
            "empty": int(((weeks < cfg.activation_outcome_weeks) & high_retained).sum()),
            "rows": int(high_retained.sum()),
        },
        "empty_week_above_median_cutoff_engagement": {
            "empty": int(((weeks < cfg.activation_outcome_weeks) & high_at_cutoff).sum()),
            "rows": int(high_at_cutoff.sum()),
        },
        "tracking_disabled_noise": {
            "mismatches": int((noise & ~enabled).sum()),
            "rows": int((~enabled).sum()),
        },
        "churn_label_noise": {
            "mismatches": int((churn.label != true_churn.label).sum()),
            "rows": len(churn),
        },
        "unique_snapshot_orgs": int(churn.org_id.nunique()),
        "unique_true_lapses": len(qualifying),
    }
