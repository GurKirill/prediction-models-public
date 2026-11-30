"""Conditional Monte Carlo replay from private state and the pending arrival log."""

from dataclasses import dataclass
from pathlib import Path

from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from saas_sim.config import resolve
from saas_sim.engine import Calendar, advance, initialize
from saas_sim.simulator import fingerprint
from saas_sim.validation import DATE
from saas_sim.warehouse import Records, materialize, org_codes, timestamp
from temporal_ml.config import utc_series
from temporal_ml.label_paths import activation_path_labels, churn_path_labels
from temporal_ml.labels import activation_labels, churn_labels
from temporal_ml.pit import PITLoader


@dataclass
class Checkpoints:
    state: pd.DataFrame
    pending_tables: dict
    pending: pd.DataFrame
    incidents: pd.DataFrame
    source: str


def _state_before(config, cal, ids, cutoff, stage):
    # Recreate arbitrary C from its previous stored state; monthly and signup
    # scoring dates are direct indexed lookups. No future state enters this path.
    if stage is None:
        s = initialize(config, cal, ids)
        first = 0
    else:
        first = int(stage.cutoff_day.iloc[0])
        s = {c: stage[c].to_numpy(copy=True) for c in stage if c != "cutoff_day"}
    for day in range(first, cutoff):
        advance(s, day, 0, config, cal)
        witness = (s["id"] == 0) & (s["signup"] == day)
        s["lifetime"] += witness * 2
        s["last_activity"] = np.where(witness, day, s["last_activity"])
    return pd.DataFrame({**s, "cutoff_day": cutoff})


def load_checkpoints(truth_root, rows, config):
    cfg = resolve(config)
    private = Path(truth_root)
    source = (private / "fingerprint").read_text()
    if source != fingerprint(cfg):
        raise ValueError("Private checkpoint/config/source fingerprint mismatch")
    rows = rows.reset_index(drop=True).copy()
    if rows.empty:
        raise ValueError("Checkpoint selection is empty")
    for col in ("cutoff_ts", "label_as_of"):
        rows[col] = utc_series(rows[col], midnight=True)
    if rows.cutoff_ts.lt(cfg.history_start).any() or rows.cutoff_ts.ge(cfg.history_end).any():
        raise ValueError("Requested checkpoint outside simulation history")
    rows["row_id"] = np.arange(len(rows))
    rows["id"] = rows.org_id.str.removeprefix("org-").astype(int)
    if (
        not np.array_equal(org_codes(rows.id), rows.org_id)
        or not rows.id.between(0, cfg.organizations - 1).all()
    ):
        raise ValueError("Unknown organization in checkpoint selection")
    rows["cutoff_day"] = (rows.cutoff_ts - cfg.history_start).dt.days
    rows["asof_day"] = (rows.label_as_of - cfg.history_start).dt.days
    if (rows.label_as_of > cfg.history_end).any():
        raise ValueError("Extraction exceeds the generated observation period")
    connection = duckdb.connect()
    try:
        connection.execute("SET TimeZone='UTC'")
        connection.register(
            "requested", rows[["row_id", "org_id", "id", "cutoff_ts", "cutoff_day", "asof_day"]]
        )
        saved = connection.execute(
            """
            SELECT r.row_id, r.cutoff_day AS requested_day, c.* EXCLUDE(id), r.id
            FROM requested r ASOF LEFT JOIN read_parquet(?) c
            ON r.id=c.id AND r.cutoff_day>=c.cutoff_day ORDER BY r.row_id""",
            [str(private / "checkpoints.parquet")],
        ).df()
        parts = []
        cal = Calendar(cfg)
        for group, subset in saved.fillna({"cutoff_day": -1}).groupby(
            ["cutoff_day", "requested_day"]
        ):
            first, end = cast(tuple[int, int], group)
            stage = subset.drop(columns=["row_id", "requested_day"]).copy() if first >= 0 else None
            if stage is not None:
                # A left join can promote integer/boolean arrays to nullable columns.
                stage = stage.astype(
                    {k: v.dtype for k, v in initialize(cfg, cal, subset.id.to_numpy()).items()}
                )
            state = _state_before(cfg, cal, subset.id.to_numpy(), int(end), stage)
            state["row_id"] = subset.row_id.to_numpy()
            parts.append(state)
        state = pd.concat(parts).sort_values("row_id").reset_index(drop=True)
        state["asof_day"] = rows.asof_day
        if (state.cutoff_day < state.signup).any():
            raise ValueError("Checkpoint precedes signup")
        waiting = {}
        combined = []
        for name, occurrence in DATE.items():
            f = connection.execute(
                f"""
                 SELECT r.row_id,r.cutoff_day,e.*
                 FROM read_parquet(?) e JOIN requested r ON r.org_id=e.org_id
                 WHERE e.{occurrence}<r.cutoff_ts AND e.ingested_ts>r.cutoff_ts
                 ORDER BY r.row_id,e.{occurrence},e.ingested_ts""",
                [str(private / f"pending_{name}.parquet")],
            ).df()
            f[occurrence] = pd.to_datetime(f[occurrence], utc=True)
            f["ingested_ts"] = pd.to_datetime(f.ingested_ts, utc=True)
            waiting[name] = f
            combined.append(
                pd.DataFrame(
                    dict(
                        row_id=f.row_id,
                        cutoff_day=f.cutoff_day,
                        table=name,
                        day=(f[occurrence] - cfg.history_start).dt.days,
                        arrival=(f.ingested_ts - cfg.history_start).dt.days,
                    )
                )
            )
    finally:
        connection.close()
    return Checkpoints(
        state,
        waiting,
        pd.concat(combined, ignore_index=True),
        pd.read_parquet(private / "incidents.parquet"),
        source,
    )


def _covered(incidents, start_days, asof_days, width, cfg):
    days = start_days[:, None] + np.arange(width)
    result = np.zeros(days.shape, bool)
    reader = PITLoader({"tracking_incidents": incidents})
    for asof in np.unique(asof_days):
        mask = asof_days == asof
        known, _ = reader.read("tracking_incidents", timestamp(cfg, int(asof)))
        for row in known.loc[known.platform.eq("mobile")].itertuples():
            left = (row.start_ts - cfg.history_start).days
            end = asof if pd.isna(cast(Any, row.end_ts)) else (row.end_ts - cfg.history_start).days
            result[mask] |= (days[mask] >= left) & (days[mask] < end)
    return result


def _pending_lanes(cp, lane_rows, lanes, name):
    f = cp.pending_tables[name]
    if f.empty:
        return f.drop(columns=["row_id", "cutoff_day"]).iloc[:0].copy()
    expanded = pd.DataFrame({"row_id": lane_rows, "lane": lanes}).merge(f, on="row_id", how="inner")
    expanded["org_id"] = org_codes(expanded.lane)
    if "user_id" in expanded:
        expanded["user_id"] = expanded.org_id + expanded.user_id.str[-3:]
    if "event_id" in expanded:
        expanded["event_id"] = expanded.org_id + "|pending|" + expanded.event_id
    return expanded.drop(columns=["row_id", "cutoff_day", "lane"])


def _event_reference(cp, records, s, cfg, project, starts, asof, lane_rows):
    lanes = np.arange(len(starts))
    tables, _ = materialize(records, s, cfg, lane_ids=lanes)
    for name in DATE:
        pending = _pending_lanes(cp, lane_rows, lanes, name)
        if len(pending):
            tables[name] = pd.concat([tables[name], pending], ignore_index=True)
    tables["tracking_incidents"] = cp.incidents
    population = tables["organizations"].copy()
    population["cutoff_ts"] = timestamp(cfg, starts)
    labels = np.empty(len(starts), object)
    for end in np.unique(asof):
        mask = np.flatnonzero(asof == end)
        pop = population.iloc[mask]
        if project == "activation":
            offsets = (starts - s["signup"])[mask]
            for d in np.unique(offsets):
                selected = mask[offsets == d]
                f = activation_labels(
                    tables,
                    population.iloc[selected],
                    int(d),
                    timestamp(cfg, int(end)),
                    lag_buffer=cfg.label_lag_days,
                    outcome_start_day=cfg.activation_outcome_start_day,
                    outcome_weeks=cfg.activation_outcome_weeks,
                    min_active_weeks=cfg.activation_min_weeks,
                )
                labels[selected] = f.label.astype(object).to_numpy()
        else:
            f = churn_labels(
                tables,
                pop,
                cfg.churn_horizon_days,
                cfg.churn_grace_days,
                timestamp(cfg, int(end)),
                lag_buffer=cfg.label_lag_days,
            )
            labels[mask] = f.label.astype(object).to_numpy()
    return labels


def _chunk(cp, project, lane_rows, rollout, cfg, cal, full):
    state = cp.state.iloc[lane_rows]
    s = {
        col: state[col].to_numpy(copy=True)
        for col in state
        if col not in {"row_id", "cutoff_day", "asof_day"}
    }
    starts = state.cutoff_day.to_numpy()
    asof = state.asof_day.to_numpy()
    width = 7 * cfg.activation_outcome_weeks
    if project == "activation":
        offset = s["signup"] + cfg.activation_outcome_start_day - starts
        if (offset < 0).any() or (starts <= s["signup"]).any():
            raise ValueError("Activation prediction must lie between signup and outcome start")
        lengths = offset + width
    else:
        if (cal.dom[starts] != 1).any():
            raise ValueError("Churn snapshots must use monthly cutoffs")
        lengths = np.full(len(starts), cfg.churn_horizon_days + cfg.churn_grace_days)
        offset = np.zeros_like(lengths)
    duration = int(lengths.max())
    mature = asof >= starts + lengths + cfg.label_lag_days
    a = np.zeros((len(starts), duration), bool)
    b = np.zeros_like(a)
    truth = np.zeros_like(a)
    true_returns = np.zeros_like(a)
    engagement_sum = np.zeros(len(starts))
    records = Records() if full else None
    lanes = np.arange(len(starts))
    # Consume pending arrivals using exactly the same occurrence/as-of gates.
    # For primary prospective targets the occurrence window starts at/after C,
    # so historical pending events can become known but cannot enter the label.
    arrived = np.zeros(len(starts), int)
    pending = cp.pending
    if len(pending):
        prefix = pd.DataFrame({"row_id": lane_rows, "lane": lanes, "asof": asof}).merge(
            pending, on="row_id"
        )
        visible = prefix.loc[prefix.arrival <= prefix["asof"]]
        np.add.at(arrived, visible.lane.to_numpy(dtype=int), 1)
        if (visible.day >= starts[visible.lane.to_numpy(dtype=int)]).any():
            raise ValueError("Invalid pre-cutoff arrival queue")
    for step in range(duration):
        day = starts + step
        out = advance(s, day, rollout, cfg, cal)
        if project == "activation":
            engagement_sum += np.where(
                (step >= offset) & (step < offset + width), s["engagement"], 0.0
            )
        if records is not None:
            records.day(lanes, day, out)
        if project == "activation":
            a[:, step] = (out.counts[3] > 0) & (out.arrival[3] <= asof) & (day < asof)
            truth[:, step] = out.true_core > 0
        else:
            for mask, kind, _, arrival, _ in out.subs:
                known = (arrival <= asof) & (day < asof)
                if kind == "lapsed":
                    a[:, step] |= mask & known
                    truth[:, step] |= mask
                elif kind == "reactivated":
                    b[:, step] |= mask & known
                    true_returns[:, step] |= mask
    if project == "activation":
        indices = offset[:, None] + np.arange(width)
        core = np.take_along_axis(a, indices, axis=1)
        coverage = _covered(cp.incidents, starts + offset, asof, width, cfg)
        labels = activation_path_labels(
            core, coverage, s["tracking"], mature, cfg.activation_min_weeks
        )
        true_labels = activation_path_labels(
            np.take_along_axis(truth, indices, axis=1),
            np.zeros_like(core),
            s["tracking"],
            mature,
            cfg.activation_min_weeks,
        )
        weekly = np.asarray(np.take_along_axis(truth, indices, axis=1)).reshape(len(starts), -1, 7)
        empty_week = np.asarray(np.any(~np.any(weekly, axis=2), axis=1))
    else:
        labels = churn_path_labels(a, b, cfg.churn_horizon_days, cfg.churn_grace_days, mature)
        true_labels = churn_path_labels(
            truth, true_returns, cfg.churn_horizon_days, cfg.churn_grace_days, mature
        )
    if records is not None:
        labels = _event_reference(cp, records, s, cfg, project, starts, asof, lane_rows)
    result = pd.DataFrame(
        {
            "row_id": lane_rows,
            "rollout": rollout,
            "label": pd.array(labels, dtype="Int8"),
            "pending_arrivals": arrived,
        }
    )
    result["true_label"] = pd.array(true_labels, dtype="Int8")
    if project == "activation":
        result["empty_true_week"] = empty_week
        result["outcome_mean_engagement"] = engagement_sum / width
    return result


def replay(checkpoints, horizon, rollouts, config, *, full=False, chunk_size=8192):
    """Return one exact future outcome per row and rollout. K as an int means 1..K.

    horizon is 'activation' or 'churn'; durations come from the explicit Config.
    Include key zero explicitly for original-future parity audits.
    """
    cfg = resolve(config)
    if checkpoints.source != fingerprint(cfg):
        raise ValueError("Replay config does not match checkpoint source")
    if horizon not in {"activation", "churn"} or chunk_size < 1:
        raise ValueError("Unknown horizon or invalid chunk size")
    keys = (
        np.arange(1, rollouts + 1, dtype=int) if isinstance(rollouts, int) else np.asarray(rollouts)
    )
    if (
        not len(keys)
        or keys.dtype.kind not in "ui"
        or np.any(keys < 0)
        or len(np.unique(keys)) != len(keys)
    ):
        raise ValueError("Need distinct nonnegative rollout keys")
    rows = np.repeat(np.arange(len(checkpoints.state)), len(keys))
    keys = np.tile(keys, len(checkpoints.state))
    cal = Calendar(cfg)
    return pd.concat(
        [
            _chunk(
                checkpoints,
                horizon,
                rows[i : i + chunk_size],
                keys[i : i + chunk_size],
                cfg,
                cal,
                full,
            )
            for i in range(0, len(rows), chunk_size)
        ],
        ignore_index=True,
    )


def sample_strata(rows, *, positives, negatives, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for label, cap in [(1, positives), (0, negatives)]:
        part = rows.loc[rows.label.eq(label)]
        n = min(cap, len(part))
        if n:
            selected = part.iloc[np.sort(rng.choice(len(part), n, replace=False))].copy()
            selected["weight"] = len(part) / n
            selected["original_stratum"] = label
            parts.append(selected)
    if not parts:
        raise ValueError("No mature binary rows selected")
    return pd.concat(parts).reset_index(drop=True)


def summarize_paths(chosen, paths):
    draws = paths.loc[paths.rollout.ne(0)]
    if draws.duplicated(["row_id", "rollout"]).any():
        raise ValueError("Duplicate oracle path")
    stats = draws.groupby("row_id").label.agg(["count", "sum", "mean"]).reindex(range(len(chosen)))
    result = chosen.reset_index(drop=True).copy()
    result["rollouts"] = stats["count"]
    result["positive_paths"] = stats["sum"]
    result["probability"] = stats["mean"]
    result["mc_se"] = np.sqrt(result.probability * (1 - result.probability) / result.rollouts)
    from statsmodels.stats.proportion import proportion_confint

    low, high = proportion_confint(
        result.positive_paths.to_numpy(dtype=float),
        result.rollouts.to_numpy(dtype=float),
        method="wilson",
    )
    result["mc_low"] = low
    result["mc_high"] = high
    return result


def paired_oracle_auc(sample, *, project, model_probability=None, replicates, seed, pooled=False):
    """Whole-org percentile bootstrap conditional on Monte Carlo estimates."""
    if type(replicates) is not int or replicates < 1:
        raise ValueError("Bootstrap replicates must be a positive integer")
    f = sample.dropna(subset=["probability", "label"]).copy()
    if model_probability is not None:
        f["model"] = np.asarray(model_probability)[sample.index.get_indexer(f.index)]
    org, cluster = np.unique(f.org_id, return_inverse=True)
    groups = [np.arange(len(f))]
    if project not in {"activation", "churn"}:
        raise ValueError("Unknown target")
    if project == "churn" and not pooled:
        groups = list(f.groupby("cutoff_ts").indices.values())

    coverage = []

    def score(column, multiplicity):
        vals = []
        for g in groups:
            w = f.weight.to_numpy()[g] * multiplicity[cluster[g]]
            keep = w > 0
            y = f.label.to_numpy(dtype=int)[g][keep]
            if len(np.unique(y)) == 2:
                vals.append(roc_auc_score(y, f[column].to_numpy()[g][keep], sample_weight=w[keep]))
        if column == "probability":
            coverage.append(len(vals))
        return np.mean(vals) if vals else np.nan

    rng = np.random.default_rng(seed)
    columns = ["probability"] + (["model"] if model_probability is not None else [])
    point = [score(c, np.ones(len(org))) for c in columns]
    point_usable = coverage.pop()
    if point_usable:
        draws = []
        probabilities = np.full(len(org), 1 / len(org))
        for _ in range(replicates):
            mult = rng.multinomial(len(org), probabilities)
            draws.append([score(c, mult) for c in columns])
        boot = np.asarray(draws)
    else:
        # Resampling observed clusters cannot add a missing class to any snapshot.
        boot = np.full((replicates, len(columns)), np.nan)
        coverage = [0] * replicates

    def record(v, d):
        valid = d[np.isfinite(d)]
        return dict(
            estimate=float(v) if np.isfinite(v) else None,
            interval=np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
            valid_replicates=len(valid),
        )

    ans = {c: record(v, boot[:, i]) for i, (c, v) in enumerate(zip(columns, point, strict=True))}
    if len(columns) == 2:
        ans["oracle_minus_model"] = record(point[0] - point[1], boot[:, 0] - boot[:, 1])
    from .bands import evaluate_bands

    ans["oracle_band"] = evaluate_bands({"oracle_auc": ans["probability"]})["oracle_auc"]
    if ans["oracle_band"]["status"] == "undefined":
        if f.empty:
            reason = "no_usable_probabilities"
        elif f.label.nunique() == 1:
            reason = "single_realized_class"
        elif not point_usable:
            reason = "no_snapshot_with_both_classes"
        else:
            reason = "no_estimable_bootstrap_replicates"
        ans["oracle_band"]["reason"] = reason
    ans["snapshots"] = dict(total=len(groups), point_usable=point_usable, bootstrap_usable=coverage)
    ans["organizations"] = len(org)
    ans["positives"] = int(f.label.sum())
    ans["mean_mc_se"] = float(f.mc_se.mean()) if len(f) else None
    return ans
