"""Replay the KKBox cutoffs and evaluate the fitted model on subscribers absent from training."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import joblib
import numpy as np
import pandas as pd

from evaluate import (
    FEATURES,
    HOLDOUT,
    KEYS,
    OUTCOME_THROUGH,
    SAMPLE_MODULUS,
    SOURCE_THROUGH,
    TRAIN,
    attach_labels,
    build_cohorts,
    build_features,
    label_cohorts,
    load_transactions,
    stage_listens,
    summarize,
    verify_coverage,
)


@contextmanager
def before(db, cutoff, tables):
    """Temporarily replace input tables with rows strictly before the requested date."""
    db.execute("BEGIN TRANSACTION")
    try:
        for table, day in tables:
            db.execute(f"ALTER TABLE {table} RENAME TO {table}_full")
            db.execute(
                f"CREATE TEMP TABLE {table} AS SELECT * FROM {table}_full WHERE {day} < ?", [cutoff]
            )
        yield
    finally:
        db.execute("ROLLBACK")


def verify_as_of(db, features):
    checked = {}
    for cutoff in TRAIN + HOLDOUT:
        print(f"Replaying {cutoff} with future events removed", flush=True)
        original = features.loc[features.cutoff.eq(pd.Timestamp(cutoff))].reset_index(drop=True)
        with before(db, cutoff, (("transactions", "tx_day"), ("listening", "listened_on"))):
            db.execute("DROP TABLE cohorts")
            build_cohorts(db, (cutoff,))
            replay = build_features(db)
        pd.testing.assert_frame_equal(original, replay, check_exact=False, rtol=1e-12, atol=1e-9)
        max_delta = np.nanmax(
            np.abs(original[FEATURES].to_numpy(float) - replay[FEATURES].to_numpy(float))
        )
        checked[cutoff.isoformat()] = {
            "rows": len(original),
            "feature_count": len(FEATURES),
            "max_abs_numeric_delta": float(max_delta),
        }
    return checked


def compare(rows):
    comparisons = {}
    for score in ("recency", "model"):
        months, pooled = summarize(rows, score)
        comparisons[score] = {"months": months, "pooled": pooled}
    return comparisons


def verify_original(observed, reference):
    for score, metrics in observed.items():
        for current, saved in zip(
            metrics["months"] + [metrics["pooled"]],
            reference[score]["months"] + [reference[score]["pooled"]],
            strict=True,
        ):
            for name, value in current.items():
                if isinstance(value, float):
                    np.testing.assert_allclose(value, saved[name], atol=1e-12, rtol=0)
                elif value != saved[name]:
                    raise ValueError(f"Original {score} metric differs: {name}")


def run(db, transactions, listens, release, destination):
    reference = json.loads((release / "results.json").read_text())
    model_path = release / "model.joblib"
    model_hash = sha256(model_path.read_bytes()).hexdigest()
    saved = joblib.load(model_path)
    model = saved["model"]
    if saved["features"] != FEATURES or list(model.feature_names_in_) != FEATURES:
        raise ValueError("The original estimator has a different fitted feature schema")
    if any(model.get_params()[key] != value for key, value in reference["model_params"].items()):
        raise ValueError("The original estimator does not match the registered parameters")

    all_cutoffs = TRAIN + HOLDOUT
    tx = load_transactions(db, transactions, SAMPLE_MODULUS, OUTCOME_THROUGH)
    if tx["source_max_date"] != SOURCE_THROUGH.isoformat():
        raise ValueError("Unexpected transaction coverage")
    if tx != reference["transaction_audit"]:
        raise ValueError("Transactions differ from the original extraction audit")
    cohorts = build_cohorts(db, all_cutoffs)
    if cohorts != reference["cohort_audit"]:
        raise ValueError("Cohort summaries differ from the original fit")
    print("Streaming the original listening log", flush=True)
    activity, listening_days = stage_listens(db, listens, all_cutoffs)
    if activity != reference["activity_audit"]:
        raise ValueError("Listening history differs from the original extraction audit")
    coverage = verify_coverage(db, listening_days, all_cutoffs)
    features = build_features(db)
    audit = verify_as_of(db, features)

    labels = label_cohorts(db, TRAIN).sort_values(KEYS).reset_index(drop=True)
    with before(db, min(HOLDOUT), (("transactions", "tx_day"),)):
        replay = label_cohorts(db, TRAIN).sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(labels, replay)
    if labels.label_available_through.max().date() >= min(HOLDOUT):
        raise ValueError("A training label had not matured at the first holdout cutoff")
    train = attach_labels(features.loc[features.cutoff.dt.date.isin(TRAIN)], labels)
    train_subscribers = pd.Index(train.msno.unique())
    if (len(train), int(train.churn.sum()), len(train_subscribers)) != (
        reference["train"]["rows"],
        reference["train"]["positives"],
        reference["train"]["unique_subscribers"],
    ):
        raise ValueError("Training cohort counts differ from the original fit")
    holdout = features.loc[features.cutoff.dt.date.isin(HOLDOUT)].copy()
    if (
        not pd.MultiIndex.from_frame(train[KEYS])
        .intersection(pd.MultiIndex.from_frame(holdout[KEYS]))
        .empty
    ):
        raise ValueError("An identical subscriber snapshot appears in both roles")
    holdout["model"] = model.predict_proba(holdout[FEATURES])[:, 1]
    holdout["recency"] = holdout.recency_days
    unseen_mask = ~holdout.msno.isin(train_subscribers)
    unseen_subscribers = pd.Index(holdout.loc[unseen_mask, "msno"].unique())
    if not unseen_subscribers.intersection(train_subscribers).empty:
        raise ValueError("An unseen subscriber appears in an earlier fitting month")
    observed = attach_labels(holdout, label_cohorts(db, HOLDOUT))
    unseen = observed.loc[~observed.msno.isin(train_subscribers)]
    full_metrics = compare(observed)
    verify_original(full_metrics, reference["comparisons"])
    unseen_metrics = compare(unseen)
    overlap = holdout.msno.nunique() - len(unseen_subscribers)
    if overlap != reference["holdout"]["subscribers_also_seen_in_training"]:
        raise ValueError("Subscriber overlap differs from the original result")

    result = {
        "source": reference["source"],
        "versions": reference["versions"],
        "sample_modulus": SAMPLE_MODULUS,
        "features": FEATURES,
        "model_params": reference["model_params"],
        "train": reference["train"],
        "holdout": reference["holdout"],
        "cohort_audit": cohorts,
        "coverage": coverage,
        "transaction_audit": tx,
        "activity_audit": activity,
        "audit": {
            "cutoff_replays": audit,
            "train_labels_match_without_holdout_transactions": True,
            "train_holdout_snapshot_overlap": 0,
            "train_unseen_subscriber_overlap": 0,
            "original_holdout_metrics_reproduced": True,
            "model_refit": False,
            "model_sha256": model_hash,
        },
        "temporal_holdout": full_metrics,
        "unseen_subscribers": {
            "unique_subscribers": len(unseen_subscribers),
            "comparisons": unseen_metrics,
        },
    }
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    destination.write_text(rendered)
    print(json.dumps(result["unseen_subscribers"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transactions", type=Path, required=True)
    parser.add_argument("--listens", type=Path, required=True)
    parser.add_argument(
        "--release", type=Path, required=True, help="Trusted output from your own evaluate.py run"
    )
    parser.add_argument("--output", type=Path, required=True, help="Path for aggregate audit JSON")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="kkbox-audit-", dir=args.output.parent) as scratch:
        with duckdb.connect(str(Path(scratch) / "kkbox.duckdb")) as db:
            db.execute("SET memory_limit = '3GB'")
            db.execute("SET threads = 4")
            db.execute("SET preserve_insertion_order = false")
            run(db, args.transactions, args.listens, args.release, args.output)


if __name__ == "__main__":
    main()
