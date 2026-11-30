"""Fit and evaluate a signup-relative engagement model on KKBox subscriptions."""

import argparse
import json
import math
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from archives import LISTEN_COLUMNS, csv_batches, load_transactions

TRAIN = (date(2016, 4, 1), date(2016, 8, 1))
HOLDOUT = (date(2016, 10, 1), date(2017, 1, 1))
WINDOW_END = HOLDOUT[1] + timedelta(days=54)
SOURCE_END = date(2017, 2, 28)
SAMPLE_MODULUS = 8
KEYS = ["msno", "signup"]
MEMBERS = {"msno": pa.string(), "registration_init_time": pa.string()}
FEATURES = [
    "active_days",
    "active_days_week1",
    "active_days_week2",
    "total_seconds",
    "seconds_week2",
    "sum_daily_distinct_tracks",
    "days_until_first_listen",
    "days_since_last_listen",
]
MODEL_PARAMS = {
    "max_iter": 120,
    "max_leaf_nodes": 15,
    "learning_rate": 0.06,
    "l2_regularization": 1.0,
    "min_samples_leaf": 100,
    "early_stopping": False,
    "random_state": 19,
}


def load_members(db, source):
    with csv_batches(source, "members_v3.csv", MEMBERS) as records:
        db.register("member_csv", records)
        try:
            db.execute("""
                CREATE TABLE member_rows AS
                SELECT msno, CAST(try_strptime(registration_init_time, '%Y%m%d') AS DATE) AS signup
                FROM member_csv
            """)
        finally:
            db.unregister("member_csv")
    db.execute("""
        CREATE TABLE registry AS
        SELECT msno, count(*) AS raw_rows, min(signup) AS signup,
               count(DISTINCT signup) > 1 AS conflicting_signup
        FROM member_rows WHERE msno IS NOT NULL AND msno <> '' GROUP BY msno
    """)
    missing_ids = db.execute(
        "SELECT count(*) FROM member_rows WHERE msno IS NULL OR msno = ''"
    ).fetchone()[0]
    missing_dates = db.execute("SELECT count(*) FROM member_rows WHERE signup IS NULL").fetchone()[
        0
    ]
    db.execute("DROP TABLE member_rows")
    names = [
        "unique_member_ids",
        "duplicate_member_ids",
        "conflicting_signup_ids",
        "ids_without_valid_date",
        "ids_with_unambiguous_date",
    ]
    counts = db.execute("""
        SELECT count(*), count(*) FILTER (WHERE raw_rows > 1), count(*) FILTER (WHERE conflicting_signup),
               count(*) FILTER (WHERE signup IS NULL),
               count(*) FILTER (WHERE signup IS NOT NULL AND NOT conflicting_signup) FROM registry
    """).fetchall()[0]
    return dict(zip(names, counts, strict=True)) | {
        "raw_rows_without_id": missing_ids,
        "raw_rows_without_parseable_date": missing_dates,
    }


def build_cohort(db):
    db.execute(
        """
        CREATE TABLE registrations AS
        SELECT msno, signup FROM registry
        WHERE NOT conflicting_signup AND hash(msno) % ? = 0
          AND ((signup >= ? AND signup < ?) OR (signup >= ? AND signup < ?))
    """,
        [SAMPLE_MODULUS, *TRAIN, *HOLDOUT],
    )
    db.execute("""
        CREATE TEMP TABLE pre_cutoff_state AS
        WITH last_day AS (
            SELECT r.msno, r.signup, max(t.tx_day) AS tx_day
            FROM registrations r JOIN transactions t ON t.msno = r.msno
                AND t.tx_day >= r.signup AND t.tx_day < r.signup + 14
            GROUP BY r.msno, r.signup
        )
        SELECT r.msno, r.signup, r.tx_day, min(t.expiry) AS first_expiry, max(t.expiry) AS expiry,
               min(t.cancelled) <> max(t.cancelled) AS conflicting_cancel
        FROM last_day r JOIN transactions t USING (msno, tx_day)
        GROUP BY r.msno, r.signup, r.tx_day
    """)
    db.execute("""
        CREATE TABLE cohort AS
        SELECT msno, signup FROM pre_cutoff_state
        WHERE expiry >= signup + 14 AND expiry = first_expiry AND NOT conflicting_cancel
    """)
    rows = db.execute("""
        SELECT date_trunc('month', r.signup)::DATE AS month, count(*) AS registrations,
               count(s.msno) AS with_pre_cutoff_transaction,
               count(*) FILTER (WHERE s.expiry <> s.first_expiry OR s.conflicting_cancel) AS ambiguous,
               count(c.msno) AS subscription_eligible
        FROM registrations r LEFT JOIN pre_cutoff_state s USING (msno, signup)
        LEFT JOIN cohort c USING (msno, signup) GROUP BY month ORDER BY month
    """).fetchall()
    db.execute("DROP TABLE pre_cutoff_state")
    names = [
        "registrations",
        "with_pre_cutoff_transaction",
        "ambiguous_last_day",
        "subscription_eligible",
    ]
    return [
        {"month": month.isoformat(), **dict(zip(names, counts, strict=True))}
        for month, *counts in rows
    ]


def stage_listens(db, source):
    users = db.sql("SELECT msno FROM cohort").to_arrow_table()["msno"].combine_chunks()
    earliest = int(TRAIN[0].strftime("%Y%m%d"))
    latest = int(WINDOW_END.strftime("%Y%m%d"))
    day_codes = set()
    scanned = 0
    next_update = 100_000_000
    with csv_batches(source, "user_logs.csv", LISTEN_COLUMNS) as records:

        def selected_batches():
            nonlocal scanned, next_update
            for batch in records:
                days = batch["date"]
                day_codes.update(code for code in pc.unique(days).to_pylist() if code is not None)
                scanned += len(batch)
                if scanned >= next_update:
                    print(f"Scanned {scanned:,} listening records", flush=True)
                    next_update += 100_000_000
                within = pc.and_(pc.greater_equal(days, earliest), pc.less_equal(days, latest))
                window = batch.filter(within)
                if len(window):
                    eligible = window.filter(pc.is_in(window["msno"], value_set=users))
                    if len(eligible):
                        yield eligible

        db.register(
            "listen_csv", pa.RecordBatchReader.from_batches(records.schema, selected_batches())
        )
        try:
            db.execute("""
                CREATE TABLE listen AS
                WITH dated AS (
                    SELECT msno, CAST(try_strptime(date::VARCHAR, '%Y%m%d') AS DATE) AS listened_on,
                           total_secs, num_unq FROM listen_csv
                    WHERE total_secs > 0 AND isfinite(total_secs)
                )
                SELECT d.* FROM dated d JOIN cohort c USING (msno)
                WHERE listened_on >= signup AND listened_on < signup + 56
            """)
        finally:
            db.unregister("listen_csv")
    observed = set()
    invalid = 0
    for code in day_codes:
        try:
            observed.add(date.fromisoformat(f"{code:08}"))
        except ValueError:
            invalid += 1
    return observed, {
        "scanned_rows": scanned,
        "invalid_distinct_date_codes": invalid,
        "positive_rows_within_cohort_horizons": db.execute(
            "SELECT count(*) FROM listen"
        ).fetchone()[0],
    }


def days_between(first, last):
    return {first + timedelta(days=offset) for offset in range((last - first).days + 1)}


def verify_coverage(db, listening_days, member_audit):
    if not listening_days or max(listening_days) != SOURCE_END:
        raise ValueError("Listening history does not reach the expected original archive end")
    transaction_days = {
        row[0] for row in db.execute("SELECT DISTINCT tx_day FROM transactions").fetchall()
    }
    expected = days_between(TRAIN[0], WINDOW_END)
    if expected - listening_days or expected - transaction_days:
        raise ValueError("The registration and outcome interval contains missing source days")
    complete_starts = [
        (day,)
        for day in sorted(listening_days)
        if days_between(day, day + timedelta(days=55)).issubset(listening_days)
    ]
    db.execute("CREATE TEMP TABLE complete_starts (signup DATE)")
    db.executemany("INSERT INTO complete_starts VALUES (?)", complete_starts)
    complete = db.execute("""
        SELECT count(*) FROM registry r JOIN complete_starts s USING (signup) WHERE NOT conflicting_signup
    """).fetchone()[0]
    billing_ids, in_members, date_match = db.execute(
        """
        WITH ids AS (SELECT DISTINCT msno FROM transactions WHERE tx_day BETWEEN ? AND ?)
        SELECT count(*), count(r.msno),
               count(*) FILTER (WHERE r.signup IS NOT NULL AND NOT r.conflicting_signup)
        FROM ids LEFT JOIN registry r USING (msno)
    """,
        [TRAIN[0], WINDOW_END],
    ).fetchone()
    if not billing_ids or not date_match:
        raise ValueError("No observable link between member registrations and the billing history")
    return member_audit | {
        "first_observed_listening_day": min(listening_days).isoformat(),
        "last_observed_listening_day": max(listening_days).isoformat(),
        "days_checked_in_both_sources": len(expected),
        "missing_days_in_experiment_interval": 0,
        "members_with_complete_56_day_listening_calendar": complete,
        "sampled_billing_ids_in_interval": billing_ids,
        "billing_ids_matched_to_members": in_members,
        "billing_ids_with_unambiguous_registration": date_match,
    }


def build_features(db):
    return db.execute("""
        SELECT c.msno, c.signup, max(l.listened_on) AS last_listen,
               count(DISTINCT l.listened_on) AS active_days,
               count(DISTINCT l.listened_on) FILTER (WHERE l.listened_on < signup + 7) AS active_days_week1,
               count(DISTINCT l.listened_on) FILTER (WHERE l.listened_on >= signup + 7) AS active_days_week2,
               coalesce(sum(l.total_secs), 0) AS total_seconds,
               coalesce(sum(l.total_secs) FILTER (WHERE l.listened_on >= signup + 7), 0) AS seconds_week2,
               coalesce(sum(greatest(l.num_unq, 0)), 0) AS sum_daily_distinct_tracks,
               coalesce(min(l.listened_on) - signup, 14) AS days_until_first_listen,
               coalesce(signup + 14 - max(l.listened_on), 15) AS days_since_last_listen
        FROM cohort c LEFT JOIN listen l ON l.msno = c.msno
            AND l.listened_on >= signup AND l.listened_on < signup + 14
        GROUP BY c.msno, c.signup ORDER BY c.signup, c.msno
    """).df()


def verify_feature_cutoff(db, features):
    if (
        features.msno.duplicated().any()
        or (features.last_listen >= features.signup + pd.Timedelta(days=14)).any()
    ):
        raise ValueError("Feature dates or subscriber keys violate the split")
    db.execute("BEGIN TRANSACTION")
    try:
        db.execute("ALTER TABLE listen RENAME TO listen_all")
        db.execute("""
            CREATE TEMP TABLE listen AS SELECT l.* FROM listen_all l JOIN cohort c USING (msno)
            WHERE l.listened_on >= signup AND l.listened_on < signup + 14
        """)
        prefix = build_features(db)
    finally:
        db.execute("ROLLBACK")
    pd.testing.assert_frame_equal(
        features.sort_values(["signup", "msno"]).reset_index(drop=True),
        prefix,
        check_exact=False,
        rtol=1e-12,
        atol=1e-9,
    )
    return {"matched_rows": len(prefix), "checked_features": len(FEATURES)}


def build_labels(db, start, end):
    return db.execute(
        """
        SELECT c.msno, c.signup,
               count(DISTINCT (l.listened_on - (c.signup + 28)) // 7) AS active_weeks,
               (count(DISTINCT (l.listened_on - (c.signup + 28)) // 7) >= 3)::INTEGER AS label
        FROM cohort c LEFT JOIN listen l ON l.msno = c.msno
            AND l.listened_on >= c.signup + 28 AND l.listened_on < c.signup + 56
        WHERE c.signup >= ? AND c.signup < ? GROUP BY c.msno, c.signup
    """,
        [start, end],
    ).df()


def attach(rows, labels):
    joined = rows.merge(labels, on=KEYS, how="left", validate="one_to_one")
    if len(joined) != len(labels) or joined.label.isna().any():
        raise ValueError("Feature and label cohorts do not match")
    return joined


def metrics(rows, score, selected):
    positives = int(rows.label.sum())
    found = int(selected.label.sum())
    if not 0 < positives < len(rows) or not np.isfinite(rows[score]).all():
        raise ValueError("Evaluation requires both classes and finite scores")
    return {
        "rows": len(rows),
        "positives": positives,
        "prevalence": positives / len(rows),
        "roc_auc": roc_auc_score(rows.label, rows[score]),
        "average_precision": average_precision_score(rows.label, rows[score]),
        "top10_selected": len(selected),
        "top10_true_positives": found,
        "top10_precision": found / len(selected),
        "top10_recall": found / positives,
    }


def summarize(rows, score):
    months, picks = [], []
    for when, month in rows.groupby(rows.signup.dt.to_period("M"), sort=True):
        selection = month.sort_values([score, "msno"], ascending=[False, True]).head(
            math.ceil(len(month) / 10)
        )
        months.append({"signup_month": str(when), **metrics(month, score, selection)})
        picks.append(selection)
    return {"months": months, "pooled": metrics(rows, score, pd.concat(picks))}


def run(db, members, transactions, listens, output):
    print("Reading KKBox registrations and subscription history", flush=True)
    member_audit = load_members(db, members)
    tx = load_transactions(db, transactions, SAMPLE_MODULUS, WINDOW_END)
    if tx["source_max_date"] != SOURCE_END.isoformat():
        raise ValueError("Unexpected transaction archive coverage")
    cohorts = build_cohort(db)
    if len(cohorts) != 7 or any(c["subscription_eligible"] == 0 for c in cohorts):
        raise ValueError("A planned signup month has no supporting subscribed population")
    print(
        "Eligible cohorts: "
        + ", ".join(f"{c['month'][:7]} {c['subscription_eligible']:,}" for c in cohorts),
        flush=True,
    )
    print("Streaming KKBox listening history", flush=True)
    listening_days, listens_audit = stage_listens(db, listens)
    coverage = verify_coverage(db, listening_days, member_audit)
    print("Registration links and complete 56-day windows verified", flush=True)
    features = build_features(db)
    replay = verify_feature_cutoff(db, features)
    is_train = features.signup < pd.Timestamp(TRAIN[1])
    early = features.loc[is_train]
    late = features.loc[~is_train].copy()
    latest_training_maturity = early.signup.max().date() + timedelta(days=56)
    if latest_training_maturity > HOLDOUT[0] or not set(early.msno).isdisjoint(late.msno):
        raise ValueError("Training outcomes do not mature before the holdout or IDs overlap")
    train = attach(early, build_labels(db, *TRAIN))
    if train.label.nunique() != 2:
        raise ValueError("Training has fewer than two outcome classes")
    print(f"Training on {len(train):,} subscribers", flush=True)
    model = HistGradientBoostingClassifier(**MODEL_PARAMS).fit(train[FEATURES], train.label)
    late["model"] = model.predict_proba(late[FEATURES])[:, 1]
    late["active_days_baseline"] = late.active_days
    joblib.dump({"model": model, "features": FEATURES}, output / "model.joblib")
    print(f"Evaluating frozen predictions for {len(late):,} later registrations", flush=True)
    held = attach(late, build_labels(db, *HOLDOUT))
    by_month = (
        features.groupby(features.signup.dt.to_period("M"))
        .active_days.agg(
            rows="size", without_early_listening=lambda counts: int(counts.eq(0).sum())
        )
        .reset_index()
    )
    by_month["signup"] = by_month.signup.astype(str)
    result = {
        "sources": {
            "members": members.name,
            "transactions": transactions.name,
            "listening": listens.name,
        },
        "versions": {
            "duckdb": duckdb.__version__,
            "pyarrow": pa.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "sample_modulus": SAMPLE_MODULUS,
        "model_params": MODEL_PARAMS,
        "features": FEATURES,
        "coverage": coverage,
        "cohorts": cohorts,
        "early_listening_support": json.loads(by_month.to_json(orient="records")),
        "transaction_audit": tx,
        "listening_audit": listens_audit,
        "audit": {
            "feature_replay": replay,
            "subscriber_overlap": 0,
            "latest_training_label_maturity": latest_training_maturity.isoformat(),
            "last_required_holdout_event_day": WINDOW_END.isoformat(),
        },
        "train": {
            "from": TRAIN[0].isoformat(),
            "through_exclusive": TRAIN[1].isoformat(),
            "rows": len(train),
            "positives": int(train.label.sum()),
        },
        "holdout": {
            "from": HOLDOUT[0].isoformat(),
            "through_exclusive": HOLDOUT[1].isoformat(),
            "rows": len(held),
            "positives": int(held.label.sum()),
        },
        "comparisons": {name: summarize(held, name) for name in ("active_days_baseline", "model")},
    }
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (output / "results.json").write_text(serialized)
    print(serialized, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Directory of original CSVs or 7z archives"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for the fitted model and aggregate metrics",
    )
    args = parser.parse_args()
    inputs = []
    for name in ("members_v3.csv", "transactions.csv", "user_logs.csv"):
        csv = args.data / name
        archive = args.data / f"{name}.7z"
        path = archive if archive.is_file() else csv
        if not path.is_file():
            parser.error(f"Missing {name} or {name}.7z in {args.data}")
        inputs.append(path)
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="kkbox-onboarding-", dir=args.output) as scratch:
        with duckdb.connect(str(Path(scratch) / "onboarding.duckdb")) as db:
            db.execute("SET memory_limit = '4GB'")
            db.execute("SET threads = 4")
            db.execute("SET preserve_insertion_order = false")
            run(db, *inputs, args.output)


if __name__ == "__main__":
    main()
