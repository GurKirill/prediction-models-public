"""Evaluate temporal churn on the original, locally obtained Kaggle competition files."""

import argparse
from contextlib import contextmanager
from datetime import date, timedelta
import json
import math
from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory

import duckdb
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

TRAIN = tuple(date(2016, m, 1) for m in (7, 8, 9))
HOLDOUT = tuple(date(2016, m, 1) for m in (11, 12))
SOURCE_START = date(2015, 1, 1)
SOURCE_THROUGH = date(2017, 2, 28)
OUTCOME_THROUGH = date(2017, 1, 30)
LOOKBACK = 90
SAMPLE_MODULUS = 8
MODEL_PARAMS = {
    "max_iter": 120,
    "max_leaf_nodes": 15,
    "learning_rate": 0.06,
    "l2_regularization": 1.0,
    "min_samples_leaf": 100,
    "early_stopping": False,
    "random_state": 19,
}
KEYS = ["cutoff", "msno"]
FEATURES = [
    "recency_days",
    "active_days_7d",
    "active_days_30d",
    "active_days_previous_30d",
    "listen_seconds_30d",
    "listen_seconds_previous_30d",
    "distinct_tracks_last_30d_sum",
    "days_since_transaction",
    "days_until_expiry",
    "auto_renew",
    "cancelled",
    "plan_days",
]
TX_COLUMNS = {
    "msno": pa.string(),
    "transaction_date": pa.int32(),
    "membership_expire_date": pa.int32(),
    "is_cancel": pa.int8(),
    "is_auto_renew": pa.int8(),
    "payment_plan_days": pa.int32(),
}
LISTEN_COLUMNS = {
    "msno": pa.string(),
    "date": pa.int32(),
    "total_secs": pa.float64(),
    "num_unq": pa.int32(),
}


@contextmanager
def csv_batches(path, filename, columns):
    options = csv.ConvertOptions(include_columns=list(columns), column_types=columns)
    if path.suffix.lower() != ".7z":
        with csv.open_csv(
            path, read_options=csv.ReadOptions(block_size=16 << 20), convert_options=options
        ) as reader:
            yield reader
        return
    tar = which("bsdtar") or "tar"
    try:
        members = subprocess.check_output(
            [tar, "-tf", str(path)], text=True, stderr=subprocess.PIPE
        ).splitlines()
    except subprocess.CalledProcessError as exc:
        raise ValueError(
            f"Cannot list {path.name}. Use libarchive tar or extract the CSV first."
        ) from exc
    matches = [entry for entry in members if Path(entry).name == filename]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {filename} in {path.name}")
    # Stream the CSV without creating a second copy of the listening log.
    with subprocess.Popen(
        [tar, "-xOf", str(path), "--", matches[0]], stdout=subprocess.PIPE
    ) as archive:
        try:
            with csv.open_csv(
                archive.stdout,
                read_options=csv.ReadOptions(block_size=16 << 20),
                convert_options=options,
            ) as reader:
                yield reader
        except BaseException:
            if archive.poll() is None:
                archive.kill()
            raise
        finally:
            archive.stdout.close()
        if archive.wait() != 0:
            raise ValueError(f"Could not extract {filename} from {path.name}")


def load_transactions(db, path, modulus, end_date):
    with csv_batches(path, "transactions.csv", TX_COLUMNS) as raw:
        db.register("transaction_csv", raw)
        try:
            db.execute(
                """
                CREATE TABLE transaction_stage AS
                SELECT msno, CAST(try_strptime(transaction_date::VARCHAR, '%Y%m%d') AS DATE) AS tx_day,
                       CAST(try_strptime(membership_expire_date::VARCHAR, '%Y%m%d') AS DATE) AS expiry,
                       is_cancel AS cancelled, is_auto_renew AS auto_renew, payment_plan_days AS plan_days
                FROM transaction_csv
                WHERE msno IS NOT NULL AND msno <> '' AND hash(msno) % ? = 0
            """,
                [modulus],
            )
        finally:
            db.unregister("transaction_csv")
    rows, latest = db.execute("SELECT count(*), max(tx_day) FROM transaction_stage").fetchone()
    db.execute(
        """
        CREATE TABLE transactions AS
        SELECT * FROM transaction_stage
        WHERE tx_day <= ? AND expiry IS NOT NULL AND cancelled IN (0, 1)
    """,
        [end_date],
    )
    valid = db.execute("SELECT count(*) FROM transactions").fetchone()[0]
    db.execute("DROP TABLE transaction_stage")
    return {
        "sampled_rows": rows,
        "valid_rows": valid,
        "source_max_date": latest.isoformat() if latest else None,
    }


def set_cutoffs(db, cutoffs):
    db.execute("CREATE OR REPLACE TEMP TABLE cutoffs (cutoff DATE)")
    db.executemany("INSERT INTO cutoffs VALUES (?)", [(value,) for value in cutoffs])


def build_cohorts(db, cutoffs):
    set_cutoffs(db, cutoffs)
    db.execute("""
        CREATE TEMP TABLE latest_previous_day AS
        SELECT c.cutoff, t.msno, max(t.tx_day) AS tx_day
        FROM cutoffs c JOIN transactions t ON t.tx_day < c.cutoff
        GROUP BY c.cutoff, t.msno
    """)
    db.execute("""
        CREATE TEMP TABLE latest_state AS
        SELECT p.cutoff, p.msno, p.tx_day, min(t.expiry) AS first_expiry,
               max(t.expiry) AS expiry, min(t.cancelled) <> max(t.cancelled) AS conflicting_cancel,
               max(t.cancelled) AS cancelled, max(t.auto_renew) AS auto_renew, max(t.plan_days) AS plan_days
        FROM latest_previous_day p JOIN transactions t USING (msno, tx_day)
        GROUP BY p.cutoff, p.msno, p.tx_day
    """)
    db.execute("""
        CREATE TABLE cohorts AS
        SELECT cutoff, msno, tx_day, expiry, cancelled, auto_renew, plan_days
        FROM latest_state
        WHERE expiry >= cutoff AND expiry < cutoff + INTERVAL 1 MONTH
            AND first_expiry = expiry AND NOT conflicting_cancel
    """)
    counts = db.execute("""
        SELECT cutoff, count(*) FILTER (WHERE first_expiry <> expiry OR conflicting_cancel) AS ambiguous
        FROM latest_state GROUP BY cutoff ORDER BY cutoff
    """).fetchall()
    db.execute("DROP TABLE latest_state")
    db.execute("DROP TABLE latest_previous_day")
    return [
        {"cutoff": cutoff.isoformat(), "ambiguous_latest_day": ambiguous}
        for cutoff, ambiguous in counts
    ]


def stage_listens(db, path, cutoffs):
    users = db.sql("SELECT DISTINCT msno FROM cohorts").to_arrow_table()["msno"].combine_chunks()
    earliest = int((min(cutoffs) - timedelta(days=LOOKBACK)).strftime("%Y%m%d"))
    last_cutoff = int(max(cutoffs).strftime("%Y%m%d"))
    latest = 0
    scanned = 0
    observed_days = set()
    with csv_batches(path, "user_logs.csv", LISTEN_COLUMNS) as raw:

        def visible_batches():
            nonlocal latest, scanned
            for batch in raw:
                day = batch["date"]
                observed_days.update(
                    value for value in pc.unique(day).to_pylist() if value is not None
                )
                limit = pc.max(day).as_py()
                if limit is not None:
                    latest = max(latest, limit)
                scanned += len(batch)
                within = pc.and_(pc.greater_equal(day, earliest), pc.less(day, last_cutoff))
                window = batch.filter(within)
                eligible = window.filter(pc.is_in(window["msno"], value_set=users))
                if len(eligible):
                    yield eligible

        db.register("listen_csv", pa.RecordBatchReader.from_batches(raw.schema, visible_batches()))
        try:
            db.execute("""
                CREATE TABLE listening AS
                SELECT msno, CAST(try_strptime(date::VARCHAR, '%Y%m%d') AS DATE) AS listened_on,
                       total_secs, num_unq FROM listen_csv
                WHERE total_secs > 0 AND isfinite(total_secs)
            """)
        finally:
            db.unregister("listen_csv")
    staged = db.execute("SELECT count(*) FROM listening WHERE listened_on IS NOT NULL").fetchone()[
        0
    ]
    return {
        "source_max_date_yyyymmdd": latest,
        "scanned_rows": scanned,
        "staged_positive_rows": staged,
    }, {date.fromisoformat(f"{day:08}") for day in observed_days}


def verify_coverage(db, listening_days, cutoffs):
    """Check archive dates before treating missing records as inactivity or failed renewal."""
    expected_listening = {
        cutoff - timedelta(days=offset) for cutoff in cutoffs for offset in range(1, LOOKBACK + 1)
    }
    expected_transactions = {
        SOURCE_START + timedelta(days=offset)
        for offset in range((OUTCOME_THROUGH - SOURCE_START).days + 1)
    }
    transaction_days = {
        row[0] for row in db.execute("SELECT DISTINCT tx_day FROM transactions").fetchall()
    }
    for name, expected, actual in (
        ("listening", expected_listening, listening_days),
        ("transactions", expected_transactions, transaction_days),
    ):
        missing = expected - actual
        if missing:
            raise ValueError(
                f"{name} source has {len(missing)} missing required days, first {min(missing)}"
            )
    return {
        "listening_days_checked": len(expected_listening),
        "listening_first_required": min(expected_listening).isoformat(),
        "listening_last_required": max(expected_listening).isoformat(),
        "transaction_days_checked": len(expected_transactions),
        "transaction_first_required": SOURCE_START.isoformat(),
        "transaction_last_required": OUTCOME_THROUGH.isoformat(),
    }


def build_features(db):
    feature_rows = db.execute(
        """
        WITH activity AS (
            SELECT c.cutoff, c.msno, max(l.listened_on) AS last_listen,
                count(DISTINCT l.listened_on) FILTER (WHERE l.listened_on >= c.cutoff - 7) AS active_days_7d,
                count(DISTINCT l.listened_on) FILTER (WHERE l.listened_on >= c.cutoff - 30) AS active_days_30d,
                count(DISTINCT l.listened_on) FILTER (WHERE l.listened_on >= c.cutoff - 60
                    AND l.listened_on < c.cutoff - 30) AS active_days_previous_30d,
                sum(l.total_secs) FILTER (WHERE l.listened_on >= c.cutoff - 30) AS listen_seconds_30d,
                sum(l.total_secs) FILTER (WHERE l.listened_on >= c.cutoff - 60
                    AND l.listened_on < c.cutoff - 30) AS listen_seconds_previous_30d,
                sum(greatest(l.num_unq, 0)) FILTER (WHERE l.listened_on >= c.cutoff - 30)
                    AS distinct_tracks_last_30d_sum
            FROM cohorts c LEFT JOIN listening l ON l.msno = c.msno
                AND l.listened_on < c.cutoff AND l.listened_on >= c.cutoff - ?
            GROUP BY c.cutoff, c.msno
        )
        SELECT c.cutoff, c.msno, c.tx_day, a.last_listen,
            coalesce(c.cutoff - a.last_listen, ?) AS recency_days,
            a.active_days_7d, a.active_days_30d, a.active_days_previous_30d,
            coalesce(a.listen_seconds_30d, 0) AS listen_seconds_30d,
            coalesce(a.listen_seconds_previous_30d, 0) AS listen_seconds_previous_30d,
            coalesce(a.distinct_tracks_last_30d_sum, 0) AS distinct_tracks_last_30d_sum,
            c.cutoff - c.tx_day AS days_since_transaction, c.expiry - c.cutoff AS days_until_expiry,
            c.auto_renew, c.cancelled, c.plan_days
        FROM cohorts c JOIN activity a USING (cutoff, msno)
        ORDER BY c.cutoff, c.msno
    """,
        [LOOKBACK, LOOKBACK + 1],
    ).df()
    if (
        feature_rows.duplicated(KEYS).any()
        or (feature_rows.tx_day >= feature_rows.cutoff).any()
        or (feature_rows.last_listen >= feature_rows.cutoff).any()
    ):
        raise ValueError("Scoring features violate unique keys or the strict cutoff")
    return feature_rows


def label_cohorts(db, cutoffs):
    set_cutoffs(db, cutoffs)
    return db.execute("""
        SELECT c.cutoff, c.msno, c.expiry + 30 AS label_available_through,
               CASE WHEN EXISTS (
                   SELECT 1 FROM transactions t WHERE t.msno = c.msno
                       AND t.tx_day >= c.cutoff AND t.tx_day <= c.expiry + 30
                       AND t.cancelled = 0 AND t.expiry > c.expiry
               ) THEN 0 ELSE 1 END AS churn
        FROM cohorts c JOIN cutoffs s USING (cutoff)
    """).df()


def attach_labels(features, labels):
    joined = features.merge(labels, on=KEYS, how="left", validate="one_to_one")
    if len(joined) != len(labels) or joined.churn.isna().any():
        raise ValueError("Missing or extra labels for the scored cohort")
    return joined


def measures(rows, score, picked):
    positives = int(rows.churn.sum())
    if not 0 < positives < len(rows):
        raise ValueError("Both label classes must be present in an evaluation period")
    if not np.isfinite(rows[score]).all():
        raise ValueError("Scores must be finite on the complete evaluation cohort")
    true_positives = int(picked.churn.sum())
    return {
        "rows": len(rows),
        "positives": positives,
        "prevalence": positives / len(rows),
        "roc_auc": roc_auc_score(rows.churn, rows[score]),
        "top10_selected": len(picked),
        "top10_true_positives": true_positives,
        "top10_precision": true_positives / len(picked),
        "top10_recall": true_positives / positives,
    }


def summarize(rows, score):
    months, picks = [], []
    for cutoff, month in rows.groupby("cutoff", sort=True):
        ordered = month.sort_values([score, "msno"], ascending=[False, True])
        picked = ordered.head(math.ceil(len(ordered) / 10))
        picks.append(picked)
        months.append({"cutoff": cutoff.date().isoformat(), **measures(month, score, picked)})
    return months, measures(rows, score, pd.concat(picks))


def run(db, transactions, listens, output):
    all_cutoffs = TRAIN + HOLDOUT
    horizon = OUTCOME_THROUGH
    print("Reading KKBox transactions", flush=True)
    txn_audit = load_transactions(db, transactions, SAMPLE_MODULUS, horizon)
    if txn_audit["source_max_date"] != SOURCE_THROUGH.isoformat():
        raise ValueError("Expected the original transaction history through 2017-02-28")
    cohorts = build_cohorts(db, all_cutoffs)
    print("Streaming KKBox listening history", flush=True)
    activity_audit, listening_days = stage_listens(db, listens, all_cutoffs)
    if activity_audit["source_max_date_yyyymmdd"] != 20170228:
        raise ValueError("Expected the original listening history through 2017-02-28")
    coverage = verify_coverage(db, listening_days, all_cutoffs)
    features = build_features(db)
    actual_cutoffs = set(features.cutoff.dt.date.unique())
    if actual_cutoffs != set(all_cutoffs):
        raise ValueError("Expected nonempty cohorts for all fixed cutoffs")
    train = attach_labels(
        features.loc[features.cutoff.dt.date.isin(TRAIN)], label_cohorts(db, TRAIN)
    )
    if train.label_available_through.max().date() >= min(HOLDOUT) or train.churn.nunique() != 2:
        raise ValueError("Training labels must contain both classes and mature before holdout")
    print(f"Training on {len(train):,} earlier subscriber snapshots", flush=True)
    model = HistGradientBoostingClassifier(**MODEL_PARAMS).fit(train[FEATURES], train.churn)
    holdout = features.loc[features.cutoff.dt.date.isin(HOLDOUT)].copy()
    holdout["model"] = model.predict_proba(holdout[FEATURES])[:, 1]
    holdout["recency"] = holdout.recency_days
    joblib.dump({"model": model, "features": FEATURES}, output / "model.joblib")
    print(
        f"Evaluating the frozen scores for {len(holdout):,} late subscriber snapshots", flush=True
    )
    observed = attach_labels(holdout, label_cohorts(db, HOLDOUT))
    if observed.label_available_through.max().date() > horizon:
        raise ValueError("Holdout label extends beyond the verified outcome coverage")
    comparisons = {}
    for name in ("recency", "model"):
        months, pooled = summarize(observed, name)
        comparisons[name] = {"months": months, "pooled": pooled}
    results = {
        "source": {"transactions": transactions.name, "listens": listens.name},
        "versions": {"duckdb": duckdb.__version__, "pyarrow": pa.__version__},
        "sample_modulus": SAMPLE_MODULUS,
        "features": FEATURES,
        "model_params": MODEL_PARAMS,
        "cohort_audit": cohorts,
        "coverage": coverage,
        "transaction_audit": txn_audit,
        "activity_audit": activity_audit,
        "train": {
            "cutoffs": [d.isoformat() for d in TRAIN],
            "rows": len(train),
            "positives": int(train.churn.sum()),
            "unique_subscribers": train.msno.nunique(),
            "observed_through": train.label_available_through.max().date().isoformat(),
        },
        "holdout": {
            "cutoffs": [d.isoformat() for d in HOLDOUT],
            "unique_subscribers": holdout.msno.nunique(),
            "observed_through": observed.label_available_through.max().date().isoformat(),
            "subscribers_also_seen_in_training": len(set(train.msno) & set(holdout.msno)),
        },
        "comparisons": comparisons,
    }
    serialized = json.dumps(results, indent=2, allow_nan=False) + "\n"
    (output / "results.json").write_text(serialized)
    print(serialized, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transactions", type=Path, required=True, help="Original transactions.csv or .csv.7z"
    )
    parser.add_argument(
        "--listens", type=Path, required=True, help="Original user_logs.csv or .csv.7z"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New local directory for metrics and model"
    )
    args = parser.parse_args()
    for path in (args.transactions, args.listens):
        if not path.is_file():
            parser.error(f"Input file unavailable: {path}")
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="scratch-", dir=args.output) as scratch:
        with duckdb.connect(str(Path(scratch) / "kkbox.duckdb")) as db:
            db.execute("SET memory_limit = '3GB'")
            db.execute("SET threads = 4")
            db.execute("SET preserve_insertion_order = false")
            run(db, args.transactions, args.listens, args.output)


if __name__ == "__main__":
    main()
