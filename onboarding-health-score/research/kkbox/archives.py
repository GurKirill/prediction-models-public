"""Read original KKBox CSV files, including ones stored in a 7z archive."""

import subprocess
from contextlib import contextmanager
from pathlib import Path
from shutil import which

import pyarrow as pa
from pyarrow import csv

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
