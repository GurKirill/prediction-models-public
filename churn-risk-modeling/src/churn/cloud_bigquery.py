"""Prepare BigQuery SQL and optionally deploy the smoke model with --execute."""

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
import re
from typing import Any, Literal

import pandas as pd

from .cloud_export import (
    CLASS_ORDER,
    MAX_MODEL_BYTES,
    OUTPUTS,
    Prediction,
    _input_name,
    artifact_inputs,
    assert_parity,
    input_keys,
)
from .cloud_smoke import SmokeRun, check_version, write_json


class CloudUnavailable(RuntimeError):
    """The requested connection to Google Cloud could not be opened."""


@dataclass(frozen=True)
class CloudConfig:
    project: str
    dataset: str
    location: str
    bucket: str
    prefix: str

    def __post_init__(self) -> None:
        patterns = {
            "project": r"[a-z][a-z0-9-]{4,28}[a-z0-9]",
            "dataset": r"[A-Za-z_][A-Za-z0-9_]{0,127}",
            "location": r"(?:US|EU|[a-z]+(?:-[a-z]+)+[0-9]+)",
            "bucket": r"[a-z0-9][a-z0-9_-]{1,61}[a-z0-9]",
            "prefix": r"[a-z0-9][a-z0-9_-]*(?:/[a-z0-9][a-z0-9_-]*)*",
        }
        for field, pattern in patterns.items():
            value = getattr(self, field)
            if not isinstance(value, str) or not re.fullmatch(pattern, value):
                raise ValueError(f"Invalid BigQuery/GCS {field}")
        if len(self.prefix) > 200:
            raise ValueError("Invalid GCS prefix length")

    @classmethod
    def from_json(cls, path: Path) -> "CloudConfig":
        value = json.loads(path.read_text(encoding="utf8"))
        if not isinstance(value, dict) or set(value) != {
            "project",
            "dataset",
            "location",
            "bucket",
            "prefix",
        }:
            raise ValueError(
                "Cloud config requires exactly project, dataset, location, bucket and prefix"
            )
        return cls(**value)


@dataclass(frozen=True)
class Queries:
    model_id: str
    input_table: str
    object_name: str
    model_uri: str
    import_sql: str
    predict_sql: str


def validate_locations(config: CloudConfig, dataset_location: str, bucket_location: str) -> None:
    if any(
        not isinstance(region, str) or region.casefold() != config.location.casefold()
        for region in (dataset_location, bucket_location)
    ):
        raise ValueError(
            "Configured location, BigQuery dataset region and GCS bucket region must match"
        )


def _sql(filename: str, **values: str) -> str:
    return (
        files("churn").joinpath("cloud_sql", filename).read_text(encoding="utf8").format(**values)
    )


def render_queries(
    config: CloudConfig,
    version: str,
    model: bytes,
    *,
    purpose: Literal["smoke", "export"] = "smoke",
) -> Queries:
    check_version(version)
    if purpose not in ("smoke", "export"):
        raise ValueError("Invalid deployment purpose")
    inputs = artifact_inputs(model)
    digest = sha256(model).hexdigest()
    model_name = f"churn_{purpose}_{version}_{digest[:16]}"
    model_id = f"{config.project}.{config.dataset}.{model_name}"
    input_table = f"{config.project}.{config.dataset}.{model_name}_inputs"
    object_name = f"{config.prefix}/{version}/{digest}/model.onnx"
    model_uri = f"gs://{config.bucket}/{object_name}"

    features = []
    for name in inputs.contract.columns:
        source = f"`{name}`"
        if name in inputs.vocab:
            known = inputs.vocab[name]
            alternatives = [
                f"WHEN CAST({source} AS BYTES) = FROM_HEX('{value.encode('utf8').hex()}') THEN {code}"
                for code, value in enumerate(known, start=2)
            ]
            value = " ".join([f"CASE WHEN {source} IS NULL THEN 0", *alternatives, "ELSE 1 END"])
        else:
            value = f"COALESCE(CAST({source} AS FLOAT64), CAST('NaN' AS FLOAT64))"
        features.append(f"{value} AS `{_input_name(name)}`")
    prediction = _sql(
        "predict.sql", model_id=model_id, input_table=input_table, inputs=",\n      ".join(features)
    )
    if len(prediction.encode("utf-8")) > 1_000_000:
        raise ValueError("Fitted vocabulary exceeds the GoogleSQL unresolved query size limit")
    return Queries(
        model_id,
        input_table,
        object_name,
        model_uri,
        _sql("create_model.sql", model_id=model_id, model_uri=model_uri),
        prediction,
    )


def allowed_model_bytes(path: Path) -> bytes:
    """Upload only verified ONNX graphs that contain their own weights."""
    if path.suffix != ".onnx" or path.is_symlink() or not path.is_file():
        raise ValueError("GCS upload allowlist requires a regular .onnx model file")
    if path.stat().st_size > MAX_MODEL_BYTES:
        raise ValueError("ONNX artifact exceeds the accepted import limit")
    data = path.read_bytes()
    artifact_inputs(data)
    return data


def verification_rows(model: bytes, x: pd.DataFrame, keys: pd.DataFrame) -> list[dict[str, object]]:
    spec = artifact_inputs(model)
    ordered = input_keys(spec.contract, x, keys)
    rows = []
    for (org, cutoff), values in zip(ordered, x.itertuples(index=False, name=None), strict=True):
        row: dict[str, object] = {"org_id": org, "cutoff_ts": cutoff}
        row.update(
            {
                name: None if pd.isna(value) else value if name in spec.vocab else float(value)
                for name, value in zip(spec.contract.columns, values, strict=True)
            }
        )
        rows.append(row)
    return rows


def _cloud_clients(config: CloudConfig):
    try:
        import google.auth
        from google.auth.exceptions import DefaultCredentialsError
        from google.cloud import bigquery, storage
    except ImportError as exc:
        raise CloudUnavailable(
            "Google SDK is missing; install the optional cloud dependency group"
        ) from exc
    try:
        credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
    except DefaultCredentialsError as exc:
        raise CloudUnavailable("Application Default Credentials are unavailable") from exc
    return (
        bigquery,
        bigquery.Client(project=config.project, credentials=credentials, location=config.location),
        storage.Client(project=config.project, credentials=credentials),
    )


def _cloud_predictions(result) -> tuple[tuple[Prediction, ...], list[dict[str, str]]]:
    expected = [
        ("org_id", "STRING", "NULLABLE"),
        ("cutoff_ts", "TIMESTAMP", "NULLABLE"),
        ("label", "INTEGER", "NULLABLE"),
        ("probabilities", "FLOAT", "REPEATED"),
        ("raw_score", "FLOAT", "NULLABLE"),
    ]
    types = {"INT64": "INTEGER", "FLOAT64": "FLOAT"}
    observed = [
        (field.name, types.get(field.field_type, field.field_type), field.mode)
        for field in result.schema
    ]
    if len(observed) != len(expected) or any(
        (name, dtype) != (wanted_name, wanted_dtype)
        or (mode != wanted_mode and (wanted_mode != "NULLABLE" or mode != "REQUIRED"))
        for (name, dtype, mode), (wanted_name, wanted_dtype, wanted_mode) in zip(
            observed, expected, strict=True
        )
    ):
        raise ValueError(f"BigQuery prediction output schema differs: {observed!r}")
    predictions = []
    for row in result:
        org, cutoff, label, probabilities, raw = (row[name] for name, _, _ in expected)
        if (
            not isinstance(org, str)
            or not org.strip()
            or not isinstance(cutoff, datetime)
            or cutoff.utcoffset() != timedelta(0)
            or type(label) is not int
            or type(raw) is not float
            or not isinstance(probabilities, (list, tuple))
            or any(type(value) is not float for value in probabilities)
        ):
            raise ValueError("Invalid BigQuery prediction value or row key")
        predictions.append(Prediction((org, cutoff.isoformat()), label, tuple(probabilities), raw))
    schema = [{"name": name, "type": dtype, "mode": mode} for name, dtype, mode in observed]
    return tuple(predictions), schema


def deploy_smoke(run: SmokeRun, config: CloudConfig, *, execute: bool = False) -> dict[str, Any]:
    """Write SQL and verification files locally. Contact Google Cloud only with --execute."""
    model = allowed_model_bytes(run.directory / "model.onnx")
    artifact_sha = sha256(model).hexdigest()
    if model != run.model or artifact_sha != run.report["artifact_sha256"]:
        raise ValueError("ONNX file no longer matches verified smoke artifact")
    queries = render_queries(config, run.version, model)
    inputs = verification_rows(model, run.features, run.keys)
    evidence = run.directory / ("cloud-execution" if execute else "cloud-plan")
    evidence.mkdir(exist_ok=False)
    queries_to_save = {"create-model.sql": queries.import_sql, "predict.sql": queries.predict_sql}
    for name, statement in queries_to_save.items():
        (evidence / name).write_text(statement, encoding="utf8")
    write_json(evidence / "verification-inputs.json", inputs)

    report: dict[str, Any] = {
        "cloud_status": "NOT_RUN",
        "version": run.version,
        "artifact_sha256": artifact_sha,
        "config": asdict(config),
        "model_id": queries.model_id,
        "model_uri": queries.model_uri,
        "input_table": queries.input_table,
        "class_order": list(CLASS_ORDER),
        "ordered_outputs": list(OUTPUTS),
        "local_parity": run.report["local_parity"],
        "jobs": {},
    }
    if not execute:
        write_json(evidence / "report.json", report)
        return report

    try:
        bigquery, bq, gcs = _cloud_clients(config)
        dataset = bq.get_dataset(f"{config.project}.{config.dataset}")
        bucket = gcs.get_bucket(config.bucket)
        validate_locations(config, dataset.location, bucket.location)
        report["observed_locations"] = {"dataset": dataset.location, "bucket": bucket.location}

        blob = bucket.blob(queries.object_name)
        blob.upload_from_string(
            model, content_type="application/octet-stream", if_generation_match=0
        )
        report["gcs_generation"] = blob.generation

        def wait_job(name, job):
            report["jobs"][name] = {
                "id": job.job_id,
                "project": job.project,
                "location": job.location,
            }
            result = job.result()
            if not job.location or job.location.casefold() != config.location.casefold():
                raise ValueError(f"BigQuery {name} job region differs from configured location")
            return result

        wait_job("import", bq.query(queries.import_sql, location=config.location))
        installed = bq.get_model(queries.model_id)
        spec = artifact_inputs(model)
        columns = [field.name for field in installed.feature_columns]
        outputs = [field.name for field in installed.label_columns]
        wanted_inputs = [_input_name(name) for name in spec.contract.columns]
        if sorted(columns) != sorted(wanted_inputs) or sorted(outputs) != sorted(OUTPUTS):
            raise ValueError("Imported model column names differ from the checked ONNX")
        if not installed.location or installed.location.casefold() != config.location.casefold():
            raise ValueError("Imported model region differs from the configured location")
        report["imported_schema"] = {"inputs": columns, "outputs": outputs}
        report["observed_locations"]["model"] = installed.location

        schema = [
            bigquery.SchemaField("org_id", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("cutoff_ts", "TIMESTAMP", mode="REQUIRED"),
        ]
        schema.extend(
            bigquery.SchemaField(name, "STRING" if name in spec.vocab else "FLOAT64")
            for name in spec.contract.columns
        )
        table = bigquery.Table(queries.input_table, schema=schema)
        table.expires = datetime.now(timezone.utc) + timedelta(days=1)
        bq.create_table(table, exists_ok=False)
        load_config = bigquery.LoadJobConfig(
            schema=schema, write_disposition="WRITE_EMPTY", create_disposition="CREATE_NEVER"
        )
        wait_job(
            "input_load",
            bq.load_table_from_json(
                inputs,
                queries.input_table,
                location=config.location,
                job_config=load_config,
            ),
        )
        predicted = wait_job("predict", bq.query(queries.predict_sql, location=config.location))
        observed, output_schema = _cloud_predictions(predicted)
        report["prediction_schema"] = output_schema
        expected = tuple(sorted(run.expected, key=lambda row: row.key))
        write_json(
            evidence / "cloud-predictions.json",
            {
                "python": [asdict(row) for row in expected],
                "bigquery": [asdict(row) for row in observed],
            },
        )
        report["cloud_parity"] = assert_parity(expected, observed)
        report["cloud_status"] = "PASSED"
    except Exception as exc:
        report["cloud_status"] = "UNAVAILABLE" if isinstance(exc, CloudUnavailable) else "FAILED"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        write_json(evidence / "report.json", report)
    return report
