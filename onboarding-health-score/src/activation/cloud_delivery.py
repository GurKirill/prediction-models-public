"""Generate BigQuery SQL locally. Cloud smoke execution requires an explicit request."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib import import_module
from importlib.resources import files
import json
from pathlib import Path
import re
from typing import Iterable, Mapping
from uuid import uuid4

from .cloud_model import (
    CLOUD_ATOL,
    KEYS,
    OUTPUTS,
    LocalONNX,
    Observation,
    ServingSchema,
    compare_observations,
)
from .cloud_smoke import ARTIFACT, SmokeRun


_NAME = r"[a-zA-Z_][a-zA-Z0-9_]{0,127}"
_VERSION = r"[a-z][a-z0-9_]{0,31}"
_PREFIX_COMPONENT = r"[a-zA-Z0-9_][a-zA-Z0-9_-]{0,63}"
_SCRIPTS = ("activation_cloud_load.py", "activation_cloud_retrain.py")
_REPO_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
_RESULT_SCHEMA = (
    ("org_id", "STRING", "NULLABLE"),
    ("cutoff_ts", "TIMESTAMP", "NULLABLE"),
    ("label", "INT64", "NULLABLE"),
    ("probabilities", "FLOAT64", "REPEATED"),
    ("raw_score", "FLOAT64", "NULLABLE"),
)


@dataclass(frozen=True)
class CloudConfig:
    project: str
    dataset: str
    location: str
    bucket: str
    prefix: str
    upload_scripts: bool = False

    def __post_init__(self) -> None:
        patterns = {
            "project": r"[a-z][a-z0-9-]{4,28}[a-z0-9]",
            "dataset": _NAME,
            "location": r"(?:US|EU|[a-z]+(?:-[a-z]+)+[0-9]+)",
            "bucket": r"[a-z0-9][a-z0-9_.-]{1,61}[a-z0-9]",
            "prefix": rf"{_PREFIX_COMPONENT}(?:/{_PREFIX_COMPONENT}){{0,7}}",
        }
        for name, pattern in patterns.items():
            value = getattr(self, name)
            if not isinstance(value, str) or not re.fullmatch(pattern, value):
                raise ValueError(f"Invalid cloud {name}")
        if ".." in self.bucket or re.fullmatch(r"\d+(?:\.\d+){3}", self.bucket):
            raise ValueError("Invalid cloud bucket")
        if type(self.upload_scripts) is not bool:
            raise ValueError("upload_scripts must be a JSON boolean")

    @classmethod
    def from_json(cls, path: Path) -> "CloudConfig":
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    @property
    def dataset_id(self) -> str:
        return f"{self.project}.{self.dataset}"


@dataclass(frozen=True)
class Upload:
    name: str
    path: Path
    sha256: str

    def verified_bytes(self) -> bytes:
        if self.path.is_symlink() or not self.path.is_file():
            raise ValueError("Permitted upload requires a plain file")
        content = self.path.read_bytes()
        if sha256(content).hexdigest() != self.sha256:
            raise ValueError(f"Upload SHA differs for {self.path.name}")
        return content


@dataclass(frozen=True)
class DeploymentPlan:
    config: CloudConfig
    version: str
    artifact_sha256: str
    model_id: str
    input_table_id: str
    model_uri: str
    create_sql: str
    predict_sql: str
    uploads: tuple[Upload, ...]
    status: str = "NOT_RUN"

    def audit(self) -> dict:
        return {
            "status": self.status,
            "config": asdict(self.config),
            "version": self.version,
            "artifact_sha256": self.artifact_sha256,
            "model_id": self.model_id,
            "input_table_id": self.input_table_id,
            "model_uri": self.model_uri,
            "create_sql": self.create_sql,
            "predict_sql": self.predict_sql,
            "uploads": {obj.name: obj.sha256 for obj in self.uploads},
            "class_order": [0, 1],
            "absolute_tolerance": CLOUD_ATOL,
            "output_schema": _RESULT_SCHEMA,
        }


def _sql_template(name: str, **values: str) -> str:
    return (
        files("activation").joinpath("cloud_sql", name).read_text(encoding="utf-8").format(**values)
    )


@dataclass(frozen=True)
class ExportedModel:
    artifact: Path
    sha256: str
    schema: ServingSchema


def _allowed_uploads(
    run: SmokeRun | ExportedModel, object_root: str, scripts: bool
) -> tuple[Upload, ...]:
    model = Upload(f"{object_root}/{ARTIFACT}", run.artifact, run.sha256)
    content = model.verified_bytes()
    from onnx import load_model_from_string
    from onnx.external_data_helper import uses_external_data

    graph = load_model_from_string(content)
    if any(uses_external_data(tensor) for tensor in graph.graph.initializer):
        raise ValueError("This ONNX serving artifact cannot refer to external weights")
    LocalONNX(content, run.schema)
    if not scripts:
        return (model,)
    wrappers = []
    for name in _SCRIPTS:
        file = _REPO_SCRIPTS / name
        if file.is_symlink() or not file.is_file() or not file.stat().st_mode & 0o111:
            raise ValueError(f"Missing repository executable {name}")
        wrappers.append(
            Upload(f"{object_root}/{name}", file, sha256(file.read_bytes()).hexdigest())
        )
    return (model, *wrappers)


def _projection(run: SmokeRun | ExportedModel) -> str:
    columns = []
    for name in run.schema.contract.columns:
        if not re.fullmatch(_NAME, name) or name.casefold() in {*KEYS, *OUTPUTS}:
            raise ValueError("Unsafe serving feature column name")
        quoted = f"`{name}`"
        if name in run.schema.contract.categorical:
            value = f"IFNULL({quoted}, '')"
            missing = f"{quoted} IS NULL"
        else:
            value = (
                f"CASE WHEN IS_INF({quoted}) THEN ERROR('Infinite value for {name}') "
                f"WHEN IS_NAN({quoted}) THEN 0.0 ELSE IFNULL({quoted}, 0.0) END"
            )
            missing = f"({quoted} IS NULL OR IFNULL(IS_NAN({quoted}), FALSE))"
        columns.extend([f"{value} AS {quoted}", f"{missing} AS `{name}__missing`"])
    return ",\n".join(f"      {column}" for column in columns)


def prepare_deployment(
    run: SmokeRun | ExportedModel, config: CloudConfig, version: str
) -> DeploymentPlan:
    """Build the SQL and list the files to upload without opening a cloud connection."""
    if not isinstance(version, str) or not re.fullmatch(_VERSION, version):
        raise ValueError(
            "Invalid version; use a letter followed by lowercase letters, digits or underscores"
        )
    if isinstance(run, SmokeRun):
        run.schema.validate(run.frame, run.keys)
        model_prefix, table_prefix = "activation_smoke", "activation_probe"
    elif isinstance(run, ExportedModel):
        model_prefix, table_prefix = "activation_export", "activation_features"
    else:
        raise TypeError("Expected a verified deployment artifact")
    digest = run.sha256[:12]
    model_id = f"{config.dataset_id}.{model_prefix}_{version}_{digest}"
    table_id = f"{config.dataset_id}.{table_prefix}_{version}_{digest}"
    object_root = f"{config.prefix}/{version}-{digest}"
    model_uri = f"gs://{config.bucket}/{object_root}/{ARTIFACT}"
    uploads = _allowed_uploads(run, object_root, config.upload_scripts)
    return DeploymentPlan(
        config,
        version,
        run.sha256,
        model_id,
        table_id,
        model_uri,
        _sql_template("import_model.sql", model_id=model_id, model_uri=model_uri),
        _sql_template(
            "predict.sql",
            model_id=model_id,
            input_table_id=table_id,
            input_projection=_projection(run),
        ),
        uploads,
    )


def compare_cloud_rows(
    expected: Iterable[Observation],
    schema: Iterable[tuple[str, str, str]],
    rows: Iterable[Mapping],
) -> dict:
    """Check BigQuery's field types before comparing predictions by key."""
    aliases = {"INTEGER": "INT64", "FLOAT": "FLOAT64"}
    canonical = tuple((name, aliases.get(kind, kind), mode) for name, kind, mode in schema)
    if canonical != _RESULT_SCHEMA:
        raise ValueError(f"Unexpected BigQuery prediction schema: {canonical}")
    observations = []
    for row in rows:
        if set(row) != {*KEYS, *OUTPUTS}:
            raise ValueError("Unexpected BigQuery result fields")
        observations.append(Observation.from_record(row))
    return compare_observations(expected, observations, atol=CLOUD_ATOL)


class CloudUnavailable(RuntimeError):
    """The optional Google Cloud SDK or Application Default Credentials are unavailable."""


def _connect(config: CloudConfig):
    try:
        import google.auth
        from google.auth.exceptions import DefaultCredentialsError
        from google.cloud import bigquery

        storage = import_module("google.cloud.storage")
    except ImportError as exc:
        raise CloudUnavailable("Install the cloud dependency group before execution") from exc
    try:
        credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
    except DefaultCredentialsError as exc:
        raise CloudUnavailable("Application Default Credentials unavailable") from exc
    return (
        bigquery,
        bigquery.Client(project=config.project, location=config.location, credentials=credentials),
        storage.Client(project=config.project, credentials=credentials),
    )


def _match_location(expected: str, actual: str | None, resource: str) -> None:
    if actual is None or actual.casefold() != expected.casefold():
        raise ValueError(f"{resource} location is {actual!r}, expected {expected!r}")


def _job_reference(report: dict, job, role: str, planned_id: str) -> None:
    report["jobs"][role] = {
        "job_id": job.job_id,
        "location": job.location,
        "project": job.project,
    }
    _match_location(report["config"]["location"], job.location, f"{role} job")
    if job.job_id != planned_id or job.project != report["config"]["project"]:
        raise ValueError(f"Unexpected {role} job reference")


def _run_bigquery(
    run: SmokeRun, config: CloudConfig, plan: DeploymentPlan, report: dict, attempt: str
) -> None:
    api, bq, gcs = _connect(config)
    dataset = bq.get_dataset(config.dataset_id)
    report["dataset_location"] = dataset.location
    _match_location(config.location, dataset.location, "BigQuery dataset")
    bucket = gcs.get_bucket(config.bucket)
    report["bucket_location"] = bucket.location
    _match_location(config.location, bucket.location, "Cloud Storage bucket")

    input_rows = run.input_rows
    input_schema = [
        api.SchemaField("org_id", "STRING", mode="REQUIRED"),
        api.SchemaField("cutoff_ts", "TIMESTAMP", mode="REQUIRED"),
        *[
            api.SchemaField(
                name, "STRING" if name in run.schema.contract.categorical else "FLOAT64"
            )
            for name in run.schema.contract.columns
        ],
    ]
    report["uploaded"] = {}
    for file in plan.uploads:
        blob = bucket.blob(file.name)
        content_type = "application/octet-stream" if file.path.name == ARTIFACT else "text/x-python"
        blob.upload_from_string(
            file.verified_bytes(),
            content_type=content_type,
            if_generation_match=0,
        )
        report["uploaded"][file.name] = {"generation": blob.generation, "sha256": file.sha256}

    create_id, load_id, predict_id = (
        f"activation_{attempt}_{role}" for role in ("create", "load", "predict")
    )
    report["planned_job_ids"] = {"create": create_id, "load": load_id, "predict": predict_id}
    create = bq.query(plan.create_sql, job_id=create_id, location=config.location)
    _job_reference(report, create, "create", create_id)
    create.result()
    report["jobs"]["create"]["state"] = create.state

    bq.create_table(api.Table(plan.input_table_id, schema=input_schema))
    load = bq.load_table_from_json(
        input_rows,
        plan.input_table_id,
        job_id=load_id,
        location=config.location,
        job_config=api.LoadJobConfig(
            schema=input_schema, write_disposition="WRITE_EMPTY", create_disposition="CREATE_NEVER"
        ),
    )
    _job_reference(report, load, "load", load_id)
    load.result()
    report["jobs"]["load"]["state"] = load.state

    prediction = bq.query(plan.predict_sql, job_id=predict_id, location=config.location)
    _job_reference(report, prediction, "predict", predict_id)
    result = prediction.result()
    report["jobs"]["predict"]["state"] = prediction.state
    fields = [(field.name, field.field_type, field.mode) for field in result.schema]
    rows = [dict(row) for row in result]
    report["result_schema"] = fields
    report["bigquery_predictions"] = rows
    report["cloud_parity"] = compare_cloud_rows(run.expected, fields, rows)
    report["status"] = "PARITY_VERIFIED"


def _report_json(value):
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Unsupported audit JSON value {type(value).__name__}")


def _finite_json(value):
    # Keep a record of invalid outputs so a failed comparison can be diagnosed.
    if isinstance(value, float) and not (-float("inf") < value < float("inf")):
        return repr(value)
    if isinstance(value, dict):
        return {name: _finite_json(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(item) for item in value]
    return value


def deploy_smoke(run: SmokeRun, config: CloudConfig, version: str) -> dict:
    """Execute the prepared plan and persist a local audit, including failures."""
    plan = prepare_deployment(run, config, version)
    attempt = uuid4().hex
    report = plan.audit() | {
        "status": "STARTED",
        "jobs": {},
        "attempt": attempt,
        "inputs": run.input_rows,
        "python_predictions": [row.as_record() for row in run.expected],
    }
    path = run.directory / f"cloud-attempt-{attempt}.json"
    with path.open("x", encoding="utf-8") as output:
        try:
            _run_bigquery(run, config, plan, report, attempt)
        except CloudUnavailable as exc:
            report.update(status="BLOCKED_AUTH", error=str(exc))
            raise
        except Exception as exc:
            report.update(status="FAILED", error_type=type(exc).__name__)
            raise
        finally:
            json.dump(_finite_json(report), output, indent=2, allow_nan=False, default=_report_json)
            output.write("\n")
    return report
