"""Fit, export and compare a small onboarding model on synthetic data."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from temporal_ml.models import FittedRecipe, RecipeSpec, fit_recipe

from .cloud_model import (
    LocalONNX,
    Observation,
    ServingSchema,
    compare_observations,
    export_logistic,
    python_observations,
)
from .modeling import activation_contract


SMOKE_COLUMNS = ("venue_type", "declared_team_size", "plan_tier", "event_count", "events_per_day")
ARTIFACT = "model.onnx"
REPORT = "smoke.json"


def _frame(rows: list[tuple], schema: ServingSchema) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=SMOKE_COLUMNS).loc[:, list(schema.contract.columns)]
    return frame.astype({name: "float64" for name in schema.contract.numeric})


def _keys(n: int, role: str, day: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "org_id": [f"activation-d14-{role}-{i:02d}" for i in range(n)],
            "cutoff_ts": pd.Timestamp(day, tz="UTC"),
        }
    )


def _holdout(schema: ServingSchema) -> tuple[pd.DataFrame, pd.DataFrame]:
    values = [
        ("studio", 12, "pro", 32),
        ("club", 2, "U", 1),
        ("museum", None, "unknown", 4),
        (None, 8, None, 27),
        ("studio", None, "", 23),
        ("club", 3, "M", 2),
    ]
    features = _frame([(*value, value[-1] / 14) for value in values], schema)
    return features, _keys(len(values), "probe", "2025-03-15")


def fit_smoke(generation: int = 0) -> tuple[FittedRecipe, pd.DataFrame, pd.DataFrame]:
    """Fit the model on made-up rows and return separate rows for the scoring check."""
    if type(generation) is not int or generation < 0:
        raise ValueError("Smoke generation must be a nonnegative integer")
    contract = activation_contract(d=14, columns=SMOKE_COLUMNS)
    schema = ServingSchema(contract)
    rows, targets = [], []
    tiers = (None, "", "M", "U", "basic", "pro", "équipe")
    for i in range(56):
        venue = "studio" if i < 28 else "club"
        count = (i * 7 + generation * (i % 4 + 1)) % 35 + (7 if venue == "studio" else 0)
        size = None if i % 7 == 0 else 1 + i % 12
        rows.append((venue, size, tiers[i % len(tiers)], count, count / 14))
        targets.append(int((count > 16) != (i % 13 == 0)))
    optimizer = _frame(rows, schema)
    labels = pd.Series(targets, name="activated")
    model = fit_recipe(
        RecipeSpec(
            "activation", contract.registry_digest, "logistic", generation, 19, mode="quick"
        ),
        optimizer,
        labels,
        _keys(len(rows), "optimizer", "2025-01-15"),
        contract,
    )
    frame, keys = _holdout(schema)
    return model, frame, keys


def _input_rows(frame: pd.DataFrame, keys: pd.DataFrame) -> list[dict]:
    features = frame.astype(object).where(frame.notna(), None).to_dict("records")
    return [
        {"org_id": org, "cutoff_ts": cutoff.isoformat(), **row}
        for (org, cutoff), row in zip(
            keys.itertuples(index=False, name=None), features, strict=True
        )
    ]


@dataclass(frozen=True)
class SmokeRun:
    directory: Path
    sha256: str
    schema: ServingSchema
    frame: pd.DataFrame
    keys: pd.DataFrame
    expected: tuple[Observation, ...]
    generation: int

    @property
    def artifact(self) -> Path:
        return self.directory / ARTIFACT

    @property
    def input_rows(self) -> list[dict]:
        keys = self.schema.validate(self.frame, self.keys)
        return _input_rows(self.frame, keys)


def _create(directory: Path, generation: int, parent: str | None) -> SmokeRun:
    model, frame, keys = fit_smoke(generation)
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / ARTIFACT
    schema = export_logistic(model, path)
    reference = python_observations(model, frame, keys)
    order = [4, 2, 5, 0, 3, 1]
    observed = LocalONNX(path, schema).predict(frame.iloc[order], keys.iloc[order])
    parity = compare_observations(reference, observed)
    artifact_sha = sha256(path.read_bytes()).hexdigest()
    with (directory / REPORT).open("x", encoding="utf-8") as report:
        json.dump(
            {
                "format": 1,
                "kind": "synthetic_activation_d14_smoke",
                "generation": generation,
                "parent_artifact_sha256": parent,
                "artifact_sha256": artifact_sha,
                "feature_columns": list(schema.contract.columns),
                "optimizer": model.audit,
                "inputs": _input_rows(frame, keys),
                "python_predictions": [row.as_record() for row in reference],
                "local_onnx_predictions": [row.as_record() for row in observed],
                "local_parity": parity,
                "cloud_parity": "NOT_RUN",
                "research_status": "pending",
            },
            report,
            indent=2,
            allow_nan=False,
        )
        report.write("\n")
    return SmokeRun(directory, artifact_sha, schema, frame, keys, tuple(reference), generation)


def create_smoke_run(directory: Path) -> SmokeRun:
    return _create(directory, 0, None)


def open_smoke_run(directory: Path) -> SmokeRun:
    """Load a smoke model and recheck its hash and agreement with the saved Python scores."""
    if (directory / ARTIFACT).is_symlink() or (directory / REPORT).is_symlink():
        raise ValueError("Smoke model and report must be plain files")
    metadata = json.loads((directory / REPORT).read_text(encoding="utf-8"))
    actual_sha = sha256((directory / ARTIFACT).read_bytes()).hexdigest()
    if actual_sha != metadata["artifact_sha256"]:
        raise ValueError("Smoke artifact SHA differs from the local fit report")
    schema = ServingSchema(activation_contract(d=14, columns=SMOKE_COLUMNS))
    frame, keys = _holdout(schema)
    if (
        metadata["format"] != 1
        or metadata["kind"] != "synthetic_activation_d14_smoke"
        or tuple(metadata["feature_columns"]) != schema.contract.columns
        or metadata["inputs"] != _input_rows(frame, keys)
    ):
        raise ValueError("Expected original d14 smoke inputs and feature schema")
    expected = tuple(Observation.from_record(row) for row in metadata["python_predictions"])
    observed = LocalONNX(directory / ARTIFACT, schema).predict(frame, keys)
    compare_observations(expected, observed)
    generation = metadata["generation"]
    if type(generation) is not int or generation < 0:
        raise ValueError("Invalid smoke generation")
    return SmokeRun(directory, actual_sha, schema, frame, keys, expected, generation)


def retrain_smoke(previous: Path, output: Path) -> SmokeRun:
    parent = open_smoke_run(previous)
    result = _create(output, parent.generation + 1, parent.sha256)
    if result.sha256 == parent.sha256:
        raise ValueError("Retraining did not produce a new artifact")
    return result
