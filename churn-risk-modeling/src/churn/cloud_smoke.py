"""Build a small made-up dataset to check the export and scoring path."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from temporal_ml.calibration_math import CalibrationMap, CalibrationRows, fit_calibration_map
from temporal_ml.models import FittedRecipe, RecipeSpec, fit_recipe

from .cloud_export import (
    CLASS_ORDER,
    IR,
    OPSET,
    OUTPUTS,
    Prediction,
    assert_parity,
    export_logistic,
    onnx_predictions,
    python_predictions,
)
from .modeling import churn_contract


@dataclass(frozen=True)
class SmokeFit:
    recipe: FittedRecipe
    calibration: CalibrationMap
    features: pd.DataFrame
    keys: pd.DataFrame
    labels: pd.Series


@dataclass(frozen=True)
class SmokeRun:
    directory: Path
    version: str
    model: bytes
    features: pd.DataFrame
    keys: pd.DataFrame
    expected: tuple[Prediction, ...]
    report: dict[str, Any]


def check_version(version: str) -> None:
    if not isinstance(version, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_]{0,39}", version):
        raise ValueError("version must be 1–40 lowercase letters, digits or underscores")


def _keys(prefix: str, count: int, month: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "org_id": [f"{prefix}-{i:02d}" for i in range(count)],
            "cutoff_ts": pd.Timestamp(month, tz="UTC"),
        }
    )


def fit_smoke(seed: int = 31) -> SmokeFit:
    """Fit the pipeline on made-up rows from two peer groups."""
    if type(seed) is not int or not 0 <= seed < (2**32):
        raise ValueError("A smoke seed must be a nonnegative 32-bit integer")
    contract = churn_contract()
    rng = np.random.default_rng(seed)
    venues = ["studio"] * 31 + ["gym"] * 31 + ["M", "U", None, "é", "x\0y"] * 2
    n = len(venues)
    x = pd.DataFrame(
        {
            name: pd.Series([None] * n, dtype="string") if name in contract.categorical else np.nan
            for name in contract.columns
        }
    )
    events = rng.integers(0, 155, n).astype(float)
    events[31:62] += 40
    events[[7, 42]] = np.nan
    x["events_30d"] = events
    x["active_day_rate_30d"] = rng.uniform(0, 1, n)
    x["plan_price"] = rng.integers(20, 160, n).astype(float)
    x["venue_type"] = pd.Series(venues, dtype="string")
    x["plan_tier"] = pd.Series(["base", "pro", None] * (n // 3), dtype="string")
    x["days_since_core_activity"] = rng.integers(0, 15, n).astype(float)
    positive = (np.nan_to_num(events, nan=100) < 45) | (
        (events < 80) & (x["days_since_core_activity"].to_numpy() > 7)
    )
    labels = pd.Series(positive.astype(int))
    keys = _keys("fit", n, "2023-10-01")
    recipe = fit_recipe(
        RecipeSpec(
            "churn",
            contract.registry_digest,
            "logistic",
            seed,
            19,
            mode="quick",
            treatment="balanced",
        ),
        x,
        labels,
        keys,
        contract,
    )
    # Make up a calibration map so the smoke run can exercise that branch without reading CAL.
    calibration = fit_calibration_map(
        "probability",
        "platt",
        CalibrationRows(
            [0.02, 0.05, 0.1, 0.18, 0.3, 0.6, 0.71, 0.83, 0.91, 0.98],
            [0, 0, 0, 1, 0, 0, 1, 1, 1, 1],
        ),
    )
    smoke = x.iloc[:10].copy()
    smoke["venue_type"] = pd.Series(
        [
            "studio",
            "gym",
            None,
            "unknown",
            "M",
            "U",
            "é",
            "x\0y",
            "e\N{COMBINING ACUTE ACCENT}",
            "studio",
        ],
        dtype="string",
    )
    smoke["plan_tier"] = pd.Series(
        ["base", "pro", None, "unseen", "base", "pro", None, "unseen", "base", "pro"],
        dtype="string",
    )
    smoke["events_30d"] = [0, 185, np.nan, 0, 95, 26, 39, 98, 100, 12]
    smoke["days_since_core_activity"] = [14, 0, 6, np.nan, 6, 11, 13, 5, 9, 10]
    return SmokeFit(
        recipe, calibration, smoke, _keys("smoke", len(smoke), "2023-12-01"), labels.iloc[:10]
    )


def write_json(path: Path, data) -> None:
    with path.open("x", encoding="utf8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def run_smoke(output_dir: Path, version: str, seed: int = 31) -> SmokeRun:
    """Fit the smoke model, compare Python and ONNX scores, then save the version locally."""
    check_version(version)
    directory = output_dir / version
    if directory.exists():
        raise FileExistsError(f"Smoke version already exists: {directory}")
    fit = fit_smoke(seed)
    model = export_logistic(fit.recipe, fit.calibration)
    expected = python_predictions(fit.recipe, fit.calibration, fit.features, fit.keys)
    observed = onnx_predictions(model, fit.features, fit.keys)
    local = assert_parity(expected, observed)
    report = {
        "kind": "fabricated_churn_smoke",
        "version": version,
        "fixture_seed": seed,
        "training_seed": fit.recipe.spec.training_seed,
        "family": fit.recipe.spec.family,
        "registry_digest": fit.recipe.contract.registry_digest,
        "variant": fit.recipe.contract.variant,
        "calibration": fit.calibration.effective_method,
        "artifact_sha256": sha256(model).hexdigest(),
        "onnx_opset": OPSET,
        "onnx_ir": IR,
        "class_order": list(CLASS_ORDER),
        "ordered_outputs": list(OUTPUTS),
        "local_parity": local,
        "cloud_status": "NOT_RUN",
        "research_status": "NOT_RUN",
        "test_status": "NOT_RUN",
    }
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "model.onnx").write_bytes(model)
    write_json(directory / "smoke-report.json", report)
    write_json(
        directory / "local-predictions.json",
        {
            "python": [asdict(row) for row in expected],
            "onnx": [asdict(row) for row in observed],
        },
    )
    return SmokeRun(directory, version, model, fit.features, fit.keys, expected, report)


def load_smoke(directory: Path) -> SmokeRun:
    """Regenerate the expected scores for an existing smoke model."""
    report = json.loads((directory / "smoke-report.json").read_text(encoding="utf8"))
    version = report["version"]
    check_version(version)
    if directory.name != version or report["kind"] != "fabricated_churn_smoke":
        raise ValueError("Folder and manifest do not identify the same smoke version")
    model = (directory / "model.onnx").read_bytes()
    if sha256(model).hexdigest() != report["artifact_sha256"]:
        raise ValueError("ONNX artifact SHA does not match the smoke manifest")
    fit = fit_smoke(report["fixture_seed"])
    expected = python_predictions(fit.recipe, fit.calibration, fit.features, fit.keys)
    local = assert_parity(expected, onnx_predictions(model, fit.features, fit.keys))
    return SmokeRun(
        directory,
        version,
        model,
        fit.features,
        fit.keys,
        expected,
        {**report, "local_parity": local},
    )
