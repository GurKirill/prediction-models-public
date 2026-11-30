"""Export the churn model as an ONNX graph with tensor inputs and outputs."""

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from typing import Any, cast

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.onnx_cpp2py_export.checker import ValidationError
import pandas as pd
from sklearn.linear_model import LogisticRegression

from temporal_ml.calibration_math import CalibrationMap
from temporal_ml.dataset import _row_keys
from temporal_ml.models import FittedRecipe
from temporal_ml.preprocessing import FeatureContract
from temporal_ml.sampling import CLIP

from .modeling import Variant, churn_contract

OPSET = 15
IR = 8
FORMAT = "churn-logistic-v1"
CLASS_ORDER = (0, 1)
OUTPUTS = ("label", "probabilities", "raw_score")
PROBABILITY_ATOL = 1e-9
RAW_SCORE_ATOL = 1e-9
MAX_MODEL_BYTES = 450_000_000


@dataclass(frozen=True)
class ArtifactInputs:
    contract: FeatureContract
    vocab: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class Prediction:
    key: tuple[str, str]
    label: int
    probabilities: tuple[float, ...]
    raw_score: float


class _Graph:
    def __init__(self) -> None:
        self.nodes: list[onnx.NodeProto] = []
        self.constants: list[onnx.TensorProto] = []

    def constant(self, value, dtype=np.float64) -> str:
        name = f"constant_{len(self.constants)}"
        data = np.asarray(value, dtype=dtype)
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite fitted constant cannot be exported")
        self.constants.append(numpy_helper.from_array(data, name))
        return name

    def op(self, operation: str, *inputs: str, out: str | None = None, **attributes) -> str:
        output = out or f"value_{len(self.nodes)}"
        self.nodes.append(helper.make_node(operation, inputs, [output], **attributes))
        return output

    def log1p(self, value: str) -> str:
        # Preserve tiny nonzero counts when rounding 1 + x would erase them.
        one = self.constant(1)
        added = self.op("Add", one, value)
        rounded_to_one = self.op("Equal", added, one)
        delta = self.op("Where", rounded_to_one, one, self.op("Sub", added, one))
        corrected = self.op("Mul", value, self.op("Div", self.op("Log", added), delta))
        return self.op("Where", rounded_to_one, value, corrected)

    def logit(self, value: str, epsilon: float) -> str:
        one = self.constant(1)
        clipped = self.op("Clip", value, self.constant(epsilon), self.constant(1 - epsilon))
        return self.op("Sub", self.op("Log", clipped), self.op("Log", self.op("Sub", one, clipped)))


def _input_name(column: str) -> str:
    return f"raw_{column}"


def _export_numeric(g: _Graph, recipe: FittedRecipe) -> list[str]:
    transform = recipe.transform
    assert transform is not None and transform.imputer is not None and transform.scaler is not None
    raw = {name: _input_name(name) for name in recipe.contract.numeric}
    transformed = {
        name: g.log1p(value) if name in recipe.contract.counts else value
        for name, value in raw.items()
    }
    if transform.reference.measures:
        venue = transform.reference.group
        assert venue is not None
        codes = g.op("Squeeze", _input_name(venue), g.constant([1], np.int64))
        for name, ref in transform.reference.measures.items():
            pooled = ref["pooled"]
            levels = [
                pooled,
                pooled,
                *(ref["groups"].get(item, pooled) for item in transform.vocab[venue]),
            ]
            fitted = []
            for parameter in ("mean", "scale"):
                values = g.constant([[level[parameter]] for level in levels])
                fitted.append(g.op("Gather", values, codes, axis=0))
            mean, scale = fitted
            transformed[ref["derived"]] = g.op("Div", g.op("Sub", raw[name], mean), scale)
    numeric = g.op("Concat", *(transformed[name] for name in transform.numeric), axis=1)
    # ORT 1.12 has no DOUBLE IsNaN kernel. IEEE NaN is unequal to itself.
    missing = g.op("Not", g.op("Equal", numeric, numeric))
    values = g.op("Where", missing, g.constant(transform.imputer.statistics_), numeric)
    centered = g.op("Sub", values, g.constant(transform.scaler.mean_))
    standardized = g.op("Div", centered, g.constant(transform.scaler.scale_))
    return [standardized, g.op("Cast", missing, to=TensorProto.DOUBLE)]


def _calibrated(g: _Graph, natural: str, mapping: CalibrationMap) -> str:
    if mapping.effective_method == "identity":
        return natural
    if mapping.platt is not None:
        params = mapping.platt
        if params.slope == 0.0:
            zero = g.op("Mul", natural, g.constant(0))
            linear = g.op("Add", zero, g.constant(params.intercept))
        else:
            input_logit = g.logit(natural, mapping.settings.probability_clip)
            linear = g.op(
                "Add",
                g.op("Mul", input_logit, g.constant(params.slope)),
                g.constant(params.intercept),
            )
        return g.op("Sigmoid", linear)
    if mapping.isotonic is None:
        raise ValueError(f"Unsupported calibration method: {mapping.effective_method}")
    knots = mapping.isotonic
    result = g.op("Add", g.op("Mul", natural, g.constant(0)), g.constant(knots.y[0]))
    for left, right, low, high in zip(knots.x, knots.x[1:], knots.y, knots.y[1:]):
        lo, hi = g.constant(left), g.constant(right)
        clipped = g.op("Clip", natural, lo, hi)
        fraction = g.op("Div", g.op("Sub", clipped, lo), g.constant(right - left))
        value = g.op("Add", g.constant(low), g.op("Mul", fraction, g.constant(high - low)))
        result = g.op("Where", g.op("GreaterOrEqual", natural, lo), value, result)
    return result


def export_logistic(recipe: FittedRecipe, calibration: CalibrationMap | None) -> bytes:
    """Export preprocessing, the fitted logistic model and its calibration in one ONNX graph."""
    if recipe.spec.family != "logistic":
        raise ValueError(f"Unsupported churn export family: {recipe.spec.family}")
    contract = recipe.contract
    if contract != churn_contract(cast(Variant, contract.variant)):
        raise ValueError("Expected an accepted churn feature contract")
    transform = recipe.transform
    estimator = recipe.estimator
    if (
        recipe.spec.project != "churn"
        or recipe.spec.registry_digest != contract.registry_digest
        or transform is None
        or transform.kind != "linear"
        or transform.contract != contract
        or transform.imputer is None
        or transform.scaler is None
        or transform.encoder is None
        or tuple(transform.vocab) != contract.categorical
        or not isinstance(estimator, LogisticRegression)
        or tuple(estimator.classes_) != CLASS_ORDER
        or estimator.coef_.shape != (1, len(transform.names))
        or (calibration is not None and calibration.input_kind != "probability")
    ):
        raise ValueError("Unsupported fitted transform, estimator, class order or calibration")
    expected_levels = [
        ("M", "U", *("V" + value for value in levels)) for levels in transform.vocab.values()
    ]
    if [tuple(levels) for levels in transform.encoder.categories_] != expected_levels:
        raise ValueError("Fitted category order disagrees with the accepted preprocessing")

    graph = _Graph()
    blocks = _export_numeric(graph, recipe)
    for name, known in transform.vocab.items():
        indices = graph.constant(list(range(len(known) + 2)), np.int64)
        matches = graph.op("Equal", _input_name(name), indices)
        blocks.append(graph.op("Cast", matches, to=TensorProto.DOUBLE))
    features = graph.op("Concat", *blocks, axis=1)
    margin = graph.op(
        "Add",
        graph.op("MatMul", features, graph.constant(estimator.coef_.T)),
        graph.constant(estimator.intercept_),
    )
    natural = graph.op("Sigmoid", margin)
    offset = float(recipe.audit["treatment"]["offset"])
    if offset != 0:
        natural = graph.op(
            "Sigmoid", graph.op("Add", graph.logit(natural, CLIP), graph.constant(offset))
        )
    target = natural if calibration is None else _calibrated(graph, natural, calibration)
    below = graph.op("Sub", graph.constant(1), target)
    graph.op("Concat", below, target, out="probabilities", axis=1)
    axis = graph.constant([1], np.int64)
    graph.op("Squeeze", natural, axis, out="raw_score")
    positive = graph.op("Greater", target, graph.constant(0.5))
    graph.op("Cast", graph.op("Squeeze", positive, axis), out="label", to=TensorProto.INT64)

    inputs = [
        helper.make_tensor_value_info(
            _input_name(name),
            TensorProto.INT64 if name in contract.categorical else TensorProto.DOUBLE,
            ["batch", 1],
        )
        for name in contract.columns
    ]
    outputs = [
        helper.make_tensor_value_info("label", TensorProto.INT64, ["batch"]),
        helper.make_tensor_value_info("probabilities", TensorProto.DOUBLE, ["batch", 2]),
        helper.make_tensor_value_info("raw_score", TensorProto.DOUBLE, ["batch"]),
    ]
    model = helper.make_model(
        helper.make_graph(graph.nodes, FORMAT, inputs, outputs, graph.constants),
        producer_name="churn-risk-modeling",
        ir_version=IR,
        opset_imports=[helper.make_opsetid("", OPSET)],
    )
    helper.set_model_props(
        model,
        {
            "format": FORMAT,
            "variant": contract.variant,
            "registry_digest": contract.registry_digest,
            "vocab": json.dumps(
                transform.vocab, ensure_ascii=True, sort_keys=True, separators=(",", ":")
            ),
            "class_order": json.dumps(CLASS_ORDER),
            "calibration": "omitted" if calibration is None else calibration.effective_method,
        },
    )
    artifact = model.SerializeToString()
    artifact_inputs(artifact)
    return artifact


def artifact_inputs(model: bytes) -> ArtifactInputs:
    """Check that the ONNX graph is self-contained and recover the input column names and types."""
    if not model or len(model) > MAX_MODEL_BYTES:
        raise ValueError("ONNX artifact size is outside the accepted import limit")
    try:
        artifact = onnx.load_model_from_string(model)
    except Exception as exc:
        raise ValueError("Invalid ONNX artifact") from exc
    if any(onnx.external_data_helper.uses_external_data(t) for t in artifact.graph.initializer):
        raise ValueError("ONNX external data is outside the upload contract")
    if (
        artifact.ir_version != IR
        or [(item.domain, item.version) for item in artifact.opset_import] != [("", OPSET)]
        or artifact.functions
        or artifact.training_info
        or artifact.graph.sparse_initializer
        or any(
            node.domain or any(a.type not in (onnx.AttributeProto.INT,) for a in node.attribute)
            for node in artifact.graph.node
        )
    ):
        raise ValueError("Unsupported ONNX artifact operators or format")
    try:
        onnx.checker.check_model(artifact, full_check=True)
    except ValidationError as exc:
        raise ValueError("Invalid ONNX graph") from exc
    meta = {item.key: item.value for item in artifact.metadata_props}
    if (
        set(meta) != {"format", "variant", "registry_digest", "vocab", "class_order", "calibration"}
        or meta["format"] != FORMAT
        or meta["class_order"] != json.dumps(CLASS_ORDER)
        or meta["calibration"] not in ("identity", "isotonic", "platt", "omitted")
    ):
        raise ValueError("Unsupported ONNX serving metadata or class order")
    contract = churn_contract(cast(Variant, meta["variant"]))
    vocab = json.loads(meta["vocab"])
    if (
        meta["registry_digest"] != contract.registry_digest
        or not isinstance(vocab, dict)
        or set(vocab) != set(contract.categorical)
        or any(
            not isinstance(levels, list)
            or any(not isinstance(level, str) for level in levels)
            or levels != sorted(set(levels))
            for levels in vocab.values()
        )
    ):
        raise ValueError("ONNX vocabulary or feature registry mismatch")
    for levels in vocab.values():
        for level in levels:
            level.encode("utf-8")
    expected_inputs = [
        (
            _input_name(name),
            TensorProto.INT64 if name in vocab else TensorProto.DOUBLE,
            ("batch", 1),
        )
        for name in contract.columns
    ]
    expected_outputs = [
        ("label", TensorProto.INT64, ("batch",)),
        ("probabilities", TensorProto.DOUBLE, ("batch", 2)),
        ("raw_score", TensorProto.DOUBLE, ("batch",)),
    ]

    def tensor_schema(items) -> list[tuple[str, int, tuple[int | str, ...]]]:
        return [
            (
                item.name,
                item.type.tensor_type.elem_type,
                tuple(dim.dim_param or dim.dim_value for dim in item.type.tensor_type.shape.dim),
            )
            for item in items
        ]

    if (
        tensor_schema(artifact.graph.input) != expected_inputs
        or tensor_schema(artifact.graph.output) != expected_outputs
    ):
        raise ValueError("ONNX input/output schema or tensor shape mismatch")
    return ArtifactInputs(contract, {name: tuple(vocab[name]) for name in contract.categorical})


def input_keys(
    contract: FeatureContract, x: pd.DataFrame, keys: pd.DataFrame
) -> tuple[tuple[str, str], ...]:
    if x.empty:
        raise ValueError("Empty scoring input is outside the smoke contract")
    contract.validate(x)
    if not x.index.equals(keys.index) or list(keys.columns) != ["org_id", "cutoff_ts"]:
        raise ValueError("Features and keys require identical index and ordered native key columns")
    ordered = _row_keys(keys)
    if isinstance(x.index, pd.MultiIndex) and {"org_id", "cutoff_ts"} <= set(x.index.names):
        indexed = x.index.to_frame(index=False).loc[:, ["org_id", "cutoff_ts"]]
        if _row_keys(indexed) != ordered:
            raise ValueError("Feature key-bearing index disagrees with supplied row keys")
    if "row_keys" in x.attrs and tuple(x.attrs["row_keys"]) != ordered:
        raise ValueError("Feature rows and keys disagree with attached order")
    for org_id, _ in ordered:
        org_id.encode("utf-8")
    for name in contract.categorical:
        for value in x[name].dropna():
            value.encode("utf-8")
    return ordered


def _predictions(
    keys: tuple[tuple[str, str], ...], labels, probabilities, raw
) -> tuple[Prediction, ...]:
    count = len(keys)
    if (labels.shape, probabilities.shape, raw.shape) != ((count,), (count, 2), (count,)):
        raise ValueError("Invalid scoring output shape")
    if labels.dtype.kind not in "iu" or probabilities.dtype.kind != "f" or raw.dtype.kind != "f":
        raise ValueError("Invalid scoring output dtype")
    return tuple(
        Prediction(key, int(label), tuple(map(float, pair)), float(score))
        for key, label, pair, score in zip(keys, labels, probabilities, raw, strict=True)
    )


def python_predictions(
    recipe: FittedRecipe, calibration: CalibrationMap | None, x: pd.DataFrame, keys: pd.DataFrame
) -> tuple[Prediction, ...]:
    ordered = input_keys(recipe.contract, x, keys)
    natural = np.asarray(recipe.predict_raw(x), dtype=np.float64)
    target = natural if calibration is None else calibration.apply(natural)
    return _predictions(
        ordered, (target > 0.5).astype(np.int64), np.column_stack((1 - target, target)), natural
    )


def onnx_predictions(model: bytes, x: pd.DataFrame, keys: pd.DataFrame) -> tuple[Prediction, ...]:
    import onnxruntime

    onnxruntime.disable_telemetry_events()
    spec = artifact_inputs(model)
    ordered = input_keys(spec.contract, x, keys)
    values = {}
    for name in spec.contract.columns:
        if name in spec.vocab:
            indices = {item: index for index, item in enumerate(spec.vocab[name], start=2)}
            vector = np.asarray(
                [0 if pd.isna(v) else indices.get(v, 1) for v in x[name]], dtype=np.int64
            )
        else:
            vector = x[name].to_numpy(dtype=np.float64, na_value=np.nan)
        values[_input_name(name)] = vector.reshape(-1, 1)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(
        model, sess_options=options, providers=["CPUExecutionProvider"]
    )
    labels, probabilities, raw = session.run(list(OUTPUTS), values)
    return _predictions(ordered, labels, probabilities, raw)


def assert_parity(expected: Sequence[Prediction], observed: Sequence[Prediction]) -> dict[str, Any]:
    """Check row order, unique keys, matching labels and finite scores in [0, 1]."""
    expected_keys = tuple(row.key for row in expected)
    observed_keys = tuple(row.key for row in observed)
    if not expected_keys or any(
        len(set(keys)) != len(keys) for keys in (observed_keys, expected_keys)
    ):
        raise ValueError("Duplicate keys or empty parity reference")
    if set(expected_keys) != set(observed_keys):
        raise ValueError("Missing or unexpected parity keys")
    if expected_keys != observed_keys:
        raise ValueError("Prediction output order differs from the declared key order")
    observed_by_key = {row.key: row for row in observed}
    max_probability = max_raw = 0.0
    for row in expected:
        other = observed_by_key[row.key]
        for item in (row, other):
            if len(item.probabilities) != 2:
                raise ValueError("Prediction probability output shape is not two classes")
            all_scores = (*item.probabilities, item.raw_score)
            if not all(math.isfinite(value) and 0 <= value <= 1 for value in all_scores):
                raise ValueError("Prediction scores must be finite and in [0, 1]")
            if not math.isclose(sum(item.probabilities), 1, rel_tol=0, abs_tol=PROBABILITY_ATOL):
                raise ValueError("Prediction probability outputs must sum to one")
            if type(item.label) is not int or item.label not in CLASS_ORDER:
                raise ValueError("Unexpected binary label")
        if row.label != other.label:
            raise ValueError(f"Prediction label mismatch at {row.key}")
        p_delta = max(
            abs(a - b) for a, b in zip(row.probabilities, other.probabilities, strict=True)
        )
        r_delta = abs(row.raw_score - other.raw_score)
        if p_delta > PROBABILITY_ATOL or r_delta > RAW_SCORE_ATOL:
            raise ValueError(f"Prediction probability or raw score mismatch at {row.key}")
        max_probability = max(max_probability, p_delta)
        max_raw = max(max_raw, r_delta)
    return {
        "rows": len(expected),
        "class_order": list(CLASS_ORDER),
        "probability_atol": PROBABILITY_ATOL,
        "raw_score_atol": RAW_SCORE_ATOL,
        "max_probability_delta": max_probability,
        "max_raw_score_delta": max_raw,
    }
