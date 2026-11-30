"""Export and run the day-14 onboarding model in ONNX."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from temporal_ml.calibration_math import CalibrationMap
from temporal_ml.config import utc_series
from temporal_ml.models import FittedRecipe
from temporal_ml.preprocessing import FeatureContract, FittedTransform

from .modeling import activation_contract


KEYS = ("org_id", "cutoff_ts")
OUTPUTS = ("label", "probabilities", "raw_score")
CLASS_ORDER = (0, 1)
LOCAL_ATOL = 1e-10
CLOUD_ATOL = 1e-6


@dataclass(frozen=True)
class ServingSchema:
    contract: FeatureContract

    @property
    def class_order(self) -> tuple[int, int]:
        return CLASS_ORDER

    @property
    def inputs(self) -> tuple[tuple[str, str, bool], ...]:
        return tuple(
            field
            for name in self.contract.columns
            for field in (
                (name, name, name in self.contract.categorical),
                (name + "__missing", name, False),
            )
        )

    def validate(self, frame: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            raise ValueError("Serving requires a nonempty feature batch")
        self.contract.validate(frame)
        if tuple(keys.columns) != KEYS or not frame.index.equals(keys.index):
            raise ValueError("Expected aligned (org_id, cutoff_ts) key sidecar")
        if any(not isinstance(org, str) or not org.strip() for org in keys["org_id"]):
            raise ValueError("Expected nonempty string org_id values")
        normalized = keys.copy()
        normalized["cutoff_ts"] = utc_series(normalized["cutoff_ts"], midnight=True)
        if normalized.duplicated().any():
            raise ValueError("Duplicate serving row keys")
        for name in self.contract.categorical:
            for value in frame[name].dropna():
                value.encode("utf-8", errors="strict")
        return normalized

    def feed(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        inputs = {}
        for name in self.contract.columns:
            series = frame[name]
            if name in self.contract.categorical:
                data = series.astype(object).where(series.notna(), "").to_numpy(dtype=object)
            else:
                data = series.to_numpy(dtype=np.float64, na_value=0.0)
            inputs[name] = data.reshape(-1, 1)
            inputs[name + "__missing"] = series.isna().to_numpy(dtype=bool).reshape(-1, 1)
        return inputs


@dataclass(frozen=True)
class Observation:
    org_id: str
    cutoff_ts: str
    label: int
    probabilities: tuple[float, float]
    raw_score: float

    @classmethod
    def from_record(cls, values: Mapping) -> "Observation":
        org, cutoff, label, scores, raw = (values[name] for name in (*KEYS, *OUTPUTS))
        if not isinstance(org, str) or not org.strip():
            raise ValueError("Invalid organization key")
        try:
            cutoff = pd.Timestamp(cutoff)
            if pd.isna(cutoff) or cutoff.tzinfo is None or cutoff != cutoff.normalize():
                raise ValueError
            cutoff = cutoff.tz_convert("UTC")
            if cutoff != cutoff.normalize():
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid cutoff_ts key") from exc
        if (
            isinstance(label, (bool, np.bool_))
            or not isinstance(label, Integral)
            or label not in CLASS_ORDER
        ):
            raise ValueError("Invalid binary label")
        if not isinstance(scores, (list, tuple)) or len(scores) != len(CLASS_ORDER):
            raise ValueError("Invalid probability output shape")
        if not all(
            isinstance(n, Real) and not isinstance(n, (bool, np.bool_)) and isfinite(float(n))
            for n in (*scores, raw)
        ):
            raise ValueError("Expected finite probability and raw score outputs")
        if not all(0.0 <= item <= 1.0 for item in scores) or not np.isclose(
            sum(scores), 1.0, atol=CLOUD_ATOL, rtol=0.0
        ):
            raise ValueError("Invalid class probabilities")
        return cls(
            org, cutoff.isoformat(), int(label), (float(scores[0]), float(scores[1])), float(raw)
        )

    def as_record(self) -> dict:
        return {
            "org_id": self.org_id,
            "cutoff_ts": self.cutoff_ts,
            "label": self.label,
            "probabilities": list(self.probabilities),
            "raw_score": self.raw_score,
        }


def compare_observations(
    expected: Iterable[Observation], observed: Iterable[Observation], *, atol: float = LOCAL_ATOL
) -> dict:
    def indexed(rows):
        result = {}
        for row in rows:
            key = (row.org_id, row.cutoff_ts)
            if key in result:
                raise ValueError(f"Duplicate parity row key: {key}")
            result[key] = Observation.from_record(row.as_record())
        return result

    before, after = indexed(expected), indexed(observed)
    if not before or before.keys() != after.keys():
        raise ValueError("Parity row keys differ or are empty")
    max_prob = max_raw = 0.0
    for key, reference in before.items():
        result = after[key]
        if reference.label != result.label:
            raise ValueError(f"Class label differs for {key}")
        diff = max(abs(a - b) for a, b in zip(reference.probabilities, result.probabilities))
        if diff > atol:
            raise ValueError(f"Class probabilities differ for {key}: max delta {diff}")
        raw = abs(reference.raw_score - result.raw_score)
        if raw > atol:
            raise ValueError(f"Raw score differs for {key}: delta {raw}")
        max_prob, max_raw = max(diff, max_prob), max(raw, max_raw)
    return {
        "rows": len(before),
        "class_order": list(CLASS_ORDER),
        "absolute_tolerance": atol,
        "max_probability_delta": max_prob,
        "max_raw_score_delta": max_raw,
    }


def _observations(keys, labels, probabilities, raw_scores) -> list[Observation]:
    return [
        Observation.from_record(
            dict(zip((*KEYS, *OUTPUTS), (*key, label, probs, raw), strict=True))
        )
        for key, label, probs, raw in zip(
            keys.itertuples(index=False, name=None), labels, probabilities, raw_scores, strict=True
        )
    ]


def python_observations(
    recipe: FittedRecipe,
    frame: pd.DataFrame,
    keys: pd.DataFrame,
    *,
    calibration: CalibrationMap | None = None,
) -> list[Observation]:
    """Score with the fitted Python model to get the ONNX comparison values."""
    _logistic(recipe, calibration)
    normalized = ServingSchema(recipe.contract).validate(frame, keys)
    raw = recipe.predict_raw(frame)
    positive = raw if calibration is None else calibration.apply(raw)
    labels = (positive > 0.5).astype(np.int64)
    return _observations(
        normalized, labels, np.column_stack([1 - positive, positive]).tolist(), raw
    )


class _Graph:
    def __init__(self, helper, tensor, numpy_helper):
        self.helper = helper
        self.types = tensor
        self.numpy_helper = numpy_helper
        self.nodes = []
        self.initializers = []

    def const(self, value, dtype=np.float64) -> str:
        name = f"constant_{len(self.initializers)}"
        self.initializers.append(self.numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def op(self, operator: str, *args: str, output: str | None = None, **attrs) -> str:
        output = output or f"value_{len(self.nodes)}"
        self.nodes.append(self.helper.make_node(operator, list(args), [output], **attrs))
        return output

    def double(self, value: str) -> str:
        return self.op("Cast", value, to=self.types.DOUBLE)

    def log1p(self, value: str) -> str:
        one = self.const(1)
        total = self.op("Add", one, value)
        roundoff = self.op("Sub", self.op("Sub", total, one), value)
        return self.op("Sub", self.op("Log", total), self.op("Div", roundoff, total))


def _logistic(recipe: FittedRecipe, calibration: CalibrationMap | None) -> FittedTransform:
    if recipe.spec.family != "logistic":
        raise ValueError(f"Unsupported activation ONNX family: {recipe.spec.family}")
    selected_contract = activation_contract(d=14, columns=recipe.contract.columns)
    if (
        recipe.spec.project != "activation"
        or recipe.contract != selected_contract
        or recipe.spec.registry_digest != selected_contract.registry_digest
        or recipe.spec.treatment != "none"
        or recipe.audit["treatment"]["offset"] != 0.0
    ):
        raise ValueError("Expected an untreated production d14 activation logistic recipe")
    transform = recipe.transform
    if (
        transform is None
        or transform.kind != "linear"
        or transform.contract != recipe.contract
        or type(recipe.estimator) is not LogisticRegression
        or tuple(recipe.estimator.classes_) != CLASS_ORDER
    ):
        raise ValueError("Unsupported fitted logistic preprocessing or class order")
    if calibration is not None and calibration.input_kind != "probability":
        raise ValueError("Logistic calibration must consume the accepted probability unit")
    return transform


def _category_codes(graph: _Graph, transform: FittedTransform) -> dict[str, str]:
    codes = {}
    for name, known in transform.vocab.items():
        if known:
            encoded = graph.op(
                "LabelEncoder",
                name,
                domain="ai.onnx.ml",
                keys_strings=known,
                values_int64s=list(range(2, len(known) + 2)),
                default_int64=1,
            )
        else:
            # Keep one output row per input even when training saw only null categories.
            encoded = graph.const(1, np.int64)
        codes[name] = graph.op(
            "Where",
            name + "__missing",
            graph.const(0, np.int64),
            encoded,
        )
    return codes


def _venue_column(graph: _Graph, name: str, ref: dict, group_code: str, known: list) -> str:
    fallback = ref["pooled"]
    means = [fallback["mean"], fallback["mean"]]
    scales = [fallback["scale"], fallback["scale"]]
    for value in known:
        fitted = ref["groups"].get(value, fallback)
        means.append(fitted["mean"])
        scales.append(fitted["scale"])
    mean = graph.op("Gather", graph.const(means), group_code, axis=0)
    scale = graph.op("Gather", graph.const(scales), group_code, axis=0)
    return graph.op("Div", graph.op("Sub", name, mean), scale)


def _linear_matrix(graph: _Graph, fitted: FittedTransform) -> str:
    codes = _category_codes(graph, fitted)
    numeric = {name: (name, name + "__missing") for name in fitted.contract.numeric}
    for name, ref in fitted.reference.measures.items():
        group = fitted.reference.group
        assert group is not None
        numeric[ref["derived"]] = (
            _venue_column(graph, name, ref, codes[group], fitted.vocab[group]),
            name + "__missing",
        )
    values, missing, categorical = [], [], []
    if fitted.numeric:
        if fitted.imputer is None or fitted.scaler is None:
            raise ValueError("Missing fitted median imputer or standard scaler")
        medians = fitted.imputer.statistics_
        means = fitted.scaler.mean_
        scales = fitted.scaler.scale_
        for i, name in enumerate(fitted.numeric):
            value, absent = numeric[name]
            if name in fitted.contract.counts:
                value = graph.log1p(value)
            fill = graph.op("Where", absent, graph.const(medians[i]), value)
            center = graph.op("Sub", fill, graph.const(means[i]))
            values.append(graph.op("Div", center, graph.const(scales[i])))
            missing.append(graph.double(absent))
    if codes:
        encoder = fitted.encoder
        if encoder is None or type(encoder) is not OneHotEncoder:
            raise ValueError("Missing fitted one-hot encoder")
        for (name, known), encoder_groups in zip(fitted.vocab.items(), encoder.categories_):
            if list(encoder_groups) != ["M", "U", *("V" + value for value in known)]:
                raise ValueError("Unsupported fitted category order")
            for i in range(len(encoder_groups)):
                category = graph.op("Equal", codes[name], graph.const(i, np.int64))
                categorical.append(graph.double(category))
    blocks = [*values, *missing, *categorical]
    if len(blocks) != len(fitted.names):
        raise ValueError("Fitted ONNX input width disagrees with the original recipe")
    return graph.op("Concat", *blocks, axis=1)


def _calibrated(graph: _Graph, probability: str, calibration: CalibrationMap) -> str:
    if calibration.platt is not None:
        p = calibration.platt
        if p.slope == 0:
            return graph.op(
                "Add",
                graph.op("Mul", probability, graph.const(0)),
                graph.const(p.predict(np.array([0.0]))[0]),
            )
        clip = calibration.settings.probability_clip
        bounded = graph.op("Clip", probability, graph.const(clip), graph.const(1 - clip))
        odds = graph.op("Div", bounded, graph.op("Sub", graph.const(1), bounded))
        shifted = graph.op(
            "Add",
            graph.const(p.intercept),
            graph.op("Mul", graph.const(p.slope), graph.op("Log", odds)),
        )
        return graph.op("Sigmoid", shifted)
    if calibration.isotonic is not None:
        x, y = calibration.isotonic.x, calibration.isotonic.y
        result = graph.op("Add", graph.op("Mul", probability, graph.const(0)), graph.const(y[-1]))
        for i in reversed(range(len(x) - 1)):
            frac = graph.op(
                "Div",
                graph.op("Sub", probability, graph.const(x[i])),
                graph.const(x[i + 1] - x[i]),
            )
            frac = graph.op("Clip", frac, graph.const(0), graph.const(1))
            value = graph.op(
                "Add", graph.const(y[i]), graph.op("Mul", frac, graph.const(y[i + 1] - y[i]))
            )
            earlier = graph.op("Less", probability, graph.const(x[i + 1]))
            result = graph.op("Where", earlier, value, result)
        return result
    if calibration.effective_method != "identity":
        raise ValueError(f"Unsupported probability calibration: {calibration.effective_method}")
    return probability


def export_logistic(
    recipe: FittedRecipe, artifact: Path, *, calibration: CalibrationMap | None = None
) -> ServingSchema:
    """Export raw feature preprocessing and logistic inference into one ONNX file."""
    fitted = _logistic(recipe, calibration)
    from onnx import TensorProto, checker, helper, numpy_helper

    schema = ServingSchema(recipe.contract)
    graph = _Graph(helper, TensorProto, numpy_helper)
    matrix = _linear_matrix(graph, fitted)
    coefficients = recipe.estimator.coef_.ravel()
    intercept = recipe.estimator.intercept_[0]
    if len(coefficients) != len(fitted.names) or not np.isfinite([*coefficients, intercept]).all():
        raise ValueError("Invalid fitted coefficients")
    score = graph.op(
        "Add",
        graph.op("MatMul", matrix, graph.const(coefficients.reshape(-1, 1))),
        graph.const(intercept),
    )
    raw = graph.op("Sigmoid", score)
    positive = raw if calibration is None else _calibrated(graph, raw, calibration)
    decision = graph.op("Greater", positive, graph.const(0.5))
    columns = graph.const([1], np.int64)
    graph.op("Squeeze", graph.op("Cast", decision, to=TensorProto.INT64), columns, output="label")
    graph.op("Squeeze", raw, columns, output="raw_score")
    negative = graph.op("Sub", graph.const(1), positive)
    graph.op("Concat", negative, positive, axis=1, output="probabilities")

    inputs = []
    for name, source, categorical in schema.inputs:
        dtype = TensorProto.STRING if categorical else TensorProto.DOUBLE
        if name != source:
            dtype = TensorProto.BOOL
        inputs.append(helper.make_tensor_value_info(name, dtype, ["N", 1]))
    outputs = [
        helper.make_tensor_value_info("label", TensorProto.INT64, ["N"]),
        helper.make_tensor_value_info("probabilities", TensorProto.DOUBLE, ["N", 2]),
        helper.make_tensor_value_info("raw_score", TensorProto.DOUBLE, ["N"]),
    ]
    model = helper.make_model(
        helper.make_graph(
            graph.nodes, "activation_d14_logistic", inputs, outputs, graph.initializers
        ),
        producer_name="onboarding-health-score",
        ir_version=8,
        opset_imports=[helper.make_opsetid("", 15), helper.make_opsetid("ai.onnx.ml", 2)],
    )
    helper.set_model_props(
        model,
        {
            "class_order": "0,1",
            "positive_class": "1",
            "registry_digest": recipe.contract.registry_digest,
            "variant": recipe.contract.variant,
            "calibration": calibration.effective_method if calibration else "none",
            "raw_score_unit": "natural_positive_probability",
        },
    )
    checker.check_model(model, full_check=True)
    with artifact.open("xb") as file:
        file.write(model.SerializeToString())
    return schema


class LocalONNX:
    """Run the graph on CPU for comparison with the Python model."""

    def __init__(self, artifact: Path | bytes, schema: ServingSchema):
        from onnxruntime import InferenceSession, SessionOptions, disable_telemetry_events

        disable_telemetry_events()
        options = SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = InferenceSession(
            artifact, sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.schema = schema
        expected_inputs = [
            (
                name,
                "tensor(bool)" if name != source else "tensor(string)" if cat else "tensor(double)",
                ["N", 1],
            )
            for name, source, cat in schema.inputs
        ]
        expected_outputs = [
            ("label", "tensor(int64)", ["N"]),
            ("probabilities", "tensor(double)", ["N", 2]),
            ("raw_score", "tensor(double)", ["N"]),
        ]
        actual_inputs = [(i.name, i.type, i.shape) for i in self.session.get_inputs()]
        actual_outputs = [(i.name, i.type, i.shape) for i in self.session.get_outputs()]
        metadata = self.session.get_modelmeta().custom_metadata_map
        if (
            actual_inputs != expected_inputs
            or actual_outputs != expected_outputs
            or metadata.get("class_order") != "0,1"
            or metadata.get("registry_digest") != schema.contract.registry_digest
            or metadata.get("variant") != schema.contract.variant
        ):
            raise ValueError("Stored ONNX tensor schema or class order differs")

    def predict(self, frame: pd.DataFrame, keys: pd.DataFrame) -> list[Observation]:
        normalized = self.schema.validate(frame, keys)
        labels, probabilities, raw_scores = self.session.run(list(OUTPUTS), self.schema.feed(frame))
        if (labels.shape, probabilities.shape, raw_scores.shape) != (
            (len(frame),),
            (len(frame), 2),
            (len(frame),),
        ):
            raise ValueError("Unexpected ONNX output shape")
        return _observations(normalized, labels, probabilities.tolist(), raw_scores)
