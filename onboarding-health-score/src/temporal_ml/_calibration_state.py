"""Immutable numerical state, JSON validation, and replay for calibration_math."""

import json
import math
from collections.abc import Iterable, Mapping, Set
from dataclasses import asdict, dataclass, fields
from numbers import Real
from typing import Any, Literal, cast

import numpy as np
import scipy
import sklearn
from numpy.typing import NDArray
from scipy.special import expit, logit

from .policy import (
    LOG_LOSS_EPSILON,
    NO_CONTACT_THRESHOLD,
    Policy,
    Project,
    health_band,
    health_score,
    reference_decile,
)

InputKind = Literal["probability", "rank"]
MapMethod = Literal["identity", "platt", "isotonic"]
EffectiveMethod = Literal["identity", "platt", "isotonic", "constant"]
FitStatus = Literal["not_applicable", "intercept_only", "converged", "failure", "fallback"]
FitReason = Literal[
    "single_class", "constant_input", "optimizer_failure", "optimizer_invalid_result",
    "frozen_early_constant",
]
PolicyStatus = Literal["fitted", "insufficient_empty", "insufficient_single_class"]
PROBABILITY_METHODS: tuple[MapMethod, ...] = ("identity", "platt", "isotonic")
COST_WEIGHTS = (5, 1, 10)


def _input_unit(input_kind: InputKind) -> str:
    if input_kind == "probability":
        return "once_prior_corrected_natural_probability"
    if input_kind == "rank":
        return "target_oriented_raw_rank"
    raise ValueError("unknown calibration input kind")


def _ordered_items(values: Iterable[object], name: str) -> tuple[object, ...]:
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if isinstance(values, (Mapping, Set)):
        raise ValueError(f"{name} must have explicit row order")
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be an ordered iterable") from exc


def _real_input(values: Iterable[object], name: str) -> NDArray[np.float64]:
    items = _ordered_items(values, name)
    if any(isinstance(item, (bool, np.bool_)) or not isinstance(item, Real) for item in items):
        raise ValueError(f"{name} must contain finite real numbers")
    try:
        array = np.asarray(items, dtype=np.float64)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite binary64 numbers") from exc
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be one-dimensional and finite")
    return array


def _map_input(values: Iterable[object], kind: InputKind) -> NDArray[np.float64]:
    _input_unit(kind)
    if kind == "probability":
        # Check the original numeric values before conversion can round an invalid endpoint.
        items = _ordered_items(values, "calibration inputs")
        result = _real_input(items, "calibration inputs")
        if any(not 0 <= item <= 1 for item in cast(tuple[float, ...], items)):
            raise ValueError("target probabilities must be in [0, 1]")
        return result
    return _real_input(values, "calibration inputs")


def _probability_logit(values: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(logit(np.clip(values, SETTINGS.probability_clip, 1 - SETTINGS.probability_clip)))


def _rank_transform(
    values: NDArray[np.float64], center: float, scale: float,
) -> NDArray[np.float64]:
    with np.errstate(over="ignore", under="ignore"):
        shifted = values - center
        transformed = shifted / scale
        # If subtraction overflowed, dividing before subtracting can recover a finite result.
        overflow = np.isinf(shifted)
        transformed[overflow] = values[overflow] / scale - center / scale
    return transformed


def _integer(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative JSON integer")
    return value


def _number(value: Any) -> float:
    if type(value) not in (int, float):
        raise ValueError("expected a finite JSON number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("expected a finite JSON number") from exc
    if not math.isfinite(result):
        raise ValueError("expected a finite JSON number")
    return result


def _unit(value: Any) -> float:
    result = _number(value)
    if not 0 <= result <= 1:
        raise ValueError("expected a probability in [0, 1]")
    return result


def _text(value: Any) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError("expected nonempty JSON text")


def _fields(payload: Any, state_type: type) -> dict[str, Any]:
    if type(payload) is not dict or payload.keys() != {field.name for field in fields(state_type)}:
        raise ValueError(f"unexpected fields in {state_type.__name__}")
    return payload


def _array(payload: Any) -> list[Any]:
    if type(payload) is not list:
        raise ValueError("expected a JSON array")
    return payload


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON fields")
    return result


def _invalid_constant(token: str) -> None:
    raise ValueError(f"invalid JSON number {token}")


def _load(text: str) -> Any:
    if type(text) is not str:
        raise ValueError("state must be JSON text")
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_invalid_constant)
    except RecursionError as exc:
        raise ValueError("JSON state is nested too deeply") from exc


def _dump(state: Any) -> str:
    return json.dumps(asdict(state), sort_keys=True, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class FitCounts:
    rows: int
    positives: int

    def __post_init__(self) -> None:
        if _integer(self.positives) > _integer(self.rows):
            raise ValueError("positive count exceeds row count")

    @property
    def negatives(self) -> int:
        return self.rows - self.positives

    @property
    def prevalence(self) -> float | None:
        return self.positives / self.rows if self.rows else None

    @property
    def two_classes(self) -> bool:
        return 0 < self.positives < self.rows


@dataclass(frozen=True, slots=True)
class NumericalSettings:
    optimizer: str = "L-BFGS-B"
    penalty: float = 1e-8
    probability_clip: float = LOG_LOSS_EPSILON
    gtol: float = 1e-10
    ftol: float = 1e-15
    maxiter: int = 1000
    rank_scale_ddof: int = 0
    isotonic_increasing: bool = True
    isotonic_out_of_bounds: str = "clip"


SETTINGS = NumericalSettings()


def _read_settings(payload: Any) -> NumericalSettings:
    supplied = _fields(payload, NumericalSettings)
    for key, expected in asdict(SETTINGS).items():
        value = supplied[key]
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"unexpected calibration setting {key}")
    return SETTINGS


@dataclass(frozen=True, slots=True)
class LibraryVersions:
    numpy: str
    scipy: str
    sklearn: str

    def __post_init__(self) -> None:
        for version in (self.numpy, self.scipy, self.sklearn):
            _text(version)


VERSIONS = LibraryVersions(np.__version__, scipy.__version__, sklearn.__version__)


@dataclass(frozen=True, slots=True)
class FitDiagnostic:
    status: FitStatus
    reason: FitReason | None = None
    termination: str | None = None
    status_code: int | None = None
    iterations: int | None = None
    objective: float | None = None

    def __post_init__(self) -> None:
        expected_reasons = {
            "not_applicable": (None,),
            "intercept_only": ("constant_input",),
            "converged": (None,),
            "failure": ("single_class", "optimizer_failure", "optimizer_invalid_result"),
            "fallback": ("single_class", "constant_input", "frozen_early_constant"),
        }
        _text(self.status)
        if self.status not in expected_reasons or self.reason not in expected_reasons[self.status]:
            raise ValueError("invalid calibration fit diagnostic")
        optimizer_attempt = self.status == "converged" or self.reason in (
            "optimizer_failure", "optimizer_invalid_result",
        )
        if optimizer_attempt:
            _text(self.termination)
            _integer(self.status_code)
            _integer(self.iterations)
        elif any(item is not None for item in (self.termination, self.status_code, self.iterations)):
            raise ValueError("unexpected termination data without an optimizer attempt")
        if self.status in ("converged", "intercept_only") or self.objective is not None:
            if _number(self.objective) < 0:
                raise ValueError("invalid calibration objective")
            if not optimizer_attempt and self.status != "intercept_only":
                raise ValueError("objective requires a Platt fit attempt")


@dataclass(frozen=True, slots=True)
class PlattParameters:
    intercept: float
    slope: float
    center: float | None
    scale: float | None

    def __post_init__(self) -> None:
        intercept = _number(self.intercept)
        slope = _number(self.slope)
        if slope < 0:
            raise ValueError("Platt slope must be nonnegative")
        object.__setattr__(self, "intercept", intercept)
        object.__setattr__(self, "slope", slope)
        if self.center is None and self.scale is None:
            return
        center = _number(self.center)
        scale = _number(self.scale)
        if scale <= 0:
            raise ValueError("rank scale must be positive")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "scale", scale)

    def predict(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.slope == 0:
            return np.full(len(values), expit(self.intercept), dtype=np.float64)
        if self.center is None or self.scale is None:
            inputs = _probability_logit(values)
        else:
            inputs = _rank_transform(values, self.center, self.scale)
        with np.errstate(over="ignore", under="ignore"):
            return np.asarray(expit(self.intercept + self.slope * inputs), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class IsotonicKnots:
    x: tuple[float, ...]
    y: tuple[float, ...]

    def __post_init__(self) -> None:
        if type(self.x) is not tuple or type(self.y) is not tuple or not self.x or len(self.x) != len(self.y):
            raise ValueError("isotonic knots need two equal nonempty tuples")
        for sequence in (self.x, self.y):
            for value in sequence:
                _unit(value)
        if any(left >= right for left, right in zip(self.x, self.x[1:])):
            raise ValueError("isotonic input knots must strictly increase")
        if any(left > right for left, right in zip(self.y, self.y[1:])):
            raise ValueError("isotonic output knots must be nondecreasing")

    def predict(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        x = np.asarray(self.x, dtype=np.float64)
        y = np.asarray(self.y, dtype=np.float64)
        predicted = np.interp(values, x, y)
        overflowed = ~np.isfinite(predicted)
        if np.any(overflowed):
            # A tiny interval can overflow the slope in np.interp. Its interior
            # fraction is bounded because the query is strictly between the knots.
            queries = values[overflowed]
            right = np.searchsorted(x, queries, side="right")
            left = right - 1
            fraction = (queries - x[left]) / (x[right] - x[left])
            predicted[overflowed] = y[left] + fraction * (y[right] - y[left])
        return np.clip(predicted, 0.0, 1.0, out=predicted)


@dataclass(frozen=True, slots=True)
class CalibrationMap:
    """One replayable target-probability map with the actual numerical fit provenance."""

    input_kind: InputKind
    input_unit: str
    prescribed_method: MapMethod
    effective_method: EffectiveMethod
    fit_counts: FitCounts
    fit_diagnostic: FitDiagnostic
    platt: PlattParameters | None = None
    isotonic: IsotonicKnots | None = None
    constant_rate: float | None = None
    settings: NumericalSettings = SETTINGS
    library_versions: LibraryVersions = VERSIONS
    schema: int = 1

    def __post_init__(self) -> None:
        if _integer(self.schema) != 1:
            raise ValueError("unsupported calibration map schema")
        if self.input_unit != _input_unit(self.input_kind):
            raise ValueError("calibration input kind and unit disagree")
        if self.settings != SETTINGS or type(self.library_versions) is not LibraryVersions:
            raise ValueError("invalid numerical settings or library provenance")
        if type(self.fit_counts) is not FitCounts or self.fit_counts.rows == 0:
            raise ValueError("a calibration map needs actual nonempty fit counts")
        if type(self.fit_diagnostic) is not FitDiagnostic:
            raise ValueError("a calibration map needs fit provenance")
        if self.prescribed_method not in PROBABILITY_METHODS:
            raise ValueError("unknown prescribed calibration method")
        if self.input_kind == "rank":
            if self.prescribed_method != "platt" or self.effective_method not in ("platt", "constant"):
                raise ValueError("a rank map requires Platt or its predeclared constant branch")
        elif self.effective_method != self.prescribed_method:
            raise ValueError("a probability map must use its prescribed method")
        if (self.platt is not None) != (self.effective_method == "platt"):
            raise ValueError("unexpected Platt parameters")
        if (self.isotonic is not None) != (self.effective_method == "isotonic"):
            raise ValueError("unexpected isotonic knots")
        if (self.constant_rate is not None) != (self.effective_method == "constant"):
            raise ValueError("unexpected constant fit rate")

        diagnostic = self.fit_diagnostic
        if self.platt is not None:
            if type(self.platt) is not PlattParameters or not self.fit_counts.two_classes:
                raise ValueError("Platt coefficients need two-class fit support")
            if (self.platt.scale is not None) != (self.input_kind == "rank"):
                raise ValueError("Platt rank standardization disagrees with the input kind")
            if diagnostic.status == "intercept_only":
                if self.input_kind != "probability" or self.platt.slope != 0:
                    raise ValueError("invalid intercept-only probability fit")
                if self.platt.intercept != float(logit(self.fit_counts.prevalence)):
                    raise ValueError("intercept-only fit disagrees with its observed prevalence")
            elif diagnostic.status != "converged":
                raise ValueError("unusable Platt diagnostics")
        elif self.constant_rate is not None:
            if _unit(self.constant_rate) != self.fit_counts.prevalence:
                raise ValueError("constant fit rate disagrees with the observed prevalence")
            if diagnostic.status not in ("failure", "fallback"):
                raise ValueError("constant branch requires a documented fallback")
            if diagnostic.reason != "frozen_early_constant" and (
                (diagnostic.reason == "single_class") == self.fit_counts.two_classes
            ):
                raise ValueError("constant branch reason disagrees with class support")
        else:
            if diagnostic.status != "not_applicable":
                raise ValueError("unexpected diagnostics for identity or isotonic")
            if self.isotonic is not None and (
                type(self.isotonic) is not IsotonicKnots or not self.fit_counts.two_classes
                or len(self.isotonic.x) > self.fit_counts.rows
            ):
                raise ValueError("isotonic knots disagree with the fit support")

    def apply(self, values: Iterable[object]) -> NDArray[np.float64]:
        """Replay the map in input order on finite, target-oriented values."""
        inputs = _map_input(values, self.input_kind)
        if self.platt is not None:
            return self.platt.predict(inputs)
        if self.isotonic is not None:
            return self.isotonic.predict(inputs)
        if self.constant_rate is not None:
            return np.full(len(inputs), self.constant_rate, dtype=np.float64)
        return inputs

    def to_json(self) -> str:
        """Encode finite JSON without fitted objects or process-local identifiers."""
        return _dump(self)

    @classmethod
    def from_json(cls, text: str) -> "CalibrationMap":
        """Decode and validate a numerical map state."""
        state = _fields(_load(text), cls)
        state["fit_counts"] = FitCounts(**_fields(state["fit_counts"], FitCounts))
        state["fit_diagnostic"] = FitDiagnostic(**_fields(state["fit_diagnostic"], FitDiagnostic))
        state["settings"] = _read_settings(state["settings"])
        state["library_versions"] = LibraryVersions(**_fields(state["library_versions"], LibraryVersions))
        if state["platt"] is not None:
            state["platt"] = PlattParameters(**_fields(state["platt"], PlattParameters))
        if state["isotonic"] is not None:
            knots = _fields(state["isotonic"], IsotonicKnots)
            state["isotonic"] = IsotonicKnots(tuple(_array(knots["x"])), tuple(_array(knots["y"])))
        return cls(**state)


@dataclass(frozen=True, slots=True)
class ContactThreshold:
    threshold: float
    cost: int
    fp_cost: int
    fn_cost: int
    fp: int
    fn: int

    def __post_init__(self) -> None:
        value = _number(self.threshold)
        if not (0 <= value <= 1 or value == NO_CONTACT_THRESHOLD):
            raise ValueError("invalid contact threshold")
        if _integer(self.fp_cost) != 1 or _integer(self.fn_cost) not in COST_WEIGHTS:
            raise ValueError("invalid contact cost ratio")
        if _integer(self.cost) != _integer(self.fp) + self.fn_cost * _integer(self.fn):
            raise ValueError("contact cost disagrees with the error counts")


@dataclass(frozen=True, slots=True)
class OperatingScores:
    contact_probability: NDArray[np.float64]
    contact_primary: NDArray[np.bool_] | None
    contact_1: NDArray[np.bool_] | None
    contact_10: NDArray[np.bool_] | None
    contact_fixed_half: NDArray[np.bool_] | None
    reference_decile: NDArray[np.int64] | None
    health_score: NDArray[np.float64] | None
    health_band: NDArray[np.str_] | None


@dataclass(frozen=True, slots=True)
class OperatingPolicy:
    """In-sample contact thresholds and frozen target-probability reference statistics."""

    project: Project
    status: PolicyStatus
    contact_positive: str
    reference_decile_direction: str
    fit_counts: FitCounts
    prevalence: float | None
    in_sample_brier: float | None
    ece_edges: tuple[float, ...] | None
    reference_edges: tuple[float, ...] | None
    thresholds: tuple[ContactThreshold, ...]
    provenance_kind: str = "full_calibration_in_sample"
    schema: int = 1

    def __post_init__(self) -> None:
        if _integer(self.schema) != 1:
            raise ValueError("unsupported operating policy schema")
        definitions = Policy(self.project)
        if (self.contact_positive != definitions.contact_positive
                or self.reference_decile_direction != definitions.reference_decile_direction):
            raise ValueError("operating policy orientation disagrees with the target")
        if self.provenance_kind != "full_calibration_in_sample" or type(self.fit_counts) is not FitCounts:
            raise ValueError("invalid operating policy provenance")
        if type(self.thresholds) is not tuple:
            raise ValueError("contact thresholds must be immutable")
        rows = self.fit_counts.rows
        if not rows:
            if self.status != "insufficient_empty" or self.thresholds or any(
                item is not None for item in (self.prevalence, self.in_sample_brier, self.ece_edges, self.reference_edges)
            ):
                raise ValueError("empty calibration references cannot have fitted quantities")
            return

        required_status = "fitted" if self.fit_counts.two_classes else "insufficient_single_class"
        if self.status != required_status or _unit(self.prevalence) != self.fit_counts.prevalence:
            raise ValueError("operating policy status or prevalence disagrees with fit counts")
        _unit(self.in_sample_brier)
        if type(self.reference_edges) is not tuple or type(self.ece_edges) is not tuple:
            raise ValueError("reference and ECE edges must be immutable tuples")
        for edge in (*self.reference_edges, *self.ece_edges):
            _unit(edge)
        reference_decile(0, self.reference_edges)
        if self.ece_edges != tuple(sorted({0.0, 1.0, *self.reference_edges})):
            raise ValueError("ECE edges must collapse equal reference knots and include 0 and 1")
        self._validate_thresholds()

    def _validate_thresholds(self) -> None:
        if any(type(entry) is not ContactThreshold for entry in self.thresholds):
            raise ValueError("invalid contact threshold state")
        if tuple(entry.fn_cost for entry in self.thresholds) != COST_WEIGHTS:
            raise ValueError("operating policy requires all three contact cost ratios")
        positives = self.fit_counts.positives if self.project == "churn" else self.fit_counts.negatives
        negatives = self.fit_counts.rows - positives
        observed = tuple((entry.threshold, entry.fp, entry.fn) for entry in self.thresholds)
        candidates = (*observed, (NO_CONTACT_THRESHOLD, 0, positives), (0.0, negatives, 0))
        for entry in self.thresholds:
            if entry.fp > negatives or entry.fn > positives:
                raise ValueError("contact errors exceed the corresponding class support")
            for threshold, fp, fn in candidates:
                if threshold == entry.threshold and (fp, fn) != (entry.fp, entry.fn):
                    raise ValueError("equal contact thresholds must report equal error counts")
                if threshold > entry.threshold and (fp > entry.fp or fn < entry.fn):
                    raise ValueError("contact counts disagree with nested threshold decisions")
                if (fp + entry.fn_cost * fn, -threshold) < (entry.cost, -entry.threshold):
                    raise ValueError("a known threshold dominates the stored contact choice")

    def apply(self, target_probabilities: Iterable[object]) -> OperatingScores:
        """Apply frozen thresholds and reference scoring to target probabilities in input order."""
        target = _map_input(target_probabilities, "probability")
        contact = target if self.project == "churn" else 1 - target
        if not len(target):
            return OperatingScores(
                contact_probability=contact,
                contact_primary=np.empty(0, dtype=np.bool_),
                contact_1=np.empty(0, dtype=np.bool_),
                contact_10=np.empty(0, dtype=np.bool_),
                contact_fixed_half=np.empty(0, dtype=np.bool_),
                reference_decile=np.empty(0, dtype=np.int64),
                health_score=np.empty(0, dtype=np.float64),
                health_band=np.empty(0, dtype=np.str_),
            )
        if self.status != "fitted":
            return OperatingScores(contact, None, None, None, None, None, None, None)

        primary, sensitivity1, sensitivity10 = self.thresholds
        assert self.reference_edges is not None and self.prevalence is not None
        deciles = np.asarray([reference_decile(p, self.reference_edges) for p in target], dtype=np.int64)
        scores = np.asarray([health_score(p, self.prevalence, self.project) for p in target], dtype=np.float64)
        return OperatingScores(
            contact, contact >= primary.threshold, contact >= sensitivity1.threshold,
            contact >= sensitivity10.threshold, contact >= 0.5,
            deciles, scores, np.asarray([health_band(score) for score in scores], dtype=np.str_),
        )

    def to_json(self) -> str:
        """Encode the immutable operating policy as finite JSON."""
        return _dump(self)

    @classmethod
    def from_json(cls, text: str) -> "OperatingPolicy":
        """Decode and validate the operating state and its arithmetic constraints."""
        state = _fields(_load(text), cls)
        state["fit_counts"] = FitCounts(**_fields(state["fit_counts"], FitCounts))
        state["thresholds"] = tuple(
            ContactThreshold(**_fields(entry, ContactThreshold)) for entry in _array(state["thresholds"])
        )
        for field in ("ece_edges", "reference_edges"):
            if state[field] is not None:
                state[field] = tuple(_array(state[field]))
        return cls(**state)
