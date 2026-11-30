"""Pure target-map fitting, held-out Brier comparison, and operating-policy mathematics."""

import math
from contextvars import ContextVar
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from numbers import Real
from statistics import mean
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

from ._calibration_state import (
    PROBABILITY_METHODS,
    SETTINGS,
    CalibrationMap,
    ContactThreshold,
    EffectiveMethod,
    FitCounts,
    FitDiagnostic,
    InputKind,
    IsotonicKnots,
    MapMethod,
    OperatingPolicy,
    OperatingScores,
    PlattParameters,
    _input_unit,
    _map_input,
    _ordered_items,
    _probability_logit,
    _rank_transform,
    _real_input,
)
from .policy import Policy, Project, calibration_edges, reference_decile_edges, select_cost_thresholds

__all__ = [
    "BRIER_DECISION_GUARD",
    "BRIER_TIE_TOLERANCE",
    "BrierChoice",
    "CalibrationFitError",
    "CalibrationMap",
    "CalibrationRefit",
    "CalibrationRows",
    "CandidateAssessment",
    "InputKind",
    "MapMethod",
    "MapSelection",
    "OperatingPolicy",
    "OperatingScores",
    "compare_probability_briers",
    "fit_calibration_map",
    "fit_operating_policy",
    "refit_calibration_map",
    "select_calibration_map",
]

BRIER_TIE_TOLERANCE = 0.001
BRIER_DECISION_GUARD = 8 * math.ulp(1.0)
_ISOTONIC_MIN_ROWS = 500
_ISOTONIC_MIN_PER_CLASS = 50


@dataclass(frozen=True, slots=True, init=False)
class CalibrationRows:
    """Aligned values and binary labels in a single caller-specified row order."""

    values: tuple[float, ...]
    labels: tuple[int, ...]
    _unit_domain: bool

    def __init__(self, values: Iterable[object], labels: Iterable[object]) -> None:
        items = _ordered_items(values, "calibration values")
        numeric = _real_input(items, "calibration values")
        label_items = _ordered_items(labels, "calibration labels")
        if len(numeric) != len(label_items):
            raise ValueError("calibration values and labels must have the same length")
        if any(not isinstance(label, (Real, np.bool_)) or label not in (0, 1) for label in label_items):
            raise ValueError("calibration labels must be binary")
        object.__setattr__(self, "values", tuple(map(float, numeric)))
        object.__setattr__(self, "labels", tuple(int(label) for label in cast(tuple[int, ...], label_items)))
        object.__setattr__(self, "_unit_domain", all(0 <= x <= 1 for x in cast(tuple[float, ...], items)))

    @property
    def counts(self) -> FitCounts:
        return FitCounts(len(self.labels), sum(self.labels))

    def _inputs(self, kind: InputKind, *, require_nonempty: bool = True) -> NDArray[np.float64]:
        _input_unit(kind)
        if require_nonempty and not self.values:
            raise ValueError("calibration fit and check inputs cannot be empty")
        if kind == "probability" and not self._unit_domain:
            raise ValueError("target probabilities must be in [0, 1]")
        return np.asarray(self.values, dtype=np.float64)


class CalibrationFitError(ValueError):
    """A prescribed probability map could not be fitted on valid inputs."""

    def __init__(
        self, input_kind: InputKind, method: MapMethod, counts: FitCounts, diagnostic: FitDiagnostic,
    ) -> None:
        super().__init__(f"{input_kind} {method} fit failed: {diagnostic.reason}")
        self.input_kind = input_kind
        self.method = method
        self.fit_counts = counts
        self.diagnostic = diagnostic


# Per-call observational hook only. ContextVar isolates concurrent/nested sessions.
_observer_hook: ContextVar[Callable | None] = ContextVar("calibration_math_observer", default=None)


def _event(status, method, detail=None):
    observer = _observer_hook.get()
    if observer is not None:
        observer(status, method, detail)


def _observed_map(method, fit, *args):
    _event("map_started", method)
    try:
        result = fit(*args)
    except Exception as exc:
        _event("map_failed", method, exc.diagnostic if isinstance(exc, CalibrationFitError) else None)
        raise
    _event("map_completed", method, result.fit_diagnostic)
    return result


def _platt_objective(
    coefficients: NDArray[np.float64], inputs: NDArray[np.float64], labels: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64]]:
    intercept, slope = coefficients
    sign = 1.0 - 2.0 * labels
    signed_logit = sign * (intercept + slope * inputs)
    terms = sign * expit(signed_logit)
    loss = np.mean(np.logaddexp(0.0, signed_logit)) + 0.5 * SETTINGS.penalty * slope ** 2
    gradient = np.asarray(
        [np.mean(terms), np.mean(terms * inputs) + SETTINGS.penalty * slope], dtype=np.float64,
    )
    return float(loss), gradient


def _rank_moments(inputs: NDArray[np.float64]) -> tuple[float, float]:
    max_abs = float(np.max(np.abs(inputs)))
    try:
        center = math.fsum(inputs) / len(inputs)
    except OverflowError:
        # Exact accumulation preserves a small residual after large ranks cancel.
        center = mean(map(float, inputs))
    # Center before squaring and rescale to avoid overflowing a finite rank range. Subtract
    # the residual mean as well because the stored center can round between two adjacent ranks.
    offsets = _rank_transform(inputs, center, max_abs)
    offset_mean = math.fsum(offsets) / len(inputs)
    variance = math.fsum((value - offset_mean) ** 2 for value in offsets) / len(inputs)
    return center, max_abs * math.sqrt(variance)


def _map(
    kind: InputKind, method: MapMethod, effective: EffectiveMethod, counts: FitCounts, diag: FitDiagnostic,
    *, platt: PlattParameters | None = None, isotonic: IsotonicKnots | None = None,
    constant_rate: float | None = None,
) -> CalibrationMap:
    return CalibrationMap(
        kind, _input_unit(kind), method, effective, counts, diag,
        platt=platt, isotonic=isotonic, constant_rate=constant_rate,
    )


def _constant_rank_map(counts: FitCounts, diag: FitDiagnostic) -> CalibrationMap:
    return _map("rank", "platt", "constant", counts, diag, constant_rate=counts.prevalence)


def _fit_platt(
    kind: InputKind, values: NDArray[np.float64], labels: NDArray[np.float64], counts: FitCounts,
) -> CalibrationMap:
    if not counts.two_classes:
        if kind == "rank":
            return _constant_rank_map(counts, FitDiagnostic("fallback", "single_class"))
        raise CalibrationFitError(kind, "platt", counts, FitDiagnostic("failure", "single_class"))

    intercept = float(logit(counts.prevalence))
    if np.all(values == values[0]):
        if kind == "rank":
            return _constant_rank_map(counts, FitDiagnostic("fallback", "constant_input"))
        loss, _ = _platt_objective(np.asarray([intercept, 0.0]), values, labels)
        diagnostic = FitDiagnostic("intercept_only", "constant_input", objective=loss)
        return _map(
            kind, "platt", "platt", counts, diagnostic,
            platt=PlattParameters(intercept, 0.0, None, None),
        )

    center = scale = None
    if kind == "rank":
        center, scale = _rank_moments(values)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("rank fit standard deviation has no positive finite binary64 representation")
        inputs = _rank_transform(values, center, scale)
    else:
        inputs = _probability_logit(values)

    _event("optimizer_started", "platt")
    try:
        result = minimize(
            _platt_objective,
            np.asarray([intercept, 0.0]),
            args=(inputs, labels),
            jac=True,
            method=SETTINGS.optimizer,
            bounds=((None, None), (0, None)),
            options={"gtol": SETTINGS.gtol, "ftol": SETTINGS.ftol, "maxiter": SETTINGS.maxiter},
        )
    except Exception:
        _event("optimizer_failed", "platt")
        raise
    objective = float(result.fun)
    usable_objective = math.isfinite(objective) and objective >= 0
    termination = str(result.message)
    status_code = int(result.status)
    iterations = int(result.nit)
    if result.success:
        coefficients = np.asarray(result.x, dtype=np.float64)
        if (coefficients.shape == (2,) and np.isfinite(coefficients).all()
                and coefficients[1] >= 0 and usable_objective):
            parameters = PlattParameters(float(coefficients[0]), float(coefficients[1]), center, scale)
            predicted = parameters.predict(values)
            if np.all((0 <= predicted) & (predicted <= 1)):
                fit = FitDiagnostic(
                    "converged", termination=termination, status_code=status_code,
                    iterations=iterations, objective=objective,
                )
                _event("optimizer_completed", "platt", fit)
                return _map(kind, "platt", "platt", counts, fit, platt=parameters)

    diagnostic = FitDiagnostic(
        "failure", "optimizer_invalid_result" if result.success else "optimizer_failure",
        termination, status_code, iterations, objective if usable_objective else None,
    )
    _event("optimizer_failed", "platt", diagnostic)
    if kind == "rank":
        return _constant_rank_map(counts, diagnostic)
    raise CalibrationFitError(kind, "platt", counts, diagnostic)


def fit_calibration_map(kind: InputKind, method: MapMethod, rows: CalibrationRows) -> CalibrationMap:
    """Fit one prescribed map; candidate eligibility belongs to early/check selection."""
    inputs = rows._inputs(kind)
    counts = rows.counts
    if method == "platt":
        return _fit_platt(kind, inputs, np.asarray(rows.labels, dtype=np.float64), counts)
    if kind == "rank" or method not in PROBABILITY_METHODS:
        raise ValueError("unsupported calibration method for this input kind")
    diagnostic = FitDiagnostic("not_applicable")
    if method == "identity":
        return _map(kind, method, method, counts, diagnostic)
    if not counts.two_classes:
        raise CalibrationFitError(kind, method, counts, FitDiagnostic("failure", "single_class"))
    _event("optimizer_started", "isotonic")
    try:
        fitted = IsotonicRegression(
            increasing=SETTINGS.isotonic_increasing, out_of_bounds=SETTINGS.isotonic_out_of_bounds,
        ).fit(inputs, np.asarray(rows.labels, dtype=np.float64))
    except Exception:
        _event("optimizer_failed", "isotonic")
        raise
    _event("optimizer_completed", "isotonic")
    knots = IsotonicKnots(tuple(map(float, fitted.X_thresholds_)), tuple(map(float, fitted.y_thresholds_)))
    return _map(kind, method, method, counts, diagnostic, isotonic=knots)


@dataclass(frozen=True, slots=True)
class CheckedBrier:
    method: MapMethod
    brier: float | None
    delta: float | None


@dataclass(frozen=True, slots=True)
class BrierChoice:
    chosen_method: MapMethod
    scores: tuple[CheckedBrier, ...]
    best_brier: float
    tie_tolerance: float = BRIER_TIE_TOLERANCE
    decision_guard: float = BRIER_DECISION_GUARD


def compare_probability_briers(scores: Iterable[tuple[MapMethod, float | None]]) -> BrierChoice:
    """Choose the simplest method near the global minimum using raw binary64 differences.

    Provide each prescribed probability method exactly once. Use None for an ineligible or
    failed candidate. The caller retains the candidacy and fit diagnostics.
    """
    by_method: dict[MapMethod, float | None] = {}
    for method, brier in scores:
        if method not in PROBABILITY_METHODS or method in by_method:
            raise ValueError("duplicate or unknown probability calibration candidate")
        by_method[method] = (
            None if brier is None else float(_map_input([brier], "probability")[0])
        )
    if set(by_method) != set(PROBABILITY_METHODS):
        raise ValueError("compare a complete probability candidate set")
    available = [score for score in by_method.values() if score is not None]
    if not available:
        raise ValueError("at least one probability candidate must have a Brier score")
    best = min(available)
    comparisons = tuple(
        CheckedBrier(method, score, None if score is None else score - best)
        for method in PROBABILITY_METHODS
        for score in (by_method[method],)
    )
    chosen = next(
        item.method for item in comparisons
        if item.delta is not None and item.delta <= BRIER_TIE_TOLERANCE + BRIER_DECISION_GUARD
    )
    return BrierChoice(chosen, comparisons, best)


@dataclass(frozen=True, slots=True)
class CandidateAssessment:
    method: MapMethod
    status: Literal["eligible", "ineligible", "fit_failed"]
    effective_method: EffectiveMethod | None = None
    check_brier: float | None = None
    delta: float | None = None
    fit_diagnostic: FitDiagnostic | None = None
    ineligible_reason: Literal["insufficient_early_isotonic_support"] | None = None


@dataclass(frozen=True, slots=True)
class MapSelection:
    """Frozen numeric choice with complete early-candidate and late-check evidence."""

    selected_map: CalibrationMap
    check_counts: FitCounts
    candidates: tuple[CandidateAssessment, ...]
    best_check_brier: float
    tie_tolerance: float = BRIER_TIE_TOLERANCE
    decision_guard: float = BRIER_DECISION_GUARD

    @property
    def chosen_method(self) -> MapMethod:
        return self.selected_map.prescribed_method


def _brier(probs: Iterable[float], labels: tuple[int, ...]) -> float:
    return math.fsum((p - y) ** 2 for p, y in zip(probs, labels, strict=True)) / len(labels)


def select_calibration_map(
    kind: InputKind, early_fit: CalibrationRows, late_check: CalibrationRows, *, _observer=None,
) -> MapSelection:
    """Fit every eligible map early and compare on the complete same-order late-check input."""
    token = _observer_hook.set(_observer)
    try:
        return _select(kind, early_fit, late_check)
    finally:
        _observer_hook.reset(token)


def _select(kind: InputKind, early_fit: CalibrationRows, late_check: CalibrationRows) -> MapSelection:
    early_fit._inputs(kind)
    check = late_check._inputs(kind)
    counts = early_fit.counts
    methods: tuple[MapMethod, ...] = PROBABILITY_METHODS if kind == "probability" else ("platt",)
    candidates: list[CandidateAssessment] = []
    fitted_maps: dict[MapMethod, CalibrationMap] = {}
    for method in methods:
        if method == "isotonic" and (
            counts.rows < _ISOTONIC_MIN_ROWS or min(counts.positives, counts.negatives) < _ISOTONIC_MIN_PER_CLASS
        ):
            _event("map_skipped", method, "insufficient_early_isotonic_support")
            candidates.append(CandidateAssessment(
                method, "ineligible", ineligible_reason="insufficient_early_isotonic_support",
            ))
            continue
        try:
            fitted = _observed_map(method, fit_calibration_map, kind, method, early_fit)
        except CalibrationFitError as exc:
            candidates.append(CandidateAssessment(method, "fit_failed", fit_diagnostic=exc.diagnostic))
            continue
        score = _brier(map(float, fitted.apply(check)), late_check.labels)
        _event("checked", method, score)
        candidates.append(CandidateAssessment(
            method, "eligible", fitted.effective_method, score, fit_diagnostic=fitted.fit_diagnostic,
        ))
        fitted_maps[method] = fitted

    if kind == "rank":
        candidate = candidates[0]
        assert candidate.check_brier is not None
        return MapSelection(
            fitted_maps["platt"], late_check.counts, (replace(candidate, delta=0.0),), candidate.check_brier,
        )
    decision = compare_probability_briers((candidate.method, candidate.check_brier) for candidate in candidates)
    return MapSelection(
        fitted_maps[decision.chosen_method], late_check.counts,
        tuple(replace(candidate, delta=score.delta)
              for candidate, score in zip(candidates, decision.scores, strict=True)),
        decision.best_brier,
    )


@dataclass(frozen=True, slots=True)
class CalibrationRefit:
    """The early chosen map and the full-refit result, including any effective branch change."""

    early_map: CalibrationMap
    final_map: CalibrationMap


def refit_calibration_map(selection: MapSelection, full_fit: CalibrationRows, *, _observer=None) -> CalibrationRefit:
    """Refit only the frozen prescription and keep an early rank constant on that branch."""
    early = selection.selected_map
    def refit():
        if early.effective_method == "constant":
            full_fit._inputs(early.input_kind)
            return _constant_rank_map(full_fit.counts, FitDiagnostic("fallback", "frozen_early_constant"))
        return fit_calibration_map(early.input_kind, early.prescribed_method, full_fit)

    token = _observer_hook.set(_observer)
    try:
        final = _observed_map(early.prescribed_method, refit)
    finally:
        _observer_hook.reset(token)
    return CalibrationRefit(early, final)


def fit_operating_policy(project: Project, full_reference: CalibrationRows) -> OperatingPolicy:
    """Fit descriptive operating quantities from final target probabilities on full calibration."""
    definitions = Policy(project)
    probabilities = full_reference._inputs("probability", require_nonempty=False)
    counts = full_reference.counts
    if not counts.rows:
        return OperatingPolicy(
            project, "insufficient_empty", definitions.contact_positive, definitions.reference_decile_direction,
            counts, None, None, None, None, (),
        )

    costs = select_cost_thresholds(
        calibration_y=full_reference.labels, calibration_probabilities=probabilities, project=project,
    )
    return OperatingPolicy(
        project, "fitted" if counts.two_classes else "insufficient_single_class",
        definitions.contact_positive, definitions.reference_decile_direction, counts, counts.prevalence,
        _brier(map(float, probabilities), full_reference.labels),
        calibration_edges(calibration_probabilities=probabilities),
        reference_decile_edges(calibration_probabilities=probabilities),
        tuple(ContactThreshold(**entry) for entry in (costs["primary"], *costs["sensitivity"])),
    )
