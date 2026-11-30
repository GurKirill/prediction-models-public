"""Deterministic contact policy and scoring transforms fitted on explicit calibration inputs."""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, isfinite, log2
from numbers import Integral, Real
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

Project = Literal["churn", "activation"]
LOG_LOSS_EPSILON = 1e-15
HEALTH_EPSILON = 1e-6
NO_CONTACT_THRESHOLD = 1 + LOG_LOSS_EPSILON
CONTACT_FRACTIONS = {"churn": (.05, .10, .15), "activation": (.15, .30)}


def _require_project(project: Project) -> None:
    if project not in ("churn", "activation"):
        raise ValueError("project must be churn or activation")


def _numbers(values: Iterable[object], name: str) -> NDArray[np.float64]:
    items = list(values)
    if not all(isinstance(value, (Real, np.bool_)) for value in items):
        raise ValueError(f"{name} must contain finite real numbers")
    try:
        array = np.asarray(items, dtype=np.float64)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite real numbers") from exc
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return array


def _raw_scores(values: Iterable[object]) -> NDArray[np.float64]:
    items = list(values)
    scores = _numbers(items, "raw scores")
    # NumPy integer versus float comparison can implicitly round the integer too.
    exact_values = (int(item) if isinstance(item, Integral) else item for item in items)
    if any(item != float(score) for item, score in zip(exact_values, scores, strict=True)):
        raise ValueError("raw scores must have a lossless binary64 representation")
    return scores


def _probabilities(values: Iterable[object], name: str = "probabilities") -> NDArray[np.float64]:
    items: list[Any] = list(values)
    array = _numbers(items, name)
    if any(value < 0 or value > 1 for value in items):
        raise ValueError(f"{name} must be in [0, 1]")
    return array


def _labels(values: Iterable[object]) -> NDArray[np.int64]:
    items = list(values)
    if not all(isinstance(value, (Real, np.bool_)) and value in (0, 1) for value in items):
        raise ValueError("labels must be 0 or 1")
    return np.asarray(items, dtype=np.int64)


def _groups(values: Iterable[object]) -> tuple[str, ...]:
    result = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("organization IDs must be nonempty strings")
        result.append(value)
    return tuple(result)


def _fraction(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not 0 < value <= 1:
        raise ValueError("contact fraction must be in (0, 1]")
    return float(value)


def _ordered_contact_positions(
    raw_scores: NDArray[np.float64], groups: tuple[str, ...], project: Project,
) -> NDArray[np.intp]:
    contact_priority = -raw_scores if project == "churn" else raw_scores
    return np.lexsort((np.asarray(groups, dtype=object), contact_priority))


@dataclass(frozen=True)
class Policy:
    """Frozen reporting policy. Calibration edges are for the modeled target probabilities."""

    project: Project
    ece_edges: tuple[float, ...] | None = None
    contact_fractions: tuple[float, ...] | None = None
    cost_threshold: float | None = None

    def __post_init__(self) -> None:
        _require_project(self.project)
        if self.ece_edges is not None:
            edges = _probabilities(self.ece_edges, "ECE edges")
            if len(edges) < 2 or edges[0] != 0 or edges[-1] != 1 or (np.diff(edges) <= 0).any():
                raise ValueError("ECE edges must strictly increase from 0 to 1")
            object.__setattr__(self, "ece_edges", tuple(edges.tolist()))
        fractions = CONTACT_FRACTIONS[self.project] if self.contact_fractions is None else (
            tuple(_fraction(value) for value in self.contact_fractions)
        )
        if not fractions or len(set(fractions)) != len(fractions):
            raise ValueError("provide at least one unique contact fraction")
        object.__setattr__(self, "contact_fractions", fractions)
        if self.cost_threshold is not None:
            threshold = _numbers([self.cost_threshold], "cost threshold")[0]
            if not 0 <= threshold <= NO_CONTACT_THRESHOLD:
                raise ValueError("invalid cost threshold")
            object.__setattr__(self, "cost_threshold", float(threshold))

    @property
    def contact_positive(self) -> str:
        return "churn" if self.project == "churn" else "nonactivation"

    @property
    def reference_decile_direction(self) -> str:
        return "high_churn_risk" if self.project == "churn" else "high_activation_health"

    @property
    def primary_metric(self) -> str:
        return "target.average_precision" if self.project == "churn" else "target.roc_auc"


def deterministic_top_k(
    raw_scores: Iterable[object], groups: Iterable[object], fraction: float, *,
    project: Project = "churn",
) -> list[str]:
    """Select one cutoff's contact slots by raw score, then lexical organization ID."""
    _require_project(project)
    scores = _raw_scores(raw_scores)
    organizations = _groups(groups)
    if len(scores) != len(organizations):
        raise ValueError("raw scores and organization IDs differ in length")
    if len(set(organizations)) != len(organizations):
        raise ValueError("duplicate organization within cutoff")
    size = ceil(Fraction(str(_fraction(fraction))) * len(scores))
    order = _ordered_contact_positions(scores, organizations, project)
    return [organizations[index] for index in order[:size]]


def calibration_edges(
    *, calibration_probabilities: Iterable[object], bins: int = 10,
) -> tuple[float, ...]:
    """Fit quantile ECE edges on a supplied calibration set, collapsing equal edges."""
    if not isinstance(bins, int) or isinstance(bins, bool) or bins <= 0:
        raise ValueError("bins must be a positive integer")
    probabilities = _probabilities(calibration_probabilities, "calibration probabilities")
    if not len(probabilities):
        raise ValueError("calibration probabilities cannot be empty")
    interior = np.quantile(probabilities, np.arange(1, bins) / bins, method="linear")
    return tuple(np.unique(np.r_[0, interior, 1]).tolist())


def reference_decile_edges(
    *, calibration_probabilities: Iterable[object],
) -> tuple[float, ...]:
    """Fit nine reference quantiles, retaining ties so untouched deciles keep their labels."""
    probabilities = _probabilities(calibration_probabilities, "calibration probabilities")
    if not len(probabilities):
        raise ValueError("calibration probabilities cannot be empty")
    return tuple(np.quantile(probabilities, np.arange(1, 10) / 10, method="linear").tolist())


def reference_decile(probability: float, edges: Iterable[object]) -> int:
    """Classify modeled probability against the frozen reference, putting ties in the lower bin."""
    value = _probabilities([probability])[0]
    boundaries = _probabilities(edges, "reference edges")
    if len(boundaries) != 9 or (np.diff(boundaries) < 0).any():
        raise ValueError("reference edges must contain nine nondecreasing quantiles")
    return 1 + int(np.searchsorted(boundaries, value, side="left"))


def snapshot_churn_deciles(
    raw_scores: Iterable[object], groups: Iterable[object],
) -> list[int]:
    """Return positional risk deciles ranked by raw risk, then lexical organization ID."""
    scores = _raw_scores(raw_scores)
    organizations = _groups(groups)
    if len(scores) != len(organizations):
        raise ValueError("raw scores and organization IDs differ in length")
    if len(set(organizations)) != len(organizations):
        raise ValueError("duplicate organization within cutoff")
    if not len(organizations):
        return []
    order = _ordered_contact_positions(scores, organizations, "churn")
    deciles = np.empty(len(order), dtype=int)
    deciles[order] = 10 - 10 * np.arange(len(order)) // len(order)
    return deciles.tolist()


def health_score(probability: float, reference_prevalence: float, project: Project) -> float:
    """Scale log odds relative to the frozen prevalence, with higher scores for better health."""
    _require_project(project)
    value, prevalence = _probabilities([probability, reference_prevalence])
    if not 0 < prevalence < 1:
        raise ValueError("reference prevalence must be in (0, 1)")
    clipped = float(np.clip(value, HEALTH_EPSILON, 1 - HEALTH_EPSILON))
    log_odds = log2(clipped / (1 - clipped))
    reference_log_odds = log2(prevalence) - log2(1 - prevalence)
    direction = -1 if project == "churn" else 1
    return min(100.0, max(0.0, 50 + direction * 10 * (log_odds - reference_log_odds)))


def health_band(score: float) -> str:
    if not isfinite(score) or not 0 <= score <= 100:
        raise ValueError("health score must be in [0, 100]")
    if score < 35:
        return "at_risk"
    if score < 65:
        return "watch"
    return "healthy"


def select_cost_thresholds(
    *,
    calibration_y: Iterable[object],
    calibration_probabilities: Iterable[object],
    project: Project,
) -> dict:
    """Fit the 1:5, 1:1 and 1:10 FP:FN cost thresholds on explicit calibration rows."""
    _require_project(project)
    labels = _labels(calibration_y)
    probabilities = _probabilities(calibration_probabilities, "calibration probabilities")
    if not len(labels) or len(labels) != len(probabilities):
        raise ValueError("calibration labels and probabilities need matching nonempty rows")
    if project == "activation":
        labels, probabilities = 1 - labels, 1 - probabilities

    order = np.argsort(-probabilities, kind="stable")
    ordered_p, ordered_labels = probabilities[order], labels[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered_p)), len(order) - 1]
    tp = np.cumsum(ordered_labels)[ends]
    thresholds = np.r_[NO_CONTACT_THRESHOLD, ordered_p[ends], 0]
    fp = np.r_[0, ends + 1 - tp, len(order) - int(labels.sum())]
    fn = np.r_[int(labels.sum()), int(labels.sum()) - tp, 0]

    def best(fn_cost: int) -> dict:
        costs = fp + fn_cost * fn
        # Candidates are descending, so the first minimum uses the stricter threshold.
        index = int(np.argmin(costs))
        return {
            "threshold": float(thresholds[index]),
            "cost": int(costs[index]),
            "fp_cost": 1,
            "fn_cost": fn_cost,
            "fp": int(fp[index]),
            "fn": int(fn[index]),
        }

    return {
        "contact_positive": "churn" if project == "churn" else "nonactivation",
        "primary": best(5),
        "sensitivity": [best(1), best(10)],
    }
