"""Prediction evaluation and conditional paired organization bootstrap."""

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from math import ceil, fsum, isfinite, ulp
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .policy import (
    LOG_LOSS_EPSILON,
    Policy,
    _groups,
    _labels,
    _numbers,
    _ordered_contact_positions,
    _probabilities,
    _raw_scores,
)

FloatArray = NDArray[np.float64]
WeightArray = NDArray[Any]
IntArray = NDArray[np.intp]
Fold = int | str
Json = dict[str, Any]
RANKING_METRICS = ("roc_auc", "average_precision")
DECISION_METRICS = ("precision", "recall", "f1")
MIN_VALID_FRACTION = .8
GAIN_MARGIN_TIE_TOLERANCE = 8 * ulp(1.0)
MAX_FLOAT = np.finfo(float).max
MIN_NORMAL = float(np.finfo(float).tiny)
# Leave headroom for intp-sized row counts, clone multiplicities and weighted products.
FAST_WEIGHT_MIN = 2.0**-256
FAST_WEIGHT_MAX = 2.0**256
WIDE_WEIGHT_CONTEXT = Context(prec=40)
ISO_DAY_PREFIX = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[Tt ]|$)")


@dataclass(frozen=True)
class PredictionBatch:
    """Positional prediction vectors with explicit UTC-midnight cutoffs.

    Raw scores increase toward the modeled target. Supply them for ranking-only models
    with `p=None` or to preserve ordering across flat regions of a probability adapter.
    Raw scores must be exactly representable in binary64. String timestamps start
    with a complete ISO calendar date and include an explicit UTC offset.
    Use `weight_role="evaluation"` for intentional metric weights on the observed rows.
    Fold IDs default to a single fold, and optional signup months use YYYY-MM strings.
    """

    y: Iterable[object]
    p: Iterable[object] | None
    groups: Iterable[object]
    cutoffs: Iterable[object]
    raw_scores: Iterable[object] | None = None
    fold_ids: Iterable[object] | None = None
    sample_weight: Iterable[object] | None = None
    weight_role: str | None = None
    label_as_of: Iterable[object] | None = None
    signup_months: Iterable[object] | None = None


def _utc_dates(values: Iterable[object], name: str) -> tuple[str, ...]:
    """Require an explicit zero UTC offset and a day boundary."""
    result = []
    for value in values:
        if not isinstance(value, (str, datetime)):
            raise ValueError(f"{name} must contain explicit UTC timestamps")
        if isinstance(value, str) and not ISO_DAY_PREFIX.match(value):
            raise ValueError(f"{name} strings must start with a complete YYYY-MM-DD UTC date")
        try:
            stamp = pd.Timestamp(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must contain explicit UTC timestamps") from exc
        if pd.isna(stamp) or stamp.utcoffset() != timedelta(0):
            raise ValueError(f"{name} must contain explicit UTC timestamps")
        stamp = stamp.tz_convert("UTC")
        if stamp != stamp.normalize():
            raise ValueError(f"{name} must be at UTC midnight")
        result.append(stamp.isoformat())
    return tuple(result)


def _folds(values: Iterable[object]) -> tuple[Fold, ...]:
    result: list[Fold] = []
    for value in values:
        if isinstance(value, str) and value.strip():
            result.append(value)
        elif isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)):
            result.append(int(value))
        else:
            raise ValueError("fold IDs must be nonempty strings or integers")
    return tuple(result)


def _months(values: Iterable[object]) -> tuple[str, ...]:
    result = []
    for value in values:
        if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", value):
            raise ValueError("signup months must be YYYY-MM strings")
        result.append(value)
    return tuple(result)


def _fold_sort(fold: Fold) -> tuple[int, Fold]:
    return (0 if isinstance(fold, int) else 1, fold)


def _decimal_vector(values: FloatArray) -> WeightArray:
    return np.asarray([Decimal.from_float(float(value)) for value in values], dtype=object)


class _Rows:
    def __init__(self, batch: PredictionBatch, policy: Policy) -> None:
        labels = _labels(batch.y)
        groups = _groups(batch.groups)
        cutoffs = _utc_dates(batch.cutoffs, "cutoffs")
        p = None if batch.p is None else _probabilities(batch.p)
        raw = p if batch.raw_scores is None else _raw_scores(batch.raw_scores)
        if raw is None:
            raise ValueError("raw scores are required for ranking without probabilities")
        folds = (0,) * len(labels) if batch.fold_ids is None else _folds(batch.fold_ids)
        versions = None if batch.label_as_of is None else _utc_dates(batch.label_as_of, "label_as_of")
        months = None if batch.signup_months is None else _months(batch.signup_months)
        if months is not None and policy.project != "activation":
            raise ValueError("signup months are only applicable to activation")
        if batch.sample_weight is None:
            if batch.weight_role is not None:
                raise ValueError("weight_role requires sample_weight")
            weight = np.ones(len(labels))
        else:
            if batch.weight_role != "evaluation":
                raise ValueError("sample_weight requires explicit weight_role='evaluation'")
            weight = _numbers(batch.sample_weight, "sample_weight")
            if (weight <= 0).any():
                raise ValueError("sample_weight must be positive")
        vectors = (groups, cutoffs, p, raw, folds, versions, months, weight)
        if any(value is not None and len(value) != len(labels) for value in vectors):
            raise ValueError("prediction vectors must have the same positional length")
        keys = tuple(zip(groups, cutoffs, strict=True))
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate original (organization, cutoff) key")

        # Canonical source order makes ties, accumulation and cohort checks independent of input order.
        order = sorted(range(len(keys)), key=keys.__getitem__)
        self.keys = tuple(keys[i] for i in order)
        self.groups = tuple(groups[i] for i in order)
        self.cutoffs = tuple(cutoffs[i] for i in order)
        self.folds = tuple(folds[i] for i in order)
        self.versions = None if versions is None else tuple(versions[i] for i in order)
        self.months = None if months is None else tuple(months[i] for i in order)
        self.y, self.raw, self.weight = labels[order], raw[order], weight[order]
        self.p = None if p is None else p[order]
        self.weight_role = batch.weight_role
        self.rank_source = "probability" if batch.raw_scores is None else "raw_score"
        organizations, self.org_codes = np.unique(np.asarray(self.groups, dtype=object), return_inverse=True)
        self.n_orgs = len(organizations)
        self.wide_weights = bool(
            ((self.weight < FAST_WEIGHT_MIN) | (self.weight > FAST_WEIGHT_MAX)).any()
        )
        if not self.wide_weights and self.p is not None and policy.ece_edges and len(self.weight):
            smallest_p = float(np.min(self.p, where=self.p > 0, initial=1.0))
            self.wide_weights = smallest_p < MIN_NORMAL / float(self.weight.min())
        # Keep original units and widen the exponent range before multiplication or summation.
        self.quality_weight = _decimal_vector(self.weight) if self.wide_weights else self.weight

    def require_common_cohort(self, other: "_Rows") -> None:
        if (
            self.keys != other.keys or self.folds != other.folds or self.versions != other.versions
            or self.months != other.months or self.weight_role != other.weight_role
            or not np.array_equal(self.y, other.y) or not np.array_equal(self.weight, other.weight)
        ):
            raise ValueError("paired predictions require an identical common cohort and label versions")

    def cohort_digest(self) -> str:
        content = {
            "keys": self.keys, "folds": self.folds, "label_as_of": self.versions,
            "signup_months": self.months, "y": self.y.tolist(), "weights": self.weight.tolist(),
            "weight_role": self.weight_role,
        }
        return hashlib.sha256(json.dumps(content, ensure_ascii=True).encode()).hexdigest()


@dataclass(frozen=True)
class _Metric:
    value: float | None
    reason: str | None = None


Values = dict[str, _Metric]


def _report(values: Values) -> Json:
    return {
        "metrics": {name: metric.value for name, metric in values.items()},
        "undefined": {name: metric.reason for name, metric in values.items() if metric.value is None},
    }


def _finite_metric(value: float | Decimal) -> _Metric:
    rounded = float(value)
    return _Metric(rounded) if isfinite(rounded) else _Metric(None, "numeric_overflow")


def _ratio(numerator: Any, denominator: Any, missing: str) -> _Metric:
    if denominator <= 0:
        return _Metric(None, missing)
    return _finite_metric(numerator / denominator)


def _weight_fields(masses: dict[str, Any]) -> tuple[Json, Json]:
    values = {name: _finite_metric(weight) for name, weight in masses.items()}
    report = _report(values)
    return report["metrics"], report["undefined"]


def _bin_sums(indices: IntArray, weights: WeightArray, size: int) -> WeightArray:
    if weights.dtype != object:
        return np.bincount(indices, weights=weights, minlength=size)
    totals = np.zeros(size, dtype=object)
    np.add.at(totals, indices, weights)
    return totals


def _mass_prefix(weights: WeightArray, *, compensated: bool) -> WeightArray:
    # Counts have exact prefixes at ordinary cohort sizes. Split fractional weights
    # into short vectorized prefixes and compensate the sum of the block totals.
    block_width = 8
    if not compensated or weights.dtype == object or len(weights) <= block_width:
        return np.cumsum(weights)
    padding = -len(weights) % block_width
    blocks = np.pad(weights, (0, padding)).reshape(-1, block_width)
    offsets = np.zeros(len(blocks))
    total = correction = 0.0
    for block, subtotal in enumerate(blocks.sum(axis=1)[:-1], start=1):
        corrected_subtotal = float(subtotal) - correction
        updated = total + corrected_subtotal
        correction = (updated - total) - corrected_subtotal
        total = updated
        offsets[block] = total
    return (np.cumsum(blocks, axis=1) + offsets[:, None]).ravel()[:len(weights)]


class _Ranking:
    """Cache tied score blocks once for the original rows and all bootstrap draws."""

    def __init__(self, raw: FloatArray, *, weighted: bool) -> None:
        self.weighted = weighted
        self.order = np.argsort(-raw, kind="stable")
        ordered = raw[self.order]
        self.starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]

    def calculate(self, positive: WeightArray, negative: WeightArray, *, reverse: bool) -> Values:
        positive_weight, negative_weight = positive.sum(), negative.sum()
        if positive_weight == 0:
            reason = "empty" if negative_weight == 0 else "no_positives"
            return {name: _Metric(None, reason) for name in RANKING_METRICS}
        if negative_weight == 0:
            return {"roc_auc": _Metric(None, "no_negatives"), "average_precision": _Metric(1.0)}

        pos = np.add.reduceat(positive[self.order], self.starts)
        neg = np.add.reduceat(negative[self.order], self.starts)
        if reverse:
            pos, neg = pos[::-1], neg[::-1]
        # Start from raw score-block masses and normalize each statistic once.
        cumulative_pos = _mass_prefix(pos, compensated=self.weighted)
        cumulative_neg = _mass_prefix(neg, compensated=self.weighted)
        cumulative_total = cumulative_pos + cumulative_neg
        precision = np.divide(cumulative_pos, cumulative_total, out=np.zeros_like(pos),
                              where=cumulative_total > 0)
        ap = float(np.sum(precision * pos) / positive_weight)
        # The exclusive negative prefix in ascending score order counts strict wins;
        # adding half of the mass at the same score assigns half credit to ties.
        lower_neg = np.zeros_like(neg)
        lower_neg[:-1] = _mass_prefix(neg[:0:-1], compensated=self.weighted)[::-1]
        pair_wins = np.sum(pos * (lower_neg + neg / 2))
        auc = float(pair_wins / (positive_weight * negative_weight))
        return {
            "roc_auc": _Metric(min(1.0, auc)),
            "average_precision": _Metric(min(1.0, ap)),
        }


def _decisions(
    labels: NDArray[np.bool_],
    probabilities: FloatArray | None,
    thresholds: dict[str, float | None],
    weights: WeightArray,
    copies: IntArray,
    *,
    detail: bool,
) -> tuple[Values, Json]:
    values: Values = {}
    tables = {}
    for name, threshold in thresholds.items():
        counts: dict[str, int | None]
        weighted: Json = {}
        weighted_undefined: Json = {}
        if probabilities is None or threshold is None:
            counts = dict.fromkeys(("tn", "fp", "fn", "tp"))
            missing = "uncalibrated_ranking" if probabilities is None else "missing_calibrated_cost_threshold"
            if detail:
                weighted = dict.fromkeys(counts)
                weighted_undefined = dict.fromkeys(counts, missing)
            scores = {metric: _Metric(None, missing) for metric in DECISION_METRICS}
        else:
            predicted = probabilities >= threshold
            masks = {"tn": ~labels & ~predicted, "fp": ~labels & predicted,
                     "fn": labels & ~predicted, "tp": labels & predicted}
            counts = {key: int(copies[mask].sum()) for key, mask in masks.items()} if detail else {}
            mass = {key: weights[mask].sum() for key, mask in masks.items()}
            if detail:
                weighted, weighted_undefined = _weight_fields(mass)
            tp = mass["tp"]
            predicted_pos = tp + mass["fp"]
            actual_pos = tp + mass["fn"]
            scale = max(predicted_pos, actual_pos)
            f1 = _Metric(None, "zero_f1_denominator") if not scale else _finite_metric(
                float((2 * (tp / scale)) / (predicted_pos / scale + actual_pos / scale)),
            )
            scores = {
                "precision": _ratio(tp, predicted_pos, "no_predicted_positives"),
                "recall": _ratio(tp, actual_pos, "no_positives"),
                "f1": f1,
            }
        values.update({f"{name}.{key}": metric for key, metric in scores.items()})
        if detail:
            tables[name] = {
                "threshold": threshold, "comparator": ">=", "counts": counts,
                "weighted_counts": weighted, "weighted_counts_undefined": weighted_undefined,
                **_report(scores),
            }
    return values, tables


class _Probability:
    def __init__(
        self, labels: NDArray[np.bool_], p: FloatArray | None, edges: tuple[float, ...] | None,
        *, wide_weights: bool,
    ) -> None:
        self.labels, self.p, self.edges = labels, p, edges
        self.brier: WeightArray | None = None
        self.log_loss: WeightArray | None = None
        self.bin_indices: IntArray | None = None
        self.bin_values: WeightArray | None = None
        if p is not None:
            brier = (p - labels) ** 2
            clipped = np.clip(p, LOG_LOSS_EPSILON, 1 - LOG_LOSS_EPSILON)
            log_loss = np.where(labels, -np.log(clipped), -np.log1p(-clipped))
            self.brier = _decimal_vector(brier) if wide_weights else brier
            self.log_loss = _decimal_vector(log_loss) if wide_weights else log_loss
            if edges is not None:
                self.bin_indices = np.searchsorted(edges[1:-1], p, side="right")
                self.bin_values = _decimal_vector(p) if wide_weights else p

    def calculate(
        self, weights: WeightArray, copies: IntArray, *, detail: bool,
    ) -> tuple[Values, Json]:
        values: Values = {}
        mass = weights.sum()
        missing = "uncalibrated_ranking" if self.p is None else "empty"
        if mass and self.brier is not None and self.log_loss is not None:
            normalized_weight = weights / mass
            values["brier"] = _Metric(float(np.dot(normalized_weight, self.brier)))
            values["log_loss"] = _Metric(float(np.dot(normalized_weight, self.log_loss)))
        else:
            values.update({name: _Metric(None, missing) for name in ("brier", "log_loss")})

        ece = _Metric(None, "missing_frozen_ece_edges" if self.edges is None else missing)
        bins = []
        if self.edges is not None:
            bin_count = len(self.edges) - 1
            indices = self.bin_indices
            if indices is not None and self.bin_values is not None and mass:
                bin_mass = _bin_sums(indices, weights, bin_count)
                probability_sum = _bin_sums(indices, weights * self.bin_values, bin_count)
                positive_sum = _bin_sums(indices, weights * self.labels, bin_count)
                gap = np.sum(np.abs(probability_sum - positive_sum))
                ece = _ratio(gap, mass, "empty")
            else:
                bin_mass = probability_sum = positive_sum = np.zeros(bin_count)
            if detail:
                counts = np.bincount(indices, weights=copies, minlength=bin_count).tolist() if (
                    indices is not None
                ) else [0 for _ in range(bin_count)]
                for i in range(bin_count):
                    reported_mass = _finite_metric(bin_mass[i])
                    bins.append({
                        "lower": self.edges[i], "upper": self.edges[i + 1],
                        "upper_inclusive": i == bin_count - 1, "count": int(counts[i]),
                        "weight": reported_mass.value, "weight_reason": reported_mass.reason,
                        "probability_mean": _ratio(probability_sum[i], bin_mass[i], "empty").value,
                        "observed_fraction": _ratio(positive_sum[i], bin_mass[i], "empty").value,
                    })
        if self.p is None:
            ece = _Metric(None, "uncalibrated_ranking")
        values["ece"] = ece
        return values, {"edges": list(self.edges) if self.edges is not None else None,
                        "bins": bins, "reason": ece.reason}


@dataclass(frozen=True)
class _Capacity:
    """Contact order within one (fold, cutoff), independent of calibrated probability."""

    ordered: IntArray

    def select(self, copies: IntArray, fractions: tuple[Fraction, ...]) -> Iterable[IntArray]:
        multiplicity = copies[self.ordered]
        ends = np.cumsum(multiplicity)
        starts = ends - multiplicity
        size = int(multiplicity.sum())
        for fraction in fractions:
            yield np.minimum(multiplicity, np.maximum(0, ceil(fraction * size) - starts))


class _Cell:
    def __init__(
        self,
        rows: _Rows,
        indices: IntArray,
        policy: Policy,
        capacities: list[_Capacity],
        identity: Json,
    ) -> None:
        self.rows, self.indices, self.policy = rows, indices, policy
        self.capacities, self.identity = capacities, identity
        self.exact_fractions = tuple(Fraction(str(f)) for f in policy.contact_fractions or ())
        self.labels = rows.y[indices].astype(bool)
        self.weights = rows.quality_weight[indices]
        self.ranking = _Ranking(rows.raw[indices], weighted=rows.weight_role is not None)
        self.activation = policy.project == "activation"
        probabilities = None if rows.p is None else rows.p[indices]
        contact_p = 1 - probabilities if self.activation and probabilities is not None else probabilities
        contact_edges = policy.ece_edges
        if self.activation and contact_edges is not None:
            # Reflection can merge nearby representable edges at the opposite end of [0, 1].
            contact_edges = tuple(sorted({1 - edge for edge in contact_edges}))
        self.target_p = _Probability(
            self.labels, probabilities, policy.ece_edges, wide_weights=rows.wide_weights,
        )
        self.contact_p = _Probability(
            ~self.labels if self.activation else self.labels, contact_p, contact_edges,
            wide_weights=rows.wide_weights,
        )
        self.target_thresholds: dict[str, float | None] = {"fixed": .5}
        self.contact_thresholds = {**self.target_thresholds, "calibrated_cost": policy.cost_threshold}

    def _capacity(
        self, copies: IntArray, labels: NDArray[np.bool_], weights: WeightArray, *, detail: bool,
    ) -> tuple[Values, Json]:
        fractions = self.policy.contact_fractions
        assert fractions is not None
        total_weight = weights.sum()
        positive_weight = weights[labels].sum()
        total_rows = int(copies[self.indices].sum())
        total_positives = int(copies[self.indices][labels].sum())
        selected_counts = np.zeros(len(fractions), dtype=int)
        positive_counts = np.zeros(len(fractions), dtype=int)
        selected_weight = np.zeros(len(fractions), dtype=weights.dtype)
        selected_positive_weight = np.zeros(len(fractions), dtype=weights.dtype)
        selected_orgs: list[list[str]] = [[] for _ in fractions]
        for capacity in self.capacities:
            take = capacity.ordered
            positive = self.rows.y[take] == (0 if self.activation else 1)
            row_weights = self.rows.quality_weight[take]
            for i, selected in enumerate(capacity.select(copies, self.exact_fractions)):
                selected_counts[i] += int(selected.sum())
                positive_counts[i] += int(selected[positive].sum())
                weighted = row_weights * selected
                selected_weight[i] += weighted.sum()
                selected_positive_weight[i] += weighted[positive].sum()
                if detail and len(self.capacities) == 1:
                    selected_orgs[i].extend(self.rows.groups[index] for index in take[selected > 0])

        values: Values = {}
        tables = {}
        for i, fraction in enumerate(fractions):
            key = str(fraction)
            selected_mass, selected_pos = selected_weight[i], selected_positive_weight[i]
            precision = _ratio(selected_pos, selected_mass, "no_contacts")
            recall = _ratio(selected_pos, positive_weight, "no_positives")
            if not selected_mass:
                lift = _Metric(None, "no_contacts")
            elif not positive_weight:
                lift = _Metric(None, "no_positives")
            else:
                lift = _finite_metric((selected_pos / selected_mass) /
                                      (positive_weight / total_weight))
            measures = {"precision": precision, "recall": recall, "lift": lift}
            values.update({f"contact.top_k.{key}.{metric}": value
                           for metric, value in measures.items()})
            if detail:
                masses, mass_reasons = _weight_fields(
                    {"selected_weight": selected_mass, "selected_positive_weight": selected_pos},
                )
                tables[key] = {
                    "fraction": fraction, "eligible_count": total_rows,
                    "actual_positive_count": total_positives,
                    "selected_count": int(selected_counts[i]),
                    "selected_positive_count": int(positive_counts[i]),
                    **masses, "weight_undefined": mass_reasons,
                    "selected_organizations": selected_orgs[i] if len(self.capacities) == 1 else None,
                    **_report(measures),
                }
        return values, tables

    def calculate(
        self, copies: IntArray, *, detail: bool = False, ranking_only: bool = False,
        include_ranking: bool = True,
    ) -> tuple[Values, Json]:
        context = localcontext(WIDE_WEIGHT_CONTEXT) if self.rows.wide_weights else nullcontext()
        with context:
            return self._calculate(copies, detail=detail, ranking_only=ranking_only,
                                   include_ranking=include_ranking)

    def _calculate(
        self, copies: IntArray, *, detail: bool, ranking_only: bool, include_ranking: bool,
    ) -> tuple[Values, Json]:
        local_copies = copies[self.indices]
        weights = self.weights * local_copies
        positive = weights * self.labels
        negative = weights * ~self.labels
        both_classes = bool(positive.any() and negative.any())
        values: Values = {}
        details = {**self.identity}
        views = (
            ("target", self.target_p, self.target_thresholds, positive, negative, False),
            ("contact", self.contact_p, self.contact_thresholds, negative if self.activation else positive,
             positive if self.activation else negative, self.activation),
        )
        for prefix, p, thresholds, pos, neg, flip in views:
            rankings = self.ranking.calculate(pos, neg, reverse=flip) if include_ranking else {}
            # AP can be descriptive for an all-positive cell, but cannot measure discrimination.
            values.update({f"{prefix}.{name}": measure if both_classes else _Metric(
                None, "one_class" if (pos.any() or neg.any()) else "empty",
            ) for name, measure in rankings.items()})
            if ranking_only:
                continue
            probability, calibration = p.calculate(weights, local_copies, detail=detail)
            decisions, decision_tables = _decisions(
                p.labels, p.p, thresholds, weights, local_copies, detail=detail,
            )
            prevalence = _ratio(pos.sum(), weights.sum(), "empty")
            standard = {**probability, "prevalence": prevalence}
            values.update({f"{prefix}.{k}": measure for k, measure in {**standard, **decisions}.items()})
            if detail:
                masses, mass_reasons = _weight_fields({
                    "weight": weights.sum(),
                    "positive_weight": pos.sum(),
                    "negative_weight": neg.sum(),
                })
                details[prefix] = {
                    "counts": {"rows": int(local_copies.sum()),
                               "positives": int(local_copies[p.labels].sum()),
                               "negatives": int(local_copies[~p.labels].sum()),
                               **masses, "undefined": mass_reasons},
                    "ranking_available": both_classes, **_report({**rankings, **standard}),
                    "calibration": calibration, "decisions": decision_tables,
                }
        if not ranking_only and (self.capacities or not self.identity):
            capacity_values, capacity_details = self._capacity(copies, self.contact_p.labels, weights,
                                                              detail=detail)
            values.update(capacity_values)
            if detail:
                details["top_k"] = capacity_details
        return values, details


CellKey = tuple[str, Fold] | tuple[str, Fold, str]


class _Evaluation:
    def __init__(self, batch: PredictionBatch, policy: Policy) -> None:
        self.rows = rows = _Rows(batch, policy)
        self.policy = policy
        self.churn = policy.project == "churn"
        by_fold: dict[Fold, list[int]] = defaultdict(list)
        by_cutoff: dict[tuple[Fold, str], list[int]] = defaultdict(list)
        by_month: dict[str, list[int]] = defaultdict(list)
        for i, (fold, cutoff) in enumerate(zip(rows.folds, rows.cutoffs, strict=True)):
            by_fold[fold].append(i)
            by_cutoff[(fold, cutoff)].append(i)
            if rows.months is not None:
                by_month[rows.months[i]].append(i)

        self.folds: dict[CellKey, _Cell] = {}
        self.cutoffs: dict[CellKey, _Cell] = {}
        capacity_by_fold: dict[Fold, list[_Capacity]] = defaultdict(list)
        for (fold, cutoff), positions in sorted(
            by_cutoff.items(), key=lambda item: (_fold_sort(item[0][0]), item[0][1]),
        ):
            indices = np.asarray(positions, dtype=np.intp)
            order = _ordered_contact_positions(rows.raw[indices], tuple(rows.groups[i] for i in indices),
                                               policy.project)
            capacity = _Capacity(indices[order])
            cap_key: CellKey = ("cutoff", fold, cutoff)
            self.cutoffs[cap_key] = _Cell(rows, indices, policy, [capacity],
                                          {"fold_id": fold, "cutoff": cutoff})
            capacity_by_fold[fold].append(capacity)
        for fold, positions in sorted(by_fold.items(), key=lambda item: _fold_sort(item[0])):
            self.folds[("fold", fold)] = _Cell(
                rows, np.asarray(positions, dtype=np.intp), policy, capacity_by_fold[fold],
                {"fold_id": fold},
            )
        self.pooled = _Cell(rows, np.arange(len(rows.y)), policy,
                            [cap for caps in capacity_by_fold.values() for cap in caps], {})
        self.months = [
            _Cell(rows, np.asarray(positions, dtype=np.intp), policy, [], {"signup_month": month})
            for month, positions in sorted(by_month.items())
        ]

    def cells(self, copies: IntArray) -> dict[CellKey, Values]:
        values = {
            key: cell.calculate(copies, include_ranking=not self.churn)[0]
            for key, cell in self.folds.items()
        }
        if self.churn:
            values.update({key: cell.calculate(copies, ranking_only=True)[0]
                           for key, cell in self.cutoffs.items()})
        return values

    def default_copies(self) -> IntArray:
        return np.ones(len(self.rows.y), dtype=np.intp)

    def policy_report(self) -> Json:
        return {
            "project": self.policy.project,
            "target_positive": self.policy.project,
            "contact_positive": self.policy.contact_positive,
            "primary_metric": self.policy.primary_metric,
            "ranking_input": self.rows.rank_source,
            "average_precision_definition": "step_area_weighted_by_recall_increments",
            "log_loss_epsilon": LOG_LOSS_EPSILON,
            "ece_edges": list(self.policy.ece_edges) if self.policy.ece_edges is not None else None,
            "cost_threshold": self.policy.cost_threshold,
            "fixed_threshold": .5,
            "contact_fractions": list(self.policy.contact_fractions or ()),
            "capacity_partition": ["fold_id", "cutoff"],
            "capacity_unit": "physical_row_or_bootstrap_clone",
            "capacity_quality_weighting": "observed_contact_list_evaluation_weights",
            "contact_order": [
                "descending_raw_score" if self.churn else "ascending_raw_score", "organization_id",
            ],
            "weight_role": self.rows.weight_role,
        }

    def prediction_digest(self) -> str:
        data = {"raw_scores": self.rows.raw.tolist(),
                "probabilities": None if self.rows.p is None else self.rows.p.tolist(),
                "policy": self.policy_report()}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class _Aggregation:
    """Metric-specific original-cell mask and fixed weights, reused across all draws."""

    mode: str
    original: tuple[tuple[CellKey, str | None], ...]
    selected: tuple[tuple[CellKey, float], ...]
    reason: str | None

    def combine(self, cells: dict[CellKey, Values], metric: str) -> _Metric:
        if not self.selected:
            return _Metric(None, self.reason)
        total = []
        for key, weight in self.selected:
            item = cells[key][metric]
            if item.value is None:
                return _Metric(None, "required_cell_undefined")
            total.append(item.value * weight)
        try:
            return _finite_metric(fsum(total))
        except OverflowError:
            return _Metric(None, "numeric_overflow")

    def describe(self) -> Json:
        selected = dict(self.selected)
        return {
            "mode": self.mode,
            "required_cell_count": len(self.selected),
            "original_cell_count": len(self.original),
            "cells": [
                {"fold_id": key[1], "cutoff": key[2] if len(key) == 3 else None,
                 "weight": selected.get(key, 0.0), "reason": reason}
                for key, reason in self.original
            ],
        }


def _aggregations(
    evaluation: _Evaluation,
    schema: Values,
    original: dict[CellKey, Values],
    other: dict[CellKey, Values] | None = None,
) -> dict[str, _Aggregation]:
    return _aggregation_plans(evaluation.churn, schema, original, other)


def _aggregation_plans(
    churn: bool,
    schema: Values,
    original: dict[CellKey, Values],
    other: dict[CellKey, Values] | None = None,
) -> dict[str, _Aggregation]:
    plans = {}
    for metric, fallback in schema.items():
        by_snapshot = churn and metric.rsplit(".", 1)[1] in RANKING_METRICS
        kind = "cutoff" if by_snapshot else "fold"
        coverage = []
        per_fold: dict[Fold, int] = defaultdict(int)
        for key, values in original.items():
            if key[0] != kind:
                continue
            own = values[metric]
            peer = None if other is None else other[key].get(metric)
            reason = own.reason or (peer.reason if peer is not None else None)
            if other is not None and peer is None:
                reason = "metric_not_available_for_both"
            coverage.append((key, reason))
            if reason is None:
                per_fold[key[1]] += 1
        selected = tuple(
            (key, 1 / (len(per_fold) * per_fold[key[1]]))
            for key, reason in coverage if reason is None
        )
        reasons = {reason for _, reason in coverage}
        undefined = None if selected else (
            next(iter(reasons)) if len(reasons) == 1 else
            "no_eligible_original_cells" if coverage else fallback.reason or "empty"
        )
        plans[metric] = _Aggregation("macro_fold_snapshot" if by_snapshot else "macro_fold",
                                     tuple(coverage), selected, undefined)
    return plans


def _headline(plans: dict[str, _Aggregation], values: dict[CellKey, Values]) -> Values:
    return {metric: plan.combine(values, metric) for metric, plan in plans.items()}


def evaluate_predictions(
    y: Iterable[object],
    p: Iterable[object] | None,
    groups: Iterable[object],
    cutoffs: Iterable[object],
    policy: Policy,
    *,
    raw_scores: Iterable[object] | None = None,
    fold_ids: Iterable[object] | None = None,
    sample_weight: Iterable[object] | None = None,
    weight_role: str | None = None,
    label_as_of: Iterable[object] | None = None,
    signup_months: Iterable[object] | None = None,
) -> Json:
    """Return headline, fold, cutoff and descriptive pooled evaluation.

    Undefined scores are None, with reasons alongside their table. Cutoffs and label
    versions require explicit UTC timestamps. Capacity counts physical rows and evaluates
    the selected list using any supplied evaluation weights.
    """
    batch = PredictionBatch(y, p, groups, cutoffs, raw_scores, fold_ids, sample_weight,
                            weight_role, label_as_of, signup_months)
    evaluation = _Evaluation(batch, policy)
    copies = evaluation.default_copies()
    schema, pooled = evaluation.pooled.calculate(copies, detail=True)
    fold_reports = {key: cell.calculate(copies, detail=True) for key, cell in evaluation.folds.items()}
    cutoff_reports = {
        key: cell.calculate(copies, detail=True) for key, cell in evaluation.cutoffs.items()
    }
    values = {key: result[0] for key, result in {**fold_reports, **cutoff_reports}.items()}
    plans = _aggregations(evaluation, schema, values)
    return {
        "status": "ok" if len(evaluation.rows.y) else "insufficient",
        "policy": evaluation.policy_report(),
        "headline": {
            **_report(_headline(plans, values)),
            "aggregation": {metric: plan.describe() for metric, plan in plans.items()},
        },
        "pooled": pooled,
        "folds": [report[1] for report in fold_reports.values()],
        "cutoffs": [report[1] for report in cutoff_reports.values()],
        "signup_months": [cell.calculate(copies, detail=True)[1] for cell in evaluation.months],
    }


def _difference(candidate: _Metric, incumbent: _Metric) -> _Metric:
    if candidate.value is None or incumbent.value is None:
        return _Metric(None, candidate.reason or incumbent.reason)
    return _Metric(candidate.value - incumbent.value)


def _deltas(candidate: Values, incumbent: Values, primary: str) -> Values:
    result = {key: _difference(value, incumbent[key]) for key, value in candidate.items()}
    gain, base = result[primary], incumbent[primary]
    result["primary_relative_gain"] = gain if gain.value is None else _ratio(
        gain.value, base.value or 0, "zero_incumbent_primary",
    )
    return result


def _intervals(point: Values, draws: list[Json], section: str, n: int) -> dict[str, Json]:
    result = {}
    for metric, base in point.items():
        available = [draw[section][metric] for draw in draws if draw[section][metric] is not None]
        defined = len(available)
        valid_fraction = defined / n
        bounds = None
        if available:
            scale = 2 if max(map(abs, available)) > MAX_FLOAT / 2 else 1
            quantiles = np.quantile(np.asarray(available) / scale, [.025, .975], method="linear")
            bounds = (quantiles * scale).tolist()
        status = "insufficient" if base.value is None else (
            "ok" if valid_fraction >= MIN_VALID_FRACTION else "inconclusive"
        )
        result[metric] = {
            "point": base.value, "ci95": bounds, "defined": defined, "undefined": n - defined,
            "valid_fraction": valid_fraction, "status": status,
            "reason": base.reason if base.value is None else (
                None if status == "ok" else "too_few_defined_replicates"
            ),
        }
    return result


def _promotion(differences: dict[str, Json], policy: Policy) -> Json:
    churn = policy.project == "churn"
    gain_metric = "primary_relative_gain" if churn else policy.primary_metric
    margin = .10 if churn else .01

    def clears(interval: Json, minimum: float) -> bool | None:
        return interval["ci95"][0] > minimum if interval["status"] == "ok" else None

    return {
        "gain_metric": gain_metric, "primary_metric": policy.primary_metric, "margin": margin,
        "margin_tie_tolerance": GAIN_MARGIN_TIE_TOLERANCE,
        # AP/AUC subtraction and division can move exact equality a few binary64 ULPs upward.
        "passes_margin": clears(differences[gain_metric], margin + GAIN_MARGIN_TIE_TOLERANCE),
        "log_loss_veto": clears(differences["target.log_loss"], 0),
    }


def cluster_bootstrap(
    predictions: PredictionBatch,
    seed: int,
    n: int,
    *,
    policy: Policy,
    incumbent: PredictionBatch | None = None,
    incumbent_policy: Policy | None = None,
) -> Json:
    """Resample complete organization histories for fixed-prediction percentile intervals.

    A paired comparison verifies identical keyed observations, label versions (if
    supplied), folds and weights. Both sides share a draw and the original eligible
    cells for each paired metric, including the promotion gain and probability loss.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n <= 0:
        raise ValueError("n must be a positive integer")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed, n = int(seed), int(n)
    if incumbent_policy is not None and incumbent is None:
        raise ValueError("incumbent_policy requires incumbent predictions")
    if incumbent_policy is not None and (
        incumbent_policy.project != policy.project
        or incumbent_policy.contact_fractions != policy.contact_fractions
    ):
        raise ValueError("paired policies require the same project and contact fractions")

    candidate = _Evaluation(predictions, policy)
    peer = None if incumbent is None else _Evaluation(incumbent, incumbent_policy or policy)
    if peer is not None:
        candidate.rows.require_common_cohort(peer.rows)
    copies = candidate.default_copies()
    schema = candidate.pooled.calculate(copies)[0]
    original = candidate.cells(copies)
    plans = _aggregations(candidate, schema, original)
    point = _headline(plans, original)
    incumbent_point: Values = {}
    point_delta: Values = {}
    paired_plans: dict[str, _Aggregation] = {}
    peer_plans: dict[str, _Aggregation] = {}
    if peer is not None:
        peer_schema = peer.pooled.calculate(copies)[0]
        peer_original = peer.cells(copies)
        peer_plans = _aggregations(peer, peer_schema, peer_original)
        incumbent_point = _headline(peer_plans, peer_original)
        paired_plans = _aggregations(candidate, schema, original, peer_original)
        point_delta = _deltas(_headline(paired_plans, original), _headline(paired_plans, peer_original),
                              policy.primary_metric)

    replicates: list[Json] = []
    n_orgs = candidate.rows.n_orgs
    if n_orgs:
        rng = np.random.Generator(np.random.PCG64(seed))
        for replicate in range(n):
            draw = rng.integers(n_orgs, size=n_orgs)
            multiplicity = np.bincount(draw, minlength=n_orgs)[candidate.rows.org_codes]
            draw_values = candidate.cells(multiplicity)
            result: Json = {
                "id": replicate, "candidate": _report(_headline(plans, draw_values))["metrics"],
            }
            if peer is not None:
                peer_values = peer.cells(multiplicity)
                result["incumbent"] = _report(_headline(peer_plans, peer_values))["metrics"]
                differences = _deltas(_headline(paired_plans, draw_values),
                                      _headline(paired_plans, peer_values), policy.primary_metric)
                result["differences"] = _report(differences)["metrics"]
            replicates.append(result)

    summary = _intervals(point, replicates, "candidate", n)
    deltas = _intervals(point_delta, replicates, "differences", n) if peer is not None else None
    return {
        "status": summary[policy.primary_metric]["status"],
        "candidate": summary,
        "incumbent": _intervals(incumbent_point, replicates, "incumbent", n) if peer is not None else None,
        "differences": deltas,
        "promotion": None if deltas is None else _promotion(deltas, policy),
        "replicates": replicates,
        "aggregation": {
            "candidate": {metric: plan.describe() for metric, plan in plans.items()},
            "incumbent": None if peer is None else {
                metric: plan.describe() for metric, plan in peer_plans.items()
            },
            "paired": None if peer is None else {
                metric: plan.describe() for metric, plan in paired_plans.items()
            },
        },
        "provenance": {
            "estimand": "conditional_fixed_prediction_organization_bootstrap",
            "seed": seed, "rng": "numpy.PCG64", "numpy_version": np.__version__,
            "replicate_count": n, "organizations": n_orgs,
            "organization_order": "lexical", "confidence_level": .95,
            "quantile_method": "linear", "minimum_valid_fraction": MIN_VALID_FRACTION,
            "paired_difference": "candidate_minus_incumbent",
            "cohort_sha256": candidate.rows.cohort_digest(),
            "label_versions_supplied": candidate.rows.versions is not None,
            "candidate_prediction_sha256": candidate.prediction_digest(),
            "incumbent_prediction_sha256": None if peer is None else peer.prediction_digest(),
        },
    }
