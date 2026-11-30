"""Paired decision rules and common keyed cohorts for staged DEV selection."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isfinite
from statistics import mean
from typing import cast

import pandas as pd

from .metrics import (
    GAIN_MARGIN_TIE_TOLERANCE,
    PredictionBatch,
    cluster_bootstrap,
    evaluate_predictions,
)
from .models import RANK, Family
from .policy import Policy, Project
from .training import OuterCell

from ._selection_design import LADDER as LADDER, ML as ML


def best_ml(project: str, points: dict[str, float | None]) -> Family:
    candidates = ML[project]
    if any(points.get(f) is None or not isfinite(cast(float, points[f])) for f in candidates):
        raise ValueError("Missing descriptive ML headline on the common cohort")
    return min(candidates, key=lambda f: (-cast(float, points[f]), f))


def prediction_batch(family: str, rows: pd.DataFrame) -> PredictionBatch:
    rank = family in RANK
    if (rank and not rows.p.isna().all()) or (not rank and rows.p.isna().any()):
        raise ValueError("Probability coverage differs from declared family support")
    return PredictionBatch(
        tuple(rows.y),
        None if rank else tuple(rows.p),
        tuple(rows.org_id),
        tuple(rows.cutoff_ts),
        tuple(rows.raw_score),
        tuple(rows.fold),
        label_as_of=tuple(rows.label_as_of),
        signup_months=(tuple(rows.signup_ts.dt.strftime("%Y-%m")) if "signup_ts" in rows else None),
    )


def promotion_gate(
    project: str, candidate_family: str, incumbent_family: str, margin: float, report: dict
) -> dict:
    promotion = report["promotion"]
    interval = report["differences"][promotion["gain_metric"]]
    passed = (
        promotion["passes_margin"]
        if promotion["margin"] == margin
        else (
            interval["ci95"][0] > margin + GAIN_MARGIN_TIE_TOLERANCE
            if interval["status"] == "ok"
            else None
        )
    )
    rank = candidate_family in RANK or incumbent_family in RANK
    veto = promotion["log_loss_veto"]
    status = (
        "inapplicable_rank_only"
        if rank
        else "inconclusive"
        if veto is None
        else "veto"
        if veto
        else "clear"
    )
    return {
        "margin": margin,
        "gain_metric": promotion["gain_metric"],
        "passes_margin": passed,
        "veto_status": status,
        "promoted": passed is True and (rank or veto is False),
    }


def family_ladders(project: str, compare: Callable[[str, str, float], dict]) -> dict:
    traces = {}
    for name, factor in (("central", 1.0), ("half", 0.5), ("double", 2.0)):
        margin = (0.1 if project == "churn" else 0.01) * factor
        incumbent, *rest = LADDER[project]
        steps = []
        for challenger in rest:
            gate = compare(challenger, incumbent, margin)
            steps.append({"challenger": challenger, "incumbent": incumbent, **gate})
            if gate["promoted"]:
                incumbent = challenger
        traces[name] = {"winner": incumbent, "steps": steps, "margin": margin}
    return traces


class Cohorts:
    """One world's common ordered keys/versions and memoized fixed-prediction comparisons."""

    def __init__(self, project: Project, folds: int, *, comparison_draws: int = 1000):
        if type(comparison_draws) is not int or comparison_draws < 1:
            raise ValueError("Unknown comparison draw count")
        self._comparison_draws = comparison_draws
        self.policy = Policy(project)
        self.folds = folds
        self.keys: pd.DataFrame | None = None
        self.batches: dict[str, PredictionBatch] = {}
        self.families: dict[str, Family] = {}
        self.reports: dict[str, dict] = {}
        self.pairs: dict[str, dict] = {}

    @property
    def comparison_draws(self) -> int:
        return self._comparison_draws

    def add(self, name: str, family: Family, cells: Sequence[OuterCell]) -> None:
        ordered = sorted(cells, key=lambda c: c.fold)
        if [c.fold for c in ordered] != list(range(1, self.folds + 1)) or any(
            c.family != family for c in ordered
        ):
            raise ValueError("Incomplete scheduled family prediction cohort")
        rows = pd.concat([c.rows for c in ordered], ignore_index=True)
        columns = [
            "fold",
            "org_id",
            "cutoff_ts",
            "target",
            "y",
            "label_as_of",
            "evaluation_request",
            "evaluation_version",
            "cohort_hash",
        ]
        if self.policy.project == "activation":
            columns.append("signup_ts")
        keys = rows[columns]
        if self.keys is None:
            self.keys = keys
        elif not self.keys.equals(keys):
            raise ValueError("Prediction rows, label versions or cohort provenance differ")
        batch = prediction_batch(family, rows)
        self.batches[name], self.families[name] = batch, family
        report = evaluate_predictions(
            batch.y,
            batch.p,
            batch.groups,
            batch.cutoffs,
            self.policy,
            raw_scores=batch.raw_scores,
            fold_ids=batch.fold_ids,
            label_as_of=batch.label_as_of,
            signup_months=batch.signup_months,
        )
        # Churn fold headlines average eligible snapshots, not pooled fold AP.
        primary = self.policy.primary_metric.split(".")[1]
        cells_by_fold = report["cutoffs"] if self.policy.project == "churn" else report["folds"]
        fold_values = {}
        for fold in range(1, self.folds + 1):
            values = [
                c["target"]["metrics"][primary]
                for c in cells_by_fold
                if c["fold_id"] == fold and c["target"]["ranking_available"]
            ]
            fold_values[str(fold)] = mean(values) if values else None
        defined = [v for v in fold_values.values() if v is not None]
        report.update(
            primary_by_fold=fold_values,
            primary_fold_range=(max(defined) - min(defined) if defined else None),
        )
        self.reports[name] = report

    def point(self, name: str) -> float | None:
        return self.reports[name]["headline"]["metrics"][self.policy.primary_metric]

    def comparison(self, candidate: str, incumbent: str) -> dict:
        key = f"{candidate} vs {incumbent}"
        if key not in self.pairs:
            report = cluster_bootstrap(
                self.batches[candidate],
                19,
                self.comparison_draws,
                policy=self.policy,
                incumbent=self.batches[incumbent],
            )
            self.pairs[key] = {k: v for k, v in report.items() if k != "replicates"}
        return self.pairs[key]

    def gate(self, candidate: str, incumbent: str, margin: float) -> dict:
        report = self.comparison(candidate, incumbent)
        return {
            "comparison": f"{candidate} vs {incumbent}",
            **promotion_gate(
                self.policy.project,
                self.families[candidate],
                self.families[incumbent],
                margin,
                report,
            ),
        }
