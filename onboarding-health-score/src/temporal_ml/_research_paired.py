"""Reconcile paired estimates using reported original cells, without resampling or scoring."""

from ._artifact_json import integer, keys, number, require, same
from .metrics import (
    MIN_VALID_FRACTION,
    RANKING_METRICS,
    _Metric,
    _aggregation_plans,
    _deltas,
    _headline,
    _report,
)
from .policy import Policy


def _measures(doc):
    return {k: _Metric(v, doc["undefined"].get(k)) for k, v in doc["metrics"].items()}


def _values(cell):
    values = {}
    for view in ("target", "contact"):
        row = cell[view]
        measures = _measures(row)
        if not row["ranking_available"]:
            # Descriptive AP can exist in a one-class cell. Its inferential point cannot.
            missing = _Metric(None, "one_class" if row["counts"]["rows"] else "empty")
            measures.update(dict.fromkeys(RANKING_METRICS, missing))
        values.update({f"{view}.{k}": v for k, v in measures.items()})
        for rule, table in row["decisions"].items():
            values.update({f"{view}.{rule}.{k}": v for k, v in _measures(table).items()})
    for fraction, table in cell["top_k"].items():
        values.update({f"contact.top_k.{fraction}.{k}": v for k, v in _measures(table).items()})
    return values


def _original_cells(report, churn):
    cells: dict[tuple, dict] = {("fold", f["fold_id"]): _values(f) for f in report["folds"]}
    if churn:
        cells.update({("cutoff", c["fold_id"], c["cutoff"]): _values(c) for c in report["cutoffs"]})
    return cells


def _verify_intervals(group, points, plans, draws, primary):
    keys(group, points)
    for metric, base in points.items():
        interval = group[metric]
        keys(
            interval,
            ("point", "ci95", "defined", "undefined", "valid_fraction", "status", "reason"),
        )
        defined = integer(interval["defined"])
        plan = plans[primary if metric == "primary_relative_gain" else metric]
        require(defined <= draws and (plan.selected or not defined), "Invalid comparison draws")
        bounds = interval["ci95"]
        require(
            (defined == 0 and bounds is None)
            or (
                defined > 0
                and type(bounds) is list
                and len(bounds) == 2
                and number(bounds[0]) <= number(bounds[1])
                and (defined != 1 or bounds[0] == bounds[1])
            ),
            "Invalid comparison interval",
        )
        fraction = defined / draws
        status = (
            "insufficient"
            if base.value is None
            else "ok"
            if fraction >= MIN_VALID_FRACTION
            else "inconclusive"
        )
        reason = (
            base.reason
            if base.value is None
            else (None if status == "ok" else "too_few_defined_replicates")
        )
        same(
            interval,
            dict(
                point=base.value,
                ci95=bounds,
                defined=defined,
                undefined=draws - defined,
                valid_fraction=fraction,
                status=status,
                reason=reason,
            ),
            "paired original point, reason and coverage",
        )


def verify_paired(pair, candidate, incumbent, project, draws):
    churn = project == "churn"
    primary = Policy(project).primary_metric
    schema = _values(candidate["pooled"])
    own, peer = _original_cells(candidate, churn), _original_cells(incumbent, churn)
    keys(pair["aggregation"], ("candidate", "incumbent", "paired"))
    for label, report, cells in (("candidate", candidate, own), ("incumbent", incumbent, peer)):
        plans = _aggregation_plans(churn, _values(report["pooled"]), cells)
        points = _headline(plans, cells)
        expected = {metric: plan.describe() for metric, plan in plans.items()}
        same(
            report["headline"], {**_report(points), "aggregation": expected}, "historical headline"
        )
        same(pair["aggregation"][label], expected, "original comparison membership")
        _verify_intervals(pair[label], points, plans, draws, primary)
    common = _aggregation_plans(churn, schema, own, peer)
    same(
        pair["aggregation"]["paired"],
        {k: p.describe() for k, p in common.items()},
        "common eligible comparison cells",
    )
    deltas = _deltas(_headline(common, own), _headline(common, peer), primary)
    _verify_intervals(pair["differences"], deltas, common, draws, primary)
    same(pair["status"], pair["candidate"][primary]["status"], "primary comparison status")
