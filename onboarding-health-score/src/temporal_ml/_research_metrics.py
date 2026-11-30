"""Validate historical report structure, cohort membership and aggregation coverage without scoring."""

from collections import Counter, defaultdict
from math import ceil
from fractions import Fraction

from ._artifact_json import integer, keys, number, require, same
from .policy import CONTACT_FRACTIONS, LOG_LOSS_EPSILON, Policy

_BASE = ("roc_auc", "average_precision", "brier", "log_loss", "ece", "prevalence")
_DECISION = ("precision", "recall", "f1")
_CAPACITY = ("precision", "recall", "lift")


def _measures(doc, names):
    values = doc["metrics"]
    keys(values, names)
    keys(doc["undefined"], [k for k, v in values.items() if v is None])
    for k, v in values.items():
        if v is None:
            require(
                type(doc["undefined"][k]) is str and doc["undefined"][k],
                "Undefined measure lacks reason",
            )
        else:
            number(v)


def _policy(project):
    p = Policy(project)
    return dict(
        project=project,
        target_positive=project,
        contact_positive=p.contact_positive,
        primary_metric=p.primary_metric,
        ranking_input="raw_score",
        average_precision_definition="step_area_weighted_by_recall_increments",
        log_loss_epsilon=LOG_LOSS_EPSILON,
        ece_edges=None,
        cost_threshold=None,
        fixed_threshold=0.5,
        contact_fractions=p.contact_fractions,
        capacity_partition=["fold_id", "cutoff"],
        capacity_unit="physical_row_or_bootstrap_clone",
        capacity_quality_weighting="observed_contact_list_evaluation_weights",
        contact_order=[
            "descending_raw_score" if project == "churn" else "ascending_raw_score",
            "organization_id",
        ],
        weight_role=None,
    )


def _detail(doc, rows, project, identity):
    capacity = "signup_month" not in identity
    keys(doc, (*identity, "contact", "target", *(("top_k",) if capacity else ())))
    same({k: doc[k] for k in identity}, identity, "historical report key")
    n = len(rows)
    y = sum(r["y"] for r in rows)
    rank = rows[0]["p"] is None
    contact = n - y if project == "activation" else y
    for name, positive in (("target", y), ("contact", contact)):
        v = doc[name]
        keys(v, ("calibration", "counts", "decisions", "metrics", "ranking_available", "undefined"))
        same(
            v["counts"],
            dict(
                rows=n,
                positives=positive,
                negatives=n - positive,
                weight=float(n),
                positive_weight=float(positive),
                negative_weight=float(n - positive),
                undefined={},
            ),
            "historical view counts",
        )
        same(v["ranking_available"], 0 < positive < n, "historical ranking coverage")
        _measures(v, _BASE)
        same(
            v["calibration"],
            dict(
                bins=[],
                edges=None,
                reason="uncalibrated_ranking" if rank else "missing_frozen_ece_edges",
            ),
            "original calibration status",
        )
        ds = v["decisions"]
        keys(ds, ("fixed",) if name == "target" else ("fixed", "calibrated_cost"))
        for rule, data in ds.items():
            keys(
                data,
                (
                    "comparator",
                    "counts",
                    "metrics",
                    "threshold",
                    "undefined",
                    "weighted_counts",
                    "weighted_counts_undefined",
                ),
            )
            same(
                [data["comparator"], data["threshold"]],
                [">=", 0.5 if rule == "fixed" else None],
                "original threshold",
            )
            _measures(data, _DECISION)
            c = data["counts"]
            keys(c, ("fn", "fp", "tn", "tp"))
            if rank or rule == "calibrated_cost":
                same(c, dict.fromkeys(c), "unavailable classification counts")
                same(data["weighted_counts"], c, "unavailable weighted counts")
                same(
                    data["weighted_counts_undefined"],
                    dict.fromkeys(
                        c, "uncalibrated_ranking" if rank else "missing_calibrated_cost_threshold"
                    ),
                    "missing threshold",
                )
            else:
                require(
                    sum(integer(k) for k in c.values()) == n and c["tp"] + c["fn"] == positive,
                    "Invalid threshold counts",
                )
                same(
                    data["weighted_counts"], {k: float(v) for k, v in c.items()}, "weighted counts"
                )
                same(data["weighted_counts_undefined"], {}, "weighted counts coverage")
    if capacity:
        fractions = CONTACT_FRACTIONS[project]
        keys(doc["top_k"], map(str, fractions))
        partitions = Counter((r["fold"], r["cutoff_ts"]) for r in rows)
        labels = {r["org_id"]: r["y"] for r in rows}
        for f in fractions:
            item = doc["top_k"][str(f)]
            keys(
                item,
                "fraction eligible_count actual_positive_count selected_count selected_positive_count selected_weight selected_positive_weight weight_undefined selected_organizations metrics undefined".split(),
            )
            selected = sum(ceil(Fraction(str(f)) * v) for v in partitions.values())
            pos = integer(item["selected_positive_count"])
            require(pos <= min(selected, contact), "Invalid positive contacts")
            orgs = item["selected_organizations"]
            if len(partitions) == 1:
                require(
                    type(orgs) is list
                    and len(orgs) == len(set(orgs)) == selected
                    and set(orgs) <= labels.keys()
                    and sum(labels[o] == (0 if project == "activation" else 1) for o in orgs)
                    == pos,
                    "Invalid historical contact list",
                )
            else:
                require(orgs is None, "Unexpected pooled contact list")
            for k, val in dict(
                fraction=f,
                eligible_count=n,
                actual_positive_count=contact,
                selected_count=selected,
                selected_weight=float(selected),
                selected_positive_weight=float(pos),
                weight_undefined={},
            ).items():
                same(item[k], val, "capacity history")
            _measures(item, _CAPACITY)


def aggregation(raw, project, metrics, folds, cuts):
    keys(raw, metrics)
    for k, plan in raw.items():
        keys(plan, ("mode", "cells", "original_cell_count", "required_cell_count"))
        snapshot = project == "churn" and k.rsplit(".", 1)[-1] in _BASE[:2]
        order = cuts if snapshot else [(f, None) for f in folds]
        cells = plan["cells"]
        require(len(cells) == len(order), "Missing aggregation cells")
        valid = Counter(c["fold_id"] for c in cells if c["reason"] is None)
        for (fold, cut), c in zip(order, cells, strict=True):
            keys(c, ("fold_id", "cutoff", "weight", "reason"))
            reason = c["reason"]
            require(reason is None or type(reason) is str, "Invalid aggregation reason")
            same(
                [c["fold_id"], c["cutoff"], c["weight"]],
                [fold, cut, 1 / (len(valid) * valid[fold]) if reason is None else 0.0],
                "original weighted report membership",
            )
        same(
            [plan["mode"], plan["original_cell_count"], plan["required_cell_count"]],
            ["macro_fold_snapshot" if snapshot else "macro_fold", len(order), sum(valid.values())],
            "aggregation coverage",
        )


def verify_metrics(report, rows, project, *, combined):
    names = ("status", "policy", "headline", "pooled", "folds", "cutoffs", "signup_months")
    keys(report, (*names, *(("primary_by_fold", "primary_fold_range") if combined else ())))
    same(report["policy"], _policy(project), "original project policy")
    same(report["status"], "ok", "concluded score report")
    _detail(report["pooled"], rows, project, {})
    folds: dict[int, list] = defaultdict(list)
    cutoffs: dict[tuple, list] = defaultdict(list)
    months: dict[str, list] = defaultdict(list)
    for r in rows:
        folds[r["fold"]].append(r)
        cutoffs[r["fold"], r["cutoff_ts"]].append(r)
        if project == "activation":
            months[r["signup_ts"][:7]].append(r)
    for f, item in zip(sorted(folds), report["folds"], strict=True):
        _detail(item, folds[f], project, {"fold_id": f})
    for (f, cut), item in zip(sorted(cutoffs), report["cutoffs"], strict=True):
        _detail(item, cutoffs[f, cut], project, {"fold_id": f, "cutoff": cut})
    for month, item in zip(sorted(months), report["signup_months"], strict=True):
        _detail(item, months[month], project, {"signup_month": month})
    metric_names = {f"{view}.{name}" for view in ("target", "contact") for name in _BASE}
    metric_names.update(
        f"{view}.{rule}.{m}"
        for view in ("target", "contact")
        for rule in (("fixed",) if view == "target" else ("fixed", "calibrated_cost"))
        for m in _DECISION
    )
    metric_names.update(
        f"contact.top_k.{f}.{m}" for f in CONTACT_FRACTIONS[project] for m in _CAPACITY
    )
    h = report["headline"]
    keys(h, ("metrics", "undefined", "aggregation"))
    _measures(h, metric_names)
    aggregation(h["aggregation"], project, metric_names, sorted(folds), sorted(cutoffs))
