"""Validate the exact audit schema produced by models.fit_recipe without refitting."""

from dataclasses import asdict, fields
from math import ceil
from typing import Any

import numpy as np
from scipy.special import logit

from ._artifact_json import clock, integer, keys, number, require, same, sha
from .models import RANK, RecipeSpec, _check_spec, _parameters, load_manifest
from .research_freeze import digest
from .sampling import CLIP

UNITS = {
    "recency": "days",
    "checklist": "completed_steps",
    "rule": "risk_terms",
    "scorecard": "exact_activation_points",
}


def _allocation(data):
    keys(
        data,
        "rows orgs key_hash feature_hash class_counts first_cutoff last_cutoff label_hash".split(),
    )
    rows = integer(data["rows"], 1)
    require(integer(data["orgs"], 1) <= rows, "Invalid optimizer org count")
    for name in ("key_hash", "feature_hash", "label_hash"):
        sha(data[name])
    counts = data["class_counts"]
    require(
        type(counts) is list and len(counts) == 2 and sum(map(integer, counts)) == rows,
        "Invalid allocation counts",
    )
    require(clock(data["first_cutoff"]) <= clock(data["last_cutoff"]), "Invalid cutoff range")
    return counts


def _diagnostics(diag, rows, contract):
    keys(diag, ("rows", "fractional_count_rows", "hard_violation_rows", "hard_counts"))
    same(diag["rows"], rows, "diagnostic rows")
    for name in ("fractional_count_rows", "hard_violation_rows"):
        require(integer(diag[name]) <= rows, "Invalid diagnostic count")
    names = {f"negative:{n}" for n in (*contract.nonnegative, *contract.counts)}
    names.update(f"binary:{n}" for n in contract.binary)
    names.update(f"category:{n}" for n in contract.categorical)
    names.update(f"{rule.kind}:{','.join(rule.columns)}" for rule in contract.constraints)
    counts = diag["hard_counts"]
    keys(counts, names)
    hard = diag["hard_violation_rows"]
    require(
        all(integer(v) <= hard for v in counts.values()) and sum(counts.values()) >= hard,
        "Inconsistent hard violation counts",
    )


def _treatment(a, spec, counts, contract, trained):
    method, ratio = spec.treatment, spec.ratio
    sampled = method in ("under", "over", "smotenc")
    require(
        method in ("none", "balanced", "under", "over", "smotenc")
        and (type(ratio) is float and ratio in (0.25, 0.5) if sampled else ratio is None),
        "Invalid treatment or ratio",
    )
    minor = 0 if counts[0] <= counts[1] else 1
    major = 1 - minor
    requested, achieved = counts.copy(), counts.copy()
    if method == "under":
        requested[major] = ceil(counts[minor] / ratio)
        achieved[major] = min(counts[major], requested[major])
    elif sampled:
        requested[minor] = ceil(counts[major] * ratio)
        achieved[minor] = max(counts[minor], requested[minor])
    natural, observed = counts[1] / sum(counts), achieved[1] / sum(achieved)
    weights = [sum(counts) / (2 * n) for n in counts] if method == "balanced" else [1.0, 1.0]
    effective = 0.5 if method == "balanced" else observed
    wr = weights[1] / weights[0]
    offset = (
        -np.log(wr)
        if method == "balanced"
        else logit(natural) - logit(effective)
        if sampled
        else 0.0
    )
    approx = (
        "synthetic_prior"
        if method == "smotenc"
        else "weighted_tree"
        if method == "balanced" and spec.family != "logistic"
        else "none"
    )
    expected = dict(
        method=method,
        seed=spec.training_seed,
        requested_ratio=ratio,
        requested_counts=requested,
        achieved_counts=achieved,
        natural_counts=counts,
        natural_prior=natural,
        effective_prior=effective,
        observed_prior=observed,
        class_weights=weights,
        class_weight_ratio=wr,
        clip=CLIP if trained else None,
        no_op=sampled and achieved == counts,
        approximation=approx,
    )
    if trained:
        synth_rows = sum(achieved) - sum(counts) if method == "smotenc" else 0
        _diagnostics(a["synthetic"], synth_rows, contract)
        _diagnostics(a["all_rows"], sum(achieved), contract)
        expected.update(
            minority_label=minor,
            achieved_ratio=min(achieved) / max(achieved),
            k_neighbors=min(5, counts[minor] - 1) if method == "smotenc" else None,
            synthetic=a["synthetic"],
            all_rows=a["all_rows"],
            release_eligible=not (method == "smotenc" and a["all_rows"]["hard_violation_rows"]),
        )
    # Both +0 and -0 are legitimate recorded offsets (balanced equal prevalence).
    require(number(a["offset"]) == offset, "Inconsistent sampling offset")
    same(a, dict(expected, offset=a["offset"]), "sampling treatment")
    return achieved


def audit_state(state, contract) -> RecipeSpec:
    raw = state["spec"]
    keys(raw, [f.name for f in fields(RecipeSpec)])
    spec = RecipeSpec(**raw)
    audit = state["audit"]
    keys(
        audit,
        (
            "fit_stages manifest_hash contract_hash optimizer stop treatment parameters "
            "fixed_parameters raw_units requested_iterations best_iteration actual_iterations "
            "count_method stage mode training_seed data_seed"
        ).split()
        + (["stop_log_loss"] if audit["stop"] is not None else []),
    )
    manifest = load_manifest()
    requested = _check_spec(spec, contract, True if audit["stop"] is not None else None, manifest)
    params = _parameters(spec, manifest)
    counts = _allocation(audit["optimizer"])
    trained = spec.family not in RANK | {"prevalence"}
    require(not trained or min(counts) >= 2, "Insufficient optimizer classes")
    achieved = _treatment(audit["treatment"], spec, counts, contract, trained)
    natural = dict(key_hash=audit["optimizer"]["key_hash"], rows=sum(counts))
    stages: dict[str, Any] = {}
    if trained:
        stages["binning_and_shortlist" if spec.family == "scorecard" else "scoring_transform"] = (
            natural
        )
        stages["estimator"] = dict(source_key_hash=natural["key_hash"], rows=sum(achieved))
    else:
        stages["baseline"] = natural
    if spec.treatment in ("under", "over", "smotenc"):
        stages["sampler"] = natural
    best = audit["best_iteration"]
    actual = audit["actual_iterations"]
    if spec.family == "lightgbm":
        require(1 <= integer(actual) <= requested, "Invalid native iteration count")
    else:
        require(actual is None, "Unexpected native count")
    if audit["stop"] is not None:
        stop = audit["stop"]
        require(
            min(_allocation(stop)) >= 20
            and stop["orgs"] >= 100
            and clock(stop["first_cutoff"]) > clock(audit["optimizer"]["last_cutoff"]),
            "Invalid stopping allocation",
        )
        require(
            actual <= integer(best, 1) <= requested and number(audit["stop_log_loss"]) >= 0,
            "Invalid best iteration or loss",
        )
        stages["stopping_metric"] = dict(key_hash=stop["key_hash"], rows=stop["rows"])
    else:
        require(best is None, "Unexpected best iteration")
    expected = dict(
        fit_stages=stages,
        manifest_hash=digest(manifest),
        contract_hash=digest(asdict(contract)),
        parameters=params,
        fixed_parameters=manifest["families"][spec.family].get("fixed", {}),
        raw_units=UNITS.get(spec.family, "natural_positive_probability"),
        requested_iterations=requested,
        count_method=spec.tree_count_method,
        stage=spec.stage,
        mode=spec.mode,
        training_seed=spec.training_seed,
        data_seed=spec.data_seed,
    )
    same({k: audit[k] for k in expected}, expected, "fitting audit/spec")
    return spec
