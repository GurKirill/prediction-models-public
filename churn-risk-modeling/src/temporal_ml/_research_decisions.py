"""Data-only verification of ordinary decisions, ordered comparisons and reached phase folds."""

from hashlib import sha256
import json
from statistics import mean

from ._artifact_json import keys, number, require, same
from ._research_metrics import verify_metrics
from ._research_paired import verify_paired
from ._research_history import add_counts, totals
from ._research_origins import encoded, scope_id
from ._research_proofs import fields_match
from ._selection_design import LADDER, ML
from .metrics import GAIN_MARGIN_TIE_TOLERANCE, MIN_VALID_FRACTION
from .policy import Policy

_METHODS = ("balanced", "under", "over", "smotenc")
_RANK = ("recency", "rule", "checklist")


def _report(report, cells, project):
    names = ("status", "policy", "headline", "pooled", "folds", "cutoffs", "signup_months")
    keys(report, (*names, "primary_by_fold", "primary_fold_range"))
    same(report["status"], "ok", "concluded metric report")
    same(report["folds"], [s["metrics"]["folds"][0] for s in cells], "ordered fold reports")
    same(
        report["cutoffs"],
        [r for s in cells for r in s["metrics"]["cutoffs"]],
        "ordered cutoff reports",
    )
    same(report["policy"], cells[0]["metrics"]["policy"], "score-report policy")
    primary = Policy(project).primary_metric
    folddoc = report["cutoffs"] if project == "churn" else report["folds"]
    fold_values = {}
    for s in cells:
        v = [
            r["target"]["metrics"][primary.split(".")[1]]
            for r in folddoc
            if r["fold_id"] == s["fold"] and r["target"]["ranking_available"]
        ]
        fold_values[str(s["fold"])] = mean(v) if v else None
    defined = [v for v in fold_values.values() if v is not None]
    same(
        [report["primary_by_fold"], report["primary_fold_range"]],
        [fold_values, max(defined) - min(defined) if defined else None],
        "fold headlines",
    )
    rows = sorted(
        (r for s in cells for r in s["rows"]), key=lambda r: (r["org_id"], r["cutoff_ts"])
    )
    verify_metrics(report, rows, project, combined=True)
    data = dict(
        raw_scores=[float(r["raw_score"]) for r in rows],
        probabilities=None if rows[0]["p"] is None else [r["p"] for r in rows],
        policy=report["policy"],
    )
    cohort = dict(
        keys=[(r["org_id"], r["cutoff_ts"]) for r in rows],
        folds=[r["fold"] for r in rows],
        label_as_of=[r["label_as_of"] for r in rows],
        signup_months=[r["signup_ts"][:7] for r in rows] if project == "activation" else None,
        y=[r["y"] for r in rows],
        weights=[1.0] * len(rows),
        weight_role=None,
    )
    return (
        sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(),
        sha256(json.dumps(cohort).encode()).hexdigest(),
        len({r["org_id"] for r in rows}),
    )


def _gate(pairs, candidate, incumbent, margin, project, hashes, reports, draws, numpy_version):
    key = f"{candidate} vs {incumbent}"
    pair = pairs[key]
    keys(
        pair,
        (
            "status",
            "candidate",
            "incumbent",
            "differences",
            "promotion",
            "aggregation",
            "provenance",
        ),
    )
    primary = Policy(project).primary_metric
    gain = "primary_relative_gain" if project == "churn" else primary
    prov = pair["provenance"]
    keys(
        prov,
        (
            "estimand",
            "seed",
            "rng",
            "numpy_version",
            "replicate_count",
            "organizations",
            "organization_order",
            "confidence_level",
            "quantile_method",
            "minimum_valid_fraction",
            "paired_difference",
            "cohort_sha256",
            "label_versions_supplied",
            "candidate_prediction_sha256",
            "incumbent_prediction_sha256",
        ),
    )
    cand, peer = hashes[candidate], hashes[incumbent]
    same(cand[1:], peer[1:], "paired comparison cohort")
    fields_match(
        prov,
        dict(
            estimand="conditional_fixed_prediction_organization_bootstrap",
            seed=19,
            rng="numpy.PCG64",
            numpy_version=numpy_version,
            replicate_count=draws,
            organizations=cand[2],
            organization_order="lexical",
            confidence_level=0.95,
            quantile_method="linear",
            minimum_valid_fraction=MIN_VALID_FRACTION,
            paired_difference="candidate_minus_incumbent",
            cohort_sha256=cand[1],
            label_versions_supplied=True,
            candidate_prediction_sha256=cand[0],
            incumbent_prediction_sha256=peer[0],
        ),
        "paired original predictions",
    )
    verify_paired(pair, reports[candidate], reports[incumbent], project, draws)

    def clears(metric, threshold):
        i = pair["differences"][metric]
        return i["ci95"][0] > threshold if i["status"] == "ok" else None

    central = 0.1 if project == "churn" else 0.01
    veto = clears("target.log_loss", 0)
    same(
        pair["promotion"],
        dict(
            gain_metric=gain,
            primary_metric=primary,
            margin=central,
            margin_tie_tolerance=GAIN_MARGIN_TIE_TOLERANCE,
            passes_margin=clears(gain, central + GAIN_MARGIN_TIE_TOLERANCE),
            log_loss_veto=veto,
        ),
        "original promotion",
    )
    passed = clears(gain, margin + GAIN_MARGIN_TIE_TOLERANCE)
    rank = candidate in _RANK or incumbent in _RANK
    return dict(
        comparison=key,
        margin=margin,
        gain_metric=gain,
        passes_margin=passed,
        veto_status="inapplicable_rank_only"
        if rank
        else "inconclusive"
        if veto is None
        else "veto"
        if veto
        else "clear",
        promoted=passed is True and (rank or veto is False),
    )


def _natural_reports(families, summaries, project):
    groups: dict[str, list] = {}
    for (family, branch, _), s in summaries.items():
        groups.setdefault(f"default/{family}" if branch == "default" else family, []).append(s)
    models = families["models"]
    keys(models, groups)
    return {name: _report(models[name], cells, project) for name, cells in groups.items()}


def verify_families(families, raw, context, counts, summaries, numpy_version):
    keys(
        families,
        ("run", "winner", "best_ml", "ladders", "comparisons", "models", "counts", "physical_fits"),
    )
    fields_match(
        families,
        dict(
            run=context,
            winner=raw["winner"],
            best_ml=raw["best_ml"],
            counts=counts,
            physical_fits=counts["started"],
        ),
        "family decision",
    )
    project = context["project"]
    hashes = _natural_reports(families, summaries, project)
    models = families["models"]
    primary = Policy(project).primary_metric
    same(
        raw["best_ml"],
        min(ML[project], key=lambda f: (-number(models[f]["headline"]["metrics"][primary]), f)),
        "best ML headline",
    )
    used = set()
    keys(families["ladders"], ("central", "half", "double"))
    for name, factor in (("central", 1.0), ("half", 0.5), ("double", 2.0)):
        incumbent, *challengers = LADDER[project]
        margin = (0.1 if project == "churn" else 0.01) * factor
        steps = []
        for challenger in challengers:
            g = _gate(
                families["comparisons"],
                challenger,
                incumbent,
                margin,
                project,
                hashes,
                models,
                context["comparison_draws"],
                numpy_version,
            )
            used.add(g["comparison"])
            steps.append(dict(challenger=challenger, incumbent=incumbent, **g))
            if g["promoted"]:
                incumbent = challenger
        same(
            families["ladders"][name],
            dict(winner=incumbent, steps=steps, margin=margin),
            "registered margin walk",
        )
    same(families["winner"], families["ladders"]["central"]["winner"], "central decision")
    keys(families["comparisons"], used)


def ratio_status(evidence, frame_status, phase, family, winner, entry, treatment, method):
    if frame_status == "score_failed":
        return "scoring_failed"
    if (
        phase == "confirmation"
        and evidence["status"] == "consulted"
        and family == winner
        and entry["status"] == "accepted"
        and treatment["method"] == method
    ):
        return "confirmed"
    return evidence["status"]


def verify_treatment(
    reader, ctx, raw, hist, studies, families, tmember, stage, natural, summaries, read_cell
):
    from ._research_phases import verify_phase

    keys(
        stage,
        (
            "run",
            "screen",
            "rank_only_release",
            "nominee",
            "confirmation",
            "complete_experiment",
            "diagnostic_method",
            "method",
            "counts",
            "physical_fits",
            "comparisons",
        ),
    )
    keys(stage["screen"], ("none", *_METHODS))
    folds = range(1, ctx.inputs.config.outer_folds + 1)
    base = families["models"]["default/logistic"]
    reused = totals(len(folds), reused=len(folds))
    same(
        stage["screen"]["none"],
        dict(matrix_branch="default/logistic", counts=reused, metrics=base),
        "reused screen",
    )
    same(stage["run"], families["run"], "original treatment context")
    tid = scope_id("treatment-decision", tmember["decision_json"])
    basis = [raw["matrix_evidence_id"], raw["family_decision_id"], tid]
    paths: list[dict] = []
    schedule = list(zip(tmember["path_refs"], raw["ratios"], raw["paths"], strict=True))

    def path(
        phase,
        family,
        method,
        fold,
        status,
        eid,
        pid,
        transcript,
        fit,
        ratio,
        status_ratio,
        eligible,
        settings,
        expected_cell=None,
    ):
        require(len(paths) < len(schedule), "Missing reached path")
        ref, original, proof = schedule[len(paths)]
        member = reader.get(
            ref,
            "path",
            (
                "path_id",
                "evidence_id",
                "phase",
                "family",
                "method",
                "fold",
                "parent_id",
                "fit_id",
                "cell_ref",
                "frame_status",
            ),
        )
        parent = hist.proofs.by_role["outer_train", fold, None]["request_id"]
        same(
            original,
            dict(
                phase=phase,
                family=family,
                method=method,
                parent_id=parent,
                settings_origin_id=settings,
                path_ids=[pid],
                chosen_ratio=ratio,
                release_eligible=eligible,
                status=status_ratio,
            ),
            "ratio origin",
        )
        same(
            proof,
            dict(
                path_id=pid, evidence_id=eid, transcript_json=encoded(transcript), fit_identity=fit
            ),
            "path proof",
        )
        fields_match(
            member,
            dict(
                path_id=pid,
                evidence_id=eid,
                phase=phase,
                family=family,
                method=method,
                fold=fold,
                parent_id=parent,
                fit_id=fit,
                frame_status=status,
            ),
            "path member",
        )
        paths.append(member)
        if status == "scored":
            return read_cell(member["cell_ref"], family, fold)
        same(member["cell_ref"], expected_cell, "path cell")
        return None

    for fold in folds:
        k = ("logistic", "default", fold)
        fit = summaries[k]["fit"]
        parent = fit["training"]["request"]
        eid = scope_id("natural-screen-fit", fit)
        path(
            "screen",
            "logistic",
            "none",
            fold,
            "natural_reuse",
            eid,
            scope_id("reused-screen", [*basis, parent, eid]),
            [],
            fit["identity"],
            None,
            "no_ratio",
            True,
            scope_id("manifest-default", [raw["manifest_id"], "logistic"]),
            natural[k],
        )
    counts = [reused]
    winner = raw["winner"]
    reference = raw["best_ml"] if winner in _RANK else winner
    hashes = _natural_reports(families, summaries, "churn")
    models = families["models"].copy()
    comparisons = stage["comparisons"]
    fields_match(comparisons, families["comparisons"], "original natural comparisons")
    used = set(families["comparisons"])
    passing: list[str] = []
    for phase, method in [("screen", m) for m in _METHODS] + [("confirmation", stage["nominee"])]:
        family = "logistic" if phase == "screen" else reference
        entry = stage["screen"][method] if phase == "screen" else stage["confirmation"]
        if phase == "confirmation":
            chosen = (
                max(
                    passing,
                    key=lambda m: models["screen/" + m]["headline"]["metrics"][
                        "target.average_precision"
                    ],
                )
                if passing
                else "none"
            )
            same(method, chosen, "screen nominee")
            if method == "none":
                same(
                    entry,
                    dict(
                        family=reference,
                        status="identity",
                        counts=totals(),
                        interpretation="conditional post-selection development comparison",
                    ),
                    "identity confirmation",
                )
                continue
        reached = []
        fold_counts = []
        eligible = True
        require(len(entry["folds"]) == len(folds), "Incomplete concluded fold inventory")
        for fold, rec in zip(folds, entry["folds"], strict=True):
            study = studies[family, fold] if phase == "confirmation" else None
            evidence, fit = verify_phase(hist, phase, method, family, fold, rec, study)
            fold_counts.append(evidence["counts"])
            eligible = eligible and bool(evidence.get("release_eligible", False))
            status = (
                "no_parent_fit_returned"
                if fit is None
                else "score_failed"
                if "score_error" in rec
                else "scored"
            )
            eid = scope_id("phase-fold", rec)
            pid = scope_id("selection-path", [*basis, phase, family, method, fold, eid])
            rs = ratio_status(evidence, status, phase, family, winner, entry, stage, method)
            summary = path(
                phase,
                family,
                method,
                fold,
                status,
                eid,
                pid,
                evidence["transcript"],
                fit["identity"] if fit else None,
                evidence.get("chosen_ratio"),
                rs,
                bool(evidence.get("release_eligible", False)),
                scope_id("study", study)
                if study
                else scope_id("manifest-default", [raw["manifest_id"], family]),
            )
            if summary:
                same(summary["fit"], fit, "original phase fit")
                reached.append(summary)
        complete = len(reached) == len(folds)
        keys(
            entry,
            (
                "family",
                "method",
                "folds",
                "complete",
                "release_eligible",
                "metrics",
                "counts",
                "predictions",
                *(("gate",) if complete else ()),
                *(("status", "interpretation") if phase == "confirmation" else ()),
                *(
                    ("same_as_screen_settings",)
                    if phase == "confirmation" and family == "logistic" and complete
                    else ()
                ),
            ),
        )
        if phase == "confirmation":
            same(
                entry["interpretation"],
                "conditional post-selection development comparison",
                "confirmation interpretation",
            )
            if family == "logistic" and complete:
                same(
                    entry["same_as_screen_settings"],
                    all(
                        s["fit"]["audit"]["parameters"] == {"C": 1.0, "l1_ratio": 0.0}
                        for s in reached
                    ),
                    "confirmed logistic settings",
                )
        fields_match(
            entry,
            dict(
                family=family,
                method=method,
                folds=entry["folds"],
                predictions=reached,
                release_eligible=eligible,
                complete=complete,
                counts=add_counts(fold_counts),
            ),
            "reached phase folds",
        )
        counts.append(entry["counts"])
        name = f"{phase}/{method}"
        if complete:
            hashes[name] = _report(entry["metrics"], reached, "churn")
            models[name] = entry["metrics"]
            peer = "default/logistic" if phase == "screen" else reference
            g = _gate(
                comparisons,
                name,
                peer,
                0.1,
                "churn",
                hashes,
                models,
                ctx.inputs.config.diagnostics["bootstrap"],
                hist.proofs.numpy_version,
            )
            same(entry["gate"], g, "original treatment comparison")
            used.add(g["comparison"])
            if phase == "screen" and eligible and g["promoted"]:
                passing.append(method)
        else:
            require(
                entry["metrics"] is None and "gate" not in entry, "Incomplete phase has comparison"
            )
        if phase == "confirmation":
            expected = (
                "incomplete"
                if not complete
                else "ineligible"
                if not eligible
                else "accepted"
                if entry["gate"]["promoted"]
                else "retained_natural"
            )
            same(entry["status"], expected, "original confirmation")
    require(len(paths) == len(schedule), "Unexpected reached paths")
    keys(comparisons, used)
    total = add_counts(counts)
    origin = within_a_method(tid, stage, winner)
    fields_match(
        stage,
        dict(
            method=origin["requested"],
            diagnostic_method=origin["diagnostic_method"],
            rank_only_release=winner in _RANK,
            physical_fits=total["started"],
            counts=total,
            complete_experiment=all(stage["screen"][m]["complete"] for m in _METHODS)
            and origin["confirmation_status"] != "incomplete",
        ),
        "concluded treatment",
    )
    same(raw["method_origin"], origin, "original within-A method")
    return paths


def within_a_method(treatment_id, stage, winner):
    conf = stage["confirmation"]["status"]
    diagnostic = stage["nominee"] if conf == "accepted" else "none"
    return dict(
        kind="within_A",
        treatment_decision_id=treatment_id,
        nominee=stage["nominee"],
        confirmation_status=conf,
        diagnostic_method=diagnostic,
        requested="none" if winner in _RANK else diagnostic,
    )
