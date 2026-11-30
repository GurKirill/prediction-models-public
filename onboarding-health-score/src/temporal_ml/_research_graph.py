"""Read the closed ordinary graph in schedule order; no issuer, model or estimator hydration."""

from dataclasses import asdict
from hashlib import sha256

from ._artifact_json import encode, keys, require, same
from ._research_frames import legacy_data, thaw_rows
from ._research_metrics import verify_metrics
from ._research_history import History, add_counts, totals
from ._research_origins import NaturalPath, encoded, scope_id
from ._research_proofs import Proofs, fields_match, fields_of, legacy, scientific_context
from ._research_publication import continuation
from ._selection_design import _FIXED, _TUNED
from .research_freeze import digest


def row_chunks(records):
    return [digest(records[i : i + 1024]) for i in range(0, len(records), 1024)]


def _cell(reader, ctx, origin_ref, proofs, ref, family, branch, fold, plane):
    cell = reader.get(
        ref,
        "cell",
        (
            "family",
            "branch",
            "fold",
            "fit_evidence",
            "evaluation_request",
            "evaluation_proof_ref",
            "metrics",
            "rows_ref",
        ),
    )
    a = proofs.by_role["outer_validation", fold, None]
    rid = a["request_id"]
    fields_match(
        cell,
        dict(
            family=family,
            branch=branch,
            fold=fold,
            evaluation_request=rid,
            evaluation_proof_ref=dict(origin_ref=origin_ref, allocation_proof_id=proofs.ids[rid]),
        ),
        "original cell coordinates",
    )
    names = ("table_kind", "columns", "rows", "key_digest", "content_digest")
    frame = reader.get(cell["rows_ref"], "keyed-frame", names)
    table = (
        encode({k: frame[k] for k in names}),
        ctx.reg.project,
        plane,
        family,
        a["evaluable_keys_id"],
    )
    df = thaw_rows(*table)
    info = proofs.infos[rid]
    fit = cell["fit_evidence"]
    train = proofs.by_role["outer_train", fold, None]
    labels = [
        (r, reason)
        for r, reason in zip(a["ready"], a["reasons"], strict=True)
        if reason == "evaluable"
    ]
    cols = dict(
        family=family,
        branch=branch,
        fold=fold,
        fit_identity=fit["identity"],
        freeze=ctx.lineage.freeze,
        cohort_hash=a["evaluable_keys_id"],
        recipe_identity=fit["recipe_identity"],
        evaluation_version=info["version"],
        evaluation_request=rid,
        training_request=train["request_id"],
        training_version=train["evaluable_version"],
        target=encoded(asdict(ctx.reg.target)),
    )
    require(all(df[k].eq(v).all() for k, v in cols.items()), "Changed typed cell lineage")
    same(
        df.training_label_as_of.map(lambda t: t.isoformat()).unique().tolist(),
        [train["label_as_of"]],
        "training authority",
    )
    same(
        df.label_as_of.map(lambda t: t.isoformat()).unique().tolist(),
        [a["label_as_of"]],
        "held authority",
    )
    same(
        df.label_available_at.map(lambda t: t.isoformat()).tolist(),
        [v[0] for v in labels],
        "held readiness",
    )
    c = info["counts"]
    require(
        int(df.y.sum()) == c["pos"]
        and df.y.eq(1).sum() + df.y.eq(0).sum() == c["evaluable"]
        and df[df.y.eq(1)].org_id.nunique() == c["positive_orgs"],
        "Changed held labels",
    )
    if ctx.reg.project == "churn":
        require(
            df[df.y.eq(1)].lapse_event_id.nunique() == c["lapse_ids"]
            and df.loc[df.y.eq(0), ["lapse_event_id", "lapse_reason"]].isna().all().all(),
            "Changed held lapse audit",
        )
    else:
        require(
            df.active_outcome_weeks.between(0, ctx.reg.target.outcome_weeks).all()
            and (df.active_outcome_weeks >= ctx.reg.target.min_active_weeks)
            .astype("Int8")
            .equals(df.y),
            "Changed held activation audit",
        )
    records = legacy_data(df.to_dict(orient="records"))
    verify_metrics(cell["metrics"], records, ctx.reg.project, combined=False)
    summary = dict(
        family=family,
        branch=branch,
        fold=fold,
        fit=fit,
        evaluation_request=rid,
        evaluation=info,
        metrics=cell["metrics"],
        rows=records,
    )
    preimage = [
        family,
        branch,
        fold,
        fit["identity"],
        fit["spec"],
        digest(fit),
        rid,
        info,
        digest(cell["metrics"]),
        row_chunks(records),
    ]
    return table, summary, preimage


def verify_graph(reader, ctx, inputs, manifest, counts, checks):
    from ._research_decisions import verify_families, verify_treatment

    snames = (
        "design_id",
        "lineage",
        "freeze_container_sha",
        "context",
        "gate_refs",
        "matrix_evidence_id",
        "family_decision_id",
        "origin_ref",
        "study_refs",
        "cell_refs",
        "families_ref",
        "treatment_ref",
        "method_origin",
        "continuation_ref",
        "diagnostic_refs",
        "historical_counts",
    )
    seal = reader.get(asdict(manifest), "research-seal", snames)
    fields_match(
        seal,
        dict(
            design_id=ctx.data["design_id"],
            lineage=asdict(ctx.lineage),
            context=scientific_context(ctx),
            freeze_container_sha=ctx.inputs.pin.freeze_container_sha,
            gate_refs=[asdict(r) for r in inputs.dependencies],
            diagnostic_refs=[],
        ),
        "original research scope",
    )
    env = reader.get(
        seal["origin_ref"], "research-origins", ("byte_length", "sha256", "origins_json")
    )
    s = env["origins_json"]
    raw = legacy(s)
    fields_match(
        env,
        dict(byte_length=len(s), sha256=sha256(s.encode()).hexdigest()),
        "original origins bytes",
    )
    proofs = Proofs(raw, ctx, checks)
    hist = History(ctx, proofs)
    same(raw["manifest_id"], digest(hist.manifest), "original manifest")
    project = ctx.reg.project
    folds = range(1, ctx.inputs.config.outer_folds + 1)
    studies: dict[tuple[str, int], dict] = {}
    histories = []
    table_list = []
    summary_by_cell = {}
    natural_by_key = {}
    preimages = []
    ss = [(f, i) for i in folds for f in _TUNED[project]]
    for (family, fold), ref, origin in zip(ss, seal["study_refs"], raw["studies"], strict=True):
        item = reader.get(ref, "study", ("family", "fold", "parent_id", "origin_id", "history"))
        history = item["history"]
        hist.study(history, origin, family, fold)
        fields_match(
            item,
            dict(
                family=family,
                fold=fold,
                parent_id=origin["parent_id"],
                origin_id=scope_id("study", origin),
            ),
            "study member",
        )
        studies[family, fold] = origin
        histories.append(history)
    ns = [
        (f, b, i)
        for i in folds
        for f in (*_FIXED[project], *_TUNED[project])
        for b in (("fixed",) if f in _FIXED[project] else ("default", "tuned"))
    ]
    for (family, branch, fold), ref, path in zip(
        ns, seal["cell_refs"], raw["natural_paths"], strict=True
    ):
        table, summary, preimage = _cell(
            reader, ctx, seal["origin_ref"], proofs, ref, family, branch, fold, "natural"
        )
        parent = proofs.by_role["outer_train", fold, None]["request_id"]
        fit = summary["fit"]
        study = studies[family, fold] if branch == "tuned" else None
        params, count, settings = hist.settings(family, study)
        hist.fit(
            fit,
            family,
            "outer" if study else "default",
            parent,
            params,
            count,
            {"settings_origin": settings},
        )
        keys(path, fields_of(NaturalPath))
        same(
            path,
            dict(
                family=family,
                branch=branch,
                fold=fold,
                fit_identity=fit["identity"],
                parent_id=parent,
                validation_id=summary["evaluation_request"],
                ratio_status="no_ratio",
                settings_origin_id=scope_id("study", study)
                if study
                else scope_id("manifest-default", [raw["manifest_id"], family]),
            ),
            "natural fit path",
        )
        preimages.append(preimage)
        k = (family, branch, fold)
        natural_by_key[k] = ref
        summary_by_cell[k] = summary
        table_list.append(table)
    main_counts = add_counts([h["counts"] for h in histories] + [totals(1, 1, 1) for _ in ns])
    matrix = scope_id(
        "matrix", [main_counts, [scope_id("study-report", h) for h in histories], preimages]
    )
    same(
        [raw["matrix_evidence_id"], seal["matrix_evidence_id"]], [matrix, matrix], "portable matrix"
    )
    fmember = reader.get(seal["families_ref"], "families", ("decision_json",))
    fid = scope_id("family-decision", fmember["decision_json"])
    same(
        [raw["family_decision_id"], seal["family_decision_id"]],
        [fid, fid],
        "family decision identity",
    )
    families = legacy(fmember["decision_json"])
    verify_families(
        families, raw, scientific_context(ctx), main_counts, summary_by_cell, proofs.numpy_version
    )
    last = max(raw["parents"], key=lambda p: p["row_end"])["fold"]
    roles = (
        (("scorecard", "scorecard"), ("best_ml", raw["best_ml"]))
        if project == "activation"
        else (("tuned_best_ml", raw["best_ml"]),)
    )
    same(
        raw["latest_comparator_origins"],
        [[r, scope_id("study", studies[f, last])] for r, f in roles if f != raw["winner"]],
        "original latest settings origin",
    )
    treatment = None
    paths = []
    if project == "churn":
        tmember = reader.get(seal["treatment_ref"], "treatment", ("decision_json", "path_refs"))
        treatment = legacy(tmember["decision_json"])

        def treatment_cell(ref, family, fold):
            table, summary, _ = _cell(
                reader,
                ctx,
                seal["origin_ref"],
                proofs,
                ref,
                family,
                "fixed_refit",
                fold,
                "treatment",
            )
            table_list.append(table)
            return summary

        paths = verify_treatment(
            reader,
            ctx,
            raw,
            hist,
            studies,
            families,
            tmember,
            treatment,
            natural_by_key,
            summary_by_cell,
            treatment_cell,
        )
    else:
        same(
            [seal["treatment_ref"], raw["ratios"], raw["paths"], raw["method_origin"]],
            [None, [], [], {"kind": "activation_natural", "requested": "none"}],
            "natural activation method",
        )
    same(seal["method_origin"], raw["method_origin"], "original method origin")
    tc = treatment["counts"] if treatment else None
    same(
        seal["historical_counts"], dict(main=main_counts, treatment=tc), "original numerical totals"
    )
    numerical = add_counts([main_counts, tc or totals()])
    n = len(studies)
    same(
        asdict(counts),
        dict(
            optimizer_started=n,
            backend_started=numerical["started"],
            unknown=0,
            requested=n + numerical["started"] + numerical["reused"],
            completed=n + numerical["completed"],
            failed=numerical["failed"],
            reused=numerical["reused"],
        ),
        "durable attempts and numerical totals",
    )
    plan = continuation(ctx, raw)
    cont = reader.get(seal["continuation_ref"], "final-continuation", plan.keys())
    fields_match(cont, plan, "independently expected continuation")
    return table_list, dict(
        seal=seal,
        continuation=cont,
        origins=raw,
        studies=histories,
        cells=[{k: v for k, v in c.items() if k != "rows"} for c in summary_by_cell.values()],
        families=families,
        treatment=treatment,
        paths=paths,
    )
