"""Seal and retrieve the exact closed evidence graph of a winning ordinary fixture."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import sys

from ._artifact_json import decode, encode, keys, require, same
from ._fixture_binding import _evidence
from ._research_frames import thaw_rows
from ._research_proofs import scientific_context
from ._selection_design import COMPARATOR_RULES
from ._stage_records import ArtifactRef, StageReceipt, parse_outputs, validate_refs
from .stage_store import _stage_reservation


def _verify_fit(fit):
    same(fit.identity, fit.evidence["identity"], "original fit identity")
    same(asdict(fit.recipe.spec), fit.evidence["spec"], "original fitted recipe")
    same(fit.recipe.audit, fit.evidence["audit"], "original fitted audit")


def role_slots(project, origins):
    winner, best = origins["winner"], origins["best_ml"]
    lookup = dict(origins["latest_comparator_origins"])
    default = winner in ("recency", "rule", "checklist")
    slots = [["selected", winner, "manifest_default" if default else "fresh_final_search", None]]
    for role, branch, _ in COMPARATOR_RULES[project]:
        family = role if role in ("scorecard", "recency") else best
        origin = (
            "manifest_default"
            if branch == "default"
            else "fresh_final_search"
            if family == winner
            else "latest_scheduled_outer"
        )
        slots.append(
            [role, family, origin, lookup[role] if origin == "latest_scheduled_outer" else None]
        )
    return slots


def continuation(ctx, origins):
    return dict(
        design_id=ctx.data["design_id"],
        lineage=asdict(ctx.lineage),
        context=scientific_context(ctx),
        matrix_evidence_id=origins["matrix_evidence_id"],
        family_decision_id=origins["family_decision_id"],
        method_origin=origins["method_origin"],
        winner=origins["winner"],
        best_ml=origins["best_ml"],
        slots=role_slots(ctx.reg.project, origins),
        dependencies_max_as_of=origins["selection_max_label_as_of"],
    )


def closure(seal, members):
    return (seal, *sorted(set(members) - {seal}, key=lambda r: (r.kind, r.content_id)))


@dataclass(frozen=True)
class ResearchResult:
    receipt: StageReceipt
    # Every outward-facing container, including each score table, is re-created on render.
    _tables: tuple
    _documents: bytes

    def render(self):
        data = decode(self._documents)
        data["frames"] = [thaw_rows(*table) for table in self._tables]
        return data


class _Projection:
    def __init__(self, ctx, input_id):
        self.ctx, self.input_id = ctx, input_id
        self.members: dict[ArtifactRef, bytes] = {}

    def add(self, schema, **record):
        from ._research_stages import _header

        data = encode({**_header(self.ctx, schema, self.input_id), **record})
        ref = _evidence("research", data)
        require(ref not in self.members, "Duplicated original research member")
        self.members[ref] = data
        return asdict(ref)

    def cell(self, witness, origin_ref, proofs):
        from .training import _Batch

        meta = decode(witness.metadata)
        req = meta["evaluation_request"]
        proof = proofs[req]
        rows = decode(witness.frame)
        same(rows["key_digest"], proof.evaluable_keys_id, "issued held keys")
        fref = self.add("keyed-frame", **rows)
        evaluation = meta.pop("evaluation")
        require(
            witness.held.request is witness.request and witness.request.identity == req,
            "Original held request changed",
        )
        same(
            evaluation,
            _Batch.allocation_info(witness.held, witness.held.take_evaluable()),
            "original held view",
        )
        fields = dict(origin_ref=origin_ref, allocation_proof_id=proof.proof_id)
        return self.add("cell", **meta, evaluation_proof_ref=fields, rows_ref=fref), evaluation

    def project(self, driver, main, families, treatment, origins, original):
        from ._research_stages import _FIXTURE_DIAGNOSTICS

        cap, sel = driver.capture, driver.selection
        sel._verify()
        family, treatment_issue, matrix_receipt = original
        require(
            cap is not None
            and cap.matrix is not None
            and cap.matrix[0] is main
            and cap.matrix[1] is matrix_receipt
            and sel._matrix is main
            and sel._engine is driver.engine
            and sel._family_binding is family
            and family.decision is families
            and family.matrix_receipt is matrix_receipt
            and sel._treatment_issue is treatment_issue
            and sel._treatments is treatment
            and cap.pending is None,
            "Changed original research graph",
        )
        method = treatment_issue.method if treatment_issue is not None else family.method
        require(
            method is not None
            and origins.to_bytes()
            == sel._export_origins(family, treatment_issue, method).to_bytes(),
            "Changed original research origins",
        )
        require(not _FIXTURE_DIAGNOSTICS, "Missing required live research diagnostics")
        raw = origins.to_bytes()
        origin_ref = self.add(
            "research-origins",
            byte_length=len(raw),
            sha256=sha256(raw).hexdigest(),
            origins_json=raw.decode(),
        )
        proofs = {p.request_id: p for p in origins.allocations}
        study_refs = [
            self.add(
                "study",
                family=s.family,
                fold=s.parent.fold,
                parent_id=s.parent.identity,
                origin_id=o.origin_id,
                history=s.summary(),
            )
            for s, o in zip(main.studies, origins.studies, strict=True)
        ]
        natural = []
        reused = {}
        for c, w in zip(main.cells, cap.natural, strict=True):
            w.verify(self.ctx.reg.project, c, "natural")
            _verify_fit(c.fit)
            ref, evaluation = self.cell(w, origin_ref, proofs)
            same(c.evaluation, evaluation, "original natural evaluation")
            natural.append(ref)
            if (c.family, c.branch) == ("logistic", "default"):
                reused[c.fold] = ref
        fref = self.add("families", decision_json=families.evidence_json)
        tref = None
        used: set = set()
        if treatment_issue is not None:
            lookup = {(p.phase, p.method, p.fold): p for p in treatment_issue.phases}
            parents = {p.parent_id: p.fold for p in origins.parents}
            paths = []
            for path, ratio in zip(origins.paths, origins.ratios, strict=True):
                fold = parents[ratio.parent_id]
                cref = None
                if ratio.method == "none":
                    status, cref = "natural_reuse", reused[fold]
                else:
                    phase = lookup[ratio.phase, ratio.method, fold]
                    if phase.fit is not None:
                        _verify_fit(phase.fit)
                    witness = cap.phases.get(phase)
                    if witness is None:
                        status = "no_parent_fit_returned" if phase.fit is None else "score_failed"
                    else:
                        require(
                            witness.fit is phase.fit
                            and witness.held
                            is driver.dataset._require_resolved(
                                witness.request, expected_block=witness.held
                            ),
                            "Treatment phase lost original held allocation",
                        )
                        status = "scored"
                        used.add(phase)
                        cref, _ = self.cell(witness, origin_ref, proofs)
                paths.append(
                    self.add(
                        "path",
                        path_id=path.path_id,
                        evidence_id=path.evidence_id,
                        phase=ratio.phase,
                        family=ratio.family,
                        method=ratio.method,
                        fold=fold,
                        parent_id=ratio.parent_id,
                        fit_id=path.fit_identity,
                        cell_ref=cref,
                        frame_status=status,
                    )
                )
            tref = self.add("treatment", decision_json=treatment.evidence_json, path_refs=paths)
        require(used == cap.phases.keys(), "Unmatched original treatment capture")
        cont = continuation(self.ctx, asdict(origins))
        cref = self.add("final-continuation", **cont)
        return ArtifactRef(
            **self.add(
                "research-seal",
                **{
                    k: cont[k]
                    for k in (
                        "design_id",
                        "lineage",
                        "context",
                        "matrix_evidence_id",
                        "family_decision_id",
                        "method_origin",
                    )
                },
                freeze_container_sha=self.ctx.inputs.pin.freeze_container_sha,
                gate_refs=[asdict(r) for r in driver.stage_input.dependencies],
                origin_ref=origin_ref,
                study_refs=study_refs,
                cell_refs=natural,
                families_ref=fref,
                treatment_ref=tref,
                continuation_ref=cref,
                diagnostic_refs=[],
                historical_counts=dict(
                    main=main.counts, treatment=treatment.summary()["counts"] if treatment else None
                ),
            )
        )


class _Members:
    def __init__(self, ctx, input_id, outputs):
        self.ctx, self.input_id, self.outputs = ctx, input_id, outputs
        self.seen: set[ArtifactRef] = set()

    def get(self, raw, schema, names):
        from ._research_stages import _header

        (ref,) = parse_outputs([raw])
        require(ref in self.outputs and ref not in self.seen, "Unexpected or multiply owned member")
        data = self.ctx.store.read_evidence(ref)
        same(ref == _evidence("research", data), True, "research outer kind")
        item = decode(data)
        header = _header(self.ctx, schema, self.input_id)
        keys(item, (*header, *names))
        same({k: item[k] for k in header}, header, "original member header")
        self.seen.add(ref)
        return item


def decode_graph(world, inputs, outputs, counts):
    from ._research_stages import _input_for, _ordinary_gate, _world, _ORDINARY
    from ._research_graph import verify_graph

    ctx = _world(world)
    require(inputs == _input_for(world, _ORDINARY), "Foreign ordinary stage input")
    validate_refs(outputs, outputs=True)
    input_id = _stage_reservation(ctx.reg, inputs).request_id
    gate = _ordinary_gate(world)
    require(
        inputs.dependencies == (ctx.inputs.binding, gate.receipt.reference), "Original gate changed"
    )
    members = _Members(ctx, input_id, set(outputs))
    tables, docs = verify_graph(members, ctx, inputs, outputs[0], counts, decode(gate.checks))
    require(
        outputs == closure(outputs[0], members.seen) and members.seen == set(outputs),
        "Incomplete or unreachable research outputs",
    )
    return tuple(tables), encode(docs)


def read_research(world, inputs, receipt):
    from ._research_stages import _world, _input_for, _ORDINARY

    ctx = _world(world)
    require(inputs == _input_for(world, _ORDINARY), "Foreign ordinary stage input")
    status = ctx.store.inspect_stage(ctx.reg, inputs)
    actual = status.receipt if status is not None else None
    if type(actual) is not StageReceipt or type(receipt) is not StageReceipt:
        raise ValueError("No matching ordinary completion")
    require(
        (receipt.reference, receipt.input_id, receipt.outputs, receipt.counts)
        == (actual.reference, actual.input_id, actual.outputs, actual.counts),
        "No matching ordinary completion",
    )
    tables, docs = decode_graph(world, inputs, actual.outputs, actual.counts)
    return ResearchResult(actual, tables, docs)


def publish(driver, main, families, treatment, origins):
    from ._research_driver import _ORDINARY_TERMINAL
    from ._research_stages import _input_for, _world, _ORDINARY, _ORDINARY_WINNERS

    caller = sys._getframe(1)
    cap = driver.capture
    if (
        cap is None
        or not cap.terminal_used
        or caller.f_code is not _ORDINARY_TERMINAL[1]
        or caller.f_back is not driver.root_activation
        or caller.f_locals.get("self") is not driver
    ):
        driver.deny()
    grant = _ORDINARY_WINNERS.get(driver)
    if grant is None:
        from ._research_source import ResearchAuthorityError

        raise ResearchAuthorityError("No winning ordinary publication")
    world, ctx, inputs, handle, engine, selection, issued_capture = grant
    original = (cap.family_issue, cap.treatment_issue, cap.matrix[1])

    def capture():
        driver.check()
        require(
            _ORDINARY_WINNERS.get(driver) is grant
            and cap is issued_capture
            and driver.engine is selection._engine is engine
            and driver.dataset is engine.dataset
            and driver.source is engine._source
            and driver.selection is selection
            and cap is driver.capture
            and handle is driver.handle
            and _world(world) is ctx
            and inputs == _input_for(world, _ORDINARY)
            and driver.registration == ctx.reg
            and driver.stage_input is inputs
            and handle.input_id == _stage_reservation(ctx.reg, inputs).request_id,
            "Ordinary reservation binding changed",
        )
        projection = _Projection(ctx, handle.input_id)
        seal = projection.project(driver, main, families, treatment, origins, original)
        return projection, closure(seal, projection.members)

    first, outputs = capture()
    for ref, data in first.members.items():
        actual = driver.write(
            "publish_evidence", lambda: ctx.store.publish_evidence("research", data)
        )
        require(actual == ref, "Published different research member")
    counts = driver.counts()
    decode_graph(world, inputs, outputs, counts)
    status = ctx.store.inspect_stage(ctx.reg, inputs)
    require(
        status is not None
        and status.state == "unknown"
        and counts == status.counts == driver.counts()
        and driver.engine.attempted_fits == counts.backend_started
        and [(e.sequence, e.attempt_id, e.transition) for e in status.events] == driver.last_events,
        "Physical ordinary history differs from original attempt prefix",
    )
    late, late_outputs = capture()
    require(
        outputs == late_outputs and late.members == first.members, "Changed late research snapshot"
    )
    return driver.write("complete", lambda: handle.complete(outputs, expected_counts=counts))
