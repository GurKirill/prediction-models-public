"""Transient original-row witnesses owned only by the winning ordinary driver."""

from dataclasses import dataclass, field
import sys
from typing import Any
from weakref import ref

from ._artifact_json import encode, require
from ._research_driver import _owner
from ._research_frames import freeze_rows
from ._research_source import ResearchAuthorityError


@dataclass(frozen=True, eq=False)
class CellWitness:
    original: ref
    fit: object
    held: Any
    request: object
    frame: bytes
    metadata: bytes

    @classmethod
    def issue(cls, project, cell, plane):
        rows = freeze_rows(cell.rows, project, plane, cell.family)
        metadata = encode(
            dict(
                family=cell.family,
                branch=cell.branch,
                fold=cell.fold,
                fit_evidence=cell.fit.evidence,
                metrics=cell.metrics,
                evaluation=cell.evaluation,
                evaluation_request=cell.evaluation_block.request.identity,
            )
        )
        return cls(
            ref(cell),
            cell.fit,
            cell.evaluation_block,
            cell.evaluation_block.request,
            rows,
            metadata,
        )

    def verify(self, project, cell, plane):
        require(
            cell is not None
            and self.fit is cell.fit
            and self.held is cell.evaluation_block
            and self.request is self.held.request
            and self.original() is cell,
            "Changed original score issuer",
        )
        now = self.issue(project, cell, plane)
        require((self.frame, self.metadata) == (now.frame, now.metadata), "Changed original score")


@dataclass(eq=False)
class Captures:
    natural: list = field(default_factory=list)
    pending: CellWitness | None = None
    phases: dict = field(default_factory=dict)
    family_issue: object = None
    treatment_issue: object = None
    reached: list = field(default_factory=list)
    matrix: tuple | None = None
    terminal_used: bool = False


def _capture(receiver, method, caller):
    owner = _owner(receiver)
    if owner is None or owner.operation != "ordinary":
        return None
    owner.check()
    edge = owner.stack[-1] if owner.stack else None
    if (
        owner.capture is None
        or edge is None
        or edge is owner.root
        or edge.receiver is not receiver
        or edge.name != method
        or caller.f_code is not edge.callee.implementation[-1][1]
        or caller.f_locals.get("_child") is not edge.issuer
    ):
        owner.deny()
    return owner.capture


def issued_cell(engine, cell, fit, held):
    cap = _capture(engine, "_evaluate", sys._getframe(1))
    if cap is None:
        return
    try:
        require(
            cell.fit is fit
            and cell.evaluation_block is held.physical
            and engine._fits.get(id(fit)) is fit,
            "Unissued cell fit or held block",
        )
        plane = "treatment" if cell.branch == "fixed_refit" else "natural"
        witness = CellWitness.issue(engine.contract.project, cell, plane)
        if plane == "treatment":
            require(cap.matrix is not None and cap.pending is None, "Unmatched treatment cell")
            cap.pending = witness
        else:
            require(cap.matrix is None, "Natural matrix already issued")
            cap.natural.append(witness)
    except (TypeError, KeyError, ValueError) as exc:
        raise ResearchAuthorityError("Invalid original scored frame") from exc


def issued_matrix(engine, matrix):
    cap = _capture(engine, "run_main", sys._getframe(1))
    if cap is not None:
        require(
            cap.matrix is None
            and len(cap.natural) == len(matrix.cells)
            and all(w.original() is c for w, c in zip(cap.natural, matrix.cells, strict=True)),
            "Incomplete original matrix capture",
        )
        cap.matrix = (matrix, engine._matrices[id(matrix)])


def scored_phase(selection, phase, cell):
    cap = _capture(selection, "_method_path", sys._getframe(1))
    if cap is not None:
        witness = cap.pending
        if (
            witness is None
            or witness.original() is not cell
            or witness.fit is not phase.fit
            or not cap.reached
            or cap.reached[-1] is not phase
            or phase is not selection._phase_issues[-1]
            or phase.family_issue is not selection._family_binding
            or phase.fold != cell.fold
            or phase in cap.phases
        ):
            raise ResearchAuthorityError("Original scored phase no longer matches its issued cell")
        cap.phases[phase] = witness
        cap.pending = None


def issued_phase(selection, issue):
    cap = _capture(selection, "_method_path", sys._getframe(1))
    if cap is not None:
        require(
            issue.family_issue is cap.family_issue and issue is selection._phase_issues[-1],
            "Phase does not belong to original family",
        )
        cap.reached.append(issue)


def issued_families(selection):
    cap = _capture(selection, "select_families", sys._getframe(1))
    if cap is not None:
        family = selection._family_binding
        require(
            cap.family_issue is None
            and cap.matrix is not None
            and family.matrix is cap.matrix[0]
            and family.matrix_receipt is cap.matrix[1],
            "Family not issued against original matrix",
        )
        cap.family_issue = family


def issued_treatment(selection):
    cap = _capture(selection, "treatments", sys._getframe(1))
    if cap is not None:
        issue = selection._treatment_issue
        require(
            cap.treatment_issue is None
            and issue.family is cap.family_issue
            and issue.phases == tuple(cap.reached),
            "Incomplete original treatment issue",
        )
        cap.treatment_issue = issue
