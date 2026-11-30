"""Issued in-process DEV family, treatment, transport and final-comparator decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
from typing import cast
from weakref import ReferenceType, ref

import joblib

from ._research_origins import (
    ActivationNatural,
    BMethodOnly,
    NaturalPath,
    PathProof,
    Phase,
    RatioOrigin,
    RatioStatus,
    ResearchOrigins,
    StudyOrigin,
    WithinA,
    scope_id,
)
from ._research_capture import issued_families, issued_phase, issued_treatment, scored_phase
from ._research_driver import _guarded, _ordinary, _owner, _unregistered
from ._research_source import ResearchAuthorityError
from ._selection_design import COMPARATOR_RULES, selection_design
from .models import RANK, Family, FittedRecipe
from .policy import Project
from .research_freeze import SELECTION_DOCUMENTS, canonical, digest
from .sampling import Treatment
from .selection_metrics import ML, Cohorts, best_ml, family_ladders
from .training import (
    FitResult,
    MainResult,
    NestedEngine,
    OuterCell,
    ParentStudy,
    TrainingFailure,
    _active_operation,
    _OriginInputs,
    _TUNED,
)

_METHODS: tuple[Treatment, ...] = ("balanced", "under", "over", "smotenc")
_TRANSPORT_FIELDS = (
    "project",
    "protocol",
    "decisions",
    "mode",
    "data_seed",
    "training_seed",
    "contract",
    "target",
    "calendar",
)


@dataclass(frozen=True)
class Decision:
    evidence_json: str

    def summary(self) -> dict:
        return json.loads(self.evidence_json)


@dataclass(frozen=True)
class TreatmentDecision(Decision):
    paths: tuple[tuple[str, tuple[FitResult, ...]], ...]

    def fits(self, name: str) -> tuple[FitResult, ...]:
        return dict(self.paths)[name]


class TreatmentFailure(TrainingFailure):
    """A terminal interrupted experiment, including its actual completed outer fits."""

    def __init__(self, partial: TreatmentDecision):
        super().__init__("Treatment experiment aborted", partial.summary())
        self.partial = partial


@dataclass(frozen=True)
class FinalResult(Decision):
    selected: FitResult
    invalid_candidate: FitResult | None


@dataclass(frozen=True)
class EffectivePolicy(Decision):
    issuer: SelectionRun = field(repr=False, compare=False)


@dataclass(frozen=True)
class FinalInventory(Decision):
    slots: tuple[tuple[str, FitResult], ...]

    def fit(self, role: str) -> FitResult:
        return dict(self.slots)[role]


def _decision_hashes(engine: NestedEngine) -> dict:
    if engine._source is None:
        raise ResearchAuthorityError("A bound source is required for selection decisions")
    return engine._source.decision_hashes(SELECTION_DOCUMENTS)


def _fit_signature(fit: FitResult) -> str:
    recipe = fit.recipe
    components = recipe.export_components()
    # Include the active booster, not just the previously exported native model.
    active = recipe.estimator.model_to_string() if recipe.native_model is not None else None
    return digest(
        [
            fit.identity,
            id(recipe.estimator),
            id(recipe.transform),
            fit.evidence,
            fit.training_block.request.identity,
            fit.training_block.version,
            components["state"],
            components["lightgbm"],
            active,
            joblib.hash(components["sklearn"]),
            asdict(recipe.transform.contract) if recipe.transform else None,
        ]
    )


def _total(records: list[dict]) -> dict:
    keys = ("scheduled", "started", "completed", "failed", "reused")
    return {key: sum(r[key] for r in records) for key in keys}


def _single(*, reused: bool = False) -> dict:
    return dict(
        scheduled=1,
        started=int(not reused),
        completed=int(not reused),
        failed=0,
        reused=int(reused),
    )


def _failed_counts(evidence: dict) -> dict:
    if "counts" in evidence:
        return evidence["counts"]
    started = int("attempt_id" in evidence)
    return dict(scheduled=1, started=started, completed=0, failed=started, reused=0)


@dataclass(frozen=True, eq=False)
class _PolicyIssue:
    owner: ReferenceType[SelectionRun]
    policy: EffectivePolicy
    issuer: SelectionRun
    evidence_json: str
    run_json: str
    policy_id: str


@dataclass(frozen=True, eq=False)
class _FamilyIssue:
    owner: ReferenceType[SelectionRun]
    matrix: MainResult
    matrix_receipt: tuple[ReferenceType[MainResult], str, tuple[str, str]]
    decision: Decision
    evidence_json: str
    decision_id: str
    method: ActivationNatural | BMethodOnly | None
    winner: Family
    best_ml: Family

    @property
    def signature(self) -> tuple[str, str]:
        return self.matrix_receipt[2]


@dataclass(frozen=True, eq=False)
class _PhaseIssue:
    family_issue: _FamilyIssue
    phase: Phase
    family: Family
    method: Treatment
    fold: int
    study: ParentStudy | None
    fit: FitResult | None
    evidence_json: str


@dataclass(frozen=True, eq=False)
class _TreatmentIssue:
    family: _FamilyIssue
    decision: TreatmentDecision
    evidence_json: str
    phases: tuple[_PhaseIssue, ...]
    method: WithinA


class SelectionRun:
    """One immutable lineage. A B coordinator must open this flow before its engine fits."""

    def __init__(
        self, engine: NestedEngine, *, a_policy: EffectivePolicy | None = None, _construction=None
    ):
        owner = _owner(engine)
        if owner is not None:
            owner.consume_construction("selection", _construction)
        self._engine = engine
        ctx = self._current_context()
        self._context_json = canonical(ctx)
        self._project = cast(Project, ctx["project"])
        self._world = ctx["world"]
        self._policy_issue: _PolicyIssue | None = None
        if self._world == "B":
            if (
                type(a_policy) is not EffectivePolicy
                or type(a_policy.issuer) is not SelectionRun
                or engine.attempted_fits
            ):
                raise ValueError("B requires a previously frozen A method before its first fit")
            verified = a_policy.issuer._transport_policy(a_policy).summary()
            source = verified["run"]
            fields = _TRANSPORT_FIELDS + (
                ("selection_design_id", "comparison_draws") if ctx["mode"] != "full" else ()
            )
            if (
                any(source.get(k) != ctx[k] for k in fields)
                or replace(engine.config, world="A") != a_policy.issuer._engine.config
            ):
                raise ValueError("A method belongs to a different project, protocol or run design")
            self._policy_issue = _PolicyIssue(
                ref(self),
                a_policy,
                a_policy.issuer,
                a_policy.evidence_json,
                canonical(source),
                digest(verified),
            )
        elif a_policy is not None:
            raise ValueError("A cannot inherit an A policy")
        self._a_policy = a_policy
        self._matrix: MainResult | None = None
        self._families: Decision | None = None
        self._family_binding: _FamilyIssue | None = None
        self._treatment_issue: _TreatmentIssue | None = None
        self._phase_issues: list[_PhaseIssue] = []
        self._treatments: TreatmentDecision | None = None
        self._path_fits: dict[str, tuple[FitResult, ...]] = {}
        self._final: FinalResult | None = None
        self._policy: EffectivePolicy | None = None
        self._effective_issue: tuple[EffectivePolicy, str] | None = None
        self._inventory: FinalInventory | None = None
        self._base_proofs: dict[int, tuple[FittedRecipe, str]] = {}
        self._final_study: ParentStudy | None = None
        self._studies: dict[tuple[Family, int | None], ParentStudy] = {}
        self._failed: dict[str, TrainingFailure] = {}
        folds = engine.config.outer_folds
        assert folds is not None
        self._design = selection_design(engine.config, self._project)
        self._cohorts = Cohorts(
            self._project, folds, comparison_draws=self._design.comparison_draws
        )

    @_active_operation
    def _current_context(self) -> dict:
        ctx = self._engine.selection_context()
        cfg = self._engine.config
        ctx["decisions"] = _decision_hashes(self._engine)
        ctx["calendar"] = [
            cfg.history_start.isoformat(),
            cfg.history_months,
            cfg.outer_folds,
            cfg.inner_folds,
        ]
        ctx["scope"] = "full_development" if cfg.mode == "full" else "lower_mode_nonrelease"
        return ctx

    @_active_operation
    def _verify(self) -> None:
        if (
            self._context_json != canonical(self._current_context())
            or self._design != selection_design(self._engine.config, self._project)
            or self._cohorts.comparison_draws != self._design.comparison_draws
        ):
            raise ResearchAuthorityError("Selection run binding changed")
        try:
            binding, families, matrix = self._family_binding, self._families, self._matrix
        except AttributeError as exc:
            raise ResearchAuthorityError("Family selection binding disappeared") from exc
        if binding is not None or families is not None or matrix is not None:
            if type(binding) is not _FamilyIssue or binding.owner() is not self:
                raise ResearchAuthorityError("Issued family decision has no valid matrix binding")
            issued_matrix = binding.matrix
            if (
                families is not binding.decision
                or matrix is not issued_matrix
                or families.evidence_json != binding.evidence_json
            ):
                raise ResearchAuthorityError("Consumed family decision or matrix was replaced")
            try:
                self._engine.verify_main(issued_matrix)
            except ResearchAuthorityError:
                raise
            except ValueError as exc:
                raise ResearchAuthorityError("Consumed family matrix lost its issuer") from exc
            if self._engine._matrices[id(issued_matrix)] is not binding.matrix_receipt:
                raise ResearchAuthorityError("Family matrix issuance signature changed")
        if self._world == "B":
            self._checked_a_policy()
        elif self._a_policy is not None:
            raise ResearchAuthorityError("Unexpected transported method")
        try:
            treatment, decision = self._treatment_issue, self._treatments
        except AttributeError as exc:
            raise ResearchAuthorityError("Treatment issuance binding disappeared") from exc
        if treatment is not None or decision is not None:
            if (
                type(treatment) is not _TreatmentIssue
                or treatment.family is not binding
                or self._treatments is not treatment.decision
                or treatment.decision.evidence_json != treatment.evidence_json
                or tuple(getattr(self, "_phase_issues", ())) != treatment.phases
            ):
                raise ResearchAuthorityError("Original treatment decision or phase linkage changed")

    @_guarded
    @_active_operation
    def select_families(self, main: MainResult | None = None, *, _child=_ordinary) -> Decision:
        self._verify()
        if self._families is not None:
            if main is not None and self._matrix is not main:
                raise ValueError("Family decision already bound to another matrix")
            return self._families
        matrix = main if main is not None else self._engine.run_main()
        self._engine.verify_main(matrix)
        self._studies = {(s.family, s.parent.fold): s for s in matrix.studies}
        if self._project == "churn" and self._world == "A":
            self._path_fits["screen/none"] = tuple(
                c.fit for c in matrix.cells if (c.family, c.branch) == ("logistic", "default")
            )
        groups: dict[tuple[str, Family], list[OuterCell]] = {}
        for cell in matrix.cells:
            name = f"default/{cell.family}" if cell.branch == "default" else cell.family
            groups.setdefault((name, cell.family), []).append(cell)
        for (name, family), cells in groups.items():
            self._cohorts.add(name, family, cells)
        traces = family_ladders(self._project, self._cohorts.gate)
        try:
            best = best_ml(self._project, {f: self._cohorts.point(f) for f in ML[self._project]})
        except ResearchAuthorityError:
            raise
        except ValueError as exc:
            raise TrainingFailure(
                str(exc),
                {
                    "ladders": traces,
                    "models": self._cohorts.reports,
                    "comparisons": self._cohorts.pairs,
                    "counts": matrix.counts,
                },
            ) from exc
        winner = traces["central"]["winner"]
        decision = Decision(
            canonical(
                {
                    "run": json.loads(self._context_json),
                    "winner": winner,
                    "best_ml": best,
                    "ladders": traces,
                    "comparisons": self._cohorts.pairs,
                    "models": self._cohorts.reports,
                    "counts": matrix.counts,
                    "physical_fits": matrix.counts["started"],
                }
            )
        )
        method: ActivationNatural | BMethodOnly | None = None
        if self._world == "B":
            method, _ = self._transported_method(winner)
        elif self._project == "activation":
            method = ActivationNatural()
        self._family_binding = _FamilyIssue(
            ref(self),
            matrix,
            self._engine._matrices[id(matrix)],
            decision,
            decision.evidence_json,
            scope_id("family-decision", decision.evidence_json),
            method,
            winner,
            best,
        )
        self._families, self._matrix = decision, matrix
        issued_families(self)
        return decision

    def _family_ids(self) -> tuple[Family, Family]:
        if self._families is None:
            raise ValueError("Complete the main family decision first")
        result = self._families.summary()
        return result["winner"], result["best_ml"]

    @_guarded
    def _method_path(
        self, stage: dict, family: Family, method: Treatment, *, screened: bool, _child=_ordinary
    ) -> dict:
        name = f"screen/{method}" if screened else f"confirmation/{method}"
        entry: dict = {
            "family": family,
            "method": method,
            "folds": [],
            "complete": False,
            "release_eligible": True,
            "metrics": None,
        }
        if screened:
            stage["screen"][method] = entry
        else:
            stage["confirmation"] = entry
        cells, counts, fitted = [], [], []
        family_issue = self._family_binding
        assert family_issue is not None
        phase: Phase = "screen" if screened else "confirmation"
        try:
            for fold in range(1, self._cohorts.folds + 1):
                study = None if screened else self._studies[family, fold]
                try:
                    result = _child(
                        self._engine,
                        "fit_treatment",
                        family,
                        method,
                        fold=fold,
                        study=study,
                    )
                except ResearchAuthorityError as exc:
                    entry["folds"].append({"fold": fold, "failure": exc.evidence})
                    if "counts" in exc.evidence:
                        counts.append(exc.evidence["counts"])
                    raise
                except TrainingFailure as exc:
                    self._phase_issues.append(
                        _PhaseIssue(
                            family_issue,
                            phase,
                            family,
                            method,
                            fold,
                            study,
                            None,
                            canonical(exc.evidence),
                        )
                    )
                    issued_phase(self, self._phase_issues[-1])
                    entry["folds"].append({"fold": fold, "failure": exc.evidence})
                    counts.append(exc.evidence["counts"])
                    entry["release_eligible"] = False
                    continue
                self._phase_issues.append(
                    _PhaseIssue(
                        family_issue,
                        phase,
                        family,
                        method,
                        fold,
                        study,
                        result.fit,
                        result.evidence_json,
                    )
                )
                issued_phase(self, self._phase_issues[-1])
                fitted.append(result.fit)
                record: dict = {"fold": fold, "fit": result.summary()}
                entry["folds"].append(record)
                counts.append(record["fit"]["counts"])
                entry["release_eligible"] = entry["release_eligible"] and result.release_eligible
                try:
                    cell = _child(self._engine, "evaluate_outer", result.fit)
                    scored_phase(self, self._phase_issues[-1], cell)
                    cells.append(cell)
                except ResearchAuthorityError:
                    raise
                except FloatingPointError as exc:
                    record["score_error"] = f"{type(exc).__name__}: {exc}"
                except Exception as exc:
                    record["score_error"] = f"{type(exc).__name__}: {exc}"
                    raise
            if len(cells) == self._cohorts.folds:
                self._cohorts.add(name, family, cells)
                entry.update(complete=True, metrics=self._cohorts.reports[name])
            return entry
        finally:
            # Keep successful fits even when their held-out predictions could not be scored.
            self._path_fits[name] = tuple(fitted)
            entry["counts"] = _total(counts)
            entry["predictions"] = MainResult({}, cells=cells).summary()["cells"]

    @_guarded
    @_active_operation
    def treatments(self, *, _child=_ordinary) -> TreatmentDecision:
        self._verify()
        if (self._world, self._project) != ("A", "churn"):
            raise ValueError("The treatment screen and confirmation belong to churn A only")
        if "treatments" in self._failed:
            raise self._failed["treatments"]
        if self._treatments is not None:
            return self._treatments
        winner, best = self._family_ids()
        folds, legs = self._cohorts.folds, self._engine.config.inner_folds
        assert legs is not None
        natural = "default/logistic"
        owner = _owner(self)
        if owner is not None:
            for fit in self._path_fits["screen/none"]:
                req = fit.training_block.request
                owner.reuse(
                    dict(
                        phase="screen",
                        parent=req.identity,
                        fold=req.fold,
                        family="logistic",
                        branch="none",
                        trial_or_ratio=None,
                        leg=None,
                        role=req.role,
                    )
                )
        stage: dict = {
            "run": json.loads(self._context_json),
            "screen": {
                "none": {
                    "matrix_branch": natural,
                    "counts": _total([_single(reused=True)] * folds),
                    "metrics": self._cohorts.reports[natural],
                }
            },
            "rank_only_release": winner in RANK,
            "nominee": None,
            "confirmation": None,
            "complete_experiment": False,
        }
        # Five parent fits and two ratios per sampled method and ordinary inner leg.
        planned = folds * (5 + 3 * 2 * legs)
        try:
            _child(self, "_screen_and_confirm", stage, winner, best, natural)
        except ResearchAuthorityError as exc:
            raise exc.context(treatment_stage=stage) from exc
        except Exception as exc:
            stage["error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, TrainingFailure):
                stage["cause"] = exc.evidence
        parts = [e["counts"] for e in stage["screen"].values()]
        if stage["confirmation"] is not None:
            parts.append(stage["confirmation"]["counts"])
        if stage["nominee"] not in (None, "none"):
            planned += folds * (1 if stage["nominee"] == "balanced" else 1 + 2 * legs)
        counts = _total(parts)
        counts["scheduled"] = planned
        stage.update(
            counts=counts, physical_fits=counts["started"], comparisons=self._cohorts.pairs
        )
        decision = TreatmentDecision(canonical(stage), tuple(self._path_fits.items()))
        if "error" in stage:
            self._failed["treatments"] = TreatmentFailure(decision)
            raise self._failed["treatments"]
        assert self._family_binding is not None
        method = WithinA(
            scope_id("treatment-decision", decision.evidence_json),
            stage["nominee"],
            stage["confirmation"]["status"],
            stage["diagnostic_method"],
            stage["method"],
        )
        self._treatment_issue = _TreatmentIssue(
            self._family_binding,
            decision,
            decision.evidence_json,
            tuple(self._phase_issues),
            method,
        )
        self._treatments = decision
        issued_treatment(self)
        return decision

    @_guarded
    def _screen_and_confirm(
        self, stage: dict, winner: Family, best: Family, natural: str, *, _child=_ordinary
    ) -> None:
        reference = best if winner in RANK else winner
        screen = stage["screen"]
        passing: list[Treatment] = []
        for method in _METHODS:
            name = f"screen/{method}"
            entry = _child(self, "_method_path", stage, "logistic", method, screened=True)
            if entry["complete"]:
                entry["gate"] = self._cohorts.gate(name, natural, 0.10)
                if entry["release_eligible"] and entry["gate"]["promoted"]:
                    passing.append(method)
        # max retains the first input on an exact tie; _METHODS is the registered priority.
        nominee: Treatment = (
            max(passing, key=lambda m: cast(float, self._cohorts.point(f"screen/{m}")))
            if passing
            else "none"
        )
        stage["nominee"] = nominee
        confirmed: Treatment = "none"
        confirmation: dict
        if nominee == "none":
            confirmation = {"status": "identity", "family": reference, "counts": _total([])}
        else:
            name = f"confirmation/{nominee}"
            confirmation = _child(self, "_method_path", stage, reference, nominee, screened=False)
            if confirmation["complete"]:
                gate = self._cohorts.gate(name, reference, 0.1)
                confirmation["gate"] = gate
                if gate["promoted"] and confirmation["release_eligible"]:
                    confirmed = nominee
            confirmation["status"] = (
                "incomplete"
                if not confirmation["complete"]
                else "ineligible"
                if not confirmation["release_eligible"]
                else "accepted"
                if confirmed != "none"
                else "retained_natural"
            )
        confirmation["interpretation"] = "conditional post-selection development comparison"
        if nominee != "none" and reference == "logistic" and confirmation["complete"]:
            confirmation["same_as_screen_settings"] = all(
                f["fit"]["parent_fit"]["audit"]["parameters"] == {"C": 1.0, "l1_ratio": 0.0}
                for f in confirmation["folds"]
            )
        method = "none" if winner in RANK else confirmed
        stage.update(
            confirmation=confirmation,
            diagnostic_method=confirmed,
            method=method,
            complete_experiment=all(screen[m]["complete"] for m in _METHODS)
            and confirmation["status"] != "incomplete",
        )

    @_guarded
    @_active_operation
    def export_research_origins(self, *, _child=_ordinary) -> ResearchOrigins:
        """Project already concluded DEV inputs, retaining no fitting authority."""
        self._verify()  # Includes exactly one verify_main on the consumed matrix.
        issue = self._family_binding
        if issue is None:
            raise ValueError("Complete the main family decision first")
        if "treatments" in self._failed:
            raise self._failed["treatments"]
        treatment = self._treatment_issue
        method = treatment.method if treatment is not None else issue.method
        if method is None:
            raise ValueError("Complete the A treatment decision first")
        try:
            return self._export_origins(issue, treatment, method)
        except ResearchAuthorityError:
            raise
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            raise ResearchAuthorityError("Invalid live research origin evidence") from exc

    def _export_origins(
        self,
        issue: _FamilyIssue,
        treatment: _TreatmentIssue | None,
        method: ActivationNatural | BMethodOnly | WithinA,
    ) -> ResearchOrigins:
        engine = self._engine
        inputs = _OriginInputs(engine.dataset)
        folds = range(1, self._cohorts.folds + 1)
        parents = tuple(
            engine.dataset._parent_key_proof(engine._parent(i, "selection")) for i in folds
        )
        expected = [(family, i) for i in folds for family in _TUNED[self._project]]
        actual = [(s.family, s.parent.fold) for s in issue.matrix.studies]
        if actual != expected or self._studies.keys() != set(expected):
            raise ResearchAuthorityError("Incomplete or unregistered outer study schedule")
        studies: dict[tuple[Family, int | None], StudyOrigin] = {}
        for s in issue.matrix.studies:
            key = (s.family, s.parent.fold)
            if self._studies[key] is not s:
                raise ResearchAuthorityError("Foreign outer study in selection index")
            studies[key] = engine._export_study_origin(
                s,
                family=s.family,
                parent=engine._parent(s.parent.fold, "selection"),
                _inputs=inputs,
            )

        natural = []
        manifest = issue.matrix.cells[0].fit.evidence["audit"]["manifest_hash"]
        for cell in issue.matrix.cells:
            parent, held = (
                engine._parent(cell.fold, "selection"),
                engine._request("outer_validation", fold=cell.fold),
            )
            inputs.require(parent, cell.fit.training_block)
            inputs.require(held, cell.evaluation_block)
            if (
                cell.evaluation != inputs.infos[held.identity]
                or cell.fit.evidence["training"] != inputs.infos[parent.identity]
                or cell.fit.evidence["audit"]["manifest_hash"] != manifest
            ):
                raise ResearchAuthorityError(
                    "Natural cell no longer matches its actual allocations"
                )
            settings_id = (
                studies[cell.family, cell.fold].origin_id
                if cell.branch == "tuned"
                else scope_id("manifest-default", [manifest, cell.family])
            )
            natural.append(
                NaturalPath(
                    cell.family,
                    cell.branch,
                    cell.fold,
                    cell.fit.identity,
                    parent.identity,
                    held.identity,
                    settings_id,
                )
            )
        paths: list[PathProof] = []
        ratios: list[RatioOrigin] = []
        if treatment is not None:
            self._export_phases(treatment, studies, manifest, inputs, ratios, paths)
        role_families = (
            (("scorecard", "scorecard"), ("best_ml", issue.best_ml))
            if self._project == "activation"
            else (("tuned_best_ml", issue.best_ml),)
        )
        latest = max(parents, key=lambda p: p.row_end).fold
        comparators = tuple(
            (role, studies[cast(Family, family), latest].origin_id)
            for role, family in role_families
            if family != issue.winner
        )
        allocations = tuple(inputs.allocations.values())
        return ResearchOrigins(
            self._context_json,
            engine.dataset._require_source_scopes(),
            manifest,
            issue.signature[1],
            issue.decision_id,
            issue.winner,
            issue.best_ml,
            max(a.label_as_of for a in allocations if a.role == "outer_validation"),
            max(a.label_as_of for a in allocations),
            method,
            tuple(studies.values()),
            tuple(ratios),
            parents,
            allocations,
            tuple(inputs.keys.values()),
            tuple(paths),
            tuple(natural),
            comparators,
        )

    def _export_phases(
        self,
        issue: _TreatmentIssue,
        studies: dict[tuple[Family, int | None], StudyOrigin],
        manifest: str,
        inputs: _OriginInputs,
        ratios: list[RatioOrigin],
        paths: list[PathProof],
    ) -> None:
        summary = issue.decision.summary()
        receipts = dict(issue.decision.paths)
        if receipts.keys() != self._path_fits.keys() or any(
            self._path_fits[name] is not fits for name, fits in receipts.items()
        ):
            raise ResearchAuthorityError("Treatment path fit collection was replaced")
        expected_natural = tuple(
            c.fit
            for c in issue.family.matrix.cells
            if c.family == "logistic" and c.branch == "default"
        )
        if tuple(map(id, expected_natural)) != tuple(map(id, receipts["screen/none"])):
            raise ResearchAuthorityError("Natural screen reference changed")
        for natural_fit in expected_natural:
            parent = natural_fit.training_block.request
            evidence_id = scope_id("natural-screen-fit", natural_fit.evidence)
            path_id = scope_id(
                "reused-screen",
                [
                    issue.family.signature[1],
                    issue.family.decision_id,
                    issue.method.treatment_decision_id,
                    parent.identity,
                    evidence_id,
                ],
            )
            paths.append(PathProof(path_id, evidence_id, "[]", natural_fit.identity))
            ratios.append(
                RatioOrigin(
                    "screen",
                    "logistic",
                    "none",
                    parent.identity,
                    scope_id("manifest-default", [manifest, "logistic"]),
                    (path_id,),
                    None,
                    True,
                    "no_ratio",
                )
            )
        for phase in issue.phases:
            parent = self._engine._parent(phase.fold, "selection")
            stage = (
                summary["screen"][phase.method]
                if phase.phase == "screen"
                else summary["confirmation"]
            )
            record = stage["folds"][phase.fold - 1]
            evidence = record["fit" if phase.fit is not None else "failure"]
            if (
                phase.family_issue is not issue.family
                or phase.family != stage["family"]
                or phase.method != stage["method"]
                or phase.fold != record["fold"]
                or canonical(evidence) != phase.evidence_json
                or evidence["phase"] != phase.phase
                or evidence["parent"] != parent.identity
                or evidence["family"] != phase.family
                or evidence["method"] != phase.method
            ):
                raise ResearchAuthorityError("Treatment fold evidence lost its original phase")
            if phase.phase == "confirmation":
                if phase.study is not self._studies[phase.family, phase.fold]:
                    raise ResearchAuthorityError("Confirmation settings are from a foreign study")
                settings_id = studies[phase.family, phase.fold].origin_id
            else:
                if phase.study is not None:
                    raise ResearchAuthorityError("The fixed screen has unexpected tuned settings")
                settings_id = scope_id("manifest-default", [manifest, phase.family])
            fit = phase.fit
            if fit is not None:
                if (
                    self._engine._fits.get(id(fit)) is not fit
                    or not any(f is fit for f in receipts[f"{phase.phase}/{phase.method}"])
                    or fit.recipe.spec.family != phase.family
                    or fit.recipe.spec.treatment != phase.method
                    or canonical(fit.evidence) != canonical(evidence["parent_fit"])
                ):
                    raise ResearchAuthorityError("Original treatment fit changed")
                inputs.require(parent, fit.training_block)
            dispatches = {}
            for event in evidence["transcript"]:
                kind = event["event"]
                if kind == "dispatch":
                    req = self._engine._request(event["role"], fold=phase.fold, leg=event["leg"])
                    if event["request_id"] != req.identity:
                        raise ResearchAuthorityError("Treatment dispatch request changed")
                    dispatches[event["dispatch_id"]] = req
                if kind in ("physical_return", "batch_accepted"):
                    allocation = inputs.require(dispatches[event["dispatch_id"]])
                    fields = (
                        ("physical_version", "assigned_keys_id")
                        if kind == "physical_return"
                        else ("evaluable_version", "evaluable_keys_id")
                    )
                    if any(event[key] != getattr(allocation, key) for key in fields):
                        raise ResearchAuthorityError("Historical treatment allocation changed")
            evidence_id = scope_id("phase-fold", record)
            path_id = scope_id(
                "selection-path",
                [
                    issue.family.signature[1],
                    issue.family.decision_id,
                    issue.method.treatment_decision_id,
                    phase.phase,
                    phase.family,
                    phase.method,
                    phase.fold,
                    evidence_id,
                ],
            )
            paths.append(
                PathProof(
                    path_id,
                    evidence_id,
                    canonical(evidence["transcript"]),
                    fit.identity if fit is not None else None,
                )
            )
            status: RatioStatus = evidence["status"]
            if "score_error" in record:
                status = "scoring_failed"
            elif (
                status == "consulted"
                and phase.phase == "confirmation"
                and phase.family == issue.family.winner
                and issue.method.confirmation_status == "accepted"
                and issue.method.requested == phase.method
            ):
                status = "confirmed"
            ratios.append(
                RatioOrigin(
                    phase.phase,
                    phase.family,
                    phase.method,
                    parent.identity,
                    settings_id,
                    (path_id,),
                    evidence.get("chosen_ratio"),
                    bool(evidence.get("release_eligible", False)),
                    status,
                )
            )

    def _checked_a_policy(self) -> _PolicyIssue:
        issue: _PolicyIssue | None = getattr(self, "_policy_issue", None)
        if type(issue) is not _PolicyIssue or issue.owner() is not self:
            raise ResearchAuthorityError("Original transported A policy changed")
        try:
            verified = issue.issuer._transport_policy(issue.policy)
        except ResearchAuthorityError:
            raise
        except ValueError as exc:
            raise ResearchAuthorityError("Consumed A policy lost its original issuer") from exc
        current: _PolicyIssue | None = getattr(self, "_policy_issue", None)
        if (
            type(current) is not _PolicyIssue
            or current is not issue
            or getattr(self, "_a_policy", None) is not issue.policy
            or verified is not issue.policy
            or verified.issuer is not issue.issuer
            or verified.evidence_json != issue.evidence_json
        ):
            raise ResearchAuthorityError("Original transported A policy changed")
        return issue

    def _transported_method(self, winner: Family) -> tuple[BMethodOnly, dict]:
        issue = self._checked_a_policy()
        source = json.loads(issue.evidence_json)
        match = source["family"] == winner
        applies = match and winner not in RANK and self._project == "churn"
        requested: Treatment = source["method"] if applies else "none"
        return BMethodOnly(issue.policy_id, issue.run_json, match, applies, requested), source

    def _requested_method(self, winner: Family) -> tuple[Treatment, dict]:
        if self._world == "B":
            method, source = self._transported_method(winner)
            return method.requested, {
                "kind": "world_A_method_only",
                "source_policy": source,
                "family_match": method.family_match,
                "applicable": method.applicable,
                "requested": method.requested,
                "within_world_confirmation": method.within_world_confirmation,
            }
        if self._project == "activation":
            return "none", {"kind": "activation_natural"}
        if self._treatments is None:
            raise ValueError("Complete the A treatment screen and confirmation first")
        decision = self._treatments.summary()
        return decision["method"], {
            "kind": "within_A",
            "nominee": decision["nominee"],
            "confirmation": decision["confirmation"]["status"],
            "screen_complete": decision["complete_experiment"],
            "rank_only_release": winner in RANK,
        }

    @_unregistered
    @_active_operation
    def finalize(self) -> FinalResult:
        self._verify()
        if "final" in self._failed:
            raise self._failed["final"]
        if self._final is not None:
            self._verify_fit(self._final.selected)
            return self._final
        winner, _ = self._family_ids()
        requested, origin = self._requested_method(winner)
        counts: list[dict] = []
        data: dict = {
            "run": json.loads(self._context_json),
            "family": winner,
            "requested": requested,
            "method_origin": origin,
            "fallback": None,
        }
        invalid = None
        try:
            if winner not in RANK:
                self._final_study = self._engine.tune_parent(winner)
                counts.append(self._final_study.counts)
                data["study"] = self._final_study.summary()
            if requested == "none":
                fit = self._engine.fit_parent(winner, study=self._final_study)
                counts.append(_single())
            else:
                candidate = self._engine.fit_treatment(winner, requested, study=self._final_study)
                treatment = candidate.summary()
                data["treatment"] = treatment
                counts.append(treatment["counts"])
                fit = candidate.fit
                if not candidate.release_eligible:
                    if requested != "smotenc":
                        raise ValueError("Unexpected non-SMOTENC release invalidity")
                    invalid = fit
                    data["fallback"] = "smotenc_selected_path_hard_violation"
                    fit = self._engine.fit_parent(winner, study=self._final_study)
                    counts.append(_single())
        except ResearchAuthorityError as exc:
            raise exc.context(final=data, completed_counts=_total(counts)) from exc
        except TrainingFailure as exc:
            failure_counts = _total([*counts, _failed_counts(exc.evidence)])
            legs = self._engine.config.inner_folds
            assert legs is not None
            planned = 1 if winner in RANK else 1 + legs * data["run"]["trial_budget"]
            if requested in ("under", "over", "smotenc"):
                planned += legs * 2
            failure_counts["scheduled"] = max(planned, failure_counts["scheduled"])
            data.update(
                failure=exc.evidence, counts=failure_counts, physical_fits=failure_counts["started"]
            )
            self._failed["final"] = TrainingFailure("Selected final development fit failed", data)
            raise self._failed["final"] from exc
        completed_counts = _total(counts)
        data.update(
            method=fit.recipe.spec.treatment,
            selected_fit=fit.evidence,
            counts=completed_counts,
            physical_fits=completed_counts["started"],
        )
        self._remember_fit(fit)
        self._final = FinalResult(canonical(data), fit, invalid)
        return self._final

    def _remember_fit(self, fit: FitResult) -> None:
        self._base_proofs[id(fit)] = fit.recipe, _fit_signature(fit)

    def _verify_fit(self, fit: FitResult) -> None:
        proof = self._base_proofs.get(id(fit))
        try:
            unchanged = (
                proof is not None and proof[0] is fit.recipe and _fit_signature(fit) == proof[1]
            )
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ResearchAuthorityError("Invalid issued final recipe") from exc
        if not unchanged:
            raise ResearchAuthorityError("Final recipe, fitted state or settings binding changed")

    @_unregistered
    @_active_operation
    def freeze_policy(self) -> EffectivePolicy:
        self._verify()
        if self._world != "A" or self._final is None:
            raise ValueError("A policy needs completed effective final development")
        self._verify_fit(self._final.selected)
        if self._policy is not None:
            return self._policy
        s = self._final.summary()
        self._policy = EffectivePolicy(
            canonical(
                {
                    "run": s["run"],
                    "family": s["family"],
                    "method": s["method"],
                    "fallback": s["fallback"],
                    "method_origin": s["method_origin"],
                    "selected_fit": self._final.selected.identity,
                    "final_decision": digest(s),
                }
            ),
            self,
        )
        if self._effective_issue is None:
            self._effective_issue = self._policy, self._policy.evidence_json
        return self._policy

    @_unregistered
    @_active_operation
    def _transport_policy(self, policy: EffectivePolicy) -> EffectivePolicy:
        verified = self.require_effective_policy(policy)
        proof = self._effective_issue
        if proof is None or proof[0] is not verified or proof[1] != verified.evidence_json:
            raise ResearchAuthorityError("Effective A policy differs from original issuance")
        return verified

    @_unregistered
    @_active_operation
    def require_effective_policy(self, policy: EffectivePolicy) -> EffectivePolicy:
        if self._policy is None or self._policy is not policy:
            raise ValueError("Unissued effective A policy")
        return self.freeze_policy()

    @_unregistered
    @_active_operation
    def comparators(self) -> FinalInventory:
        self._verify()
        if self._inventory is not None:
            return self.require_final_inventory(self._inventory)
        if "comparators" in self._failed:
            raise self._failed["comparators"]
        if self._final is None:
            raise ValueError("Finalize the selected recipe before fitting comparators")
        winner, best = self._family_ids()
        selected = self._final.selected
        self._verify_fit(selected)
        roles = [
            (role, cast(Family, role) if role in ("recency", "scorecard") else best, branch)
            for role, branch, _ in COMPARATOR_RULES[self._project]
        ]
        slots = {"selected": selected}
        evidence = {
            "selected": {
                "origin": "manifest_default" if winner in RANK else "fresh_final_search",
                "fit": selected.evidence,
                "alias_of": None,
            }
        }
        counts: list[dict] = []
        for role, family, branch in roles:
            source = (
                "manifest_default"
                if branch == "default"
                else "fresh_final_search"
                if family == winner
                else "latest_scheduled_outer"
            )
            same = (
                family == winner
                and selected.recipe.spec.treatment == "none"
                and (source == "fresh_final_search" or family in RANK)
            )
            try:
                if same:
                    fit = selected
                elif source == "manifest_default":
                    fit = self._engine.fit_parent(family)
                elif source == "fresh_final_search":
                    fit = self._engine.fit_parent(family, study=self._final_study)
                else:
                    latest = self._engine.latest_fold()
                    fit = self._engine.fit_latest_comparator(family, self._studies[family, latest])
            except ResearchAuthorityError as exc:
                raise exc.context(
                    comparator=role, completed_roles=evidence, completed_counts=_total(counts)
                ) from exc
            except TrainingFailure as exc:
                failure_counts = _total([*counts, _failed_counts(exc.evidence)])
                failure_counts["scheduled"] = len(roles)
                self._failed["comparators"] = TrainingFailure(
                    "Required comparator failed",
                    {
                        "role": role,
                        "cause": exc.evidence,
                        "completed_roles": evidence,
                        "counts": failure_counts,
                        "physical_fits": failure_counts["started"],
                    },
                )
                raise self._failed["comparators"] from exc
            counts.append(_single(reused=same))
            slots[role] = fit
            evidence[role] = {
                "origin": source,
                "fit": fit.evidence,
                "alias_of": "selected" if same else None,
            }
            if not same:
                self._remember_fit(fit)
        self._inventory = FinalInventory(
            canonical(
                {
                    "run": json.loads(self._context_json),
                    "roles": evidence,
                    "counts": _total(counts),
                    "physical_fits": sum(c["started"] for c in counts),
                    "selected_decision": digest(self._final.summary()),
                    "search_convention": "Selected family retuned on final DEV. Other tuned families use the latest scheduled outer parent.",
                }
            ),
            tuple(slots.items()),
        )
        return self._inventory

    @_unregistered
    @_active_operation
    def require_final_inventory(self, inventory: FinalInventory) -> FinalInventory:
        self._verify()
        if self._inventory is None or self._inventory is not inventory:
            raise ValueError("Unissued final inventory")
        for _, fit in inventory.slots:
            self._verify_fit(fit)
        return inventory

    @_unregistered
    @_active_operation
    def require_inventory_fit(
        self, inventory: FinalInventory, role: str, fit: FitResult
    ) -> FitResult:
        if self.require_final_inventory(inventory).fit(role) is not fit:
            raise ValueError("Fit is outside the issued final role")
        return fit
