"""Local, staged calibration of a complete previously fitted primary-world inventory."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, is_dataclass, replace
import json
from threading import RLock

import pandas as pd

from . import calibration_math as math
from ._calibration_features import build_cohort
from ._calibration_recipe import (
    CalibratedBatch,
    CalibratedInventory,
    CalibratedRecipe,
    channels,
    input_kind,
)
from ._calibration_roles import _visible_content, resolve_role
from .calibration_data import CalibrationCoordinator, IssuedCalibrationRun, SelectionLineage
from .config import as_utc
from .dataset import _row_keys, _sha
from .models import RANK
from .research_freeze import canonical, digest
from .selection import FinalInventory, SelectionRun
from .selection_metrics import LADDER, ML
from .training import FitResult

__all__ = [
    "CalibrationWorkflow",
    "CalibrationSession",
    "FrozenChoices",
    "CalibratedBatch",
    "CalibratedRecipe",
    "CalibratedInventory",
]

_SLOTS = {
    "activation": ("selected", "scorecard", "best_ml"),
    "churn": ("selected", "recency", "default_best_ml", "tuned_best_ml"),
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True, slots=True, eq=False)
class FrozenChoices:
    evidence_json: str
    identity: str

    def summary(self):
        return json.loads(self.evidence_json)


class CalibrationWorkflow:
    """Trusted bootstrap binds one selection issuer, its independent DEV lineage and native builder."""

    def __init__(
        self,
        coordinator: CalibrationCoordinator,
        *,
        selection: SelectionRun,
        selection_lineage: SelectionLineage,
        build_features: Callable,
    ):
        _require(
            type(coordinator) is CalibrationCoordinator
            and type(selection) is SelectionRun
            and type(selection_lineage) is SelectionLineage
            and callable(build_features),
            "Invalid calibration bootstrap dependencies",
        )
        self._co = coordinator
        self._selection = selection
        self._lineage = selection_lineage
        self._build = build_features
        self._session: CalibrationSession | None = None
        self._lock = RLock()

    def _support(self, run, evidence_id):
        _, _, _, report = self._co._stored(run)
        _require(
            report is not None and report.evidence_id == evidence_id and report.gate().sufficient,
            "Expected an existing passing calibration support record with the issued evidence ID",
        )
        return report

    def open(
        self, run: IssuedCalibrationRun, support_evidence_id: str, inventory: FinalInventory
    ) -> CalibrationSession:
        with self._lock:
            if self._session is not None:
                session = self._session
                _require(
                    run is session._run
                    and inventory is session._inventory
                    and support_evidence_id == session._support.evidence_id,
                    "Different calibration binding",
                )
                session._verify()
                return session
            lineage = self._lineage
            snapshot = replace(lineage)
            access = self._co._workflow_access(run, snapshot)
            _require(
                self._selection.require_final_inventory(inventory) is inventory, "Foreign inventory"
            )
            _verify_inventory(inventory, access)
            report = self._support(run, support_evidence_id)
            _verify_final(self._selection, inventory, access, report)
            session = CalibrationSession(self, run, inventory, access, report, lineage, snapshot)
            session._verify_lineage()
            self._session = session
            return session


def _verify_inventory(inventory, access):
    context = access.context
    project = context["project"]
    doc = inventory.summary()
    roles = doc["roles"]
    _require(
        doc["run"] == context
        and tuple(s for s, _ in inventory.slots) == _SLOTS[project]
        and set(roles) == set(_SLOTS[project]),
        "Inventory differs from registered world, lineage or slots",
    )
    start = as_utc(access.full.row_start)
    if project == "activation":
        start += pd.Timedelta(days=access.cfg.activation_days)
    families = {slot: fit.recipe.spec.family for slot, fit in inventory.slots}
    _require(families["selected"] in LADDER[project], "Unknown selected family")
    if project == "activation":
        _require(
            families["scorecard"] == "scorecard" and families["best_ml"] in ML[project],
            "Unexpected activation comparator family",
        )
    else:
        _require(
            families["recency"] == "recency"
            and families["default_best_ml"] == families["tuned_best_ml"]
            and families["default_best_ml"] in ML[project],
            "Unexpected churn comparator family",
        )
    seen: dict[str, tuple[str, FitResult]] = {}
    for slot, fit in inventory.slots:
        _sha(fit.identity)
        family = families[slot]
        winner = families["selected"]
        default = slot in {"recency", "default_best_ml"} or (slot == "selected" and winner in RANK)
        origin = (
            "manifest_default"
            if default
            else "fresh_final_search"
            if family == winner
            else "latest_scheduled_outer"
        )
        settings = fit.evidence["settings_origin"]
        expected_settings = "manifest_default" if default else "winning_trial"
        _require(
            roles[slot]["origin"] == origin and settings["kind"] == expected_settings,
            "Role differs from the prescribed settings origin",
        )
        if not default:
            _require(
                (settings["parent"] == context["parent"]) == (origin == "fresh_final_search"),
                "Role's trial settings belong to the wrong DEV parent",
            )
        expected_alias = (
            slot != "selected"
            and family == winner
            and inventory.fit("selected").recipe.spec.treatment == "none"
            and (origin == "fresh_final_search" or family in RANK)
        )
        _require(
            slot == "selected" or (fit is inventory.fit("selected")) == expected_alias,
            "Different selected/comparator alias membership",
        )
        previous = seen.get(fit.identity)
        _require(
            previous is None or previous[1] is fit,
            "Different fitted objects share one base identity",
        )
        _require(
            roles[slot]["alias_of"] == (previous[0] if previous else None)
            and canonical(roles[slot]["fit"]) == canonical(fit.evidence),
            "Wrong role alias or fit evidence",
        )
        if slot != "selected":
            _require(fit.recipe.spec.treatment == "none", "Non-natural prespecified comparator")
        if previous:
            continue
        seen[fit.identity] = slot, fit
        _verify_base(fit, access, start)


def _verify_base(fit, access, start):
    context = access.context
    block = fit.training_block
    req = block.request
    evidence = fit.evidence
    train = evidence["training"]
    spec = asdict(fit.recipe.spec)
    expected = dict(
        role="final_dev",
        purpose="selection",
        fold=None,
        leg=None,
        request=context["parent"],
        label_as_of=start.isoformat(),
        physical_version=block.version,
        version=block.take_evaluable().version,
        **{
            k: context[k] for k in ("target", "source", "config", "protocol", "registry", "dataset")
        },
    )
    _require(
        all(k in train and train[k] == value for k, value in expected.items()),
        "Final fit evidence differs from its training block or DEV lineage",
    )
    parent = dict(
        request=req.identity,
        role=req.role,
        purpose=req.purpose,
        fold=req.fold,
        leg=req.leg,
        label_as_of=req.label_as_of.isoformat(),
        dataset=req.dataset_identity,
        config=req.config_digest,
        protocol=req.protocol_digest,
        registry=req.registry_digest,
        target=asdict(req.target),
        source=dict(req.source.tables),
    )
    _require(
        all(expected[k] == value for k, value in parent.items())
        and req.mode == "full"
        and req.trial_budget == context["trial_budget"],
        "Unregistered DEV parent request",
    )
    _require(
        all(spec[k] == context[k] for k in ("project", "mode", "data_seed", "training_seed"))
        and spec["registry_digest"] == context["registry"]
        and fit.recipe.contract == access.contract,
        "Base model differs from registered project, seeds or native contract",
    )
    audit = fit.recipe.audit
    fit_id = digest([context["freeze"], spec, train["version"], None, audit])
    recipe_id = digest([spec, audit["manifest_hash"], audit["contract_hash"]])
    _require(
        evidence["identity"] == fit.identity == fit_id
        and evidence["recipe_identity"] == recipe_id
        and evidence.get("stop") is None
        and evidence["freeze"] == context["freeze"]
        and evidence["spec"] == spec
        and evidence["audit"] == audit,
        "Changed final fit identity",
    )
    origin = evidence["settings_origin"]
    if origin["kind"] == "winning_trial":
        _sha(origin["parent"])
        _require(
            origin["freeze"] == context["freeze"] and as_utc(origin["max_label_as_of"]) <= start,
            "Unbound or late settings origin",
        )
    else:
        _require(
            origin == {"kind": "manifest_default", "max_label_as_of": None},
            "Unknown settings origin",
        )


def _verify_final(selection, inventory, access, report):
    final = selection.finalize()
    decision = final.summary()
    _require(
        final.selected is inventory.fit("selected")
        and decision["run"] == access.context
        and digest(decision) == inventory.summary()["selected_decision"],
        "Different final selection decision",
    )
    if access.world == "B":
        origin = decision["method_origin"]
        _require(
            origin.get("kind") == "world_A_method_only"
            and digest(origin.get("source_policy")) == report.a_policy_id,
            "Final B method differs from previously registered A policy",
        )


def _scored(fit, cohort):
    rank, natural = channels(fit.recipe, cohort.x)
    frame = cohort.labels[
        ["org_id", "cutoff_ts", "signup_ts", "label_as_of", "label_available_at", "label"]
    ].copy()
    frame.rename(columns={"label": "y"}, inplace=True)
    frame.attrs = {}
    frame["y"] = frame.y.astype(int)
    frame["label_version"] = cohort.proof["role"]["role_id"]
    frame["raw_rank"] = rank
    frame["natural_p"] = pd.array(
        natural if natural is not None else [None] * len(frame), dtype="Float64"
    )
    rows = math.CalibrationRows(rank if natural is None else natural, frame.y)
    return frame, rows


def _counts():
    return dict(scheduled=0, started=0, completed=0, failed=0, skipped=0, reused=0)


class CalibrationSession:
    """Only a complete verified choice receipt opens the test-start *calibration* label version."""

    def __init__(self, workflow, run, inventory, access, support, lineage, lineage_snapshot):
        self._workflow = workflow
        self._lineage = lineage
        self._lineage_snapshot = lineage_snapshot
        self._run = run
        self._inventory = inventory
        self._access = access
        self._build = workflow._build
        self._support = support
        self._slots = tuple(inventory.slots)
        self._inventory_json = inventory.evidence_json
        self._bases = {fit.identity: fit for _, fit in self._slots}
        self._scheduled = {
            "choice": sum(
                3 if input_kind(fit.recipe) == "probability" else 1 for fit in self._bases.values()
            ),
            "refit": len(self._bases),
        }
        self._aliases = {
            fid: [s for s, f in self._slots if f is fit] for fid, fit in self._bases.items()
        }
        self._receipt: FrozenChoices | None = None
        self._choice_proof: tuple[str, str] | None = None
        self._result: CalibratedInventory | None = None
        self._numeric: dict[str, math.MapSelection] = {}
        self._frames: dict[tuple[str, str], bytes] = {}
        self._lock = RLock()
        self._terminal = False
        self._running = False
        self._ledger = dict(
            stage="open",
            base_fits=0,
            maps=_counts(),
            optimizers=_counts(),
            events=[],
            roles=[],
            bases=[],
            failure=None,
        )
        self._current: str | None = None
        self._operation = "open"
        self._role: str | None = None

    def diagnostics(self) -> dict:
        with self._lock:
            return json.loads(canonical(self._ledger))

    def _verify_lineage(self):
        _require(
            self._workflow._lineage is self._lineage and self._lineage == self._lineage_snapshot,
            "Changed open-time DEV lineage",
        )

    def _verify_choices(self, choices: FrozenChoices) -> tuple[str, str]:
        proof = self._choice_proof
        if (
            proof is None
            or choices is not self._receipt
            or (choices.identity, choices.evidence_json) != proof
        ):
            raise ValueError("Expected the exact complete issued choices")
        return proof

    def _verify(self, choices=None):
        self._verify_lineage()
        _require(
            self._workflow._session is self and self._workflow._build is self._build,
            "Unissued calibration binding",
        )
        selection = self._workflow._selection
        current = self._workflow._support(self._run, self._support.evidence_id)
        _require(current == self._support, "Support evidence changed")
        _require(
            selection.require_final_inventory(self._inventory) is self._inventory
            and self._inventory.evidence_json == self._inventory_json
            and len(self._slots) == len(self._inventory.slots)
            and all(
                s == t and fit is other
                for (s, fit), (t, other) in zip(self._slots, self._inventory.slots)
            ),
            "Changed issued inventory or base identity",
        )
        _verify_inventory(self._inventory, self._access)
        _verify_final(selection, self._inventory, self._access, current)
        # The preceding live authority checks can call externally supplied verifiers.
        self._verify_lineage()
        if choices is not None:
            self._verify_choices(choices)

    def _verify_slot(self, slot):
        _require(self._workflow._session is self, "Unissued calibration session")
        fit = dict(self._slots)[slot]
        _require(
            self._inventory.evidence_json == self._inventory_json
            and self._workflow._selection.require_inventory_fit(self._inventory, slot, fit) is fit,
            "Changed issued base for slot",
        )
        return fit

    def _event(self, event, method, detail):
        prefix, _, status = event.partition("_")
        if prefix in ("map", "optimizer"):
            counts = self._ledger["maps" if prefix == "map" else "optimizers"]
            counts[status] += 1
            if prefix == "optimizer" and status == "started":
                counts["scheduled"] += 1
        self._ledger["events"].append(
            dict(
                stage=self._ledger["stage"],
                base=self._current,
                event=event,
                method=method,
                detail=asdict(detail)
                if is_dataclass(detail) and not isinstance(detail, type)
                else detail,
            )
        )

    def _resolve(self, window):
        self._operation, self._role = "resolve_role", window.role
        a = self._access
        role = resolve_role(a.source, a.cfg, a.target, window, a.readiness, self._run.identity)
        self._ledger["roles"].append(dict(stage=self._ledger["stage"], role=asdict(role.summary)))
        return role

    def _cohort(self, role):
        self._operation, self._role = "build_features", role.summary.role
        return build_cohort(role, self._access, self._access.contract, self._build)

    def _stage(self, stage, work, *, choices=None):
        _require(
            not self._terminal and not self._running,
            "Calibration session already failed or is running",
        )
        self._running = True
        self._ledger["stage"] = stage
        self._current = None
        self._operation, self._role = "verify_authority", None
        self._ledger["maps"]["scheduled"] += self._scheduled[stage]
        try:
            self._verify(choices)
            result = work()
            self._operation, self._role = "verify_issuance", None
            self._verify(choices)
            return result
        except BaseException as exc:
            self._terminal = True
            for name in ("maps", "optimizers"):
                counts = self._ledger[name]
                counts["failed"] += counts["started"] - counts["completed"] - counts["failed"]
                counts["skipped"] = counts["scheduled"] - counts["started"]
            self._ledger["failure"] = dict(
                stage=stage,
                base=self._current,
                role=self._role,
                operation=self._operation,
                error=type(exc).__name__,
            )
            raise
        finally:
            self._running = False

    def choose_maps(self) -> FrozenChoices:
        with self._lock:
            if self._receipt is not None:
                self._verify(self._receipt)
                return self._receipt
            self._receipt, self._choice_proof = self._stage("choice", self._choose)
            return self._receipt

    def _choose(self):
        roles = [self._resolve(window) for window in self._access.historical]
        for role, expected in zip(roles, self._support.roles, strict=True):
            s = role.summary
            self._operation, self._role = "verify_historical_support", s.role
            _require(
                s == expected and s.orgs >= 100 and min(s.n0, s.n1) >= 20,
                "Historical role differs from pre-fit support or lacks independent support",
            )
        early, check = [
            set(_row_keys(role.labels.loc[role.labels.label.notna()])) for role in roles
        ]
        _require(early.isdisjoint(check), "Historical calibration cohorts overlap")
        cohorts = [self._cohort(role) for role in roles]
        bases = {}
        for fid, fit in self._bases.items():
            self._current = fid
            rec = dict(stage="choice", base=fid, scored=[], selected=False)
            self._ledger["bases"].append(rec)
            data = []
            for cohort in cohorts:
                self._operation, self._role = "score_base", cohort.proof["role"]["role"]
                scored = _scored(fit, cohort)
                rec["scored"].append(cohort.proof["role"]["role_id"])
                data.append(scored)
            self._operation, self._role = "select_maps", None
            chosen = math.select_calibration_map(
                input_kind(fit.recipe), data[0][1], data[1][1], _observer=self._event
            )
            rec["selected"] = True
            self._numeric[fid] = chosen
            predictions = {}
            for role, (frame, rows) in zip(roles, data, strict=True):
                frame["calibrated_p"] = chosen.selected_map.apply(rows.values)
                self._frames[fid, role.summary.role] = frame.to_parquet(index=False)
                predictions[role.summary.role] = _visible_content(frame)
            bases[fid] = dict(
                slots=self._aliases[fid],
                recipe=asdict(fit.recipe.spec),
                choice=asdict(chosen),
                predictions=predictions,
                base_evidence=digest(fit.evidence),
                settings_origin=fit.evidence["settings_origin"],
                training_version=fit.evidence["training"]["version"],
                raw_unit=(
                    "exact_additive_points"
                    if fit.recipe.spec.family == "scorecard"
                    else "target_oriented_raw_rank"
                    if input_kind(fit.recipe) == "rank"
                    else "once_prior_corrected_natural_probability"
                ),
            )
            self._ledger["maps"]["reused"] += len(self._aliases[fid]) - 1
        record = dict(
            schema=1,
            run=self._run.identity,
            support=self._support.evidence_id,
            a_policy_id=self._support.a_policy_id,
            context=self._access.context,
            decisions=self._access.decisions,
            inventory=digest(self._inventory.summary()),
            roles=[c.proof for c in cohorts],
            bases=bases,
        )
        evidence_json, choice_id = canonical(record), digest(record)
        return FrozenChoices(evidence_json, choice_id), (choice_id, evidence_json)

    def refit(self, choices: FrozenChoices) -> CalibratedInventory:
        with self._lock:
            choice_id, evidence_json = self._verify_choices(choices)
            if self._result is not None:
                self._verify(choices)
                return self._result
            self._result = self._stage(
                "refit", lambda: self._refit(choice_id, evidence_json), choices=choices
            )
            return self._result

    def _refit(self, choice_id, evidence_json):
        evidence = json.loads(evidence_json)
        _require(
            set(self._numeric) == set(self._bases) == set(evidence["bases"])
            and all(
                canonical(asdict(selection)) == canonical(evidence["bases"][fid]["choice"])
                for fid, selection in self._numeric.items()
            ),
            "Changed or incomplete frozen numeric choices",
        )
        role = self._resolve(self._access.full)
        if not role.summary.n0 or not role.summary.n1:
            status = "insufficient_single_class" if role.summary.evaluable else "insufficient_empty"
            self._ledger["policy_status"] = status
            raise ValueError(status)
        cohort = self._cohort(role)
        states = {}
        for fid, fit in self._bases.items():
            self._current = fid
            rec = dict(stage="refit", base=fid, scored=[], policy=None)
            self._ledger["bases"].append(rec)
            self._operation, self._role = "score_base", role.summary.role
            frame, rows = _scored(fit, cohort)
            rec["scored"].append(role.summary.role_id)
            self._operation = "refit_map"
            mapping = math.refit_calibration_map(
                self._numeric[fid], rows, _observer=self._event
            ).final_map
            frame["calibrated_p"] = mapping.apply(rows.values)
            self._operation = "fit_policy"
            policy = math.fit_operating_policy(
                self._access.context["project"], math.CalibrationRows(frame.calibrated_p, frame.y)
            )
            rec["policy"] = policy.status
            _require(policy.status == "fitted", "Insufficient calibration operating policy")
            self._frames[fid, role.summary.role] = frame.to_parquet(index=False)
            states[fid] = dict(
                schema=1,
                choice_id=choice_id,
                base_id=fid,
                run_id=self._run.identity,
                support=self._support.evidence_id,
                a_policy_id=self._support.a_policy_id,
                context=self._access.context,
                decisions=self._access.decisions,
                inventory=evidence["inventory"],
                base=evidence["bases"][fid],
                historical=evidence["roles"],
                refit=cohort.proof,
                refit_predictions=_visible_content(frame),
                development_drift_origin=asdict(self._lineage_snapshot),
                map=json.loads(mapping.to_json()),
                policy=json.loads(policy.to_json()),
            )
            self._ledger["maps"]["reused"] += len(self._aliases[fid]) - 1
        return CalibratedInventory(self, states, self._frames.copy())
