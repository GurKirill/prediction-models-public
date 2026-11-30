"""Nested natural-recipe research fits on issued, time-versioned development blocks."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from functools import partial, wraps
import json
from math import floor
import resource
from statistics import median
import sys
from threading import RLock, get_ident
from time import perf_counter
from typing import Any, TypeVar, cast
import warnings
from weakref import ReferenceType, WeakValueDictionary, ref

import numpy as np
import optuna
from optuna.study import _optimize
import pandas as pd
from sklearn.metrics import log_loss

from ._research_origins import AllocationProof, KeyScope, StudyOrigin, scope_id
from ._research_driver import _guarded, _ordinary, _unregistered, _owner
from ._research_frames import legacy_data as _json_data
from ._research_capture import issued_cell, issued_matrix
from ._research_source import ResearchAuthorityError, ResearchSource, bound_source
from .config import Config
from .dataset import BlockRequest, DatasetBlock, DevelopmentDataset, _sha
from .metrics import evaluate_predictions
from .models import (
    CountMethod,
    Family,
    FittedRecipe,
    Mode,
    RecipeSpec,
    Stage,
    StopBlock,
    _lightgbm,
    _within_space,
    fit_recipe,
    load_manifest,
    suggest_parameters,
)
from .policy import LOG_LOSS_EPSILON, Policy, Project
from .preprocessing import FeatureContract
from .sampling import Treatment
from .research_freeze import ResearchFreeze, canonical, digest, verify_freeze

from ._selection_design import _FIXED, _TUNED, selection_design

_OBJECTIVE = "mean across legs of unweighted natural row-mean binary log loss"
_NUMERICAL = (FloatingPointError, np.linalg.LinAlgError)


# LightGBM registers a process-wide logger and sends native lines through its info method.
_LOGGER_LOCK = RLock()


@contextmanager
def _capture_boost_warnings(family: Family, counts: Counter[str]) -> Iterator[None]:
    if family != "lightgbm":
        yield
        return
    lgb = _lightgbm()
    with _LOGGER_LOCK:
        # register_logger exposes setters only. Preserve custom method names as well as the object.
        basic = lgb.basic
        previous = basic._LOGGER
        info_name, warning_name = basic._INFO_METHOD_NAME, basic._WARNING_METHOD_NAME
        owner = get_ident()

        class FitLogger:
            def info(self, message: str) -> None:
                if (
                    message.startswith("[LightGBM] [Warning]")
                    and get_ident() == owner
                    and basic._LOGGER is self
                ):
                    counts[message] += 1
                getattr(previous, info_name)(message)

            def warning(self, message: str) -> None:
                if get_ident() == owner and basic._LOGGER is self:
                    counts[message] += 1
                getattr(previous, warning_name)(message)

        lgb.register_logger(FitLogger())
        try:
            yield
        finally:
            lgb.register_logger(previous, info_name, warning_name)


class TrainingFailure(RuntimeError):
    def __init__(self, message: str, evidence: dict):
        super().__init__(message)
        self.evidence = evidence


class _InvalidTrial(Exception):
    """Numerical fit/score failure with structured evidence retained for each leg."""


def winning_tree_count(counts: list[int]) -> int:
    if not counts or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Missing successful winning-leg tree count")
    return max(1, floor(median(counts) + 0.5))


def _counts(n: int) -> dict[str, int]:
    return {"scheduled": n, "started": 0, "completed": 0, "failed": 0, "reused": 0}


def block_provenance(block: DatasetBlock) -> dict:
    """Expand the retained physical allocation and its original scoped PIT/label evidence."""
    return _json_data(
        {
            "request": asdict(block.request),
            "version": block.version,
            "counts": block.counts,
            "label_definition": block.label_definition,
            "read_scope": block.read_scope,
            "label_reads": [asdict(r) for r in block.label_reads],
            "feature_reads": [asdict(r) for r in block.feature_reads],
        }
    )


@dataclass
class _Batch:
    physical: DatasetBlock
    view: DatasetBlock
    x: pd.DataFrame
    y: pd.Series
    keys: pd.DataFrame
    info: dict

    @classmethod
    def from_block(cls, block: DatasetBlock, parent: BlockRequest) -> _Batch:
        req = block.request
        counts = block.counts
        full_holdout = req.mode == "full" and req.role in {"stop", "objective", "outer_validation"}
        min_class, min_orgs = (20, 100) if full_holdout else (2, 0)
        if (
            not parent.row_start <= req.row_start < req.row_end <= parent.row_end
            or counts["orgs"] < min_orgs
            or min(counts["neg"], counts["pos"]) < min_class
        ):
            raise TrainingFailure(
                "Insufficient or out-of-parent development allocation",
                {
                    "request": req.identity,
                    "role": req.role,
                    "fold": req.fold,
                    "leg": req.leg,
                    "counts": counts,
                    "min_orgs": min_orgs,
                    "min_class": min_class,
                    "row_start": req.row_start.isoformat(),
                    "row_end": req.row_end.isoformat(),
                },
            )
        view = block.take_evaluable()
        return cls(block, view, view.x, view.y, view.keys, cls.allocation_info(block, view))

    @staticmethod
    def allocation_info(block: DatasetBlock, view: DatasetBlock) -> dict:
        req = block.request
        return {
            "request": req.identity,
            "parent": req.parent,
            "role": req.role,
            "fold": req.fold,
            "leg": req.leg,
            "purpose": req.purpose,
            "dataset": req.dataset_identity,
            "config": req.config_digest,
            "protocol": req.protocol_digest,
            "registry": req.registry_digest,
            "target": asdict(req.target),
            "source": dict(req.source.tables),
            "label_as_of": req.label_as_of.isoformat(),
            "row_start": req.row_start.isoformat(),
            "row_end": req.row_end.isoformat(),
            "assigned_hash": req.keys_hash,
            "evaluable_hash": view.assigned_hash,
            "physical_version": block.version,
            "version": view.version,
            "counts": block.counts,
            "read_scope": block.read_scope,
        }


class _OriginInputs:
    """One export batch. Revalidate live identity even on an already expanded proof."""

    def __init__(self, dataset: DevelopmentDataset):
        self.dataset = dataset
        self.allocations: dict[str, AllocationProof] = {}
        self.proof_ids: dict[str, str] = {}
        self.keys: dict[str, KeyScope] = {}
        self.infos: dict[str, dict] = {}

    def require(self, req: BlockRequest, expected: DatasetBlock | None = None) -> AllocationProof:
        block = self.dataset._require_resolved(req, expected_block=expected)
        if req.identity in self.allocations:
            return self.allocations[req.identity]
        if req.fold is None or req.purpose != "selection":
            raise ResearchAuthorityError("Research origin outside ordinary outer selection")
        block._verify_resolution()
        view = block.take_evaluable()
        for b in (block, view):
            self.keys.setdefault(b.assigned_hash, KeyScope(b.assigned_hash, b.row_keys))
        provenance = block_provenance(block)
        meta = block.metadata
        ready = tuple(meta.label_available_at.map(pd.Timestamp.isoformat))
        reasons = tuple(meta.reason)
        proof = AllocationProof(
            req.identity,
            block.version,
            view.version,
            block.assigned_hash,
            view.assigned_hash,
            canonical(provenance),
            req.parent,
            req.purpose,
            req.row_start.isoformat(),
            req.row_end.isoformat(),
            req.membership_hash,
            ready,
            reasons,
            tuple(sorted(block.counts.items())),
            tuple(sorted(view.counts.items())),
            req.role,
            req.fold,
            req.leg,
            req.label_as_of.isoformat(),
        )
        self.allocations[req.identity] = proof
        self.proof_ids[req.identity] = proof.proof_id
        self.infos[req.identity] = _Batch.allocation_info(block, view)
        return proof


@dataclass
class _TreatmentJournal:
    operation_id: str
    events: list[dict] = field(default_factory=list)
    accepted: dict[str, str] = field(default_factory=dict)

    def add(self, event: str, **facts) -> None:
        self.events.append({"event": event, **facts})

    def physical_return(self, dispatch: str, block: DatasetBlock) -> None:
        # The resolver returned even if this object's metadata cannot be read.
        receipt = {"event": "physical_return", "dispatch_id": dispatch}
        self.events.append(receipt)
        field = "assigned_keys_id"
        try:
            keys = block.assigned_hash
            _sha(keys)
            receipt[field] = keys
            field = "physical_version"
            version = block.version
            _sha(version)
            receipt[field] = version
        except ResearchAuthorityError:
            raise
        except Exception as exc:
            raise ResearchAuthorityError(
                "Invalid physical return receipt",
                evidence={
                    "dispatch_id": dispatch,
                    "receipt_field": field,
                    "receipt_error_type": type(exc).__name__,
                },
            ) from exc

    def dispatch(self, req: BlockRequest) -> str:
        did = scope_id("dispatch", [self.operation_id, len(self.events), req.identity])
        self.add("dispatch", dispatch_id=did, request_id=req.identity, leg=req.leg, role=req.role)
        return did


def _objective_loss(recipe: FittedRecipe, held: _Batch) -> float:
    p = np.asarray(recipe.predict_proba(held.x), dtype=float)
    if p.shape != (len(held.y),):
        raise ValueError("Invalid objective prediction shape")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise FloatingPointError("Invalid natural objective probabilities")
    loss = log_loss(
        held.y.to_numpy(dtype=int),
        np.clip(p, LOG_LOSS_EPSILON, 1 - LOG_LOSS_EPSILON),
        labels=[0, 1],
    )
    if not np.isfinite(loss):
        raise FloatingPointError("Nonfinite objective log loss")
    return float(loss)


@dataclass(frozen=True)
class FitResult:
    recipe: FittedRecipe
    identity: str
    evidence: dict
    training_block: DatasetBlock


@dataclass(frozen=True)
class TreatmentFit:
    """A fixed-settings parent fit plus immutable evidence for both ratio paths."""

    fit: FitResult
    release_eligible: bool
    evidence_json: str

    def summary(self) -> dict:
        return json.loads(self.evidence_json)


@dataclass(frozen=True)
class _Settings:
    params_json: str
    fixed_count: int | None
    max_authority: pd.Timestamp
    freeze: str
    family: Family
    parent: BlockRequest
    winner: int
    manifest_json: str


@dataclass
class ParentStudy:
    parent: BlockRequest
    family: Family
    freeze: str
    trials: list[dict]
    counts: dict[str, int]
    blocks: dict[str, DatasetBlock]
    allocations: dict[str, dict]
    winner: int | None = None
    fixed_count: int | None = None

    def summary(self) -> dict:
        return {
            "family": self.family,
            "parent": self.parent.identity,
            "fold": self.parent.fold,
            "purpose": self.parent.purpose,
            "budget": self.parent.trial_budget,
            "freeze": self.freeze,
            "data_seed": self.trials[0]["data_seed"] if self.trials else None,
            "training_seed": 19,
            "objective": _OBJECTIVE,
            "winner": self.winner,
            "fixed_count": self.fixed_count,
            "counts": self.counts,
            "trials": self.trials,
            "allocations": self.allocations,
        }


@dataclass
class OuterCell:
    family: Family
    branch: str
    fold: int
    fit: FitResult
    evaluation_block: DatasetBlock
    evaluation: dict
    rows: pd.DataFrame
    metrics: dict


@dataclass
class MainResult:
    counts: dict[str, int]
    studies: list[ParentStudy] = field(default_factory=list)
    cells: list[OuterCell] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "counts": self.counts,
            "studies": [s.summary() for s in self.studies],
            "cells": [
                {
                    "family": c.family,
                    "branch": c.branch,
                    "fold": c.fold,
                    "fit": c.fit.evidence,
                    "evaluation_request": c.evaluation_block.request.identity,
                    "evaluation": c.evaluation,
                    "metrics": c.metrics,
                    "rows": _json_data(c.rows.to_dict(orient="records")),
                }
                for c in self.cells
            ],
        }


@dataclass
class ResourceProfile:
    study: ParentStudy
    elapsed_seconds: float
    peak_rss_bytes: int

    def summary(self) -> dict:
        return {
            "study": self.study.summary(),
            "elapsed_seconds": self.elapsed_seconds,
            "peak_rss_bytes": self.peak_rss_bytes,
            "rss_scope": "process lifetime high-water mark",
            "recipe_seconds": sum(
                leg["fit"]["elapsed_seconds"]
                for trial in self.study.trials
                for leg in trial["legs"]
            ),
            "fit_verification_seconds": sum(
                leg["fit"]["verification_seconds"]
                for trial in self.study.trials
                for leg in trial["legs"]
            ),
        }


def _active_operation(method):
    """Freeze evidence once, after nested finally blocks and all operation-level counters."""

    @wraps(method)
    def guarded(self, *args, **kwargs):
        engine = getattr(self, "_engine", self)
        if engine._terminal is not None:
            raise engine._terminal
        owner = _owner(engine)
        if owner is not None:
            owner.check()
            if engine is not owner.engine:
                owner.deny()
        before = engine.attempted_fits, engine._completed, engine._failed_fits
        engine._depth += 1
        try:
            return method(self, *args, **kwargs)
        except ResearchAuthorityError as exc:
            if engine._depth != 1:
                if "fold" in kwargs and "fold" not in exc.evidence:
                    raise exc.context(
                        fold=kwargs["fold"], failed_operation=method.__name__
                    ) from exc
                raise
            details = dict(
                operation=method.__name__,
                attempted_fits=engine.attempted_fits,
                physical_counts=dict(
                    started=engine.attempted_fits,
                    completed=engine._completed,
                    failed=engine._failed_fits,
                ),
            )
            if "fold" in kwargs and "fold" not in exc.evidence:
                details["fold"] = kwargs["fold"]
            details["operation_counts"] = dict(
                started=engine.attempted_fits - before[0],
                completed=engine._completed - before[1],
                failed=engine._failed_fits - before[2],
            )
            engine._terminal = exc.context(**details)
            if owner is not None:
                owner.failure = engine._terminal
            raise engine._terminal from exc
        finally:
            engine._depth -= 1

    return guarded


@dataclass(frozen=True, slots=True)
class _MechanicsBinding:
    """Uninstrumented construction still requires an operation-time verifier."""

    dataset: DevelopmentDataset
    receipt: ResearchFreeze
    source: None = None


@dataclass(frozen=True, slots=True)
class _NativeBinding:
    source: ResearchSource
    dataset: DevelopmentDataset
    receipt: ResearchFreeze
    receipt_json: str


_IssuedObject = TypeVar("_IssuedObject", MainResult, ParentStudy)


class NestedEngine:
    def __init__(
        self,
        dataset: DevelopmentDataset,
        config: Config,
        contract: FeatureContract,
        freeze: ResearchFreeze,
        *,
        source: ResearchSource | None = None,
        _construction=None,
    ):
        owner = _owner(dataset)
        if owner is not None:
            owner.consume_construction("engine", _construction)
        self._source = bound_source(contract.project, source)
        self._native_binding: _NativeBinding | _MechanicsBinding
        if self._source is None:
            self._native_binding = _MechanicsBinding(dataset, freeze)
        else:
            if type(freeze) is not ResearchFreeze or type(freeze.json) is not str:
                raise ResearchAuthorityError("Native engine requires a research receipt")
            self._native_binding = _NativeBinding(self._source, dataset, freeze, freeze.json)
        # Allocation identities exist before label resolution, including all nested parents.
        self._allocations = dataset._issued.copy()
        self._terminal: ResearchAuthorityError | None = None
        self._depth = self._completed = self._failed_fits = 0
        self._verified: tuple[str, int, str] | None = None
        self.dataset, self.config, self.contract, self.freeze = dataset, config, contract, freeze
        self._fits: WeakValueDictionary[int, FitResult] = WeakValueDictionary()
        self._matrices: dict[int, tuple[ReferenceType[MainResult], str, tuple[str, str]]] = {}
        self._attempted_fits = 0
        self._issued: dict[int, tuple[ReferenceType[ParentStudy], _Settings, str]] = {}

    def _issued_ref(self, obj: _IssuedObject) -> ReferenceType[_IssuedObject]:
        key, owner = id(obj), ref(self)

        def cleanup(dying: ReferenceType) -> None:
            engine = owner()
            if engine is not None:
                for registry in (engine._issued, engine._matrices):
                    slot = registry.get(key)
                    if slot is not None and slot[0] is dying:
                        del registry[key]

        return ref(obj, cleanup)

    @_active_operation
    def _authority(self, purpose: str, seed: int) -> str:
        if self._terminal is not None:
            raise self._terminal
        try:
            binding = getattr(self, "_native_binding", None)
            if type(binding) is not _NativeBinding and type(binding) is not _MechanicsBinding:
                raise ResearchAuthorityError("Engine construction binding is missing or invalid")
            if (
                getattr(self, "_source", None) is not binding.source
                or getattr(self, "dataset", None) is not binding.dataset
            ):
                raise ResearchAuthorityError("Active engine source or dataset binding changed")
            if getattr(self, "freeze", None) is not binding.receipt or (
                isinstance(binding, _NativeBinding)
                and getattr(binding.receipt, "json", None) != binding.receipt_json
            ):
                raise ResearchAuthorityError("Active engine receipt container changed")
            # Recheck even when _fit already holds a resolved batch from an earlier trial.
            for key, issued in self._allocations.items():
                if self.dataset._issued.get(key) is not issued:
                    raise self._lost_allocation(issued)
            self.dataset.verify_bindings(self.config, self.contract)
            identity = verify_freeze(
                binding.receipt,
                self.dataset,
                self.config,
                self.contract,
                training_seed=seed,
                purpose=purpose,
                source=binding.source,
            )
        except ResearchAuthorityError:
            raise
        except ValueError as exc:
            raise ResearchAuthorityError(str(exc)) from exc
        self._verified = (purpose, seed, identity)
        return identity

    @staticmethod
    def _lost_allocation(issued: BlockRequest) -> ResearchAuthorityError:
        return ResearchAuthorityError(
            "Engine's issued development allocation disappeared or changed",
            evidence={
                "role": issued.role,
                "fold": issued.fold,
                "leg": issued.leg,
                "purpose": issued.purpose,
                "allocation": issued.identity,
            },
        )

    @_active_operation
    def _request(
        self,
        role: str,
        *,
        fold: int | None = None,
        leg: int | None = None,
        purpose: str = "selection",
    ) -> BlockRequest:
        if (fold is not None and type(fold) is not int) or (
            leg is not None and type(leg) is not int
        ):
            raise ValueError("Invalid nominal fold or leg")
        issued = self._allocations.get((role, fold, leg, purpose))
        if issued is None:
            raise ValueError("No such development allocation")
        try:
            current = self.dataset.request(role, fold=fold, leg=leg, purpose=purpose)
        except (KeyError, ValueError) as exc:
            raise self._lost_allocation(issued) from exc
        if current is not issued:
            raise self._lost_allocation(issued)
        return issued

    def _parent(self, fold: int | None, purpose: str) -> BlockRequest:
        role = "outer_train" if fold is not None else "final_dev"
        return self._request(role, fold=fold, purpose=purpose)

    @_guarded
    def _read(
        self,
        request: BlockRequest,
        parent: BlockRequest,
        journal: _TreatmentJournal | None = None,
        *,
        _child=_ordinary,
    ) -> _Batch:
        if self._verified is None:
            raise ResearchAuthorityError("Dataset read before authorization")
        purpose, seed, identity = self._verified
        try:
            if self._authority(purpose, seed) != identity:
                raise ResearchAuthorityError("Research authority changed before label resolution")
        except ResearchAuthorityError as exc:
            raise exc.context(role=request.role, fold=request.fold, leg=request.leg) from exc
        dataset = self.dataset
        dispatch = journal.dispatch(request) if journal else ""
        block = _child(dataset, "resolve", request)
        try:
            if journal:
                journal.physical_return(dispatch, block)
            view, features, metadata = dataset._numerical_inputs(request, block)
            original_info = _Batch.allocation_info(block, view)
            batch = _Batch.from_block(block, parent)
            if (
                batch.physical is not block
                or batch.view.request is not request
                or batch.view.version != view.version
                or not batch.view.metadata.equals(metadata)
                or not batch.x.equals(features)
                or not batch.y.equals(metadata["label"])
                or not batch.keys.equals(metadata[["org_id", "cutoff_ts"]])
                or batch.x.attrs.get("row_keys") != view.row_keys
                or batch.y.attrs.get("row_keys") != view.row_keys
                or canonical(batch.info) != canonical(original_info)
            ):
                raise ResearchAuthorityError(
                    "Returned batch differs from its original numerical inputs"
                )
            if journal:
                journal.add(
                    "batch_accepted",
                    dispatch_id=dispatch,
                    evaluable_version=original_info["version"],
                    evaluable_keys_id=original_info["evaluable_hash"],
                )
                journal.accepted[request.identity] = dispatch
        except (ResearchAuthorityError, TrainingFailure):
            raise
        except Exception as exc:
            raise ResearchAuthorityError("Invalid returned allocation or numerical batch") from exc
        return batch

    @_guarded
    @_active_operation
    def _fit(
        self,
        spec: RecipeSpec,
        batch: _Batch,
        stop: _Batch | None,
        freeze: str,
        evidence: dict,
        counts: dict[str, int],
        journal: _TreatmentJournal | None = None,
        *,
        _child=_ordinary,
    ) -> FitResult:
        verify_start = perf_counter()
        purpose = batch.physical.request.purpose
        try:
            if self._authority(purpose, spec.training_seed) != freeze:
                raise ResearchAuthorityError("Research authority changed during the operation")
        except ResearchAuthorityError as exc:
            raise exc.context(
                fold=batch.physical.request.fold,
                leg=evidence.get("leg"),
                trial=evidence.get("trial"),
                counts=counts,
            ) from exc
        evidence["verification_seconds"] = perf_counter() - verify_start
        start = perf_counter()
        stop_block = StopBlock(stop.x, stop.y, stop.keys) if stop else None
        evidence.update(
            spec=asdict(spec),
            training=batch.info,
            stop=stop.info if stop else None,
            freeze=freeze,
            error=None,
        )
        evidence["attempt_id"] = digest(
            [
                freeze,
                asdict(spec),
                batch.info["request"],
                evidence.get("trial"),
                evidence.get("leg"),
                evidence.get("settings_origin"),
            ]
        )
        native_warnings: Counter[str] = Counter()
        owner = _owner(self)
        req = batch.physical.request
        coordinates = dict(
            phase=(
                "screen"
                if evidence.get("settings_origin", {}).get("kind") == "manifest_default"
                else "confirmation"
            )
            if journal
            else "main",
            parent=self._parent(req.fold, req.purpose).identity if owner else req.parent,
            fold=req.fold,
            family=spec.family,
            branch=f"{spec.stage}.{spec.treatment}",
            trial_or_ratio=(spec.ratio if journal else evidence.get("trial")),
            leg=evidence.get("leg"),
            role=req.role,
        )
        attempt = owner.start_unit("backend", coordinates) if owner else None
        error: Exception | None = None
        counts["started"] += 1
        self._attempted_fits += 1
        if journal:
            journal.add(
                "fit_started",
                attempt_id=evidence["attempt_id"],
                stage=spec.stage,
                ratio=spec.ratio,
                leg=evidence.get("leg"),
            )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with _capture_boost_warnings(spec.family, native_warnings):
                    recipe = fit_recipe(
                        spec, batch.x, batch.y, batch.keys, self.contract, stopping=stop_block
                    )
            except Exception as exc:
                evidence["error"] = f"{type(exc).__name__}: {exc}"
                self._failed_fits += 1
                counts["failed"] += 1
                if journal:
                    journal.add(
                        "fit_failed", attempt_id=evidence["attempt_id"], error=evidence["error"]
                    )
                error = exc
            finally:
                evidence.update(
                    elapsed_seconds=perf_counter() - start,
                    warnings=[f"{w.category.__name__}: {w.message}" for w in caught]
                    + list(native_warnings),
                    native_warning_counts=dict(native_warnings),
                )

        if error is not None:
            if owner is not None:
                owner.end_unit(attempt, coordinates, error)
            raise error
        self._completed += 1
        counts["completed"] += 1
        try:
            identity = digest(
                [
                    freeze,
                    asdict(spec),
                    batch.info["version"],
                    stop.info["version"] if stop else None,
                    recipe.audit,
                ]
            )
            recipe_id = digest(
                [asdict(spec), recipe.audit["manifest_hash"], recipe.audit["contract_hash"]]
            )
            evidence.update(identity=identity, recipe_identity=recipe_id, audit=recipe.audit)
            if journal:
                journal.add("fit_completed", attempt_id=evidence["attempt_id"], identity=identity)
        finally:
            if owner is not None:
                owner.end_unit(attempt, coordinates, None)
        return FitResult(recipe, identity, evidence, batch.physical)

    def _spec(
        self,
        family: Family,
        stage: Stage,
        seed: int,
        params: dict,
        count: int | None,
        method: CountMethod = "fixed",
    ) -> RecipeSpec:
        return RecipeSpec(
            self.contract.project,
            self.contract.registry_digest,
            family,
            self.config.seed,
            seed,
            cast(Mode, self.config.mode),
            stage,
            method,
            count,
            params,
        )

    @partial(
        _guarded,
        callback_path=(
            _optimize._run_trial.__code__,
            _optimize._optimize_sequential.__code__,
            _optimize._optimize.__code__,
            optuna.Study.optimize.__code__,
        ),
    )
    def _study(
        self, family: Family, parent: BlockRequest, freeze: str, *, _child=_ordinary
    ) -> ParentStudy:
        profile = parent.purpose == "resource_profile"
        if family not in _TUNED[self.contract.project] or (profile and family != "lightgbm"):
            raise ValueError("Only registered tunable families have a study")
        manifest = load_manifest()
        budget = 40 if profile else manifest["budgets"][self.config.mode]
        if parent.trial_budget != budget:
            raise ValueError("Issued and registered trial budgets differ")
        early = family == "lightgbm" and self.config.mode == "full"
        legs: list[tuple[_Batch, _Batch | None, _Batch]] = []
        blocks: dict[str, DatasetBlock] = {}
        allocations: dict[str, dict] = {}

        def read(role: str, leg: int) -> _Batch:
            req = self._request(role, fold=parent.fold, leg=leg, purpose=parent.purpose)
            bound = (
                self._request("inner_train", fold=parent.fold, leg=leg, purpose=parent.purpose)
                if role in {"optimizer", "stop"}
                else parent
            )
            batch = _child(self, "_read", req, bound)
            blocks[req.identity] = batch.physical
            allocations[req.identity] = batch.info
            return batch

        assert self.config.inner_folds is not None
        for leg in range(self.config.inner_folds):
            optimizer = read("optimizer" if early else "inner_train", leg)
            stop = read("stop", leg) if early else None
            legs.append((optimizer, stop, read("objective", leg)))
        report = ParentStudy(
            parent, family, freeze, [], _counts(budget * len(legs)), blocks, allocations
        )
        stage: Stage = "resource_profile" if profile else "inner_search"
        method: CountMethod = (
            "early_stopping" if early else "candidate" if family == "lightgbm" else "fixed"
        )
        sampler = optuna.samplers.TPESampler(seed=19)
        study = optuna.create_study(
            direction="minimize", sampler=sampler, pruner=optuna.pruners.NopPruner()
        )

        trial_active = False

        def objective(trial: optuna.Trial) -> float:
            nonlocal trial_active
            if owner is not None:
                owner.check()
                if trial_active or trial.number != len(report.trials) or trial.number >= budget:
                    raise ResearchAuthorityError("Unexpected optimizer trial entry")
            trial_active = True
            started = perf_counter()
            log: dict[str, Any] = {
                "number": trial.number,
                "state": "RUNNING",
                "params": {},
                "loss": None,
                "legs": [],
                "freeze": freeze,
                "data_seed": self.config.seed,
                "error": None,
            }
            report.trials.append(log)
            try:
                params = suggest_parameters(trial, family, cast(Mode, self.config.mode))
                count = params.pop("fixed_count", None)
                log.update(params=params.copy(), fixed_count=count)
                spec = self._spec(family, stage, 19, params, count, method)
                for i, (train, stop, held) in enumerate(legs):
                    record: dict[str, Any] = {
                        "leg": i,
                        "fit": {"trial": trial.number, "leg": i},
                        "objective": held.info,
                        "warnings": [],
                        "loss": None,
                        "error": None,
                    }
                    log["legs"].append(record)
                    try:
                        fitted = _child(
                            self, "_fit", spec, train, stop, freeze, record["fit"], report.counts
                        )
                        with warnings.catch_warnings(record=True) as scoring_warnings:
                            warnings.simplefilter("always")
                            try:
                                record["loss"] = _objective_loss(fitted.recipe, held)
                            finally:
                                record["warnings"] = [
                                    f"{w.category.__name__}: {w.message}" for w in scoring_warnings
                                ]
                    except ResearchAuthorityError:
                        raise
                    except _NUMERICAL as exc:
                        record["error"] = f"{type(exc).__name__}: {exc}"
                if any(r["loss"] is None for r in log["legs"]):
                    raise _InvalidTrial("One or more required legs failed")
                value = float(np.mean([r["loss"] for r in log["legs"]]))
                log.update(state="COMPLETE", loss=value)
                return value
            except Exception as exc:
                log.update(state="FAIL", error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                trial_active = False
                log["elapsed_seconds"] = perf_counter() - started

        owner = _owner(self)
        coordinates = dict(
            phase="main",
            parent=parent.identity,
            fold=parent.fold,
            family=family,
            branch="study",
            trial_or_ratio=None,
            leg=None,
            role=parent.role,
        )
        optimizer_error: Exception | None = None
        try:
            attempt = owner.start_unit("optimizer", coordinates) if owner else None
            try:
                study.optimize(objective, n_trials=budget, n_jobs=1, catch=(_InvalidTrial,))
            except Exception as exc:
                optimizer_error = exc
            if owner is not None:
                owner.end_unit(attempt, coordinates, optimizer_error)
            if optimizer_error is not None:
                raise optimizer_error
        except ResearchAuthorityError as exc:
            raise exc.context(study=report.summary(), counts=report.counts) from exc
        except Exception as exc:
            raise TrainingFailure(
                f"Study aborted: {type(exc).__name__}: {exc}", report.summary()
            ) from exc
        valid = [t for t in report.trials if t["state"] == "COMPLETE"]
        if not valid:
            raise TrainingFailure("No valid trial in the fixed study budget", report.summary())
        best = min(valid, key=lambda t: (t["loss"], t["number"]))
        count = (
            winning_tree_count([r["fit"]["audit"]["best_iteration"] for r in best["legs"]])
            if early
            else best["fixed_count"]
        )
        report.winner, report.fixed_count = best["number"], count
        if not profile:
            settings = _Settings(
                canonical(best["params"]),
                count,
                max(b.request.label_as_of for b in blocks.values()),
                freeze,
                family,
                parent,
                best["number"],
                canonical(manifest),
            )
            self._issued[id(report)] = (
                self._issued_ref(report),
                settings,
                scope_id("study-report", report.summary()),
            )
        return report

    @_unregistered
    @_active_operation
    def tune_parent(self, family: Family, *, fold: int | None = None) -> ParentStudy:
        freeze = self._authority("selection", 19)
        return self._study(family, self._parent(fold, "selection"), freeze)

    def _settings(
        self, study: ParentStudy, family: Family, parent: BlockRequest, source: NestedEngine
    ) -> _Settings:
        issued = source._issued.get(id(study))
        if issued is None or issued[0]() is not study:
            raise ValueError("Study was not issued for ordinary selection by its source engine")
        s = issued[1]
        p = s.parent
        if (
            study.parent is not p
            or study.freeze != s.freeze
            or study.family != s.family
            or p is not source._parent(p.fold, "selection")
        ):
            raise ResearchAuthorityError("Issued study parent or freeze binding changed")
        if (
            s.family != family
            or p is not source._parent(parent.fold, "selection")
            or p.fold != parent.fold
            or p.mode != parent.mode
            or p.target.project != parent.target.project
            or source.config.world != self.config.world
            or source.config.seed != self.config.seed
            or p.protocol_digest != parent.protocol_digest
            or p.source != parent.source
            or p.row_start != parent.row_start
            or p.row_end != parent.row_end
            or s.max_authority > parent.label_as_of
        ):
            raise ValueError(
                "Settings origin exceeds or differs from the destination parent authority"
            )
        return s

    @_active_operation
    def _export_study_origin(
        self,
        study: ParentStudy,
        *,
        family: Family,
        parent: BlockRequest,
        _inputs: _OriginInputs | None = None,
    ) -> StudyOrigin:
        if _inputs is None:
            self._authority("selection", 19)
        settings = self._settings(study, family, parent, self)
        if (
            parent is not settings.parent
            or parent.fold is None
            or parent.purpose != "selection"
            or self._verified != ("selection", 19, settings.freeze)
        ):
            raise ResearchAuthorityError("Study is outside the verified outer schedule")
        signature = self._issued[id(study)][2]
        manifest = json.loads(settings.manifest_json)
        budget = manifest["budgets"][self.config.mode]
        legs = self.config.inner_folds
        assert legs is not None
        if (
            scope_id("study-report", study.summary()) != signature
            or parent.trial_budget != budget
            or tuple(t["number"] for t in study.trials) != tuple(range(budget))
        ):
            raise ResearchAuthorityError("Completed study report, trial order or budget changed")
        inputs = _inputs or _OriginInputs(self.dataset)
        early = family == "lightgbm" and self.config.mode == "full"
        roles = ("optimizer", "stop", "objective") if early else ("inner_train", "objective")
        allocated = []
        for leg in range(legs):
            for role in roles:
                req = self._request(role, fold=parent.fold, leg=leg)
                bound = (
                    self._request("inner_train", fold=parent.fold, leg=leg)
                    if role in ("optimizer", "stop")
                    else parent
                )
                if (
                    req.parent != bound.identity
                    or req.identity not in study.blocks
                    or study.blocks[req.identity] is None
                ):
                    raise ResearchAuthorityError(
                        "Study allocation hierarchy or retained block changed"
                    )
                inputs.require(req, study.blocks[req.identity])
                if inputs.infos[req.identity] != study.allocations.get(req.identity):
                    raise ResearchAuthorityError(
                        "Study allocation report differs from physical input"
                    )
                allocated.append(req)
        ids = tuple(req.identity for req in allocated)
        if set(ids) != study.blocks.keys() or set(ids) != study.allocations.keys():
            raise ResearchAuthorityError("Unexpected study allocation")
        max_authority = max(req.label_as_of for req in allocated)
        search = manifest["families"][family]["search"]
        actual_counts = _counts(budget * legs)
        count_method: CountMethod = (
            "early_stopping" if early else "candidate" if family == "lightgbm" else "fixed"
        )
        for trial in study.trials:
            params, count = trial["params"], trial["fixed_count"]
            lower_boost = family == "lightgbm" and not early
            if (
                params.keys() != search.keys()
                or any(
                    not _within_space(value, search[name])
                    or (search[name]["kind"] != "categorical" and type(value) is not float)
                    for name, value in params.items()
                )
                or (
                    lower_boost
                    and (
                        type(count) is not int
                        or count not in manifest["boosting"]["candidates"][self.config.mode]
                    )
                )
                or (not lower_boost and count is not None)
                or len(trial["legs"]) != legs
            ):
                raise ResearchAuthorityError(
                    "Study trial has an unregistered typed parameter or leg"
                )
            spec = self._spec(family, "inner_search", 19, params, count, count_method)
            expected_spec = canonical(asdict(spec))
            for i, record in enumerate(trial["legs"]):
                chunk = allocated[i * len(roles) : (i + 1) * len(roles)]
                fit = record["fit"]
                actual_counts["started"] += int("attempt_id" in fit)
                actual_counts["completed"] += int("identity" in fit)
                actual_counts["failed"] += int(fit["error"] is not None)
                if (
                    canonical(fit["spec"]) != expected_spec
                    or fit["freeze"] != settings.freeze
                    or record["leg"] != i
                    or fit["leg"] != i
                    or fit["trial"] != trial["number"]
                    or fit["training"] != inputs.infos[chunk[0].identity]
                    or fit["stop"] != (inputs.infos[chunk[1].identity] if early else None)
                    or record["objective"] != inputs.infos[chunk[-1].identity]
                ):
                    raise ResearchAuthorityError("Trial leg refers to a different allocation")
            losses = [r["loss"] for r in trial["legs"]]
            complete = all(loss is not None and np.isfinite(loss) for loss in losses)
            if trial["state"] != ("COMPLETE" if complete else "FAIL") or trial["loss"] != (
                float(np.mean(losses)) if complete else None
            ):
                raise ResearchAuthorityError("Trial outcome differs from its actual scored legs")
        if canonical(actual_counts) != canonical(study.counts):
            raise ResearchAuthorityError("Study totals differ from actual physical attempts")
        best = min(
            (t for t in study.trials if t["state"] == "COMPLETE"),
            key=lambda t: (t["loss"], t["number"]),
        )
        fixed = (
            winning_tree_count([r["fit"]["audit"]["best_iteration"] for r in best["legs"]])
            if early
            else best["fixed_count"]
        )
        if (
            canonical(best["params"]) != settings.params_json
            or best["number"] != settings.winner
            or fixed != settings.fixed_count
            or max_authority != settings.max_authority
            or max_authority > parent.label_as_of
        ):
            raise ResearchAuthorityError("Numerical settings do not match the issued winner")
        return StudyOrigin(
            family,
            parent.identity,
            settings.winner,
            settings.params_json,
            settings.fixed_count,
            max_authority.isoformat(),
            tuple(inputs.proof_ids[rid] for rid in ids),
            signature,
        )

    def _fixed_parameters(
        self, family: Family, settings: _Settings | None
    ) -> tuple[dict, int | None, dict]:
        manifest = load_manifest()
        if family not in (*_FIXED[self.contract.project], *_TUNED[self.contract.project]):
            raise ValueError("Family unavailable for this project")
        if settings is None:
            params = manifest["families"][family]["defaults"].copy()
            count = manifest["boosting"]["default_count"] if family == "lightgbm" else None
            origin: dict[str, Any] = {"kind": "manifest_default", "max_label_as_of": None}
        else:
            params, count = json.loads(settings.params_json), settings.fixed_count
            origin = {
                "kind": "winning_trial",
                "parent": settings.parent.identity,
                "number": settings.winner,
                "freeze": settings.freeze,
                "max_label_as_of": settings.max_authority.isoformat(),
            }
        return params, count, origin

    @_guarded
    def _parent_fit(
        self,
        family: Family,
        parent: BlockRequest,
        batch: _Batch,
        seed: int,
        freeze: str,
        settings: _Settings | None,
        counts: dict[str, int],
        treatment: Treatment = "none",
        ratio: float | None = None,
        journal: _TreatmentJournal | None = None,
        *,
        _child=_ordinary,
    ) -> FitResult:
        params, count, origin = self._fixed_parameters(family, settings)
        stage: Stage = (
            "default" if settings is None else "refit" if parent.fold is None else "outer"
        )
        evidence = {"settings_origin": origin}
        try:
            result = _child(
                self,
                "_fit",
                replace(
                    self._spec(family, stage, seed, params, count), treatment=treatment, ratio=ratio
                ),
                batch,
                None,
                freeze,
                evidence,
                counts,
                journal,
            )
            self._fits[id(result)] = result
            return result
        except ResearchAuthorityError as exc:
            raise exc.context(parent_fit=evidence, counts=counts) from exc
        except Exception as exc:
            raise TrainingFailure(
                f"Parent fit failed: {type(exc).__name__}: {exc}", evidence
            ) from exc

    @_unregistered
    @_active_operation
    def fit_parent(
        self,
        family: Family,
        *,
        fold: int | None = None,
        study: ParentStudy | None = None,
        training_seed: int = 19,
        source_engine: NestedEngine | None = None,
    ) -> FitResult:
        freeze = self._authority("selection", training_seed)
        parent = self._parent(fold, "selection")
        source = source_engine or self
        settings = self._settings(study, family, parent, source) if study is not None else None
        if source_engine is not None and settings is None:
            raise ValueError("An explicit source engine requires an issued winning study")
        if settings is not None:
            origin_freeze = (
                freeze
                if source is self and training_seed == 19
                else source._authority("selection", 19)
            )
            if origin_freeze != settings.freeze:
                raise ResearchAuthorityError("Invalid source settings authority")
        batch = self._read(parent, self._request("dev_root"))
        return self._parent_fit(family, parent, batch, training_seed, freeze, settings, _counts(1))

    @_active_operation
    def selection_context(self) -> dict:
        """Identify the current authorized run without resolving observations."""
        freeze = self._authority("selection", 19)
        p = self._parent(None, "selection")
        design = selection_design(self.config, self.contract.project)
        return {
            **(
                {
                    "selection_design_id": design.identity,
                    "comparison_draws": design.comparison_draws,
                }
                if self.config.mode != "full"
                else {}
            ),
            "project": self.contract.project,
            "world": self.config.world,
            "mode": self.config.mode,
            "data_seed": self.config.seed,
            "training_seed": 19,
            "target": asdict(p.target),
            "registry": p.registry_digest,
            "contract": digest(asdict(self.contract)),
            "protocol": p.protocol_digest,
            "source": dict(p.source.tables),
            "dataset": p.dataset_identity,
            "freeze": freeze,
            "parent": p.identity,
            "config": p.config_digest,
            "trial_budget": p.trial_budget,
        }

    @property
    def attempted_fits(self) -> int:
        return self._attempted_fits

    @staticmethod
    def _matrix_signature(matrix: MainResult) -> tuple[str, str]:
        # Bound peak memory independently of the number of folds and annual row count.
        # Object membership is local to this issuer; JSON evidence identities remain portable.
        study_ids = [id(s) for s in matrix.studies]
        studies = [scope_id("study-report", s.summary()) for s in matrix.studies]
        cell_ids = []
        cells = []
        for c in matrix.cells:
            row_chunks = [
                digest(_json_data(c.rows.iloc[start : start + 1024].to_dict(orient="records")))
                for start in range(0, len(c.rows), 1024)
            ]
            cell_ids.append((id(c), id(c.fit), id(c.fit.recipe), id(c.evaluation_block)))
            cells.append(
                [
                    c.family,
                    c.branch,
                    c.fold,
                    c.fit.identity,
                    asdict(c.fit.recipe.spec),
                    digest(c.fit.evidence),
                    c.evaluation_block.request.identity,
                    c.evaluation,
                    digest(c.metrics),
                    row_chunks,
                ]
            )
        return digest([study_ids, cell_ids]), scope_id("matrix", [matrix.counts, studies, cells])

    @_active_operation
    def verify_main(self, matrix: MainResult) -> None:
        """Accept only this engine's complete, unchanged, scheduled natural matrix."""
        binding = canonical(self.selection_context())
        issued = self._matrices.get(id(matrix))
        if issued is None or issued[0]() is not matrix:
            raise ValueError("Main matrix was not issued by this engine")
        try:
            unchanged = binding == issued[1] and self._matrix_signature(matrix) == issued[2]
        except (AttributeError, ValueError, KeyError, TypeError, IndexError) as exc:
            raise ResearchAuthorityError("Invalid issued main matrix") from exc
        if not unchanged:
            raise ResearchAuthorityError("Issued main matrix or its active binding changed")

    @_active_operation
    def latest_fold(self) -> int:
        self._authority("selection", 19)
        assert self.config.outer_folds is not None
        return max(
            range(1, self.config.outer_folds + 1),
            key=lambda fold: self._parent(fold, "selection").row_end,
        )

    @_unregistered
    @_active_operation
    def fit_latest_comparator(self, family: Family, study: ParentStudy) -> FitResult:
        """Refit on final DEV with the same world's latest scheduled outer winner."""
        freeze = self._authority("selection", 19)
        latest = self._parent(self.latest_fold(), "selection")
        settings = self._settings(study, family, latest, self)
        parent = self._parent(None, "selection")
        if freeze != settings.freeze:
            raise ResearchAuthorityError("Issued comparator freeze changed")
        if (
            settings.max_authority > parent.label_as_of
            or not parent.row_start <= latest.row_start < latest.row_end <= parent.row_end
        ):
            raise ValueError("Latest comparator settings exceed final authority")
        batch = self._read(parent, self._request("dev_root"))
        return self._parent_fit(family, parent, batch, 19, freeze, settings, _counts(1))

    @_guarded
    @_active_operation
    def fit_treatment(
        self,
        family: Family,
        method: Treatment,
        *,
        fold: int | None = None,
        study: ParentStudy | None = None,
        _child=_ordinary,
    ) -> TreatmentFit:
        """Select a local ratio when needed; fit the entire authorized parent once."""
        freeze = self._authority("selection", 19)
        parent = self._parent(fold, "selection")
        if (
            self.contract.project != "churn"
            or family not in _TUNED["churn"]
            or method not in ("none", "balanced", "under", "over", "smotenc")
            or (
                study is None and (family != "logistic" or fold is None or self.config.world != "A")
            )
        ):
            raise ValueError(
                "Treatment requires an issued churn family study or fixed screen logistic"
            )
        settings = self._settings(study, family, parent, self) if study is not None else None
        if settings is not None and settings.freeze != freeze:
            raise ResearchAuthorityError("Invalid treatment settings authority")
        params, count, origin = self._fixed_parameters(family, settings)
        if study is None and params != {"C": 1.0, "l1_ratio": 0.0}:
            raise ValueError("Fixed logistic screen differs from the registered natural default")
        ratios = (
            load_manifest()["sampling_ratios"] if method in ("under", "over", "smotenc") else []
        )
        assert self.config.inner_folds is not None
        counts = _counts(len(ratios) * self.config.inner_folds + 1)
        phase = "screen" if study is None else "final" if fold is None else "confirmation"
        journal = _TreatmentJournal(
            scope_id(
                "treatment-operation", [family, method, phase, parent.identity, origin, freeze]
            )
        )
        paths: list[dict] = []
        evidence: dict = {
            "operation_id": journal.operation_id,
            "phase": phase,
            "freeze": freeze,
            "transcript": journal.events,
            "status": "allocation_failed",
            "family": family,
            "method": method,
            "parent": parent.identity,
            "settings_origin": origin,
            "ratios": paths,
            "counts": counts,
        }
        try:
            legs = [
                (
                    _child(
                        self,
                        "_read",
                        self._request("inner_train", fold=fold, leg=i),
                        parent,
                        journal,
                    ),
                    _child(
                        self, "_read", self._request("objective", fold=fold, leg=i), parent, journal
                    ),
                )
                for i in range(self.config.inner_folds)
                if ratios
            ]
            for ratio in ratios:
                evidence["status"] = "incomplete"
                path: dict = {
                    "ratio": ratio,
                    "loss": None,
                    "legs": [],
                    "release_eligible": None,
                    "status": "incomplete",
                    "counts": _counts(len(legs)),
                }
                paths.append(path)
                spec = replace(
                    self._spec(family, "ratio_selection", 19, params, count),
                    treatment=method,
                    ratio=ratio,
                )
                for i, (train, objective) in enumerate(legs):
                    journal.add(
                        "ratio_leg_entered",
                        ratio=ratio,
                        leg=i,
                        train_dispatch_id=journal.accepted[train.physical.request.identity],
                        objective_dispatch_id=journal.accepted[objective.physical.request.identity],
                    )
                    record: dict = {
                        "fit": {"leg": i, "settings_origin": origin},
                        "objective": objective.info,
                        "loss": None,
                    }
                    path["legs"].append(record)
                    record["error"] = None
                    before = counts.copy()
                    try:
                        inner = _child(
                            self, "_fit", spec, train, None, freeze, record["fit"], counts, journal
                        )
                        journal.add("score_started", ratio=ratio, leg=i)
                        with warnings.catch_warnings(record=True) as scoring_warnings:
                            warnings.simplefilter("always")
                            try:
                                record["loss"] = _objective_loss(inner.recipe, objective)
                            except Exception as exc:
                                journal.add("score_failed", ratio=ratio, leg=i, error=str(exc))
                                raise
                            finally:
                                record["warnings"] = [
                                    f"{w.category.__name__}: {w.message}" for w in scoring_warnings
                                ]
                        journal.add("score_completed", ratio=ratio, leg=i, loss=record["loss"])
                    except ResearchAuthorityError:
                        raise
                    except _NUMERICAL as exc:
                        record["error"] = f"{type(exc).__name__}: {exc}"
                    finally:
                        for key in ("started", "completed", "failed"):
                            path["counts"][key] += counts[key] - before[key]
                if all(r["loss"] is not None for r in path["legs"]):
                    path["status"] = "complete"
                    path["loss"] = float(np.mean([r["loss"] for r in path["legs"]]))
                    path["release_eligible"] = all(
                        r["fit"]["audit"]["treatment"]["release_eligible"] for r in path["legs"]
                    )
            if any(path["loss"] is None for path in paths):
                raise _InvalidTrial("Incomplete required ratio comparison")
            winner = min(paths, key=lambda r: (r["loss"], r["ratio"])) if paths else None
            chosen = winner["ratio"] if winner else None
            evidence.update(chosen_ratio=chosen, status="parent_fit_failed")
            if winner:
                journal.add(
                    "ratio_chosen", ratio=chosen, release_eligible=winner["release_eligible"]
                )
            batch = _child(self, "_read", parent, self._request("dev_root"), journal)
            fit = _child(
                self,
                "_parent_fit",
                family,
                parent,
                batch,
                19,
                freeze,
                settings,
                counts,
                method,
                chosen,
                journal,
            )
            eligible = (winner is None or winner["release_eligible"]) and fit.recipe.audit[
                "treatment"
            ]["release_eligible"]
            evidence.update(
                parent_fit=fit.evidence,
                release_eligible=eligible,
                status="no_ratio" if not ratios else "consulted" if eligible else "ineligible",
            )
            return TreatmentFit(fit, eligible, canonical(evidence))
        except ResearchAuthorityError as exc:
            evidence.update(
                status="authority_aborted",
                interrupted_phase="parent"
                if "chosen_ratio" in evidence
                else "ratio"
                if paths
                else "allocation",
            )
            raise exc.context(treatment=evidence, counts=counts) from exc
        except Exception as exc:
            evidence["error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, TrainingFailure):
                evidence["cause"] = exc.evidence
            raise TrainingFailure("Fixed-settings treatment failed", evidence) from exc

    @_unregistered
    @_active_operation
    def resource_profile(self) -> ResourceProfile:
        start = perf_counter()
        freeze = self._authority("resource_profile", 19)
        parent = self._parent(None, "resource_profile")
        if self.config.mode != "medium" or self.config.world != "A" or self.config.seed != 2021:
            raise ValueError("Resource profile requires primary medium world A")
        study = self._study("lightgbm", parent, freeze)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return ResourceProfile(
            study, perf_counter() - start, int(rss if sys.platform == "darwin" else rss * 1024)
        )

    @_guarded
    def _evaluate(
        self, fit: FitResult, branch: str, held: _Batch, freeze: str, *, _child=_ordinary
    ) -> OuterCell:
        req = held.physical.request
        assert req.fold is not None
        rows = held.view.metadata.rename(columns={"label": "y"})
        raw, p = fit.recipe.predict_raw(held.x), fit.recipe.predict_proba(held.x)
        rows["raw_score"] = raw
        rows["p"] = p
        rows["family"], rows["branch"], rows["fold"] = fit.recipe.spec.family, branch, req.fold
        rows["fit_identity"], rows["freeze"], rows["cohort_hash"] = (
            fit.identity,
            freeze,
            held.info["evaluable_hash"],
        )
        rows["recipe_identity"] = fit.evidence["recipe_identity"]
        rows["evaluation_version"], rows["evaluation_request"] = held.info["version"], req.identity
        rows["training_request"] = fit.training_block.request.identity
        rows["training_version"] = fit.evidence["training"]["version"]
        rows["training_label_as_of"] = fit.training_block.request.label_as_of
        rows["target"] = canonical(asdict(req.target))
        months = None
        if self.contract.project == "activation":
            rows["signup_ts"] = rows.cutoff_ts - pd.Timedelta(days=req.target.d)
            months = rows.signup_ts.dt.strftime("%Y-%m")
        metrics = evaluate_predictions(
            rows.y,
            p,
            rows.org_id,
            rows.cutoff_ts,
            Policy(cast(Project, self.contract.project)),
            raw_scores=raw,
            fold_ids=rows.fold,
            label_as_of=rows.label_as_of,
            signup_months=months,
        )
        cell = OuterCell(
            fit.recipe.spec.family, branch, req.fold, fit, held.physical, held.info, rows, metrics
        )
        issued_cell(self, cell, fit, held)
        return cell

    @_guarded
    @_active_operation
    def evaluate_outer(self, fit: FitResult, *, _child=_ordinary) -> OuterCell:
        """Score one actual same-engine outer fit at its issued natural validation authority."""
        if self._fits.get(id(fit)) is not fit or fit.training_block.request.fold is None:
            raise ValueError("Evaluation requires this engine's issued outer training fit")
        req = fit.training_block.request
        freeze = self._authority("selection", fit.recipe.spec.training_seed)
        if req is not self._parent(req.fold, "selection"):
            raise self._lost_allocation(req)
        if freeze != fit.evidence["freeze"]:
            raise ResearchAuthorityError("Outer fit and scoring freeze differ")
        request = self._request("outer_validation", fold=req.fold)
        held = _child(self, "_read", request, self._request("dev_root"))
        return _child(self, "_evaluate", fit, "fixed_refit", held, freeze)

    @_guarded
    @_active_operation
    def run_main(self, *, _child=_ordinary) -> MainResult:
        context = self.selection_context()
        binding, freeze = canonical(context), context["freeze"]
        fixed, tunable = _FIXED[self.contract.project], _TUNED[self.contract.project]
        folds, legs = self.config.outer_folds, self.config.inner_folds
        assert folds is not None and legs is not None
        budget = load_manifest()["budgets"][self.config.mode]
        result = MainResult(_counts(folds * (len(fixed) + len(tunable) * (2 + budget * legs))))
        bounds = self._request("dev_root")
        try:
            for fold in range(1, folds + 1):
                parent = self._parent(fold, "selection")
                batch = _child(self, "_read", parent, bounds)
                fitted = []
                for family in (*fixed, *tunable):
                    settings = None
                    if family in tunable:
                        study = _child(self, "_study", family, parent, freeze)
                        result.studies.append(study)
                        for key in ("started", "completed", "failed", "reused"):
                            result.counts[key] += study.counts[key]
                        settings = self._settings(study, family, parent, self)
                    default = _child(
                        self, "_parent_fit", family, parent, batch, 19, freeze, None, result.counts
                    )
                    fitted.append((default, "fixed" if family in fixed else "default"))
                    if settings is not None:
                        fitted.append(
                            (
                                _child(
                                    self,
                                    "_parent_fit",
                                    family,
                                    parent,
                                    batch,
                                    19,
                                    freeze,
                                    settings,
                                    result.counts,
                                ),
                                "tuned",
                            )
                        )
                held = _child(self, "_read", self._request("outer_validation", fold=fold), bounds)
                result.cells.extend(
                    _child(self, "_evaluate", fit, branch, held, freeze) for fit, branch in fitted
                )
            if canonical(self.selection_context()) != binding:
                raise ResearchAuthorityError("Main matrix run changed before issuance")
            self._matrices[id(result)] = (
                self._issued_ref(result),
                binding,
                self._matrix_signature(result),
            )
            issued_matrix(self, result)
        except ResearchAuthorityError as exc:
            actual = result.counts.copy()
            if "study" in exc.evidence:
                for key in ("started", "completed", "failed", "reused"):
                    actual[key] += exc.evidence["study"]["counts"][key]
            raise exc.context(
                counts=actual,
                completed_cells=len(result.cells),
                studies=[s.summary() for s in result.studies],
            ) from exc
        except Exception as exc:
            cause = exc.evidence if isinstance(exc, TrainingFailure) else {}
            if "trials" in cause:
                for key in ("started", "completed", "failed", "reused"):
                    result.counts[key] += cause["counts"][key]
            raise TrainingFailure(
                f"Outer matrix aborted: {type(exc).__name__}: {exc}",
                {
                    "counts": result.counts,
                    "cause": cause,
                    "completed_cells": len(result.cells),
                    "studies": [s.summary() for s in result.studies],
                },
            ) from exc
        return result
