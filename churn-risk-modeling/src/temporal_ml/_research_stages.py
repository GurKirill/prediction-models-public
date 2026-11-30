"""Private registered fixture admission. The owning worker supplies the fixed adapter."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import os
import json
from typing import Protocol
from threading import RLock
from pathlib import Path
import sys
from types import CodeType, FunctionType, MethodType

from weakref import WeakKeyDictionary

from ._fixture_binding import (
    _CapturePin as _CapturePin,
    _OwnerInputs as _OwnerInputs,
    _checked,
    _evidence,
)
from ._artifact_json import decode, encode, integer, keys, require, same
from ._research_driver import _Driver, _bound_root, _has_bound_method
from ._research_source import ResearchAuthorityError, ResearchSource, current_source
from ._stage_context import FeatureContext, TargetContext, StagePurpose, digest
from ._selection_design import COMPARATOR_RULES
from ._stage_records import (
    AttemptCounts,
    StageInput,
    StageReceipt,
    StageStatus,
    content_hash,
)
from .calibration_data import Availability, SelectionLineage
from .config import Config
from .dataset import DevelopmentDataset
from .preprocessing import FeatureContract
from .research_freeze import ResearchFreeze, SELECTION_DOCUMENTS
from .selection import SelectionRun
from .stage_store import StageHandle, StoreConflict, _stage_reservation
from .training import NestedEngine, TrainingFailure
from . import _research_publication as publication
from ._preflight_record import capture_checks, verify_checks


@dataclass(frozen=True)
class _ActiveInputs:
    dataset: DevelopmentDataset
    config: Config
    contract: FeatureContract
    freeze: ResearchFreeze
    availability: Availability
    source: ResearchSource | None


class _OwnerAdapter(Protocol):
    def lookup(self) -> _OwnerInputs: ...
    def construct(self, driver: _Driver) -> _ActiveInputs: ...


@dataclass(frozen=True, slots=True, eq=False)
class _EpochFixtureChannel:
    """Captured once in the owning worker's frozen epoch, before its first dispatch."""

    owner_token: object
    endpoint: FunctionType
    adapter: _OwnerAdapter
    lookup: MethodType
    construct: MethodType
    _codes: tuple[CodeType, ...] = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.endpoint) is not FunctionType or any(
            type(fn) is not MethodType or fn.__self__ is not self.adapter
            for fn in (self.lookup, self.construct)
        ):
            raise ResearchAuthorityError("Invalid native fixture callable snapshot")
        object.__setattr__(
            self,
            "_codes",
            (
                self.endpoint.__code__,
                self.lookup.__func__.__code__,
                self.construct.__func__.__code__,
            ),
        )
        self.check_callables(self.endpoint)

    def check_callables(self, endpoint):
        if endpoint is not self.endpoint or self.endpoint.__code__ is not self._codes[0]:
            raise ResearchAuthorityError("Changed native fixture endpoint")
        for role, bound, code in zip(
            ("lookup", "construct"), (self.lookup, self.construct), self._codes[1:], strict=True
        ):
            if (
                not _has_bound_method(self.adapter, role, bound.__func__)
                or bound.__func__.__code__ is not code
                or bound.__name__ != role
            ):
                raise ResearchAuthorityError("Changed native fixture owner method")


@dataclass(frozen=True, slots=True, eq=False)
class _LiveAdapter:
    source: ResearchSource
    channel: _EpochFixtureChannel

    def check(self):
        source, channel = self.source, self.channel
        source.check()
        epoch = source._epoch
        main = sys.modules["__main__"]
        endpoint = getattr(main, "_registered_fixture_adapter", None)
        if (
            getattr(epoch, "registered_fixture_channel", None) is not channel
            or epoch.pid != os.getpid()
            or source.producer_scope != "native_hand_fixture"
            or type(endpoint) is not FunctionType
            or endpoint is not channel.endpoint
            or endpoint.__module__ != "__main__"
            or endpoint.__code__.co_filename != str(epoch.root / "scripts/research_worker.py")
        ):
            raise ResearchAuthorityError("Registered worker epoch or endpoint differs")
        channel.check_callables(endpoint)
        origins = dict(epoch.observed.origins)
        for bound in (channel.lookup, channel.construct):
            fn = bound.__func__
            if not fn.__module__.startswith(source.project + ".") or origins.get(
                fn.__module__
            ) != Path(fn.__code__.co_filename):
                raise ResearchAuthorityError("Changed native fixture method origin")
        token, adapter = endpoint()
        if token is not channel.owner_token or adapter is not channel.adapter:
            raise ResearchAuthorityError("Replaced native fixture owner")
        channel.check_callables(getattr(main, "_registered_fixture_adapter", None))

    def lookup(self):
        self.check()
        return self.channel.lookup()

    def construct(self, driver):
        context = _CONSTRUCTORS.pop(driver, None)
        if context is None or context.adapter is not self:
            raise ResearchAuthorityError("No winning native construction grant")
        self.check()
        driver.bind_source(self.source)
        return self.channel.construct(driver)


def _owner_adapter(owner_inputs: object) -> _OwnerAdapter:
    main = sys.modules["__main__"]
    project = getattr(main, "PROJECT", None)
    if (
        not sys.flags.isolated
        or not sys.dont_write_bytecode
        or project not in ("churn", "activation")
        or getattr(main, "_registered_fixture_adapter", None) is None
    ):
        raise ResearchAuthorityError("No registered fixture input issued by the owning worker")
    source = current_source(project, None)
    channel = getattr(source._epoch, "registered_fixture_channel", None)
    if type(channel) is not _EpochFixtureChannel or channel.owner_token is not owner_inputs:
        raise ResearchAuthorityError("Unissued native fixture owner token")
    return _LiveAdapter(source, channel)


@dataclass(frozen=True, eq=False)
class RegisteredWorld:
    """Opaque identity. Copies and caller-constructed instances have no binding."""

    _admission_lock: RLock = field(default_factory=RLock, init=False, repr=False)
    _admission_failures: dict = field(default_factory=dict, init=False, repr=False)


@dataclass(frozen=True, eq=False)
class _FixtureReader:
    """Opaque read-only identity with no issuer or construction handle."""


@dataclass(frozen=True)
class _World:
    adapter: _OwnerAdapter | None
    inputs: _OwnerInputs
    anchor: bytes

    @property
    def reg(self):
        return self.inputs.registration

    @property
    def store(self):
        return self.inputs.store

    @property
    def data(self):
        return decode(self.anchor)

    @property
    def lineage(self):
        return SelectionLineage(
            self.reg.dev_dataset_id, self.inputs.pin.freeze_id, self.data["final_parent_id"]
        )


_WORLDS: WeakKeyDictionary[RegisteredWorld, _World] = WeakKeyDictionary()
_READERS: WeakKeyDictionary[_FixtureReader, _World] = WeakKeyDictionary()
_CONSTRUCTORS: WeakKeyDictionary[_Driver, _World] = WeakKeyDictionary()
_PREFLIGHT = "dev-preflight"
_DRIVER = "fixture-research-driver"
_ORDINARY = "ordinary"
_PUBLISHER = (publication.publish, publication.publish.__code__)
_ORDINARY_WINNERS: WeakKeyDictionary[_Driver, tuple] = WeakKeyDictionary()
_FIXTURE_DIAGNOSTICS: tuple[str, ...] = ()


def _registered_fixture_world(owner_inputs: object) -> RegisteredWorld:
    adapter = _owner_adapter(owner_inputs)
    inputs = adapter.lookup()
    expected = "native_hand_fixture" if type(adapter) is _LiveAdapter else "test_hand_mechanics"
    if inputs.pin.producer_scope != expected or (
        isinstance(adapter, _LiveAdapter) and inputs.registration.project != adapter.source.project
    ):
        raise ResearchAuthorityError("Native fixture scope requires its authenticated own worker")
    _checked(inputs)
    token = RegisteredWorld()
    _WORLDS[token] = _World(adapter, inputs, inputs.companion)
    return token


def _readonly_fixture_owner(inputs: _OwnerInputs) -> _FixtureReader:
    """The fixed read-only owner supplies its independently retained capture pin and inputs."""
    if type(inputs) is not _OwnerInputs:
        raise ResearchAuthorityError("Missing fixed owner inputs")
    _checked(inputs)
    reader = _FixtureReader()
    _READERS[reader] = _World(None, inputs, inputs.companion)
    return reader


def _world(world):
    if type(world) is _FixtureReader and world in _READERS:
        ctx = _READERS[world]
        _checked(ctx.inputs)
        return ctx
    if type(world) is not RegisteredWorld or world not in _WORLDS:
        raise ResearchAuthorityError("Unissued registered fixture world")
    ctx = _WORLDS[world]
    assert ctx.adapter is not None
    fresh = ctx.adapter.lookup()
    _checked(fresh)
    require(
        fresh.registration == ctx.reg
        and fresh.pin == ctx.inputs.pin
        and fresh.companion == ctx.anchor
        and fresh.binding == ctx.inputs.binding
        and fresh.store._root_identity == ctx.store._root_identity,
        "Trusted fixture binding changed",
    )
    return ctx


def _ordinary_gate(world):
    gate_input = _input_for(world, _PREFLIGHT)
    ctx = _world(world)
    status = ctx.store.inspect_stage(ctx.reg, gate_input)
    require(status is not None and status.receipt is not None, "Missing completed DEV preflight")
    gate = _gate(ctx, status.receipt)
    require(gate.sufficient, "Insufficient ordinary DEV preflight")
    return gate


def _input_for(world, operation) -> StageInput:
    ctx = _world(world)
    require(operation in (_PREFLIGHT, _DRIVER, _ORDINARY), "Unregistered fixture operation")
    refs = [ctx.inputs.binding]
    if operation in (_DRIVER, _ORDINARY):
        refs.append(_ordinary_gate(world).receipt.reference)
    data = ctx.data
    purpose: StagePurpose
    plan: str | dict
    if operation == _ORDINARY:
        from ._research_proofs import ordinary_metadata

        require(not _FIXTURE_DIAGNOSTICS, "Missing registered research diagnostic outputs")
        ordinary_metadata(ctx)
        if ctx.inputs.pin.producer_scope == "test_hand_mechanics":
            frozen = json.loads(ctx.inputs.freeze_container)["inputs"]
            same(
                frozen["decisions"],
                data["selection_decision_ids"],
                "original frozen decision files",
            )
        purpose = "research"
        plan = dict(
            science="ordinary-selection",
            roles=COMPARATOR_RULES[ctx.reg.project],
            method_origin="within_A" if ctx.reg.project == "churn" else "activation_natural",
            diagnostics=_FIXTURE_DIAGNOSTICS,
        )
    elif operation == _PREFLIGHT:
        purpose, plan = "controls", "ordinary-selection"
    else:
        purpose, plan = "diagnostic", "nonrelease-driver-exercise"
    settings = digest(
        "fixture-stage-settings",
        [
            1,
            operation,
            ctx.inputs.pin.producer_scope,
            data["design_id"],
            asdict(ctx.lineage),
            data["freeze_container_sha"],
            data["availability_id"],
            data["selection_decision_ids"],
            plan,
        ],
    )
    return StageInput(purpose, operation, settings, tuple(refs))


@dataclass(frozen=True)
class FixtureGate:
    receipt: StageReceipt
    sufficient: bool
    checks: bytes


@dataclass(frozen=True)
class FixtureDiagnostic:
    receipt: StageReceipt


def _header(ctx, schema, input_id):
    return dict(
        schema=f"temporal-ml/{schema}",
        version=1,
        producer_scope=ctx.inputs.pin.producer_scope,
        registration_id=ctx.reg.identity,
        input_id=input_id,
    )


def _payload(ctx, ref, kind):
    data = ctx.store.read_evidence(ref)
    require(ref == _evidence(kind, data), "Wrong evidence kind")
    return decode(data)


def _gate(ctx, receipt):
    require(len(receipt.outputs) == 1 and receipt.counts == AttemptCounts(), "Invalid gate receipt")
    raw = _payload(ctx, receipt.outputs[0], "controls")
    header = _header(ctx, "dev-preflight", receipt.input_id)
    expected = dict(
        **header,
        design_id=ctx.data["design_id"],
        lineage=asdict(ctx.lineage),
        freeze_container_sha=ctx.inputs.pin.freeze_container_sha,
    )
    keys(raw, (*expected, "checks", "sufficient"))
    same({k: raw[k] for k in expected}, expected, "ordinary gate")
    passed = verify_checks(raw["checks"], ctx.reg, ctx.lineage)
    same(raw["sufficient"], passed, "ordinary preflight sufficiency")
    return FixtureGate(receipt, passed, encode(raw["checks"]))


def _summary(ctx, inputs, input_id, counts):
    return dict(
        schema="temporal-ml/fixture-research-driver/v1",
        scope=ctx.inputs.pin.producer_scope,
        registration_id=ctx.reg.identity,
        input_id=input_id,
        design_id=ctx.data["design_id"],
        ordinary_preflight_ref=asdict(inputs.dependencies[1]),
        attempt_counts=asdict(counts),
    )


def _result(world, ctx, inputs, receipt):
    if inputs.slot == _PREFLIGHT:
        return _gate(ctx, receipt)
    if inputs.slot == _ORDINARY:
        from ._research_publication import read_research

        return read_research(world, inputs, receipt)
    require(len(receipt.outputs) == 1, "Unexpected driver outputs")
    same(
        _payload(ctx, receipt.outputs[0], "diagnostic"),
        _summary(ctx, inputs, receipt.input_id, receipt.counts),
        "driver summary",
    )
    return FixtureDiagnostic(receipt)


def _read_fixture_result(reader, operation):
    if type(reader) is not _FixtureReader or reader not in _READERS:
        raise ResearchAuthorityError("Unissued detached fixture reader")
    inputs = _input_for(reader, operation)
    ctx = _world(reader)
    status = ctx.store.inspect_stage(ctx.reg, inputs)
    require(status is not None and status.receipt is not None, "No completed fixture result")
    return _result(reader, ctx, inputs, status.receipt)


@dataclass(frozen=True)
class OrdinaryInspection:
    state: str
    result: object = None
    failure: object = None


def _inspect_ordinary(reader):
    if type(reader) is not _FixtureReader or reader not in _READERS:
        raise ResearchAuthorityError("Unissued detached fixture reader")
    inputs = _input_for(reader, _ORDINARY)
    ctx = _world(reader)
    status = ctx.store.inspect_stage(ctx.reg, inputs)
    if status is None:
        return OrdinaryInspection("absent")
    if status.receipt is not None:
        return OrdinaryInspection("completed", _result(reader, ctx, inputs, status.receipt))
    return OrdinaryInspection(status.state, failure=_inspect_failure(reader, _ORDINARY))


def _verified_prefix(ctx, inputs):
    try:
        status = ctx.store.inspect_stage(ctx.reg, inputs)
        if status is None:
            return {"verified_state": "absent", "verified_prefix": []}
        return {
            "verified_state": status.state,
            "verified_counts": asdict(status.counts),
            "verified_prefix": [(e.sequence, e.attempt_id, e.transition) for e in status.events],
        }
    except Exception as error:
        return {"prefix_read_error": f"{type(error).__name__}: {error}"}


def _begin_fixture_stage(world, operation):
    if type(world) is not RegisteredWorld or world not in _WORLDS:
        raise ResearchAuthorityError("Live fixture stage requires a registered execution owner")
    ctx = _WORLDS[world]
    with world._admission_lock:
        if operation in world._admission_failures:
            raise world._admission_failures[operation]
        inputs = _input_for(world, operation)
        if operation == _ORDINARY:
            status = ctx.store.inspect_stage(ctx.reg, inputs)
            if status is not None:
                if status.receipt is None:
                    raise StoreConflict("Ordinary stage already consumed without a completion")
                return _result(world, ctx, inputs, status.receipt)
        try:
            claim = ctx.store.begin_stage(ctx.reg, inputs)
        except StoreConflict:
            raise
        except Exception as exc:
            error = ResearchAuthorityError(
                "Registered stage admission write failed",
                evidence={
                    **_verified_prefix(ctx, inputs),
                    "transition": "begin_stage",
                    "stage_operation": operation,
                    "write_uncertain": True,
                    "coordinates": {"input_id": _stage_reservation(ctx.reg, inputs).request_id},
                    "storage_cause": f"{type(exc).__name__}: {exc}",
                },
            )
            world._admission_failures[operation] = error
            raise error from exc
    return (
        (ctx, inputs, claim)
        if isinstance(claim, StageHandle)
        else _result(world, ctx, inputs, claim)
    )


def _active(ctx, driver):
    assert ctx.adapter is not None
    live = ctx.adapter.construct(driver)
    ds, reg, data = live.dataset, ctx.reg, ctx.data
    require(
        ds is driver.dataset and type(ds) is DevelopmentDataset, "Dataset not bound at construction"
    )
    ds.verify_bindings(live.config, live.contract)
    require(
        live.config == ctx.inputs.config
        and FeatureContext.from_contract(live.contract) == reg.feature_contract,
        "Active config or contract differs",
    )
    p = ds.request("final_dev", purpose="selection")
    if ctx.inputs.pin.producer_scope == "native_hand_fixture":
        require(
            type(live.source) is ResearchSource
            and live.source is driver.source
            and live.source.producer_scope == "native_hand_fixture",
            "Unissued native source",
        )
        live.source.native(ds)
        verified_files = json.loads(live.freeze.json)["inputs"]["files"]
        config_file = live.source.root / "configs/quick.yaml"
        require(
            Config.from_yaml(config_file) == live.config
            and content_hash(config_file.read_bytes()) == verified_files["configs/quick.yaml"]
            and verified_files["configs/search_spaces.yaml"] == reg.search_id
            and verified_files["research/PROTOCOL.md"] == reg.protocol_id,
            "Active ordinary config, search or protocol differs",
        )
        same(
            live.source.decision_hashes(SELECTION_DOCUMENTS),
            data["selection_decision_ids"],
            "current decision files",
        )
    else:
        require(live.source is None, "Mechanics fixture cannot adopt a native source")
    require(
        type(live.freeze) is ResearchFreeze
        and live.freeze.identity == ctx.inputs.pin.freeze_id
        and content_hash(live.freeze.json.encode()) == ctx.inputs.pin.freeze_container_sha
        and json.loads(live.freeze.json)["source_commit"] == data["source_commit"],
        "Active freeze differs",
    )
    require(
        TargetContext.from_target(p.target) == reg.target
        and p.source.tables == reg.sources
        and p.config_digest == reg.config_id
        and p.protocol_digest == reg.protocol_id
        and ds.identity == reg.dev_dataset_id
        and ds.feature_identity == reg.dev_features_id
        and p.identity == ctx.lineage.parent
        and live.availability.entries == ()
        and live.availability._freeze(p.source)[0] == data["availability_id"],
        "Active fixture lineage differs",
    )
    with driver.constructing("engine") as token:
        engine = NestedEngine(
            ds, live.config, live.contract, live.freeze, source=live.source, _construction=token
        )
    driver.bind_engine(engine)
    same(engine._authority("selection", 19), ctx.lineage.freeze, "currently verified freeze")
    return engine


@dataclass(frozen=True, slots=True, eq=False)
class _RootGrant:
    driver: _Driver
    operation: str
    target: object


def _root_allowed(grant, driver, operation, target, caller):
    return (
        type(grant) is _RootGrant
        and grant.driver is driver
        and grant.operation == operation
        and grant.target is target
        and caller is not None
        and caller.f_code is _COORDINATOR_CODE
        and caller.f_locals.get("grant") is grant
        and caller.f_locals.get("driver") is driver
    )


def _run_registered_fixture(world, operation):
    entry = _begin_fixture_stage(world, operation)
    if not isinstance(entry, tuple):
        return entry
    ctx, inputs, handle = entry
    driver = _Driver(handle, operation, registration=ctx.reg, stage_input=inputs)
    try:
        _CONSTRUCTORS[driver] = ctx
        engine = _active(ctx, driver)
        if operation == _PREFLIGHT:
            grant = _RootGrant(driver, operation, engine.dataset)
            actual = _bound_root(driver, operation)(grant)
            raw = dict(
                **_header(ctx, "dev-preflight", handle.input_id),
                design_id=ctx.data["design_id"],
                lineage=asdict(ctx.lineage),
                freeze_container_sha=ctx.inputs.pin.freeze_container_sha,
                checks=capture_checks(actual),
                sufficient=actual.sufficient,
            )
            same(
                verify_checks(raw["checks"], ctx.reg, ctx.lineage),
                actual.sufficient,
                "preflight result",
            )
            kind = "controls"
        else:
            with driver.constructing("selection") as token:
                selection = SelectionRun(engine, _construction=token)
            same(
                decode(selection._context_json.encode())["decisions"],
                ctx.data["selection_decision_ids"],
                "active selection decisions",
            )
            grant = _RootGrant(driver, operation, selection)
            if operation == _ORDINARY:
                from ._research_capture import Captures

                driver.capture = Captures()
                _ORDINARY_WINNERS[driver] = (
                    world,
                    ctx,
                    inputs,
                    handle,
                    engine,
                    selection,
                    driver.capture,
                )
                receipt = _bound_root(driver, operation)(selection, grant)
            else:
                _bound_root(driver, operation)(selection, grant)
                require(
                    driver.local["backend_started"] == engine.attempted_fits,
                    "Actual backend count differs",
                )
                raw = _summary(ctx, inputs, handle.input_id, driver.counts())
                kind = "diagnostic"
        if operation != _ORDINARY:
            ref = driver.write(
                "publish_evidence", lambda: ctx.store.publish_evidence(kind, encode(raw))
            )
            receipt = driver.write(
                "complete", lambda: handle.complete((ref,), expected_counts=driver.counts())
            )
    except Exception as exc:
        if isinstance(exc, ResearchAuthorityError):
            driver.failure = exc
        if (
            operation == _ORDINARY
            and driver.failure is not None
            and driver.uncertain
            and (driver.failure.evidence.get("transition") == "complete")
        ):
            raise
        try:
            _publish_failure(ctx, inputs, driver, exc)
        except ResearchAuthorityError as detail_error:
            if not isinstance(exc, ResearchAuthorityError):
                driver.failure = detail_error
                raise
            exc._retain_storage_failure(detail_error)
        except Exception as detail_error:
            exc.add_note(f"Failure detail publication interrupted: {detail_error!r}")
        raise
    finally:
        _ORDINARY_WINNERS.pop(driver, None)
        _CONSTRUCTORS.pop(driver, None)
        driver.close()
    result = _result(world, ctx, inputs, receipt)
    if operation == _ORDINARY:
        # Only this winning handle performed work. Reads always return the inspected replay.
        return replace(result, receipt=receipt)
    return result


_COORDINATOR_CODE = _run_registered_fixture.__code__


def _failure_input(ctx, inputs):
    parent = _stage_reservation(ctx.reg, inputs)
    return StageInput(
        "diagnostic",
        f"failure.{inputs.purpose}.{inputs.slot}",
        digest("failure-detail", [ctx.reg.identity, parent.key, parent.request_id]),
    )


def _parent_fields(ctx, inputs, status):
    parent = _stage_reservation(ctx.reg, inputs)
    events = [(e.sequence, e.attempt_id, e.transition) for e in status.events]
    return dict(
        parent_purpose=inputs.purpose,
        parent_slot=inputs.slot,
        parent_slot_key=parent.key,
        parent_input_id=parent.request_id,
        event_count=len(events),
        event_prefix_digest=digest("failure-event-prefix", [parent.request_id, events]),
        counts=asdict(status.counts),
    )


def _causes(error):
    chain = []
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        chain.append({"type": type(error).__name__, "message": str(error)})
        error = error.__cause__ or error.__context__
    return chain


def _publish_failure(ctx, inputs, driver, error):
    if driver.pid != os.getpid() or driver.closed:
        driver.deny()
    driver.closed = True

    def write(transition, action):
        try:
            return action()
        except Exception as exc:
            raise ResearchAuthorityError(
                "Registered failure publication interrupted",
                evidence={
                    **_verified_prefix(ctx, inputs),
                    "transition": transition,
                    "stage_operation": inputs.slot,
                    "coordinates": {"parent_input_id": driver.handle.input_id},
                    "write_uncertain": transition != "inspect_original",
                    "scientific_cause": _causes(error),
                    "storage_causes": _causes(exc),
                    "storage_cause": f"{type(exc).__name__}: {exc}",
                    "local_unit_counts": dict(driver.local),
                },
            ) from exc

    try:
        status = write("inspect_original", lambda: ctx.store.inspect_stage(ctx.reg, inputs))
        require(status is not None and status.state != "completed", "Original claim not available")
        diag = _failure_input(ctx, inputs)
        h = write("begin_failure_detail", lambda: ctx.store.begin_stage(ctx.reg, diag))
        require(isinstance(h, StageHandle), "Diagnostic already consumed")
        facts = (
            error.evidence if isinstance(error, (ResearchAuthorityError, TrainingFailure)) else {}
        )
        causes = _causes(error)
        partial = {
            **_header(ctx, "failure-partial", h.input_id),
            "evidence": facts,
            "local_unit_counts": dict(driver.local),
            "causes": causes,
        }
        ref = write(
            "publish_failure_partial",
            lambda: ctx.store.publish_evidence("diagnostic", encode(partial)),
        )
        raw = {
            **_header(ctx, "failure-detail", h.input_id),
            **_parent_fields(ctx, inputs, status),
            "operation": facts.get("operation", inputs.slot),
            "coordinates": facts.get("coordinates", {}),
            "cause": causes[0],
            "partial_ref": asdict(ref),
        }
        main = write(
            "publish_failure_detail", lambda: ctx.store.publish_evidence("diagnostic", encode(raw))
        )
        write(
            "complete_failure_detail",
            lambda: h.complete((main, ref), expected_counts=AttemptCounts()),
        )
    except Exception as first:
        if not driver.uncertain:
            try:
                write("abort_original", driver.handle.abort)
            except ResearchAuthorityError as abort_error:
                if not isinstance(first, ResearchAuthorityError):
                    raise
                first._retain_storage_failure(abort_error)
        raise
    else:
        if not driver.uncertain:
            write("abort_original", driver.handle.abort)


@dataclass(frozen=True)
class FailureInspection:
    original: StageStatus | None
    detail_state: str
    detail: bytes | None = None
    partial: bytes | None = None


def _inspect_failure(world, operation):
    inputs = _input_for(world, operation)
    ctx = _world(world)
    original = ctx.store.inspect_stage(ctx.reg, inputs)
    diag = _failure_input(ctx, inputs)
    status = ctx.store.inspect_stage(ctx.reg, diag)
    if status is None or status.receipt is None:
        return FailureInspection(original, "missing" if status is None else "interrupted")
    require(
        original is not None
        and original.state != "completed"
        and status.counts == AttemptCounts()
        and len(status.receipt.outputs) == 2,
        "Invalid diagnostic completion",
    )
    manifest, member = status.receipt.outputs
    raw, partial = _payload(ctx, manifest, "diagnostic"), _payload(ctx, member, "diagnostic")
    header = _header(ctx, "failure-detail", status.receipt.input_id)
    expected = {**header, **_parent_fields(ctx, inputs, original), "partial_ref": asdict(member)}
    keys(raw, (*expected, "operation", "coordinates", "cause"))
    same({k: raw[k] for k in expected}, expected, "original failed stage/prefix")
    header = _header(ctx, "failure-partial", status.receipt.input_id)
    keys(partial, (*header, "local_unit_counts", "evidence", "causes"))
    same({k: partial[k] for k in header}, header, "partial evidence")
    require(
        type(partial["evidence"]) is dict
        and type(partial["local_unit_counts"]) is dict
        and type(partial["causes"]) is list
        and partial["causes"],
        "Invalid partial evidence",
    )
    for value in partial["local_unit_counts"].values():
        integer(value)
    for item in partial["causes"]:
        keys(item, ("type", "message"))
        require(all(type(v) is str for v in item.values()), "Invalid causal chain")
    same(raw["cause"], partial["causes"][0], "failure cause")
    same(raw["coordinates"], partial["evidence"].get("coordinates", {}), "failure coordinates")
    same(raw["operation"], partial["evidence"].get("operation", inputs.slot), "failure operation")
    return FailureInspection(original, "present", encode(raw), encode(partial))
