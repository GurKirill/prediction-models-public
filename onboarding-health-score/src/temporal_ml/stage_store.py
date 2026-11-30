"""Durable stage and single-use test storage. Receipts confer no scientific authority."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re

from ._artifact_json import clock, decode, encode, integer, keys, require, same, sha
from ._stage_context import (
    CalendarWindow as CalendarWindow,
    FeatureConstraint as FeatureConstraint,
    FeatureContext as FeatureContext,
    Registration as Registration,
    RoleCalendar as RoleCalendar,
    TargetContext as TargetContext,
    decode_registration,
    digest,
    registration_record,
    scientific_test_key as scientific_test_key,
)
from ._stage_files import directory, lock, mkdir, owned_path, publish, read, storage_errors
from ._stage_records import (
    ArtifactRef as ArtifactRef,
    AttemptCounts as AttemptCounts,
    AttemptEvent as AttemptEvent,
    AttemptHistory,
    Dependency as Dependency,
    EvidenceKind,
    ReceiptKind,
    ReceiptRef as ReceiptRef,
    StageInput as StageInput,
    StageReceipt as StageReceipt,
    StageStatus as StageStatus,
    TestRequest as TestRequest,
    TestResult as TestResult,
    TestTransaction as TestTransaction,
    Transition,
    _ref,
    content_hash,
    evidence_record,
    json_record,
    parse_evidence,
    parse_outputs,
    validate_refs,
)

_DIRS = (
    "registrations",
    "evidence",
    "fitted",
    "stages",
    "tests",
    "test_results",
    "receipts",
    "locks",
    "pending",
)
_LAYOUT = {"schema_version": 2, "format": "temporal-ml/stage-store"}
_LAYOUT_FILE = "store.json"
_OWNER_LOCK = "publication"
_RESERVATION = "reservation.json"
_TERMINAL = "terminal.json"
_EVENT = re.compile(r"event-[0-9]{12}\.json")
_FITTED_MEMBERS = {
    "recipe.json",
    "booster.txt",
    "encoder.skops",
    "imputer.skops",
    "scaler.skops",
    "estimator.skops",
}
_PUBLISHABLE_RUNTIME = (
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "lightgbm",
    "skops",
    "joblib",
    "python",
    "implementation",
    "machine",
    "system",
)


class StoreConflict(ValueError):
    """A requested transition conflicts with durable stage or test state."""


@dataclass(frozen=True)
class _Reservation:
    kind: ReceiptKind
    key: str
    request_id: str
    raw: dict


def _reservation(
    kind: ReceiptKind,
    key: str,
    registration_id: str,
    request: StageInput | TestRequest,
    **extra: object,
) -> _Reservation:
    raw = {
        "schema_version": 1,
        "key": key,
        "registration_id": registration_id,
        "request": asdict(request),
        **extra,
    }
    return _Reservation(kind, key, digest(f"{kind}-request", raw), raw)


def _stage_reservation(expected: Registration, inputs: StageInput) -> _Reservation:
    require(type(expected) is Registration, "Expected a declared stage registration")
    registration_id = expected.identity
    StageInput.validate(inputs)
    require(
        (expected.purpose == "resource_profile") == (inputs.purpose == "resource_profile"),
        "Resource profile requires its own stage purpose",
    )
    key = digest("stage-slot", [registration_id, inputs.purpose, inputs.slot])
    return _reservation("stage", key, registration_id, inputs)


def _test_reservation(expected: Registration, request: TestRequest) -> _Reservation:
    TestRequest.validate(request)
    key = scientific_test_key(expected)
    return _reservation(
        "test",
        key,
        expected.identity,
        request,
        source_id=expected.source_id,
        calendar=asdict(expected.roles.test),
    )


def _parse_reservation(
    kind: ReceiptKind, key: str, data: bytes | None
) -> tuple[_Reservation, tuple[Dependency, ...]]:
    members = ("key", "registration_id", "request")
    raw = json_record(data, members if kind == "stage" else (*members, "source_id", "calendar"))
    same(raw["key"], key, "reservation key")
    registration_id = sha(raw["registration_id"])
    body = raw["request"]
    require(type(body) is dict, "Invalid reservation request")
    extra: dict[str, object] = {}
    if kind == "stage":
        keys(body, ("purpose", "slot", "settings_id", "dependencies"))
    else:
        keys(
            body,
            (
                "bundle_id",
                "selected_inventory_id",
                "comparator_ids",
                "calibration_ids",
                "cohort_policy_id",
                "filter_policy_id",
                "dependencies",
            ),
        )
        sha(raw["source_id"])
        calendar = raw["calendar"]
        keys(calendar, ("row_start", "row_end", "label_as_of"))
        CalendarWindow(**calendar).validate()
        extra = {"source_id": raw["source_id"], "calendar": calendar}
    require(type(body["dependencies"]) is list, "Expected a dependency array")
    dependencies = tuple(_ref(ref) for ref in body["dependencies"])
    typed: StageInput | TestRequest
    if kind == "stage":
        typed = StageInput(body["purpose"], body["slot"], body["settings_id"], dependencies)
        typed.validate()
        same(digest("stage-slot", [registration_id, typed.purpose, typed.slot]), key, "stage slot")
    else:
        for name in ("comparator_ids", "calibration_ids"):
            require(type(body[name]) is list, "Expected an inventory array")
        typed = TestRequest(
            body["bundle_id"],
            body["selected_inventory_id"],
            tuple(body["comparator_ids"]),
            tuple(body["calibration_ids"]),
            body["cohort_policy_id"],
            body["filter_policy_id"],
            dependencies,
        )
        typed.validate()
    checked = _reservation(kind, key, registration_id, typed, **extra)
    same(raw, checked.raw, "reservation request")
    return checked, dependencies


def _matches(data: bytes | None, setup: _Reservation) -> bool:
    if data is None:
        return False
    if data != encode(setup.raw):
        raise StoreConflict("Existing reservation conflicts with the exact requested input")
    return True


def _match_stage(fd: int, setup: _Reservation) -> bool:
    if _matches(read(fd, _RESERVATION, optional=True), setup):
        return True
    if os.listdir(fd):
        raise StoreConflict("Reservation is missing from a populated stage entry")
    return False


def _test_reservation_name(key: str) -> str:
    return f"reservation-{key}.json"


def _test_result_name(key: str) -> str:
    return f"result-{key}.json"


def _entry_exists(parent: int, name: str) -> bool:
    with storage_errors():
        try:
            os.stat(name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return False
    return True


def _stage_history(fd: int, input_id: str) -> AttemptHistory:
    names = set(os.listdir(fd)) - {_RESERVATION, _TERMINAL}
    require(all(_EVENT.fullmatch(name) for name in names), "Unexpected stage entry")
    history = AttemptHistory()
    for name in sorted(names):
        raw = json_record(
            read(fd, name),
            ("sequence", "input_id", "attempt_id", "transition", "previous"),
        )
        event = history.next(raw["attempt_id"], raw["transition"])
        same(name, _event_name(event.sequence), "attempt event sequence")
        same(raw, history.record(input_id, event), "attempt event record")
        history.append(event, raw)
    return history


def _event_name(sequence: int) -> str:
    require(sequence < 10**12, "Attempt event sequence exhausted")
    return f"event-{sequence:012d}.json"


def _receipt_ref(setup: _Reservation, raw: dict) -> ReceiptRef:
    return ReceiptRef(setup.kind, setup.key, digest(f"{setup.kind}-receipt", raw))


def _completion_pointer(setup: _Reservation, receipt_id: str) -> dict:
    return {
        "schema_version": 1,
        "key": setup.key,
        "kind": setup.kind,
        "request_id": setup.request_id,
        "content_id": receipt_id,
    }


def _publish_completion(
    root: int, pending: int, parent: int, name: str, setup: _Reservation, raw: dict
) -> ReceiptRef:
    ref = _receipt_ref(setup, raw)
    body = encode(raw)
    with directory(root, "receipts") as receipts:
        if not publish(receipts, pending, ref.content_id, body):
            require(
                read(receipts, ref.content_id, sync=True) == body,
                "Receipt body differs from expected immutable bytes",
            )
    require(
        publish(
            parent, pending, name, encode(_completion_pointer(setup, ref.content_id)), terminal=True
        ),
        "Existing completion pointer",
    )
    return ref


def _read_completion(
    root: int, parent: int, name: str, setup: _Reservation, fields: tuple[str, ...]
) -> tuple[ReceiptRef, dict] | None:
    # The caller holds the owner lock. A prior process may have died after
    # linking the pointer. Confirm the anchored body and sync before use.
    data = read(parent, name, optional=True, sync=True)
    if data is None:
        return None
    pointer = json_record(data, ("key", "kind", "request_id", "content_id"))
    receipt_id = sha(pointer["content_id"])
    same(pointer, _completion_pointer(setup, receipt_id), "completion pointer")
    with directory(root, "receipts") as receipts:
        raw = json_record(read(receipts, receipt_id, sync=True), fields)
        reference = _receipt_ref(setup, raw)
        require(reference.content_id == receipt_id, "Receipt body differs from pinned receipt ID")
        with storage_errors():
            os.fsync(receipts)
            os.fsync(parent)
    return reference, raw


def _terminal_record(setup: _Reservation, outputs: tuple[ArtifactRef, ...]) -> dict:
    return {
        "schema_version": 1,
        "key": setup.key,
        "request_id": setup.request_id,
        "registration_id": setup.raw["registration_id"],
        "outputs": [asdict(ref) for ref in outputs],
    }


def _stage_terminal(
    setup: _Reservation, history: AttemptHistory, outputs: tuple[ArtifactRef, ...], state: str
) -> dict:
    return {
        **_terminal_record(setup, outputs),
        "state": state,
        "event_head": history.head,
        "counts": asdict(history.counts),
    }


def _stage_status(root: int, fd: int, setup: _Reservation) -> StageStatus:
    history = _stage_history(fd, setup.request_id)
    terminal = _read_completion(
        root,
        fd,
        _TERMINAL,
        setup,
        ("key", "request_id", "registration_id", "outputs", "state", "event_head", "counts"),
    )
    if terminal is None:
        return StageStatus("unknown", history.counts, tuple(history.events))
    reference, raw = terminal
    state = raw["state"]
    require(state in ("completed", "failed"), "Invalid stage terminal state")
    outputs = parse_outputs(raw["outputs"]) if state == "completed" else ()
    same(raw, _stage_terminal(setup, history, outputs, state), "stage terminal record")
    receipt = None
    if state == "completed":
        require(history.counts.unknown == 0, "Completed stage contains unknown attempts")
        receipt = StageReceipt(reference, setup.request_id, outputs, history.counts, True)
    return StageStatus(state, history.counts, tuple(history.events), receipt)


def _test_result(root: int, fd: int, setup: _Reservation) -> TestResult:
    terminal = _read_completion(
        root,
        fd,
        _test_result_name(setup.key),
        setup,
        ("key", "request_id", "registration_id", "outputs", "source_id"),
    )
    if terminal is None:
        raise StoreConflict("Final test is consumed and has no completed result")
    reference, raw = terminal
    outputs = parse_outputs(raw["outputs"])
    same(
        raw, _terminal_record(setup, outputs) | {"source_id": setup.raw["source_id"]}, "test result"
    )
    return TestResult(reference, setup.request_id, setup.raw["source_id"], outputs, True)


class StageStore:
    """Open one existing, explicitly bootstrapped owning project directory."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)
        with owned_path(self._root) as fd:
            same(
                json_record(read(fd, _LAYOUT_FILE), ("format",), version=2),
                _LAYOUT,
                "stage store layout",
            )
            same(sorted(os.listdir(fd)), sorted((*_DIRS, _LAYOUT_FILE)), "owned directory members")
            for name in _DIRS:
                with directory(fd, name):
                    pass
            with directory(fd, "locks") as locks:
                same(os.listdir(locks), [_OWNER_LOCK], "fixed publication lock")
            info = os.fstat(fd)
            self._root_identity = (info.st_dev, info.st_ino)

    @classmethod
    def create(cls, root: Path) -> StageStore:
        """Bootstrap a new empty owner directory. Existing or partial roots fail closed."""
        root = Path(root)
        require(root.name not in ("", ".."), "Invalid owning directory name")
        with owned_path(root.parent) as parent:
            mkdir(parent, root.name)
            with directory(parent, root.name) as fd:
                for name in _DIRS:
                    mkdir(fd, name)
                with directory(fd, "pending") as pending, directory(fd, "locks") as locks:
                    require(publish(locks, pending, _OWNER_LOCK, b""), "Duplicate lock")
                    require(
                        publish(fd, pending, _LAYOUT_FILE, encode(_LAYOUT)),
                        "Owned directory was already initialized",
                    )
        return cls(root)

    @property
    def fitted_root(self) -> Path:
        """Pass this fixed path to the existing fitted codec, which owns snapshot publication."""
        return self._root / "fitted"

    @contextmanager
    def _open(self) -> Iterator[int]:
        with owned_path(self._root) as fd:
            info = os.fstat(fd)
            require((info.st_dev, info.st_ino) == self._root_identity, "Owner root was replaced")
            yield fd

    @contextmanager
    def _locked(self) -> Iterator[int]:
        # Every committed-receipt read and publication uses this same lock.
        # The dependency traversal never acquires a second lock.
        with self._open() as root, directory(root, "locks") as locks, lock(locks, _OWNER_LOCK):
            yield root

    @contextmanager
    def _entry(self, root: int, key: str, *, create: bool = False) -> Iterator[int | None]:
        sha(key)
        with directory(root, "stages") as entries:
            if create:
                mkdir(entries, key, exist_ok=True)
            if _entry_exists(entries, key):
                with directory(entries, key) as fd:
                    yield fd
            else:
                yield None

    def register(self, expected: Registration) -> str:
        """Persist an owner's declared context. Owners authenticate its scientific inputs."""
        raw = registration_record(expected)
        registration_id = expected.identity
        with self._open() as root, directory(root, "registrations") as records:
            with directory(root, "pending") as pending:
                publish(records, pending, registration_id, encode(raw))
            self._verify_registration(records, expected)
        return registration_id

    def load_registration(self, expected: Registration) -> Registration:
        """Read against independently expected context rather than trusting a supplied file ID."""
        Registration.validate(expected)
        with self._open() as root, directory(root, "registrations") as records:
            self._verify_registration(records, expected)
        return expected

    @staticmethod
    def _registered_context(records: int, expected_id: str) -> Registration:
        sha(expected_id)
        raw = json_record(
            read(records, expected_id, sync=True), tuple(Registration.__dataclass_fields__)
        )
        require(
            digest("stage-registration", raw) == expected_id,
            "Registration bytes differ from pinned registration ID",
        )
        context = decode_registration(raw)
        with storage_errors():
            os.fsync(records)
        return context

    @classmethod
    def _verify_registration(cls, records: int, expected: Registration) -> None:
        context = cls._registered_context(records, expected.identity)
        same(registration_record(context), registration_record(expected), "expected registration")

    def publish_evidence(self, kind: EvidenceKind, data: bytes) -> ArtifactRef:
        record = evidence_record(kind, data)
        ref = ArtifactRef("evidence", digest("stage-evidence", record))
        with self._open() as root, directory(root, "evidence") as evidence:
            with directory(root, "pending") as pending:
                publish(evidence, pending, ref.content_id, encode(record))
            require(
                parse_evidence(read(evidence, ref.content_id), ref.content_id) == data,
                "Published evidence bytes differ",
            )
        return ref

    def read_evidence(self, expected: ArtifactRef) -> bytes:
        ArtifactRef.validate(expected)
        require(expected.kind == "evidence", "Expected an evidence reference")
        with self._open() as root, directory(root, "evidence") as evidence:
            return parse_evidence(read(evidence, expected.content_id), expected.content_id)

    def verify_artifact(self, expected: ArtifactRef) -> None:
        ArtifactRef.validate(expected)
        with self._open() as root:
            self._verify_artifact(root, expected)

    @staticmethod
    def _verify_artifact(root: int, expected: ArtifactRef) -> None:
        if expected.kind == "evidence":
            with directory(root, "evidence") as evidence:
                parse_evidence(read(evidence, expected.content_id, sync=True), expected.content_id)
                with storage_errors():
                    os.fsync(evidence)
        else:
            _verify_fitted(root, expected.content_id)

    def _verify_dependencies(self, root: int, dependencies: tuple[Dependency, ...]) -> None:
        # The caller holds the sole owner lock throughout this walk.
        verified: set[Dependency] = set()
        active: set[ReceiptRef] = set()

        def verify(ref: Dependency) -> None:
            if ref in verified:
                return
            if isinstance(ref, ArtifactRef):
                self._verify_artifact(root, ref)
            else:
                require(ref not in active, "Cyclic receipt dependency")
                active.add(ref)
                result: StageReceipt | TestResult
                if ref.kind == "stage":
                    with self._entry(root, ref.key) as fd:
                        require(fd is not None, "Missing referenced stage receipt")
                        assert fd is not None
                        setup, prerequisites = _parse_reservation(
                            "stage",
                            ref.key,
                            read(fd, _RESERVATION),
                        )
                        receipt = _stage_status(root, fd, setup).receipt
                        require(receipt is not None, "Referenced stage did not complete")
                        assert receipt is not None
                        result = receipt
                else:
                    with directory(root, "tests") as index:
                        setup, prerequisites = _parse_reservation(
                            "test",
                            ref.key,
                            read(index, _test_reservation_name(ref.key)),
                        )
                    with directory(root, "test_results") as results:
                        result = _test_result(root, results, setup)
                same(asdict(result.reference), asdict(ref), "independently expected receipt")
                with directory(root, "registrations") as records:
                    context = self._registered_context(records, setup.raw["registration_id"])
                if ref.kind == "test":
                    same(scientific_test_key(context), setup.key, "registered test key")
                    same(context.source_id, setup.raw["source_id"], "registered test source")
                    same(
                        asdict(context.roles.test), setup.raw["calendar"], "registered test window"
                    )
                for dependency in (*prerequisites, *result.outputs):
                    verify(dependency)
                active.remove(ref)
            verified.add(ref)

        for dependency in dependencies:
            verify(dependency)

    def begin_stage(
        self,
        expected: Registration,
        inputs: StageInput,
        *,
        expected_outputs: tuple[ArtifactRef, ...] | None = None,
    ) -> StageHandle | StageReceipt:
        """Reserve a stage or return its verified historical completion and zero new work."""
        setup = _stage_reservation(expected, inputs)
        if expected_outputs is not None:
            validate_refs(expected_outputs, outputs=True)
        with self._locked() as root, directory(root, "registrations") as records:
            self._verify_registration(records, expected)
            self._verify_dependencies(root, inputs.dependencies)
            with self._entry(root, setup.key, create=True) as fd:
                assert fd is not None
                if not _match_stage(fd, setup):
                    with directory(root, "pending") as pending:
                        require(
                            publish(fd, pending, _RESERVATION, encode(setup.raw)),
                            "Stage reservation raced with an unexpected writer",
                        )
                    return StageHandle(self, setup, inputs.dependencies, expected_outputs)
                receipt = _stage_status(root, fd, setup).receipt
                if receipt is None:
                    raise StoreConflict("Stage was already reserved without a completion")
                if expected_outputs is not None:
                    require(receipt.outputs == expected_outputs, "Unexpected stage outputs")
                self._verify_dependencies(root, receipt.outputs)
                return receipt

    def inspect_stage(self, expected: Registration, inputs: StageInput) -> StageStatus | None:
        """Read exact historical state without reserving or resuming it."""
        setup = _stage_reservation(expected, inputs)
        with self._locked() as root, directory(root, "registrations") as records:
            self._verify_registration(records, expected)
            with self._entry(root, setup.key) as fd:
                if fd is None or not _match_stage(fd, setup):
                    return None
                status = _stage_status(root, fd, setup)
                if status.receipt is not None:
                    self._verify_dependencies(root, (*inputs.dependencies, *status.receipt.outputs))
                return status

    @contextmanager
    def _test_index(self, root: int) -> Iterator[tuple[int, int]]:
        with directory(root, "tests") as index, directory(root, "test_results") as results:
            yield index, results

    def evaluate_test(
        self,
        expected: Registration,
        request: TestRequest,
        evaluate: Callable[[TestTransaction], tuple[ArtifactRef, ...]],
    ) -> TestResult:
        """Consume the fixed split before evaluation, or return an exact verified cached result."""
        setup = _test_reservation(expected, request)
        reserve_name = _test_reservation_name(setup.key)
        result_name = _test_result_name(setup.key)
        with self._locked() as root, directory(root, "registrations") as records:
            self._verify_registration(records, expected)
            self._verify_dependencies(root, request.dependencies)
            with self._test_index(root) as (index, results):
                if _matches(read(index, reserve_name, optional=True), setup):
                    result = _test_result(root, results, setup)
                    self._verify_dependencies(root, result.outputs)
                    return result
                require(not _entry_exists(results, result_name), "Missing final test reservation")
                with directory(root, "pending") as pending:
                    require(
                        publish(index, pending, reserve_name, encode(setup.raw)),
                        "Final test reservation raced with an unexpected writer",
                    )
        # Only the process with the durable reservation can reach the callback.
        transaction = TestTransaction(
            setup.key,
            setup.request_id,
            expected.identity,
            expected.source_id,
            expected.roles.test,
        )
        outputs = evaluate(transaction)
        validate_refs(outputs, outputs=True)
        with self._locked() as root, self._test_index(root) as (index, results):
            require(_matches(read(index, reserve_name), setup), "Missing final test reservation")
            self._verify_dependencies(root, (*request.dependencies, *outputs))
            terminal = _terminal_record(setup, outputs) | {"source_id": expected.source_id}
            with directory(root, "pending") as pending:
                reference = _publish_completion(
                    root, pending, results, result_name, setup, terminal
                )
            return TestResult(reference, setup.request_id, expected.source_id, outputs, False)

    def read_test_result(self, expected: Registration, request: TestRequest) -> TestResult:
        """Render a matching historical result without any callback or provider."""
        setup = _test_reservation(expected, request)
        with self._locked() as root, directory(root, "registrations") as records:
            self._verify_registration(records, expected)
            with self._test_index(root) as (index, results):
                require(
                    _matches(read(index, _test_reservation_name(setup.key)), setup),
                    "Missing final test reservation",
                )
                result = _test_result(root, results, setup)
                self._verify_dependencies(root, (*request.dependencies, *result.outputs))
                return result


class StageHandle:
    """Mutating handle for the winning process. Lost handles cannot be reconstructed."""

    def __init__(
        self,
        store: StageStore,
        setup: _Reservation,
        dependencies: tuple[Dependency, ...],
        expected_outputs: tuple[ArtifactRef, ...] | None,
    ) -> None:
        self._store = store
        self._setup = setup
        self._dependencies = dependencies
        self._expected_outputs = expected_outputs
        self._owner_pid = os.getpid()
        self._history = AttemptHistory()
        self._uncertain = False

    @property
    def input_id(self) -> str:
        return self._setup.request_id

    @contextmanager
    def _write(self) -> Iterator[tuple[int, int, int]]:
        if self._owner_pid != os.getpid():
            raise StoreConflict("Stage handle belongs to a different process")
        setup = self._setup
        with self._store._locked() as root:
            if self._uncertain:
                raise StoreConflict("Stage handle experienced an uncertain publication failure")
            with self._store._entry(root, setup.key) as fd:
                require(fd is not None and _match_stage(fd, setup), "Missing stage reservation")
                assert fd is not None
                if _entry_exists(fd, _TERMINAL):
                    raise StoreConflict("Stage already has a terminal record")
                with directory(root, "pending") as pending:
                    yield root, fd, pending

    def record(self, attempt_id: str, transition: Transition) -> AttemptEvent:
        """Append and sync one legal attempt transition before returning it."""
        with self._write() as (_, fd, pending):
            event = self._history.next(attempt_id, transition)
            raw = self._history.record(self.input_id, event)
            self._uncertain = True
            require(
                publish(fd, pending, _event_name(event.sequence), encode(raw)),
                "Event sequence already published",
            )
            self._history.append(event, raw)
            self._uncertain = False
            return event

    def complete(
        self, outputs: tuple[ArtifactRef, ...], *, expected_counts: AttemptCounts
    ) -> StageReceipt:
        """Publish a terminal success only after files and exact terminal accounting verify."""
        validate_refs(outputs, outputs=True)
        AttemptCounts.validate(expected_counts)
        if self._expected_outputs is not None:
            require(outputs == self._expected_outputs, "Unexpected stage outputs")
        with self._write() as (root, fd, pending):
            history = self._verified_history(fd)
            require(
                history.counts == expected_counts and history.counts.unknown == 0,
                "Stage attempt accounting differs or contains unknown attempts",
            )
            self._store._verify_dependencies(root, (*self._dependencies, *outputs))
            raw = _stage_terminal(self._setup, history, outputs, "completed")
            self._uncertain = True
            reference = _publish_completion(root, pending, fd, _TERMINAL, self._setup, raw)
            return StageReceipt(
                reference,
                self.input_id,
                outputs,
                history.counts,
                False,
            )

    def abort(self) -> None:
        """Retain a durable failure with all known and unknown attempt counts."""
        with self._write() as (root, fd, pending):
            history = self._verified_history(fd)
            raw = _stage_terminal(self._setup, history, (), "failed")
            self._uncertain = True
            _publish_completion(root, pending, fd, _TERMINAL, self._setup, raw)

    def _verified_history(self, fd: int) -> AttemptHistory:
        history = _stage_history(fd, self.input_id)
        require(history.head == self._history.head, "Stage attempt history changed")
        return history


def _verify_fitted(root: int, content_id: str) -> None:
    # Reuse Task 5a's format in place. Reconstruction and independently expected
    # contract/provenance checks remain the fitted codec's separate responsibility.
    with directory(root, "fitted") as fitted, directory(fitted, "objects") as objects:
        with directory(objects, content_id) as fd:
            data = read(fd, "manifest.json", sync=True)
            manifest = json_record(data, ("runtime", "provenance", "files", "content_id"))
            same(manifest.pop("content_id"), content_id, "independent fitted artifact ID")
            same(digest("fitted-recipe", manifest), content_id, "fitted manifest content ID")
            runtime = manifest["runtime"]
            keys(runtime, _PUBLISHABLE_RUNTIME)
            require(
                all(type(value) is str and value for value in runtime.values()), "Invalid runtime"
            )
            provenance = manifest["provenance"]
            keys(provenance, ("fit_id", "freeze_id", "dataset_id", "target", "training", "stop"))
            for name in ("fit_id", "freeze_id", "dataset_id"):
                sha(provenance[name])
            target = provenance["target"]
            keys(target, tuple(TargetContext.__dataclass_fields__))
            require(target["project"] in ("churn", "activation"), "Unknown fitted target project")
            TargetContext(**target).validate(target["project"])
            lineages = [provenance["training"]]
            if provenance["stop"] is not None:
                lineages.append(provenance["stop"])
            for lineage in lineages:
                keys(lineage, ("request", "version", "row_start", "row_end", "label_as_of"))
                sha(lineage["request"])
                sha(lineage["version"])
                require(
                    clock(lineage["row_start"]) < clock(lineage["row_end"]),
                    "Invalid fitted lineage interval",
                )
                clock(lineage["label_as_of"])
            files = manifest["files"]
            require(
                type(files) is dict
                and "recipe.json" in files
                and files.keys() <= _FITTED_MEMBERS
                and set(os.listdir(fd)) == {"manifest.json", *files},
                "Unexpected or missing fitted artifact files",
            )
            for name, descriptor in files.items():
                keys(descriptor, ("size", "sha256"))
                integer(descriptor["size"])
                sha(descriptor["sha256"])
                payload = read(fd, name, sync=True)
                assert payload is not None
                same(
                    descriptor,
                    {"size": len(payload), "sha256": content_hash(payload)},
                    "fitted artifact member",
                )
                if name == "recipe.json":
                    require(type(decode(payload)) is dict, "Invalid embedded fitted recipe")
            with storage_errors():
                for directory_fd in (fd, objects, fitted):
                    os.fsync(directory_fd)
