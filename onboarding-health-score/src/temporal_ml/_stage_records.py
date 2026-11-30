"""Strict wire types and transitions for the durable stage store."""

from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from typing import Literal, TypeAlias

from ._artifact_json import decode, encode, integer, keys, require, same, sha
from ._stage_context import CalendarWindow, StagePurpose, _STAGE_PURPOSES, digest, token

ArtifactKind = Literal["evidence", "fitted"]
ReceiptKind = Literal["stage", "test"]
Transition = Literal[
    "requested", "optimizer_started", "backend_started", "completed", "failed", "reused"
]
EvidenceKind = Literal[
    "research", "inventory", "calibration", "policy", "bundle", "test", "diagnostic", "controls"
]
EVIDENCE_KINDS = {
    "research",
    "inventory",
    "calibration",
    "policy",
    "bundle",
    "test",
    "diagnostic",
    "controls",
}
_TRANSITIONS = {
    "requested",
    "optimizer_started",
    "backend_started",
    "completed",
    "failed",
    "reused",
}
_OUTCOMES = {"completed", "failed", "reused"}
_STATES = {"unknown", "failed", "completed"}
EMPTY_EVENT_HEAD = digest("stage-events", [])


@dataclass(frozen=True)
class ArtifactRef:
    kind: ArtifactKind
    content_id: str

    def validate(self) -> None:
        require(
            type(self) is ArtifactRef and self.kind in ("evidence", "fitted"),
            "Invalid artifact reference kind",
        )
        sha(self.content_id)


@dataclass(frozen=True)
class ReceiptRef:
    kind: ReceiptKind
    key: str
    content_id: str

    def validate(self) -> None:
        require(
            type(self) is ReceiptRef and self.kind in ("stage", "test"),
            "Invalid receipt reference kind",
        )
        sha(self.key)
        sha(self.content_id)


Dependency: TypeAlias = ArtifactRef | ReceiptRef


def validate_refs(value: tuple, *, outputs: bool = False) -> None:
    require(type(value) is tuple and (not outputs or bool(value)), "Invalid reference inventory")
    for ref in value:
        if type(ref) is ArtifactRef:
            ref.validate()
        elif not outputs and type(ref) is ReceiptRef:
            ref.validate()
        else:
            raise ValueError("Unexpected reference type in inventory")
    require(len(set(value)) == len(value), "Duplicate references in inventory")


def _ref(raw: dict) -> Dependency:
    require(type(raw) is dict, "Invalid reference record")
    if raw.get("kind") in ("stage", "test"):
        keys(raw, ("kind", "key", "content_id"))
        receipt = ReceiptRef(**raw)
        receipt.validate()
        return receipt
    keys(raw, ("kind", "content_id"))
    artifact = ArtifactRef(**raw)
    artifact.validate()
    return artifact


def parse_outputs(raw: list) -> tuple[ArtifactRef, ...]:
    require(type(raw) is list, "Invalid outputs array")
    outputs = []
    for item in raw:
        ref = _ref(item)
        require(type(ref) is ArtifactRef, "Invalid artifact output reference")
        assert isinstance(ref, ArtifactRef)
        outputs.append(ref)
    result = tuple(outputs)
    validate_refs(result, outputs=True)
    return result


@dataclass(frozen=True)
class StageInput:
    purpose: StagePurpose
    slot: str
    settings_id: str
    dependencies: tuple[Dependency, ...] = ()

    def validate(self) -> None:
        require(
            type(self) is StageInput
            and type(self.purpose) is str
            and self.purpose in _STAGE_PURPOSES,
            "Invalid stage purpose",
        )
        token(self.slot)
        sha(self.settings_id)
        validate_refs(self.dependencies)


@dataclass(frozen=True)
class TestRequest:
    bundle_id: str
    selected_inventory_id: str
    comparator_ids: tuple[str, ...]
    calibration_ids: tuple[str, ...]
    cohort_policy_id: str
    filter_policy_id: str
    dependencies: tuple[Dependency, ...] = ()

    def validate(self) -> None:
        require(type(self) is TestRequest, "Expected a declared final test request")
        for value in (
            self.bundle_id,
            self.selected_inventory_id,
            self.cohort_policy_id,
            self.filter_policy_id,
        ):
            sha(value)
        for inventory in (self.comparator_ids, self.calibration_ids):
            require(type(inventory) is tuple, "Expected immutable test inventory")
            for value in inventory:
                sha(value)
            require(len(set(inventory)) == len(inventory), "Duplicate test inventory identifiers")
        validate_refs(self.dependencies)


@dataclass(frozen=True)
class TestTransaction:
    """Storage transaction metadata for the callback, with no provider authority."""

    test_key: str
    request_id: str
    registration_id: str
    source_id: str
    window: CalendarWindow


@dataclass(frozen=True)
class AttemptCounts:
    requested: int = 0
    optimizer_started: int = 0
    backend_started: int = 0
    completed: int = 0
    failed: int = 0
    reused: int = 0
    unknown: int = 0

    def validate(self) -> None:
        require(type(self) is AttemptCounts, "Expected stage attempt counts")
        for field in fields(self):
            integer(getattr(self, field.name))
        require(
            self.optimizer_started <= self.requested
            and self.backend_started <= self.requested
            and self.requested == self.completed + self.failed + self.reused + self.unknown,
            "Inconsistent attempt accounting",
        )


@dataclass(frozen=True)
class AttemptEvent:
    sequence: int
    attempt_id: str
    transition: Transition


@dataclass(frozen=True)
class StageReceipt:
    reference: ReceiptRef
    input_id: str
    outputs: tuple[ArtifactRef, ...]
    counts: AttemptCounts
    replayed: bool

    @property
    def new_optimizer_started(self) -> int:
        return 0 if self.replayed else self.counts.optimizer_started

    @property
    def new_backend_started(self) -> int:
        return 0 if self.replayed else self.counts.backend_started


@dataclass(frozen=True)
class StageStatus:
    state: Literal["unknown", "failed", "completed"]
    counts: AttemptCounts
    events: tuple[AttemptEvent, ...]
    receipt: StageReceipt | None = None


@dataclass(frozen=True)
class TestResult:
    reference: ReceiptRef
    request_id: str
    source_id: str
    outputs: tuple[ArtifactRef, ...]
    replayed: bool


class AttemptHistory:
    def __init__(self) -> None:
        self.head = EMPTY_EVENT_HEAD
        self.events: list[AttemptEvent] = []
        self._attempts: dict[str, set[Transition]] = {}
        self._counts = dict.fromkeys(_TRANSITIONS, 0)

    def next(self, attempt_id: str, transition: Transition) -> AttemptEvent:
        sha(attempt_id)
        require(
            type(transition) is str and transition in _TRANSITIONS,
            "Unknown attempt transition",
        )
        previous = self._attempts.get(attempt_id)
        if transition == "requested":
            require(previous is None, "Attempt already requested")
        else:
            require(
                previous is not None and not previous & _OUTCOMES and transition not in previous,
                "Attempt request is missing or attempt transition already recorded",
            )
            assert previous is not None
            physical = previous & {"optimizer_started", "backend_started"}
            if transition == "completed":
                require(bool(physical), "Physical completion requires a start")
            elif transition == "reused":
                require(not physical, "Reuse cannot follow a physical start")
        return AttemptEvent(len(self.events) + 1, attempt_id, transition)

    def record(self, input_id: str, event: AttemptEvent) -> dict:
        return {
            "schema_version": 1,
            "input_id": input_id,
            "previous": self.head,
            **asdict(event),
        }

    def append(self, event: AttemptEvent, record: dict) -> None:
        self.head = digest("stage-event", record)
        self.events.append(event)
        self._attempts.setdefault(event.attempt_id, set()).add(event.transition)
        self._counts[event.transition] += 1

    @property
    def counts(self) -> AttemptCounts:
        unknown = self._counts["requested"] - sum(self._counts[name] for name in _OUTCOMES)
        return AttemptCounts(**self._counts, unknown=unknown)


def json_record(data: bytes | None, members: tuple[str, ...], *, version: int = 1) -> dict:
    require(data is not None, "Missing durable stage record")
    assert data is not None
    raw = decode(data)
    keys(raw, ("schema_version", *members))
    same(raw["schema_version"], version, "stage store record version")
    return raw


def content_hash(data: bytes) -> str:
    return sha256(data).hexdigest()


def evidence_record(kind: EvidenceKind, data: bytes) -> dict:
    require(type(kind) is str and kind in EVIDENCE_KINDS, "Unknown evidence purpose")
    require(type(data) is bytes, "Expected canonical evidence bytes")
    raw = decode(data)
    require(type(raw) is dict, "Expected an evidence JSON object")
    return {
        "schema_version": 1,
        "kind": kind,
        "size": len(data),
        "sha256": content_hash(data),
        "payload": raw,
    }


def parse_evidence(data: bytes | None, expected_id: str) -> bytes:
    record = json_record(data, ("kind", "size", "sha256", "payload"))
    require(digest("stage-evidence", record) == expected_id, "Evidence content ID mismatch")
    payload = encode(record["payload"])
    same(record, evidence_record(record["kind"], payload), "evidence size, digest or kind")
    return payload
