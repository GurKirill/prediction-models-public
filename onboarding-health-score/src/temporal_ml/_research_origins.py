"""Immutable descriptions of inputs consulted by a completed live DEV selection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .models import Family
    from .sampling import Treatment


def encoded(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def scope_id(domain: str, value) -> str:
    raw = encoded(value).encode()
    return sha256(
        b"research-origins-v1\0" + domain.encode() + b"\0" + len(raw).to_bytes(8, "big") + raw
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class ParentRow:
    org_id: str
    cutoff: str
    role_date: str
    ready: str


@dataclass(frozen=True, slots=True)
class ParentKeys:
    parent_id: str
    fold: int
    row_start: str
    row_end: str
    label_as_of: str
    assigned_hash: str
    membership_hash: str
    membership: tuple[tuple[str, int], ...]
    rows: tuple[ParentRow, ...]
    dataset_id: str
    feature_scope_id: str
    population_scope_id: str
    source_json: str
    target_json: str


@dataclass(frozen=True, slots=True)
class SourceScopes:
    population_scope_id: str
    population_reads_json: str
    feature_scope_id: str
    feature_reads_json: str


@dataclass(frozen=True, slots=True)
class KeyScope:
    keys_id: str
    rows: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class AllocationProof:
    request_id: str
    physical_version: str
    evaluable_version: str
    assigned_keys_id: str
    evaluable_keys_id: str
    provenance_json: str
    parent_request_id: str | None
    purpose: str
    row_start: str
    row_end: str
    membership_hash: str | None
    ready: tuple[str, ...]
    reasons: tuple[str, ...]
    physical_counts: tuple[tuple[str, int], ...]
    evaluable_counts: tuple[tuple[str, int], ...]
    role: str
    fold: int
    leg: int | None
    label_as_of: str

    @property
    def proof_id(self) -> str:
        return scope_id("allocation-proof", asdict(self))


@dataclass(frozen=True, slots=True)
class StudyOrigin:
    family: Family
    parent_id: str
    winner: int
    params_json: str
    fixed_count: int | None
    max_label_as_of: str
    allocation_ids: tuple[str, ...]
    trial_evidence_id: str

    @property
    def origin_id(self) -> str:
        return scope_id("study", asdict(self))


Phase = Literal["screen", "confirmation"]
RatioStatus = Literal[
    "no_ratio",
    "incomplete",
    "allocation_failed",
    "parent_fit_failed",
    "ineligible",
    "scoring_failed",
    "consulted",
    "confirmed",
]


@dataclass(frozen=True, slots=True)
class RatioOrigin:
    phase: Phase
    family: Family
    method: Treatment
    parent_id: str
    settings_origin_id: str
    path_ids: tuple[str, ...]
    chosen_ratio: float | None
    release_eligible: bool
    status: RatioStatus


@dataclass(frozen=True, slots=True)
class PathProof:
    path_id: str
    evidence_id: str
    transcript_json: str
    fit_identity: str | None


@dataclass(frozen=True, slots=True)
class ActivationNatural:
    requested: Literal["none"] = "none"
    kind: Literal["activation_natural"] = "activation_natural"


@dataclass(frozen=True, slots=True)
class WithinA:
    treatment_decision_id: str
    nominee: Treatment
    confirmation_status: str
    diagnostic_method: Treatment
    requested: Treatment
    kind: Literal["within_A"] = "within_A"


@dataclass(frozen=True, slots=True)
class BMethodOnly:
    a_policy_id: str
    verified_a_run_json: str
    family_match: bool
    applicable: bool
    requested: Treatment
    within_world_confirmation: Literal[False] = False
    kind: Literal["B_method_only"] = "B_method_only"


@dataclass(frozen=True, slots=True)
class NaturalPath:
    family: Family
    branch: str
    fold: int
    fit_identity: str
    parent_id: str
    validation_id: str
    settings_origin_id: str
    ratio_status: Literal["no_ratio"] = "no_ratio"


@dataclass(frozen=True, slots=True)
class ResearchOrigins:
    context_json: str
    source_scopes: SourceScopes
    manifest_id: str
    matrix_evidence_id: str
    family_decision_id: str
    winner: Family
    best_ml: Family
    family_label_as_of: str
    selection_max_label_as_of: str
    method_origin: ActivationNatural | WithinA | BMethodOnly
    studies: tuple[StudyOrigin, ...]
    ratios: tuple[RatioOrigin, ...]
    parents: tuple[ParentKeys, ...]
    allocations: tuple[AllocationProof, ...]
    key_scopes: tuple[KeyScope, ...]
    paths: tuple[PathProof, ...]
    natural_paths: tuple[NaturalPath, ...]
    latest_comparator_origins: tuple[tuple[str, str], ...]

    def to_bytes(self) -> bytes:
        return encoded({"schema": "research-origins-v1", **asdict(self)}).encode()
