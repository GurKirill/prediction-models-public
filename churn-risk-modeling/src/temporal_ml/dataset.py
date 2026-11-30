"""Issue and resolve immutable development-only temporal allocations."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from hashlib import sha256
import json
from numbers import Integral
import re
from types import MappingProxyType
from typing import Protocol
from weakref import ReferenceType, ref

import numpy as np
import pandas as pd

from ._research_driver import _guarded, _ordinary
from ._research_origins import ParentKeys, ParentRow, SourceScopes, encoded
from ._research_source import ResearchAuthorityError
from .config import Config, as_utc, utc_series
from .labels import activation_labels, churn_labels
from .pit import PITLoader, PUBLIC_TABLES, ReadAudit
from .population import build_population
from .preprocessing import FeatureContract
from .splits import (
    Fold,
    LabelBlock,
    NestedAllocations,
    _times,
    make_nested_allocations,
    make_role_splits,
    nominal_outer_splits,
    validate_protocol_folds,
)

RowKey = tuple[str, str]
_KEYS = ["org_id", "cutoff_ts"]
_SCOPE = ("selection", "resource_profile")


# The feature API sees only observable columns of the reviewed public schema. A caller
# may additionally carry effective label availability in its population source.
_FEATURE_COLUMNS = {
    "organizations": {
        "org_id",
        "signup_ts",
        "venue_type",
        "discipline",
        "region",
        "acquisition_channel",
        "declared_team_size",
        "is_internal",
        "mobile_tracking_enabled",
    },
    "subscription_events": {
        "org_id",
        "event_id",
        "event_type",
        "plan_id",
        "lapse_reason",
        "event_ts",
        "ingested_ts",
    },
    "user_events": {
        "org_id",
        "event_id",
        "user_id",
        "event_type",
        "role_after",
        "event_ts",
        "ingested_ts",
    },
    "activity_daily": {
        "org_id",
        "user_id",
        "date",
        "event_type",
        "platform",
        "batch_id",
        "feature_area",
        "event_count",
        "ingested_ts",
    },
    "onboarding_step_events": {"org_id", "step_code", "completed_ts", "ingested_ts"},
    "plans": {
        "plan_id",
        "version_id",
        "tier",
        "price",
        "seat_limit",
        "valid_from",
        "valid_to",
        "known_ts",
    },
    "tracking_incidents": {
        "incident_id",
        "version_id",
        "platform",
        "start_ts",
        "end_ts",
        "announced_ts",
        "known_ts",
        "resolution_announced_ts",
    },
}


def _json_default(value):
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in fields(value)}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if value is pd.NA or value is pd.NaT:
        return None
    raise TypeError(f"Unsupported identity data type: {type(value).__name__}")


def _digest(*parts):
    encoded = json.dumps(
        parts,
        default=_json_default,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return sha256(encoded.encode("ascii")).hexdigest()


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a lowercase SHA-256 identity")


def _row_keys(frame) -> tuple[RowKey, ...]:
    times = utc_series(frame.cutoff_ts, midnight=True)
    orgs = frame.org_id
    if not all(isinstance(o, str) and o.strip() for o in orgs):
        raise ValueError("Every organization key must be a nonempty raw string")
    clocks = {t: t.isoformat() for t in times.unique()}
    keys = tuple((o, clocks[t]) for o, t in zip(orgs, times, strict=True))
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate organization / prediction date")
    return keys


def key_digest(keys: pd.DataFrame) -> str:
    """Fingerprint ordered raw UTF-8 organization IDs and full UTC prediction times."""
    return _digest("row-keys-v1", _row_keys(keys))


def _frame_hash(frame):
    # Hash columns separately to bound temporary memory. Include logical types and nulls.
    parts = []
    for name, series in frame.items():
        values = series.astype(object).where(series.notna(), None).tolist()
        parts.append((name, str(series.dtype), _digest(values)))
    return _digest("frame-v1", len(frame), parts)


@dataclass(frozen=True)
class SourceIdentity:
    """Sorted (public table name, exact verified public-file digest) entries."""

    tables: tuple[tuple[str, str], ...]

    def __post_init__(self):
        if type(self.tables) is not tuple or not self.tables:
            raise ValueError("A public source manifest is required")
        names = []
        for pair in self.tables:
            if type(pair) is not tuple or len(pair) != 2 or pair[0] not in PUBLIC_TABLES:
                raise ValueError("Only public warehouse table identities are permitted")
            _sha(pair[1])
            names.append(pair[0])
        if names != sorted(set(names)):
            raise ValueError("Source tables must be unique and sorted")


@dataclass(frozen=True)
class TargetSpec:
    project: str
    d: int
    horizon: int
    grace: int
    lag: int
    outcome_start_day: int
    outcome_weeks: int
    min_active_weeks: int
    exclude_incidents: bool
    retry_days: int

    @classmethod
    def from_config(cls, project: str, config: Config, *, exclude_incidents: bool = True):
        if project not in {"activation", "churn"} or type(exclude_incidents) is not bool:
            raise ValueError("Invalid target project or incident policy")
        if project == "churn" and not exclude_incidents:
            raise ValueError("Incident sensitivity applies to activation only")
        return cls(
            project,
            config.activation_days,
            config.churn_horizon_days,
            config.churn_grace_days,
            config.label_lag_days,
            config.activation_outcome_start_day,
            config.activation_outcome_weeks,
            config.activation_min_weeks,
            exclude_incidents,
            config.retry_days,
        )

    def _resolve_labels(
        self, loader: PITLoader, rows: pd.DataFrame, authority: pd.Timestamp
    ) -> pd.DataFrame:
        if self.project == "churn":
            return churn_labels(
                loader, rows, self.horizon, self.grace, authority, lag_buffer=self.lag
            )
        return activation_labels(
            loader,
            rows,
            self.d,
            authority,
            lag_buffer=self.lag,
            outcome_start_day=self.outcome_start_day,
            outcome_weeks=self.outcome_weeks,
            min_active_weeks=self.min_active_weeks,
            exclude_incidents=self.exclude_incidents,
        )


class FeatureBuilder(Protocol):
    def __call__(
        self, population: pd.DataFrame, cutoffs: None, loader: PITLoader, *, retry_days: int
    ) -> pd.DataFrame: ...


@dataclass(frozen=True)
class ScopedRead:
    """Original requested filters and actual PIT audit; None denotes a global filter."""

    audit: ReadAudit
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    org_ids: tuple[str, ...] | None


class _ReadRecorder(PITLoader):
    """Forward reads unchanged while retaining their actual warehouse scopes."""

    def __init__(
        self, source: PITLoader, *, feature_cohorts: dict[pd.Timestamp, set[str]] | None = None
    ):
        self._source = source
        self._feature_cohorts = feature_cohorts
        self.reads: list[ScopedRead] = []

    def has_table(self, table: str) -> bool:
        return self._source.has_table(table)

    def read(self, table, cutoff, **kwargs):
        orgs = kwargs.get("org_ids")
        if self._feature_cohorts is not None:
            permitted = self._feature_cohorts.get(as_utc(cutoff, midnight=True))
            if permitted is None or orgs is not None and not permitted.issuperset(orgs):
                raise ValueError("Feature read exceeds its development prediction cohort")
            if orgs is None and "org_id" in _FEATURE_COLUMNS.get(table, set()):
                orgs = tuple(sorted(permitted))
                kwargs["org_ids"] = orgs
        result, audit = self._source.read(table, cutoff, **kwargs)
        start, end = kwargs.get("start"), kwargs.get("end")
        self.reads.append(
            ScopedRead(
                audit,
                as_utc(start) if start is not None else None,
                as_utc(end) if end is not None else None,
                None if orgs is None else tuple(sorted(set(orgs))),
            )
        )
        if self._feature_cohorts is not None:
            extra = set(result.columns) - _FEATURE_COLUMNS[table]
            if extra:
                result = result.drop(columns=list(extra))
        return result, audit


@dataclass(frozen=True)
class BlockRequest:
    identity: str
    parent: str | None
    role: str
    purpose: str
    mode: str
    fold: int | None
    leg: int | None
    row_start: pd.Timestamp
    row_end: pd.Timestamp
    label_as_of: pd.Timestamp
    positions: tuple[int, ...]
    keys_hash: str
    membership_hash: str | None
    target: TargetSpec
    source: SourceIdentity
    dataset_identity: str
    config_digest: str
    protocol_digest: str
    registry_digest: str
    trial_budget: int


def _subset(positions: Iterable[int], length: int) -> tuple[int, ...]:
    selected = tuple(positions)
    if any(
        not isinstance(i, Integral) or isinstance(i, (np.bool_, bool)) or not 0 <= i < length
        for i in selected
    ):
        raise ValueError("Invalid positional subset")
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate positions in subset")
    return tuple(map(int, selected))


@dataclass(frozen=True, eq=False)
class DatasetBlock:
    request: BlockRequest
    read_scope: str
    label_reads: tuple[ScopedRead, ...]
    label_definition: tuple
    _raw: pd.DataFrame = field(repr=False)
    _labels: pd.DataFrame = field(repr=False)
    _keys: tuple[RowKey, ...] = field(repr=False)
    _view: tuple[int, ...] = field(repr=False)
    _resolution: str
    _all_feature_reads: tuple[ScopedRead, ...] = field(repr=False)

    @property
    def label_audits(self) -> tuple[ReadAudit, ...]:
        return tuple(read.audit for read in self.label_reads)

    @property
    def feature_reads(self) -> tuple[ScopedRead, ...]:
        """Select contributing own-cutoff batches, retaining their original scope/counts."""
        orgs_by_cutoff: dict[str, set[str]] = defaultdict(set)
        for org, cutoff in self.row_keys:
            orgs_by_cutoff[cutoff].add(org)
        matches = []
        for read in self._all_feature_reads:
            cohort = orgs_by_cutoff.get(read.audit.cutoff.isoformat())
            if cohort and (read.org_ids is None or not cohort.isdisjoint(read.org_ids)):
                matches.append(read)
        return tuple(matches)

    @property
    def row_keys(self) -> tuple[RowKey, ...]:
        return tuple(self._keys[i] for i in self._view)

    @property
    def assigned_hash(self) -> str:
        return _digest("row-keys-v1", self.row_keys)

    @property
    def version(self) -> str:
        return _digest("block-view-v1", self._resolution, self.assigned_hash)

    @property
    def metadata(self) -> pd.DataFrame:
        return self._labels.iloc[list(self._view)].reset_index(drop=True).copy()

    @property
    def keys(self) -> pd.DataFrame:
        return self.metadata[_KEYS]

    @property
    def x(self) -> pd.DataFrame:
        positions = [self.request.positions[i] for i in self._view]
        result = self._raw.iloc[positions].reset_index(drop=True).copy()
        result.attrs["row_keys"] = self.row_keys
        result.attrs["read_audits"] = tuple(r.audit for r in self.feature_reads)
        return result

    @property
    def y(self) -> pd.Series:
        result = self.metadata["label"]
        result.attrs["row_keys"] = self.row_keys
        return result

    @property
    def evaluable(self) -> pd.Series:
        return self.metadata.label.notna()

    @property
    def counts(self) -> dict[str, int]:
        meta = self.metadata
        valid = meta.loc[meta.label.notna()]
        pos = valid.loc[valid.label.eq(1)]
        result = dict(
            physical=len(meta),
            evaluable=len(valid),
            neg=len(valid) - len(pos),
            pos=len(pos),
            orgs=len(set(valid.org_id)),
            positive_orgs=len(set(pos.org_id)),
            immature=int(meta.reason.eq("immature").sum()),
            incident=int(meta.reason.eq("incident").sum()),
        )
        if self.request.target.project == "churn":
            result["lapse_ids"] = len(set(pos.lapse_event_id.dropna()))
        return result

    def take(self, positions: Iterable[int]) -> "DatasetBlock":
        """Joint positional slice. Preserve the complete actual target-read scope."""
        selected = _subset(positions, len(self._view))
        return DatasetBlock(
            self.request,
            self.read_scope,
            self.label_reads,
            self.label_definition,
            self._raw,
            self._labels,
            self._keys,
            tuple(self._view[i] for i in selected),
            self._resolution,
            self._all_feature_reads,
        )

    def _verify_resolution(self) -> None:
        req = self.request
        ready = self._labels.label_available_at.le(req.label_as_of)
        read_scope = _digest(
            "target-read-scope",
            req.identity,
            tuple(k for k, keep in zip(self.row_keys, ready, strict=True) if keep),
            self.label_reads,
        )
        if (
            self.assigned_hash != req.keys_hash
            or read_scope != self.read_scope
            or self._resolution
            != _digest(req.identity, read_scope, self.label_definition, _frame_hash(self._labels))
        ):
            raise ResearchAuthorityError(
                "Physical keys, availability, target or scoped reads changed"
            )

    def take_evaluable(self) -> "DatasetBlock":
        return self.take(np.flatnonzero(self.evaluable))


@dataclass(frozen=True)
class BlockCheck:
    request: BlockRequest
    sufficient: bool
    issues: tuple[str, ...]
    counts: Mapping[str, int]
    assigned_hash: str
    evaluable_hash: str
    version: str
    min_class: int
    min_orgs: int
    full_coverage: bool
    allowed_start: pd.Timestamp
    allowed_end: pd.Timestamp
    earliest_feasible_cutoff: pd.Timestamp | None


@dataclass(frozen=True)
class Preflight:
    blocks: tuple[BlockCheck, ...]

    @property
    def sufficient(self) -> bool:
        return bool(self.blocks) and all(b.sufficient for b in self.blocks)


class DevelopmentDataset:
    """Own a single frozen public input/feature universe. Resolve only issued requests."""

    def __init__(
        self,
        loader: PITLoader,
        config: Config,
        project: str,
        target: TargetSpec,
        source: SourceIdentity,
        contract: FeatureContract,
        build_features: FeatureBuilder,
        *,
        protocol_digest: str,
        _execution=None,
    ):
        if _execution is not None:
            _execution.bind_dataset(self)
        validate_protocol_folds(config)
        _sha(protocol_digest)
        _sha(contract.registry_digest)
        expected = TargetSpec.from_config(
            project, config, exclude_incidents=target.exclude_incidents
        )
        if _digest(target) != _digest(expected) or project != contract.project:
            raise ValueError("Configured calendar, feature project and target must agree")
        variant = contract.variant
        if project == "activation":
            variant, marker, declared_age = variant.rpartition(":d")
            if not variant or not marker or declared_age != str(target.d):
                raise ValueError("Activation feature age must match the configured prediction age")
        if set(dict(source.tables)) != {t for t in PUBLIC_TABLES if loader.has_table(t)}:
            raise ValueError("Source identity must name precisely the supplied public tables")
        self._config_digest = _digest(config)
        self._contract_digest = _digest(contract)
        self._protocol_digest = protocol_digest
        self._registry_digest = contract.registry_digest
        self._variant = variant
        self._loader, self._config, self._target, self._source = loader, config, target, source
        self._issued: dict[tuple, BlockRequest] = {}
        self._cache: dict[str, DatasetBlock] = {}
        self._resolved: dict[str, ReferenceType[DatasetBlock]] = {}
        self._resolution_ids: dict[str, str] = {}
        self._request_proofs: dict[str, str] = {}
        self._parent_scopes: dict[str, str] = {}
        self._missing: set[int] = set()
        self._nested: dict[int | None, NestedAllocations] = {}
        empty = pd.DataFrame(
            {k: pd.Series(dtype="datetime64[ns, UTC]") for k in ("signup_ts", "cutoff_ts")}
        )
        self._dev = make_role_splits(empty, config, project)["development"]
        pop_reader = _ReadRecorder(loader)
        parts = self._populations(pop_reader)
        self._population_reads = tuple(pop_reader.reads)
        self._population_audits = tuple(a for part in parts for a in part.attrs["read_audits"])
        pop = pd.concat(parts, ignore_index=True)
        pop.attrs.clear()
        self._keys = _row_keys(pop)
        self._dates, _, self._readiness = _times(pop, project, config)
        if not (self._dates.ge(self._dev.row_start) & self._dates.lt(self._dev.row_end)).all():
            raise ValueError("Population contains rows outside development")
        self._pop = pop
        inputs = pop[[*_KEYS, "signup_ts"]].copy()
        cohorts = {
            cutoff: set(group.org_id) for cutoff, group in inputs.groupby("cutoff_ts", sort=False)
        }
        feature_reader = _ReadRecorder(loader, feature_cohorts=cohorts)
        built = build_features(inputs, None, feature_reader, retry_days=target.retry_days)
        contract.validate(built)
        if (
            built.attrs.get("row_keys") != self._keys
            or len(built) != len(pop)
            or built.attrs.get("registry_digest") != contract.registry_digest
        ):
            raise ValueError("Feature callback returned a different registry or key order")
        reads = built.attrs.get("read_audits")
        if not isinstance(reads, tuple) or not all(isinstance(a, ReadAudit) for a in reads):
            raise ValueError("Feature callback must return actual PIT read audits")
        self._feature_reads = tuple(feature_reader.reads)
        if reads != tuple(read.audit for read in self._feature_reads):
            raise ValueError("Feature audits disagree with actual callback reads")
        self._raw = built.reset_index(drop=True).copy()
        self._raw.attrs = {"registry_digest": contract.registry_digest}
        raw_hash = _frame_hash(self._raw)
        self._feature_values = {_digest("row-keys-v1", self._keys): raw_hash}
        self._feature_identity = _digest(
            "raw-features-v1",
            project,
            source,
            contract,
            self._keys,
            raw_hash,
            self._feature_reads,
            self._population_reads,
        )
        self._raw.attrs["feature_read_scope"] = self._feature_identity
        self._identity = _digest(
            "development-v5",
            config,
            target,
            source,
            protocol_digest,
            self._feature_identity,
            _frame_hash(self._readiness.to_frame("ready")),
        )
        self._population_scope_id = _digest("population-reads-v1", self._population_reads)
        self._source_scopes = self._scopes()
        self._allocate()
        for fold in range(1, (config.outer_folds or 0) + 1):
            parent = self.request("outer_train", fold=fold)
            self._parent_scopes[parent.identity] = _digest(
                "bucket-parent-v1", self._parent_rows(parent)
            )

    def verify_bindings(self, config: Config, contract: FeatureContract) -> None:
        """Authenticate caller-supplied modeling inputs against construction-time bytes."""
        if _digest(config) != self._config_digest or _digest(contract) != self._contract_digest:
            raise ValueError("Development config or feature contract binding mismatch")

    @property
    def identity(self) -> str:
        return self._identity

    @property
    def feature_identity(self) -> str:
        return self._feature_identity

    @property
    def population_audits(self) -> tuple[ReadAudit, ...]:
        return self._population_audits

    @property
    def feature_reads(self) -> tuple[ScopedRead, ...]:
        return self._feature_reads

    @property
    def population_reads(self) -> tuple[ScopedRead, ...]:
        return self._population_reads

    def membership(self, fold: int | None = None) -> tuple[tuple[str, int], ...]:
        return self._nested[fold].membership

    def _populations(self, loader):
        dev, target = self._dev, self._target
        if target.project == "activation":
            delay = pd.Timedelta(days=target.d)
            return [
                build_population(
                    loader,
                    dev.row_end + delay,
                    project="activation",
                    d=target.d,
                    since=dev.row_start + delay,
                    retry_days=target.retry_days,
                )
            ]
        return [
            build_population(loader, at, project="churn", retry_days=target.retry_days)
            for at in pd.date_range(dev.row_start, dev.row_end, inclusive="left", freq="MS")
        ]

    def _issue(
        self, role, block, parent, *, fold=None, leg=None, purpose="selection", buckets=None
    ):
        positions = block.indices
        if parent is not None:
            if block.label_as_of > parent.label_as_of or not set(positions).issubset(
                parent.positions
            ):
                raise ValueError("Allocation exceeds parent keys or label authority")
        keys_hash = _digest("row-keys-v1", tuple(self._keys[i] for i in positions))
        parent_id = None if parent is None else parent.identity
        budget = (
            40
            if purpose == "resource_profile"
            else {"quick": 8, "medium": 20, "full": 40}[self._config.mode]
        )
        ident = _digest(
            "allocation-v1",
            budget,
            self._identity,
            parent_id,
            role,
            purpose,
            fold,
            leg,
            block.row_start,
            block.row_end,
            block.label_as_of,
            positions,
            keys_hash,
            buckets,
        )
        request = BlockRequest(
            ident,
            parent_id,
            role,
            purpose,
            self._config.mode,
            fold,
            leg,
            block.row_start,
            block.row_end,
            block.label_as_of,
            positions,
            keys_hash,
            buckets,
            self._target,
            self._source,
            self._identity,
            self._config_digest,
            self._protocol_digest,
            self._registry_digest,
            budget,
        )
        if keys_hash not in self._feature_values:
            self._feature_values[keys_hash] = _frame_hash(self._raw.iloc[list(positions)])
        self._request_proofs[ident] = _digest(request)
        self._issued[role, fold, leg, purpose] = request
        return request

    def _allocate(self):
        pop, cfg, project = self._pop, self._config, self._target.project
        dev = make_role_splits(pop, cfg, project)["development"]
        self._dev = dev
        physical = LabelBlock(tuple(range(len(pop))), dev.label_as_of, dev.row_start, dev.row_end)
        root = self._issue("dev_root", physical, None)
        self._issue("inspect_dev", physical, root)
        final = self._issue("final_dev", dev, root)
        parents: list[tuple[int | None, Fold | None, BlockRequest]] = []
        for i, (outer, present) in enumerate(nominal_outer_splits(pop, cfg, project), 1):
            if not present:
                self._missing.add(i)
            train = LabelBlock(
                outer.train_indices, outer.label_as_of, dev.row_start, outer.validation_start
            )
            val = LabelBlock(
                outer.validation_indices,
                dev.label_as_of,
                outer.validation_start,
                outer.validation_end,
            )
            parent = self._issue("outer_train", train, root, fold=i)
            self._issue("outer_validation", val, root, fold=i)
            parents.append((i, outer, parent))
        parents.append((None, None, final))
        for fold, outer_parent, parent in parents:
            nested = make_nested_allocations(pop, cfg, project, outer_parent)
            self._nested[fold] = nested
            self._issue_nested(parent, nested, fold, "selection")
        if (
            cfg.mode == "medium"
            and cfg.world == "A"
            and cfg.seed == 2021
            and self._target == TargetSpec.from_config(project, Config())
            and self._variant == "production"
        ):
            resource = self._issue("final_dev", dev, root, purpose="resource_profile")
            self._issue_nested(resource, self._nested[None], None, "resource_profile")

    def _issue_nested(self, parent, nested, fold, purpose):
        for leg in nested.legs:
            kw = dict(fold=fold, leg=leg.leg, purpose=purpose, buckets=nested.membership_hash)
            train = self._issue("inner_train", leg.train, parent, **kw)
            self._issue("objective", leg.objective, parent, **kw)
            if leg.stop is not None and leg.optimizer is not None:
                self._issue("stop", leg.stop, train, **kw)
                self._issue("optimizer", leg.optimizer, train, **kw)

    def request(
        self,
        role: str,
        *,
        fold: int | None = None,
        leg: int | None = None,
        purpose: str = "selection",
    ) -> BlockRequest:
        if fold is not None and type(fold) is not int or leg is not None and type(leg) is not int:
            raise ValueError("Invalid nominal fold or leg")
        req = self._issued.get((role, fold, leg, purpose))
        if req is None:
            raise ValueError("No such development allocation")
        return req

    def _scopes(self) -> SourceScopes:
        def reads_json(reads):
            return json.dumps(
                reads, default=_json_default, sort_keys=True, separators=(",", ":"), allow_nan=False
            )

        return SourceScopes(
            self._population_scope_id,
            reads_json(self.population_reads),
            self.feature_identity,
            reads_json(self.feature_reads),
        )

    def _require_source_scopes(self) -> SourceScopes:
        if self._source_scopes != self._scopes():
            raise ResearchAuthorityError("Original population or raw feature read scope changed")
        return self._source_scopes

    def _parent_rows(self, parent: BlockRequest) -> tuple[ParentRow, ...]:
        ix = list(parent.positions)
        dates = self._dates.iloc[ix].map(pd.Timestamp.isoformat)
        readiness = self._readiness.iloc[ix].map(pd.Timestamp.isoformat)
        return tuple(
            ParentRow(*self._keys[i], date, ready)
            for i, date, ready in zip(ix, dates, readiness, strict=True)
        )

    def _parent_key_proof(self, parent: BlockRequest) -> ParentKeys:
        if (
            parent.fold is None
            or self.request("outer_train", fold=parent.fold) is not parent
            or self._request_proofs.get(parent.identity) != _digest(parent)
        ):
            raise ResearchAuthorityError("Unissued research bucket parent")
        members = self.membership(parent.fold)
        membership_hash = sha256(json.dumps(members, separators=(",", ":")).encode()).hexdigest()
        rows = self._parent_rows(parent)
        if self._parent_scopes.get(parent.identity) != _digest("bucket-parent-v1", rows) or any(
            child.membership_hash != membership_hash
            for child in self._issued.values()
            if child.fold == parent.fold and child.leg is not None
        ):
            raise ResearchAuthorityError(
                "Issued parent keys, readiness or bucket allocation changed"
            )
        return ParentKeys(
            parent.identity,
            parent.fold,
            parent.row_start.isoformat(),
            parent.row_end.isoformat(),
            parent.label_as_of.isoformat(),
            parent.keys_hash,
            membership_hash,
            members,
            rows,
            self.identity,
            self.feature_identity,
            self._population_scope_id,
            encoded(dict(parent.source.tables)),
            json.dumps(parent.target, default=_json_default, sort_keys=True, separators=(",", ":")),
        )

    def _require_resolved(
        self, request: BlockRequest, *, expected_block: DatasetBlock | None = None
    ) -> DatasetBlock:
        if (
            type(request) is not BlockRequest
            or self.request(
                request.role, fold=request.fold, leg=request.leg, purpose=request.purpose
            )
            is not request
        ):
            raise ResearchAuthorityError("Research proof requires the original issued request")
        block = self._cache.get(request.identity)
        issued = self._resolved.get(request.identity)
        if (
            self._request_proofs.get(request.identity) != _digest(request)
            or block is None
            or issued is None
            or issued() is not block
            or block.request is not request
            or block._resolution != self._resolution_ids.get(request.identity)
            or block._raw is not self._raw
            or block._all_feature_reads is not self._feature_reads
            or (expected_block is not None and expected_block is not block)
        ):
            raise ResearchAuthorityError("Research proof lost its original resolved physical block")
        return block

    def _numerical_inputs(
        self, request: BlockRequest, returned: DatasetBlock
    ) -> tuple[DatasetBlock, pd.DataFrame, pd.DataFrame]:
        """Snapshot authentic numerical rows before constructing or accepting the actual batch."""
        block = self._require_resolved(request, expected_block=returned)
        block._verify_resolution()
        assigned = self._raw.iloc[list(request.positions)]
        if _frame_hash(assigned) != self._feature_values.get(request.keys_hash):
            raise ResearchAuthorityError("Returned physical feature values changed")
        meta = block.metadata
        evaluable = np.flatnonzero(meta.label.notna())
        return (
            block.take(evaluable),
            assigned.iloc[evaluable].reset_index(drop=True),
            meta.iloc[evaluable].reset_index(drop=True),
        )

    @_guarded
    def resolve(self, request: BlockRequest, *, _child=_ordinary) -> DatasetBlock:
        """Authenticate against this issuer before any target read or cache access."""
        if (
            type(request) is not BlockRequest
            or self.request(
                request.role, fold=request.fold, leg=request.leg, purpose=request.purpose
            )
            is not request
        ):
            raise ValueError("Request differs from exact issued allocation")
        if request.identity not in self._cache:
            self._cache[request.identity] = self._resolve(request)
            self._resolved[request.identity] = ref(self._cache[request.identity])
            self._resolution_ids[request.identity] = self._cache[request.identity]._resolution
        return self._cache[request.identity]

    def _resolve(self, request):
        ix = list(request.positions)
        rows = self._pop.iloc[ix].reset_index(drop=True)
        ready = self._readiness.iloc[ix].reset_index(drop=True)
        mature = ready.le(request.label_as_of)
        # The reference resolver writes its own theoretical availability. Keep the stricter
        # supplied clock and send only effectively mature rows across the target boundary.
        reader = _ReadRecorder(self._loader)
        resolved = self._target._resolve_labels(reader, rows.loc[mature], request.label_as_of)
        derived = (
            ["label", "lapse_event_id", "lapse_reason"]
            if self._target.project == "churn"
            else ["label", "incident_excluded", "active_outcome_weeks"]
        )
        meta = rows[_KEYS].copy()
        for name in derived:
            meta[name] = resolved[name].reindex(meta.index)
        meta["label_available_at"] = ready
        meta["label_as_of"] = request.label_as_of
        meta["reason"] = pd.Series("evaluable", index=meta.index, dtype="string")
        meta.loc[~mature, "reason"] = "immature"
        if "incident_excluded" in meta:
            meta.loc[meta.incident_excluded.fillna(False), "reason"] = "incident"
        if not meta.reason.eq("evaluable").equals(meta.label.notna().astype("boolean")):
            raise ValueError("Undefined mature outcome without a documented exclusion")
        audits = tuple(resolved.attrs["label_audits"])
        reads = tuple(reader.reads)
        if audits != tuple(read.audit for read in reads):
            raise ValueError("Target audits disagree with actual reads")
        definition = tuple(resolved.attrs["label_definition"])
        keys = tuple(self._keys[i] for i in ix)
        read_scope = _digest(
            "target-read-scope",
            request.identity,
            tuple(key for key, keep in zip(keys, mature, strict=True) if keep),
            reads,
        )
        resolution = _digest(request.identity, read_scope, definition, _frame_hash(meta))
        return DatasetBlock(
            request,
            read_scope,
            reads,
            definition,
            self._raw,
            meta,
            keys,
            tuple(range(len(rows))),
            resolution,
            self._feature_reads,
        )

    @_guarded
    def preflight(self, *, purpose: str = "selection", _child=_ordinary) -> Preflight:
        """Resolve every required block at its own authority, including missing nominal slots."""
        if purpose not in _SCOPE or ("final_dev", None, None, purpose) not in self._issued:
            raise ValueError("Purpose unavailable for this development dataset")
        checks = []
        for request in self._issued.values():
            if request.purpose != purpose or request.role in {"dev_root", "inspect_dev"}:
                continue
            if purpose == "resource_profile" and request.role == "final_dev":
                continue
            block = _child(self, "resolve", request)
            counts = block.counts
            full_holdout = self._config.mode == "full" and request.role in {
                "objective",
                "outer_validation",
                "stop",
            }
            min_class, min_orgs = (20, 100) if full_holdout else (2, 0)
            allowed_end = self._dev.row_end
            if request.fold is not None and request.leg is not None:
                allowed_end = self.request("outer_train", fold=request.fold).row_end
            if request.role in {"stop", "optimizer"}:
                allowed_end = self.request(
                    "inner_train", fold=request.fold, leg=request.leg
                ).row_end
            issues = []
            if request.fold in self._missing:
                issues.append("missing_outer_fold")
            if (
                request.row_start < self._dev.row_start
                or request.row_end > allowed_end
                or request.row_start >= request.row_end
            ):
                issues.append("outside_parent_calendar")
            if counts["orgs"] < min_orgs:
                issues.append("insufficient_organizations")
            if min(counts["neg"], counts["pos"]) < min_class:
                issues.append("insufficient_class_count")
            evaluated = block.take_evaluable()
            first = evaluated.keys.cutoff_ts.min() if counts["evaluable"] else None
            checks.append(
                BlockCheck(
                    request,
                    not issues,
                    tuple(issues),
                    MappingProxyType(counts),
                    block.assigned_hash,
                    evaluated.assigned_hash,
                    block.version,
                    min_class,
                    min_orgs,
                    counts["orgs"] >= 100 and min(counts["neg"], counts["pos"]) >= 20,
                    self._dev.row_start,
                    allowed_end,
                    first,
                )
            )
        return Preflight(tuple(checks))
