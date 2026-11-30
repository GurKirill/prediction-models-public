"""Coordinator-issued, counts-only support for the registered full primary calibration roles."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

import pandas as pd

from ._calibration_roles import resolve_role as _resolve_role, verify_schema
from ._calibration_store import (
    CalibrationGate,
    CalibrationSupportReport,
    Window,
    _create_or_verify,
    decode,
    existing,
    make_report,
)
from .config import Config, as_utc
from .dataset import SourceIdentity, TargetSpec, _digest, _sha
from .pit import PITLoader
from .preprocessing import FeatureContract
from .research_freeze import CALIBRATION_DOCUMENTS, SELECTION_DOCUMENTS, canonical, digest
from .selection import EffectivePolicy, SelectionRun
from .splits import make_role_splits

__all__ = [
    "Availability",
    "CalibrationCoordinator",
    "CalibrationGate",
    "CalibrationSupportReport",
    "IssuedCalibrationRun",
    "RegisteredCalibrationRun",
    "SelectionLineage",
    "collect_calibration_support",
]

_ROOT = Path(__file__).resolve().parents[2]
_PROTOCOL = "research/PROTOCOL.md"
_FILES = (
    _PROTOCOL,
    "configs/full.yaml",
    *SELECTION_DOCUMENTS,
    *CALIBRATION_DOCUMENTS,
    *(
        f"src/temporal_ml/{name}.py"
        for name in (
            "calibration",
            "_calibration_features",
            "_calibration_recipe",
            "calibration_math",
            "_calibration_state",
            "calibration_data",
            "_calibration_roles",
            "_calibration_store",
            "config",
            "splits",
            "dataset",
            "population",
            "labels",
            "pit",
            "lifecycle",
        )
    ),
)
_ROLES = ("calibration_fit", "calibration_check")


def _files():
    return {p: sha256((_ROOT / p).read_bytes()).hexdigest() for p in _FILES}


@dataclass(frozen=True)
class SelectionLineage:
    """From the corresponding A DEV preflight, independently fixed before policy transport."""

    dataset: str
    freeze: str
    parent: str

    def __post_init__(self):
        for value in (self.dataset, self.freeze, self.parent):
            _sha(value)


@dataclass(frozen=True)
class Availability:
    """Optional bootstrap input, keyed by exact physical org and prediction clock."""

    source: SourceIdentity
    entries: tuple[tuple[str, str, str], ...] = field(repr=False)

    def _freeze(self, expected):
        try:
            if self.source != expected or type(self.entries) is not tuple:
                raise ValueError
            values = {}
            for entry in self.entries:
                if type(entry) is not tuple or len(entry) != 3:
                    raise ValueError
                org, cutoff, ready = entry
                key = org, as_utc(cutoff, midnight=True).isoformat()
                if not isinstance(org, str) or not org.strip() or key in values:
                    raise ValueError
                values[key] = as_utc(ready, midnight=True)
            identity = _digest("availability-v1", expected, sorted(values.items()))
            return identity, MappingProxyType(values)
        except (TypeError, ValueError, OverflowError):
            pass
        raise ValueError("Invalid registered availability input")


@dataclass(frozen=True, eq=False)
class RegisteredCalibrationRun:
    world: str
    identity: str


@dataclass(frozen=True, eq=False)
class IssuedCalibrationRun:
    identity: str
    _issuer: CalibrationCoordinator = field(repr=False)


@dataclass(frozen=True)
class _WorkflowAccess:
    world: str
    cfg: Config
    manifest: SourceIdentity
    source: Callable[[], PITLoader]
    historical: tuple[Window, ...]
    full: Window
    target: TargetSpec
    readiness: Mapping
    context: dict
    decisions: dict
    contract: FeatureContract


def _windows(cfg, project, roles=_ROLES):
    empty = pd.DataFrame(
        {k: pd.Series(dtype="datetime64[ns, UTC]") for k in ("cutoff_ts", "signup_ts")}
    )
    calendar = make_role_splits(empty, cfg, project)
    return tuple(
        Window(
            role,
            calendar[role].row_start.isoformat(),
            calendar[role].row_end.isoformat(),
            calendar[role].label_as_of.isoformat(),
        )
        for role in roles
    )


class CalibrationCoordinator:
    """Trusted bootstrap. Its verifier independently authenticates a stable snapshot/reader pair.

    The application owns this registry and verifier, not the caller of start_primary or collect.
    The verifier must validate immutable public bytes/snapshot membership even on a cache hit.
    """

    def __init__(
        self,
        project: str,
        contract: FeatureContract,
        *,
        manifests: Mapping[str, SourceIdentity],
        verify_source: Callable[[str], tuple[SourceIdentity, PITLoader]],
        a_selection: SelectionLineage,
        store: Path,
        availability: Mapping[str, Availability] | None = None,
    ):
        if (
            project not in {"activation", "churn"}
            or project != contract.project
            or contract.variant != ("production:d14" if project == "activation" else "production")
            or set(manifests) != {"A", "B"}
            or manifests["A"] == manifests["B"]
            or not isinstance(a_selection, SelectionLineage)
            or any(type(s) is not SourceIdentity for s in manifests.values())
            or set(availability or {}) - {"A", "B"}
        ):
            raise ValueError("Invalid primary calibration registration")
        self._project = project
        self._a_cfg = Config.from_yaml(_ROOT / "configs/full.yaml")
        if (self._a_cfg.mode, self._a_cfg.world, self._a_cfg.seed) != ("full", "A", 2021):
            raise ValueError("Expected frozen primary full configuration")
        self._contract = contract
        self._lineage = a_selection
        self._manifests = dict(manifests)
        self._verify_source = verify_source
        self._sources: dict[str, PITLoader] = {}
        self._files = _files()
        self._store = Path(store)
        self._windows = _windows(self._a_cfg, project)
        self._target = TargetSpec.from_config(project, self._a_cfg)
        self._ready = {}
        for w, source in self._manifests.items():
            sidecar = (availability or {}).get(w, Availability(source, ()))
            self._ready[w] = sidecar._freeze(source)
        self._slots = {w: RegisteredCalibrationRun(w, self._identity(w)) for w in ("A", "B")}
        self._issued: dict[str, IssuedCalibrationRun] = {}
        self._policy: EffectivePolicy | None = None
        self._policy_id: str | None = None

    def _identity(self, world):
        return _digest(
            "calibration_support/v1",
            self._project,
            replace(self._a_cfg, world=world),
            self._contract,
            self._files,
            self._windows,
            self._target,
            self._manifests[world],
            self._ready[world][0],
            19,
            self._lineage,
            self._identity("A") if world == "B" else None,
        )

    def registered(self, world: str) -> RegisteredCalibrationRun:
        if world not in self._slots:
            raise ValueError("Unknown registered primary world")
        return self._slots[world]

    def _source(self, world):
        try:
            manifest, reader = self._verify_source(world)
            expected = self._manifests[world]
            tables = set(dict(expected.tables))
            required = {"organizations", "subscription_events"}
            if self._project == "activation":
                required.update(("activity_daily", "tracking_incidents"))
            if (
                manifest == expected
                and isinstance(reader, PITLoader)
                and required <= tables
                and all(reader.has_table(t) for t in required)
                and self._sources.setdefault(world, reader) is reader
            ):
                verify_schema(reader, self._project)
                return reader
        except Exception:
            pass
        raise ValueError("Registered calibration source verification failed")

    def _require_slot(self, slot):
        if (
            type(slot) is not RegisteredCalibrationRun
            or self._slots.get(slot.world) is not slot
            or slot.identity != self._identity(slot.world)
            or _files() != self._files
        ):
            raise ValueError("Unissued or changed calibration registration")

    def _selection_context(self, world, lineage):
        cfg = replace(self._a_cfg, world=world)
        return dict(
            project=self._project,
            world=world,
            mode="full",
            scope="full_development",
            data_seed=cfg.seed,
            training_seed=19,
            target=asdict(self._target),
            registry=self._contract.registry_digest,
            contract=digest(asdict(self._contract)),
            protocol=self._files[_PROTOCOL],
            source=dict(self._manifests[world].tables),
            config=_digest(cfg),
            trial_budget=cfg.modeling["trials"],
            decisions={name: self._files[name] for name in SELECTION_DOCUMENTS},
            calendar=[
                cfg.history_start.isoformat(),
                cfg.history_months,
                cfg.outer_folds,
                cfg.inner_folds,
            ],
            **asdict(lineage),
        )

    def _verify_policy(self, policy):
        if type(policy) is not EffectivePolicy or type(policy.issuer) is not SelectionRun:
            raise ValueError("B support requires the registered issued A effective policy")
        if policy.issuer.require_effective_policy(policy) is not policy:
            raise ValueError("Unissued A effective policy")
        ctx = policy.summary()["run"]
        expected = self._selection_context("A", self._lineage)
        if canonical(ctx) != canonical(expected):
            raise ValueError("A effective method differs from registered selection authority")
        # The accepted issuer first proves that A has already completed finalization.
        # Its completed finalize() branch verifies the retained selected fit and spends zero fits.
        final = policy.issuer.finalize()
        decision = final.summary()
        spec = final.selected.recipe.spec
        reconstructed = dict(
            run=expected,
            family=spec.family,
            method=spec.treatment,
            fallback=decision.get("fallback"),
            method_origin=decision.get("method_origin"),
            selected_fit=final.selected.identity,
            final_decision=digest(decision),
        )
        if (
            canonical(decision.get("run")) != canonical(expected)
            or decision.get("family") != spec.family
            or decision.get("method") != spec.treatment
            or canonical(policy.summary()) != canonical(reconstructed)
        ):
            raise ValueError("A policy differs from its verified completed final decision")
        identity = digest(reconstructed)
        if self._policy is not None and (policy is not self._policy or identity != self._policy_id):
            raise ValueError("B calibration slot already binds another A policy")
        return identity

    def start_primary(
        self, registered_run: RegisteredCalibrationRun, *, a_method: EffectivePolicy | None = None
    ) -> IssuedCalibrationRun:
        slot = registered_run
        self._require_slot(slot)
        if slot.world == "B":
            policy_id = self._verify_policy(a_method)
            path = self._store / (slot.identity + ".policy")
            claim = canonical(dict(schema=1, run_id=slot.identity, a_policy_id=policy_id)).encode()
            prior = existing(path)
            if prior is not None and prior != claim:
                raise ValueError("Conflicting registered B policy binding")
            self._source(slot.world)
            # A competing first writer may publish between the initial check and source verification.
            _create_or_verify(path, claim)
            self._policy, self._policy_id = a_method, policy_id
        elif a_method is not None:
            raise ValueError("A support does not accept a transported policy")
        else:
            self._source(slot.world)
        return self._issued.setdefault(slot.world, IssuedCalibrationRun(slot.identity, self))

    def _authenticate(self, run):
        world = next((w for w, token in self._issued.items() if token is run), None)
        if world is None or run._issuer is not self or run.identity != self._slots[world].identity:
            raise ValueError("Unissued or changed calibration run")
        slot = self._slots[world]
        self._require_slot(slot)
        policy_id = None
        if world == "B":
            policy_id = self._verify_policy(self._policy)
            claim = canonical(dict(schema=1, run_id=slot.identity, a_policy_id=policy_id)).encode()
            if existing(self._store / (slot.identity + ".policy")) != claim:
                raise ValueError("Missing or changed registered B policy binding")
        self._source(world)
        return world, policy_id

    def _workflow_access(self, run, lineage):
        world, _ = self._authenticate(run)
        if world == "A" and lineage != self._lineage:
            raise ValueError("Wrong preregistered A DEV lineage")
        cfg = replace(self._a_cfg, world=world)
        return _WorkflowAccess(
            world,
            cfg,
            self._manifests[world],
            lambda: self._source(world),
            self._windows,
            _windows(cfg, self._project, ("calibration_refit",))[0],
            self._target,
            self._ready[world][1],
            self._selection_context(world, lineage),
            {p: self._files[p] for p in CALIBRATION_DOCUMENTS},
            self._contract,
        )

    def _stored(self, run):
        world, policy_id = self._authenticate(run)
        slot = self._slots[world]
        source_id = _digest(self._manifests[world])
        path = self._store / (slot.identity + ".json")
        binding = (
            slot.identity,
            source_id,
            policy_id,
            self._windows,
            self._target,
        )
        raw = existing(path)
        return world, path, binding, None if raw is None else decode(raw, *binding)

    def _collect(self, run):
        world, path, binding, existing_report = self._stored(run)
        if existing_report is not None:
            return existing_report
        slot = self._slots[world]
        source_id, policy_id = binding[1:3]
        cfg = replace(self._a_cfg, world=world)
        try:
            roles = []
            for window in self._windows:
                self._source(world)
                roles.append(
                    _resolve_role(
                        lambda: self._source(world),
                        cfg,
                        self._target,
                        window,
                        self._ready[world][1],
                        slot.identity,
                    ).summary
                )
        except Exception:
            # Ordinary lifecycle/reader errors may contain raw IDs. No per-row cause crosses here.
            pass
        else:
            report = make_report(slot.identity, source_id, policy_id, tuple(roles))
            raw = canonical(asdict(report)).encode()
            verified = decode(raw, *binding)
            self._source(world)
            _create_or_verify(path, raw)
            return verified
        raise ValueError("Calibration population or ordinary label evidence failed verification")


def collect_calibration_support(issued_run: IssuedCalibrationRun) -> CalibrationSupportReport:
    if (
        type(issued_run) is not IssuedCalibrationRun
        or type(issued_run._issuer) is not CalibrationCoordinator
    ):
        raise ValueError("Expected an issued local calibration run")
    return issued_run._issuer._collect(issued_run)
