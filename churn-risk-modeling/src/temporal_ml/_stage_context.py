"""Frozen, library-free wire structures for declared stage context."""

from dataclasses import asdict, dataclass, fields
from hashlib import sha256
import re
from typing import TYPE_CHECKING, Literal

from ._artifact_json import clock, encode, integer, keys, number, require, same, sha

if TYPE_CHECKING:
    from .dataset import TargetSpec
    from .preprocessing import FeatureContract

Project = Literal["activation", "churn"]
Mode = Literal["quick", "medium", "full"]
Purpose = Literal[
    "quick_validation", "medium_validation", "resource_profile", "primary", "full_diagnostic"
]
StagePurpose = Literal[
    "research",
    "final_inventory",
    "calibration_support",
    "calibration",
    "policy",
    "bundle",
    "diagnostic",
    "controls",
    "resource_profile",
]
_STAGE_PURPOSES = {
    "research",
    "final_inventory",
    "calibration_support",
    "calibration",
    "policy",
    "bundle",
    "diagnostic",
    "controls",
    "resource_profile",
}
_MODE_PURPOSES = {
    "quick": {"quick_validation"},
    "medium": {"medium_validation", "resource_profile"},
    "full": {"primary", "full_diagnostic"},
}
_PUBLIC_SOURCES = {
    "organizations",
    "user_events",
    "subscription_events",
    "activity_daily",
    "onboarding_step_events",
    "plans",
    "tracking_incidents",
}
_CONSTRAINT_KINDS = {
    "le",
    "bounded",
    "missing_flag",
    "positive_flag",
    "above_one",
    "zero_flag",
    "short_window",
    "window_value",
    "window_optional",
    "window_denominator",
    "catalog_ratio",
    "required",
    "positive",
    "age_short",
    "relative_change",
    "incident",
    "present_flag",
    "ratio",
    "scaled",
    "equal_if_flag",
    "unit_circle",
    "sum_le",
    "sum_eq",
    "sum_constant",
    "value_if_flag",
    "log_upper",
    "at_limit_flag",
    "absent",
    "not_positive_flag",
    "same_positive",
}


def digest(domain: str, value: object) -> str:
    return sha256(encode([f"temporal-ml/{domain}/v1", value])).hexdigest()


def token(value: str) -> str:
    require(
        type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", value),
        "Invalid declared identifier",
    )
    return value


def _tokens(value: tuple[str, ...]) -> set[str]:
    require(type(value) is tuple, "Expected an immutable tuple of identifiers")
    identifiers = {token(name) for name in value}
    require(len(identifiers) == len(value), "Duplicate declared identifier")
    return identifiers


def _pairs(value: tuple[tuple[str, str], ...]) -> dict[str, str]:
    require(
        type(value) is tuple and all(type(pair) is tuple and len(pair) == 2 for pair in value),
        "Expected immutable identifier pairs",
    )
    names = tuple(token(pair[0]) for pair in value)
    require(tuple(sorted(set(names))) == names, "Identifier pairs must be unique and sorted")
    return dict(value)


@dataclass(frozen=True)
class TargetContext:
    project: Project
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
    def from_target(cls, target: "TargetSpec") -> "TargetContext":
        return cls(**asdict(target))

    def validate(self, project: Project) -> None:
        require(type(self) is TargetContext and self.project == project, "Target project mismatch")
        for field in fields(self):
            if field.name not in ("project", "exclude_incidents"):
                integer(getattr(self, field.name), 0 if field.name in ("grace", "lag") else 1)
        require(
            type(self.exclude_incidents) is bool
            and (project == "activation" or self.exclude_incidents)
            and self.d <= self.outcome_start_day
            and self.min_active_weeks <= self.outcome_weeks,
            "Invalid declared target",
        )


@dataclass(frozen=True)
class FeatureConstraint:
    kind: str
    columns: tuple[str, ...]
    limit: float = 0.0


@dataclass(frozen=True)
class FeatureContext:
    project: Project
    registry_digest: str
    columns: tuple[str, ...]
    categorical: tuple[str, ...] = ()
    counts: tuple[str, ...] = ()
    binary: tuple[str, ...] = ()
    signed: tuple[str, ...] = ()
    nonnegative: tuple[str, ...] = ()
    venue_group: str | None = None
    venue_measures: tuple[str, ...] = ()
    baseline: tuple[tuple[str, str], ...] = ()
    constraints: tuple[FeatureConstraint, ...] = ()
    variant: str = "production"

    @classmethod
    def from_contract(cls, contract: "FeatureContract") -> "FeatureContext":
        raw = asdict(contract)
        raw["baseline"] = tuple(sorted(raw["baseline"].items()))
        raw["constraints"] = tuple(FeatureConstraint(**rule) for rule in raw["constraints"])
        return cls(**raw)

    def validate(self, project: Project) -> None:
        require(
            type(self) is FeatureContext and self.project == project,
            "Feature contract project mismatch",
        )
        sha(self.registry_digest)
        token(self.variant)
        columns = _tokens(self.columns)
        categorical = _tokens(self.categorical)
        signed = _tokens(self.signed)
        nonnegative = _tokens(self.nonnegative)
        partitions = (categorical, _tokens(self.counts), _tokens(self.binary), signed)
        require(
            not any(
                left & right for i, left in enumerate(partitions) for right in partitions[i + 1 :]
            )
            and not nonnegative & (categorical | signed)
            and set.union(*partitions, nonnegative) == columns,
            "Inconsistent declared feature partitions",
        )
        measures = _tokens(self.venue_measures)
        require(
            (self.venue_group is None or token(self.venue_group) in categorical)
            and (not measures or self.venue_group is not None)
            and measures <= columns - categorical
            and all(token(name) in columns for name in _pairs(self.baseline).values()),
            "Unknown declared feature reference",
        )
        require(type(self.constraints) is tuple, "Expected immutable feature constraints")
        for rule in self.constraints:
            require(
                type(rule) is FeatureConstraint
                and type(rule.kind) is str
                and rule.kind in _CONSTRAINT_KINDS
                and type(rule.columns) is tuple
                and bool(rule.columns)
                and all(token(name) in columns for name in rule.columns),
                "Invalid declared feature constraint",
            )
            number(rule.limit)


@dataclass(frozen=True)
class CalendarWindow:
    row_start: str
    row_end: str
    label_as_of: str

    def validate(self) -> None:
        require(type(self) is CalendarWindow, "Expected a declared calendar window")
        require(
            clock(self.row_start) < clock(self.row_end)
            and clock(self.row_start) <= clock(self.label_as_of),
            "Invalid calendar bounds",
        )


@dataclass(frozen=True)
class RoleCalendar:
    development: CalendarWindow
    calibration_refit: CalendarWindow
    calibration_fit: CalendarWindow
    calibration_check: CalendarWindow
    test: CalendarWindow

    def validate(self) -> None:
        require(type(self) is RoleCalendar, "Expected a declared role calendar")
        dev, combined, fit, check, test = (
            self.development,
            self.calibration_refit,
            self.calibration_fit,
            self.calibration_check,
            self.test,
        )
        for role in (dev, combined, fit, check, test):
            CalendarWindow.validate(role)
        require(
            clock(dev.row_end)
            <= clock(combined.row_start)
            <= clock(fit.row_start)
            < clock(fit.row_end)
            <= clock(check.row_start)
            < clock(check.row_end)
            <= clock(combined.row_end)
            <= clock(test.row_start),
            "Overlapping or unordered calendar roles",
        )


@dataclass(frozen=True)
class Registration:
    """Independently declared storage expectations from an owning caller."""

    project: Project
    mode: Mode
    purpose: Purpose
    world: Literal["A", "B"]
    data_seed: int
    training_seed: int
    target: TargetContext
    feature_contract: FeatureContext
    sources: tuple[tuple[str, str], ...]
    dev_dataset_id: str
    dev_features_id: str
    roles: RoleCalendar
    protocol_id: str
    search_id: str
    config_id: str
    code_id: str
    runtime_id: str
    generator_id: str
    controls_id: str

    def validate(self) -> None:
        require(
            type(self) is Registration
            and type(self.project) is str
            and self.project in ("activation", "churn")
            and type(self.mode) is str
            and self.mode in _MODE_PURPOSES
            and type(self.purpose) is str
            and self.purpose in _MODE_PURPOSES[self.mode]
            and type(self.world) is str
            and self.world in ("A", "B"),
            "Invalid project, mode, purpose or world",
        )
        integer(self.data_seed)
        integer(self.training_seed)
        TargetContext.validate(self.target, self.project)
        FeatureContext.validate(self.feature_contract, self.project)
        RoleCalendar.validate(self.roles)
        sources = _pairs(self.sources)
        require(
            bool(sources) and sources.keys() <= _PUBLIC_SOURCES, "Invalid public source manifest"
        )
        for checksum in sources.values():
            sha(checksum)
        for name in (
            "dev_dataset_id",
            "dev_features_id",
            "protocol_id",
            "search_id",
            "config_id",
            "code_id",
            "runtime_id",
            "generator_id",
            "controls_id",
        ):
            sha(getattr(self, name))

    @property
    def source_id(self) -> str:
        self.validate()
        return digest("registered-source", self.sources)

    @property
    def identity(self) -> str:
        return digest("stage-registration", registration_record(self))


def registration_record(context: Registration) -> dict:
    Registration.validate(context)
    return {"schema_version": 1, **asdict(context)}


def _array(value: object) -> tuple:
    require(type(value) is list, "Expected a registration array")
    assert isinstance(value, list)
    return tuple(value)


def decode_registration(raw: dict) -> Registration:
    """Reconstruct a registration pinned through an independently expected receipt."""
    names = tuple(Registration.__dataclass_fields__)
    keys(raw, ("schema_version", *names))
    same(raw["schema_version"], 1, "registration schema")
    payload = {name: raw[name] for name in names}
    target = payload["target"]
    keys(target, TargetContext.__dataclass_fields__)
    payload["target"] = TargetContext(**target)

    feature = payload["feature_contract"]
    keys(feature, FeatureContext.__dataclass_fields__)
    feature = feature.copy()
    for member in (
        "columns",
        "categorical",
        "counts",
        "binary",
        "signed",
        "nonnegative",
        "venue_measures",
    ):
        feature[member] = _array(feature[member])
    feature["baseline"] = tuple(_array(pair) for pair in _array(feature["baseline"]))
    constraints = []
    for constraint in _array(feature["constraints"]):
        keys(constraint, FeatureConstraint.__dataclass_fields__)
        constraints.append(
            FeatureConstraint(
                constraint["kind"], _array(constraint["columns"]), constraint["limit"]
            )
        )
    feature["constraints"] = tuple(constraints)
    payload["feature_contract"] = FeatureContext(**feature)
    payload["sources"] = tuple(_array(pair) for pair in _array(payload["sources"]))

    roles = payload["roles"]
    keys(roles, RoleCalendar.__dataclass_fields__)
    windows = {}
    for role, window in roles.items():
        keys(window, CalendarWindow.__dataclass_fields__)
        windows[role] = CalendarWindow(**window)
    payload["roles"] = RoleCalendar(**windows)
    context = Registration(**payload)
    same(raw, registration_record(context), "exact nested registration")
    return context


def scientific_test_key(context: Registration) -> str:
    Registration.validate(context)
    require(context.purpose == "primary", "Final test requires the full primary purpose")
    return digest(
        "scientific-test-key",
        {
            "project": context.project,
            "primary_target": {
                "activation": "repeat_attendance",
                "churn": "lapse_without_reactivation",
            }[context.project],
            "mode": context.mode,
            "world": context.world,
            "data_seed": context.data_seed,
            "protocol_id": context.protocol_id,
            "test_split_id": digest("test-calendar", asdict(context.roles.test)),
        },
    )
