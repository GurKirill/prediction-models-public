"""Open the installed onboarding fixture after the worker wins the registration claim."""

from dataclasses import asdict, dataclass, field
import json
import os
import sys
from threading import Lock
from types import FunctionType
from typing import Any
from weakref import WeakKeyDictionary

from temporal_ml import _research_stages as stages, pit
from temporal_ml._research_driver import _Driver
from temporal_ml._research_source import ResearchAuthorityError
from temporal_ml._stage_records import content_hash
from temporal_ml.calibration_data import Availability
from temporal_ml.config import Config
from temporal_ml.dataset import SourceIdentity
from temporal_ml.pit import PITLoader
from temporal_ml.research_freeze import ResearchFreeze

from . import _fixture_metadata, _fixture_owner, _research_fixture, modeling, research
from ._fixture_reader import render

_LOADER_CLASS = PITLoader
_HAND_TABLES = _research_fixture.hand_tables
_LOAD_OWNER = _fixture_owner.load_owner
_REGISTERED_NATIVE = research._registered_native
_OPEN_NATIVE = research.open_native_development
_CONTRACT = modeling.activation_contract
_CAPTURE = _fixture_metadata.capture
_BIND = _fixture_owner.bind
_LOCATE = _fixture_owner._locate


def _snapshot(module, name):
    fn = getattr(module, name)
    return module, name, fn, fn.__code__


_ORIGINALS = tuple(
    _snapshot(mod, name)
    for mod, name in (
        (_research_fixture, "hand_tables"),
        (research, "_registered_native"),
        (research, "open_native_development"),
        (research, "require_native_development"),
        (_fixture_owner, "load_owner"),
        (_fixture_owner, "_locate"),
        (_fixture_owner, "_capture_inputs"),
        (_fixture_owner, "_verify_checkout"),
        (_fixture_metadata, "capture"),
        (_fixture_owner, "bind"),
        (modeling, "activation_contract"),
        (research.features, "build_features"),
        (stages._LiveAdapter, "construct"),
        (PITLoader, "__init__"),
        (research.DevelopmentDataset, "__init__"),
    )
)


def _originals():
    if PITLoader is not _LOADER_CLASS or pit.PITLoader is not _LOADER_CLASS:
        raise ResearchAuthorityError("Changed installed native PIT loader class")
    for owner, name, fn, code in _ORIGINALS:
        if getattr(owner, name) is not fn or fn.__code__ is not code:
            raise ResearchAuthorityError("Changed installed native fixture binding")


def _tables():
    _originals()
    loader_class = _LOADER_CLASS
    tables = _HAND_TABLES()
    public = SourceIdentity(
        tuple(
            sorted(
                (name, content_hash(frame.to_csv(index=False, lineterminator="\n").encode()))
                for name, frame in tables.items()
            )
        )
    )
    _originals()
    return loader_class(tables), public


@dataclass(frozen=True, slots=True, eq=False)
class NativeAdapter:
    epoch: Any
    state: FunctionType
    action: str
    _state_code: object = field(init=False)
    _lock: Any = field(default_factory=Lock, init=False)
    _issued: WeakKeyDictionary = field(default_factory=WeakKeyDictionary, init=False)

    def __post_init__(self):
        object.__setattr__(self, "_state_code", self.state.__code__)

    def lookup(self):
        source = _source_for(self)
        return _LOAD_OWNER(source)

    def construct(self, driver: _Driver):
        source = _source_for(self)
        channel = self.epoch.registered_fixture_channel
        caller = sys._getframe(1)
        wrapper = caller.f_locals.get("self")
        ctx = caller.f_locals.get("context")
        if not (
            caller.f_code is _WRAPPER_CODE
            and type(wrapper) is stages._LiveAdapter
            and wrapper.source is source
            and wrapper.channel is channel
            and type(ctx) is stages._World
            and ctx.adapter is wrapper
            and type(driver) is _Driver
            and caller.f_locals["driver"] is driver
            and driver.source is source
            and driver.dataset is None
            and driver.registration is ctx.reg
            and driver not in stages._CONSTRUCTORS
        ):
            raise ResearchAuthorityError("Missing winning native construction")
        driver.check()
        with self._lock:
            if driver in self._issued:
                raise ResearchAuthorityError("Native fixture construction already consumed")
            self._issued[driver] = "entered"
        inputs = ctx.inputs
        loader, public = _tables()
        ds = _REGISTERED_NATIVE(loader, inputs.config, public, source=source, driver=driver)
        return stages._ActiveInputs(
            ds,
            inputs.config,
            _CONTRACT(d=inputs.config.activation_days, variant="production"),
            ResearchFreeze(inputs.freeze_container.decode()),
            Availability(public, ()),
            source,
        )


def _source_for(adapter: NativeAdapter):
    _originals()
    main = sys.modules["__main__"]
    epoch = adapter.epoch
    channel = epoch.registered_fixture_channel
    if (
        epoch.pid != os.getpid()
        or channel.adapter is not adapter
        or vars(main).get("_research_worker_state", object()) is not adapter.state
        or adapter.state.__code__ is not adapter._state_code
    ):
        raise ResearchAuthorityError("Changed native fixture state endpoint")
    channel.check_callables(getattr(main, "_registered_fixture_adapter", None))
    active, source, _, native, _, _ = adapter.state()
    if (
        active is not epoch
        or source._epoch is not epoch
        or native is not research.require_native_development
    ):
        raise ResearchAuthorityError("Native fixture source or issuer changed")
    return source


_WRAPPER_CODE = stages._LiveAdapter.construct.__code__


def dispatch(args, source):
    channel = source._epoch.registered_fixture_channel
    if channel.adapter.action != args.action or _source_for(channel.adapter) is not source:
        raise ResearchAuthorityError("Wrong fixture dispatch source")
    if args.action == "registered-prepare":
        _LOCATE(source)
        loader, public = _tables()
        cfg = Config.from_yaml(source.root / "configs/quick.yaml")
        ds = _OPEN_NATIVE(loader, cfg, public, source=source)
        contract = _CONTRACT(d=cfg.activation_days, variant="production")
        capture = _CAPTURE(ds, cfg, contract, source)
        raw = dict(
            freeze=capture.freeze.decode(),
            companion=capture.companion.decode(),
            config=capture.config_bytes.decode(),
            pin=asdict(capture.pin),
        )
    elif args.action == "registered-bind":
        raw = _BIND(source)
    else:
        operation = {
            "registered-preflight": "dev-preflight",
            "registered-driver": "fixture-research-driver",
        }[args.action]
        world = stages._registered_fixture_world(channel.owner_token)
        raw = render(stages._run_registered_fixture(world, operation))
    source.check()
    print(json.dumps(raw, allow_nan=False, sort_keys=True))


_ORIGINALS += tuple(
    _snapshot(sys.modules[__name__], name)
    for name in (
        "_tables",
        "_source_for",
        "_HAND_TABLES",
        "_LOAD_OWNER",
        "_REGISTERED_NATIVE",
        "_OPEN_NATIVE",
        "_CONTRACT",
        "_CAPTURE",
        "_BIND",
        "_LOCATE",
    )
)
