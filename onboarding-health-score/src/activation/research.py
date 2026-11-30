"""Issue onboarding development data and route requests to its worker."""

from dataclasses import dataclass, replace
import hashlib
import json
import re
import sys
from threading import get_ident
from typing import Any
from weakref import WeakKeyDictionary

from temporal_ml._research_source import ResearchAuthorityError, ResearchSource, current_source
from temporal_ml.config import Config
from temporal_ml.dataset import DevelopmentDataset, SourceIdentity, TargetSpec
from temporal_ml.pit import PITLoader
from temporal_ml.preprocessing import FeatureContract
from temporal_ml.research_freeze import ResearchFreeze, _source, capture_freeze, verify_freeze
from temporal_ml.selection import SelectionRun
from temporal_ml.training import NestedEngine

from . import features, modeling


@dataclass(frozen=True)
class _Construction:
    loader: PITLoader
    config: Config
    contract: FeatureContract
    source: ResearchSource
    public: SourceIdentity
    target: TargetSpec
    protocol: str
    builder: object
    identity: str
    feature_identity: str


def _issuer():
    build, contract_for = features.build_features, modeling.activation_contract
    native_features, native_modeling = features, modeling
    constructor, target_class = DevelopmentDataset, TargetSpec
    target_factory = vars(TargetSpec)["from_config"]
    issued: WeakKeyDictionary[DevelopmentDataset, _Construction] = WeakKeyDictionary()

    def bindings(source):
        if source is None:
            raise ResearchAuthorityError("Explicit native producer source required")
        owner = current_source("activation", source)
        if (
            DevelopmentDataset is not constructor
            or TargetSpec is not target_class
            or vars(TargetSpec).get("from_config") is not target_factory
            or features is not native_features
            or modeling is not native_modeling
            or features.build_features is not build
            or modeling.activation_contract is not contract_for
        ):
            raise ResearchAuthorityError("Native activation builder or contract binding changed")
        return owner

    def issue(
        loader: PITLoader,
        config: Config,
        public_source: SourceIdentity,
        *,
        owner: ResearchSource,
        execution=None,
    ) -> DevelopmentDataset:
        files = _source(owner, owner._git("rev-parse", "HEAD").strip(), config.mode)
        expected = Config.from_yaml(owner.root / "configs" / f"{config.mode}.yaml")
        if (
            config.seed != 2021
            or config.activation_days != 14
            or config != replace(expected, world=config.world)
        ):
            raise ResearchAuthorityError("Config is outside the registered native mode")
        protocol = files["research/PROTOCOL.md"]
        contract = contract_for(d=config.activation_days, variant="production")
        target = TargetSpec.from_config("activation", config)
        try:
            ds = DevelopmentDataset(
                loader,
                config,
                "activation",
                target,
                public_source,
                contract,
                build,
                protocol_digest=protocol,
                _execution=execution,
            )
        except ResearchAuthorityError:
            raise
        except (ValueError, TypeError, KeyError) as exc:
            raise ResearchAuthorityError(f"Native dataset construction failed: {exc}") from exc
        issued[ds] = _Construction(
            loader,
            config,
            contract,
            owner,
            public_source,
            target,
            protocol,
            build,
            ds.identity,
            ds.feature_identity,
        )
        return ds

    def require_native_development(ds: DevelopmentDataset, source: ResearchSource) -> None:
        """Verify the dataset identity without reading labels."""
        owner = bindings(source)
        if type(ds) is not constructor:
            raise ResearchAuthorityError("Expected an original native development dataset")
        record = issued.get(ds)
        if (
            record is None
            or record.source is not owner
            or record.builder is not build
            or ds._loader is not record.loader
            or ds._target is not record.target
            or ds._source is not record.public
            or ds._config is not record.config
            or ds._protocol_digest != record.protocol
            or ds.identity != record.identity
            or ds.feature_identity != record.feature_identity
        ):
            raise ResearchAuthorityError("Dataset was not issued with these native bindings")
        try:
            ds.verify_bindings(record.config, record.contract)
        except ResearchAuthorityError:
            raise
        except ValueError as exc:
            raise ResearchAuthorityError(str(exc)) from exc

    def open_native_development(
        loader: PITLoader, config: Config, public_source: SourceIdentity, *, source: ResearchSource
    ) -> DevelopmentDataset:
        """Build the primary onboarding dataset from the caller's verified point-in-time loader."""
        owner = bindings(source)
        if hasattr(type(owner._epoch), "registered_fixture_channel"):
            channel = owner._epoch.registered_fixture_channel
            if channel.adapter.action != "registered-prepare":
                raise ResearchAuthorityError("Unregistered construction outside capture")
        return issue(loader, config, public_source, owner=owner)

    def registered(loader, config, public, *, source, driver: Any):
        owner = bindings(source)
        channel = owner._epoch.registered_fixture_channel
        adapter = channel.adapter
        channel.check_callables(
            getattr(sys.modules["__main__"], "_registered_fixture_adapter", None)
        )
        caller = sys._getframe(1)
        if (
            driver is None
            or adapter is None
            or not (
                caller.f_code is channel._codes[2]
                and caller.f_locals["self"] is adapter
                and caller.f_locals["driver"] is driver
                and driver.source is source
                and driver.thread == get_ident()
                and not driver.closed
            )
        ):
            raise ResearchAuthorityError("Missing active native factory invocation")
        with adapter._lock:
            if adapter._issued.get(driver) != "entered":
                raise ResearchAuthorityError("Native factory invocation already consumed")
            adapter._issued[driver] = "consumed"
        return issue(loader, config, public, owner=owner, execution=driver)

    return open_native_development, require_native_development, registered


open_native_development, require_native_development, _registered_native = _issuer()
del _issuer


def _dispatch(args, source: ResearchSource):
    if args.action.startswith("registered-"):
        from ._registered_worker import dispatch

        return dispatch(args, source)

    from ._research_fixture import hand_tables

    tables = hand_tables()
    public = SourceIdentity(
        tuple(
            sorted(
                (
                    name,
                    hashlib.sha256(frame.to_csv(index=False, lineterminator="\n").encode()).hexdigest(),
                )
                for name, frame in tables.items()
            )
        )
    )
    cfg = Config.from_yaml(source.root / "configs/quick.yaml")
    loader = PITLoader(tables)
    ds = open_native_development(loader, cfg, public, source=source)
    contract = modeling.activation_contract(d=cfg.activation_days, variant="production")
    info: dict = {
        "scope": source.producer_scope,
        "interpreter": sys.executable,
        "sys_path": sys.path,
    }
    # Report the import paths the worker checked, including packages loaded on demand.
    info["roots"] = {p: str(path) for p, path in source._epoch.observed.roots}
    if args.action == "capture":
        if args.receipt is not None:
            raise ResearchAuthorityError("Capture proposes its own receipt")
        record = capture_freeze(ds, cfg, contract, source=source)
        info.update(identity=record.identity, receipt=record.json)
    else:
        if not re.fullmatch(r"[0-9a-f]{64}", args.receipt or ""):
            raise ResearchAuthorityError("Expected digest of a committed fixture receipt")
        name = f"research/freezes/{args.receipt}.json"
        record = ResearchFreeze(source._git("show", f"HEAD:{name}"))
        if record.relative_path != name:
            raise ResearchAuthorityError("Receipt name differs from its exact content")
        info["identity"] = verify_freeze(record, ds, cfg, contract, source=source)
        if args.action == "research":
            engine = NestedEngine(ds, cfg, contract, record, source=source)
            selection = SelectionRun(engine)
            info["decisions"] = selection._current_context()["decisions"]
            fit = engine.fit_parent("checklist", fold=2)
            info["attempted_fits"] = engine.attempted_fits
            info["fit"] = {
                "family": fit.recipe.spec.family,
                "fold": fit.training_block.request.fold,
                "stage": fit.recipe.spec.stage,
                "training_counts": fit.training_block.counts,
            }
    source.check()
    info["module_origins"] = {
        name: str(sys.modules[name].__file__)
        for name, _ in source._epoch.observed.origins
        if name in sys.modules
    }
    print(json.dumps(info, sort_keys=True))
