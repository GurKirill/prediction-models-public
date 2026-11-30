"""Record registration metadata for the hand-built onboarding fixture."""

from dataclasses import asdict, dataclass
import json
import re
from importlib.resources import files

import pandas as pd
import yaml

from temporal_ml._artifact_json import decode, encode, keys, require, same, sha
from temporal_ml._fixture_binding import _CapturePin
from temporal_ml._selection_design import selection_design
from temporal_ml._stage_context import (
    CalendarWindow,
    FeatureContext,
    Registration,
    RoleCalendar,
    TargetContext,
    decode_registration,
    digest,
    registration_record,
)
from temporal_ml._stage_records import content_hash
from temporal_ml.calibration_data import Availability
from temporal_ml.config import Config
from temporal_ml.dataset import SourceIdentity, TargetSpec, _digest
from temporal_ml.research_freeze import (
    REQUIRED_FILES,
    SELECTION_DOCUMENTS,
    ResearchFreeze,
    canonical,
    capture_freeze,
)
from temporal_ml.splits import make_role_splits
from .modeling import activation_contract

SCOPE = "native_hand_fixture"
COMPANION = "research/fixture-inputs/quick-A.json"


def _registration(config, target, contract, public, dataset_id, features_id, frozen):
    mapping = frozen["files"]
    controls = {
        n: mapping[n]
        for n in REQUIRED_FILES
        if n.startswith("reports/controls/") or n == "research/GENERATOR_FREEZE.json"
    }
    empty = pd.DataFrame(
        {k: pd.Series(dtype="datetime64[ns, UTC]") for k in ("signup_ts", "cutoff_ts")}
    )
    windows = make_role_splits(empty, config, "activation")
    roles = RoleCalendar(
        **{
            name: CalendarWindow(
                *(getattr(role, k).isoformat() for k in ("row_start", "row_end", "label_as_of"))
            )
            for name, role in windows.items()
        }
    )
    return Registration(
        "activation",
        "quick",
        "quick_validation",
        "A",
        2021,
        19,
        TargetContext.from_target(target),
        FeatureContext.from_contract(contract),
        public.tables,
        dataset_id,
        features_id,
        roles,
        mapping["research/PROTOCOL.md"],
        mapping["configs/search_spaces.yaml"],
        _digest(config),
        digest("native-hand-fixture-code/v1", mapping),
        digest("native-hand-fixture-runtime/v1", frozen["environment"]),
        digest(
            "activation-hand-fixture-generator/v1",
            [mapping["src/activation/_research_fixture.py"], public.tables],
        ),
        digest("native-hand-fixture-controls/v1", controls),
    )


@dataclass(frozen=True)
class NativeOwnerMetadata:
    freeze: bytes
    companion: bytes
    config_bytes: bytes
    pin: _CapturePin

    def verify(self):
        pin = self.pin
        same(
            [pin.project, pin.producer_scope, pin.mode, pin.world],
            ["activation", SCOPE, "quick", "A"],
            "fixture owner",
        )
        same(
            [len(self.companion), content_hash(self.companion), content_hash(self.freeze)],
            [pin.companion_byte_length, pin.companion_sha256, pin.freeze_container_sha],
            "retained capture",
        )
        record = ResearchFreeze(self.freeze.decode())
        raw = json.loads(record.json)
        keys(raw, ("source_commit", "inputs"))
        require(
            record.json == canonical(raw) and record.identity == pin.freeze_id,
            "Invalid native freeze",
        )
        require(
            isinstance(raw["source_commit"], str)
            and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", raw["source_commit"]),
            "Invalid captured source commit",
        )
        frozen = raw["inputs"]
        cfg = Config(**yaml.safe_load(self.config_bytes))
        same(
            [cfg.mode, cfg.world, cfg.seed, cfg.activation_days, content_hash(self.config_bytes)],
            ["quick", "A", 2021, 14, frozen["files"]["configs/quick.yaml"]],
            "quick settings",
        )
        public = SourceIdentity(tuple(sorted(frozen["tables"].items())))
        contract = activation_contract(d=cfg.activation_days, variant="production")
        reg = _registration(
            cfg,
            TargetSpec.from_config("activation", cfg),
            contract,
            public,
            frozen["dataset"],
            frozen["features"],
            frozen,
        )
        expected = dict(
            schema=3,
            producer_scope=SCOPE,
            project="activation",
            mode="quick",
            world="A",
            data_seed=2021,
            training_seed=19,
            purpose="selection",
            dataset=reg.dev_dataset_id,
            features=reg.dev_features_id,
            target=asdict(reg.target),
            tables=dict(reg.sources),
            config=reg.config_id,
            registry=reg.feature_contract.registry_digest,
            contract=asdict(contract),
        )
        keys(frozen, (*expected, "files", "environment"))
        same({name: frozen[name] for name in expected}, expected, "native freeze")
        same(
            reg.search_id,
            frozen["files"]["src/temporal_ml/defaults/search_spaces.yaml"],
            "captured search",
        )
        same(
            reg.search_id,
            content_hash(files("temporal_ml").joinpath("defaults/search_spaces.yaml").read_bytes()),
            "installed search",
        )
        anchor = decode(self.companion)
        require(decode_registration(anchor["registration"]) == reg, "Invalid native registration")
        same(
            anchor,
            _anchor(
                reg,
                cfg,
                public,
                raw,
                pin.freeze_container_sha,
                pin.freeze_id,
                sha(anchor["final_parent_id"]),
            ),
            "capture companion",
        )
        return reg, cfg, record


def _anchor(reg, cfg, public, raw, container_sha, freeze_id, parent_id):
    return dict(
        schema="temporal-ml/native-hand-fixture-inputs/v1",
        project="activation",
        producer_scope=SCOPE,
        registration=registration_record(reg),
        freeze_container_sha=container_sha,
        freeze_id=freeze_id,
        source_commit=raw["source_commit"],
        final_parent_id=parent_id,
        availability_id=Availability(public, ())._freeze(public)[0],
        selection_decision_ids={name: raw["inputs"]["files"][name] for name in SELECTION_DOCUMENTS},
        design_id=selection_design(cfg, "activation").identity,
    )


def capture(ds, cfg, contract, source):
    require(source.project == "activation" and source.producer_scope == SCOPE, "Wrong capture scope")
    record = capture_freeze(ds, cfg, contract, source=source)
    source.native(ds)
    ds.verify_bindings(cfg, contract)
    parent = ds.request("final_dev", purpose="selection")
    raw = json.loads(record.json)
    reg = _registration(
        cfg, parent.target, contract, parent.source, ds.identity, ds.feature_identity, raw["inputs"]
    )
    same(
        [parent.config_digest, parent.protocol_digest],
        [reg.config_id, reg.protocol_id],
        "native request",
    )
    freeze = record.json.encode()
    anchor = _anchor(
        reg, cfg, parent.source, raw, content_hash(freeze), record.identity, parent.identity
    )
    same(
        anchor["selection_decision_ids"],
        source.decision_hashes(SELECTION_DOCUMENTS),
        "current decisions",
    )
    companion = encode(anchor)
    cfg_bytes = (source.root / "configs/quick.yaml").read_bytes()
    metadata = NativeOwnerMetadata(
        freeze,
        companion,
        cfg_bytes,
        _CapturePin(
            "activation",
            SCOPE,
            "quick",
            "A",
            len(companion),
            content_hash(companion),
            content_hash(freeze),
            record.identity,
        ),
    )
    metadata.verify()
    source.native(ds)
    same(ds.request("final_dev", purpose="selection").identity, parent.identity, "live final parent")
    source.check()
    return metadata
