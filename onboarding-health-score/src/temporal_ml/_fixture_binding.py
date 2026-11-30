"""Metadata-only verification of independently pinned fixture inputs and their stage binding."""

from dataclasses import asdict, dataclass
from importlib.metadata import version
from importlib.resources import files
import json
import platform
import re

import pandas as pd

from ._artifact_json import decode, keys, require, same, sha
from ._selection_design import selection_design
from ._stage_context import Registration, TargetContext, digest, registration_record
from ._stage_records import (
    ArtifactRef,
    AttemptCounts,
    ReceiptRef,
    StageInput,
    content_hash,
    evidence_record,
)
from .config import Config
from .dataset import TargetSpec, _digest
from .research_freeze import ResearchFreeze, SELECTION_DOCUMENTS, canonical
from .splits import make_role_splits
from .stage_store import StageStore


@dataclass(frozen=True)
class _CapturePin:
    project: str
    producer_scope: str
    mode: str
    world: str
    companion_byte_length: int
    companion_sha256: str
    freeze_container_sha: str
    freeze_id: str


@dataclass(frozen=True)
class _OwnerInputs:
    """All fields obtained from the fixed owner's metadata-only trusted input location."""

    store: StageStore
    registration: Registration
    config: Config
    companion: bytes
    pin: _CapturePin
    binding: ReceiptRef
    freeze_container: bytes


def _checked(inputs):
    reg, pin = inputs.registration, inputs.pin
    anchor = decode(inputs.companion)
    keys(
        anchor,
        (
            "schema",
            "project",
            "producer_scope",
            "registration",
            "freeze_container_sha",
            "freeze_id",
            "source_commit",
            "final_parent_id",
            "availability_id",
            "selection_decision_ids",
            "design_id",
        ),
    )
    schemas = {
        "native_hand_fixture": "native-hand-fixture-inputs",
        "test_hand_mechanics": "test-hand-fixture-inputs",
    }
    require(pin.producer_scope in schemas, "Unknown fixture producer")
    same(anchor["schema"], f"temporal-ml/{schemas[pin.producer_scope]}/v1", "fixture schema")
    same(
        [reg.mode, reg.world, reg.purpose, reg.training_seed],
        ["quick", "A", "quick_validation", 19],
        "fixture purpose",
    )
    same([pin.project, pin.mode, pin.world], [reg.project, reg.mode, reg.world], "capture pin")
    same(
        [
            anchor["project"],
            anchor["producer_scope"],
            anchor["freeze_container_sha"],
            anchor["freeze_id"],
        ],
        [pin.project, pin.producer_scope, sha(pin.freeze_container_sha), sha(pin.freeze_id)],
        "pinned provenance",
    )
    same(
        [len(inputs.companion), content_hash(inputs.companion)],
        [pin.companion_byte_length, pin.companion_sha256],
        "pinned bytes",
    )
    same(anchor["registration"], registration_record(reg), "registered context")
    same(reg.config_id, _digest(inputs.config), "registered configuration")
    same(
        [inputs.config.seed, inputs.config.mode, inputs.config.world],
        [reg.data_seed, reg.mode, reg.world],
        "design settings",
    )
    same(
        anchor["design_id"],
        selection_design(inputs.config, reg.project).identity,
        "registered design",
    )
    require(
        content_hash(files("temporal_ml").joinpath("defaults/search_spaces.yaml").read_bytes())
        == reg.search_id,
        "Installed search manifest differs from registered input",
    )
    require(
        TargetContext.from_target(TargetSpec.from_config(reg.project, inputs.config)) == reg.target,
        "Registered target differs from mode configuration",
    )
    empty = pd.DataFrame(
        {name: pd.Series(dtype="datetime64[ns, UTC]") for name in ("signup_ts", "cutoff_ts")}
    )
    windows = make_role_splits(empty, inputs.config, reg.project)
    same(
        asdict(reg.roles),
        {
            name: {k: getattr(role, k).isoformat() for k in ("row_start", "row_end", "label_as_of")}
            for name, role in windows.items()
        },
        "registered calendar",
    )
    sha(anchor["final_parent_id"])
    sha(anchor["availability_id"])
    require(
        re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", anchor["source_commit"]),
        "Invalid captured source commit",
    )
    keys(anchor["selection_decision_ids"], SELECTION_DOCUMENTS)
    for checksum in anchor["selection_decision_ids"].values():
        sha(checksum)
    require(
        type(inputs.freeze_container) is bytes
        and content_hash(inputs.freeze_container) == pin.freeze_container_sha,
        "Pinned freeze container differs",
    )
    freeze = ResearchFreeze(inputs.freeze_container.decode("utf-8"))
    raw = json.loads(freeze.json)
    require(freeze.json == canonical(raw), "Noncanonical research freeze")
    keys(raw, ("source_commit", "inputs"))
    same(
        [freeze.identity, raw["source_commit"]],
        [pin.freeze_id, anchor["source_commit"]],
        "captured freeze",
    )
    if pin.producer_scope == "native_hand_fixture":
        frozen = raw["inputs"]
        expected = dict(
            schema=3,
            producer_scope=pin.producer_scope,
            project=reg.project,
            mode=reg.mode,
            world=reg.world,
            data_seed=reg.data_seed,
            training_seed=19,
            purpose="selection",
            dataset=reg.dev_dataset_id,
            features=reg.dev_features_id,
            target=asdict(reg.target),
            tables=dict(reg.sources),
            config=reg.config_id,
            registry=reg.feature_contract.registry_digest,
            contract={
                **asdict(reg.feature_contract),
                "baseline": dict(reg.feature_contract.baseline),
            },
        )
        keys(frozen, (*expected, "files", "environment"))
        same(
            {name: frozen["files"][name] for name in SELECTION_DOCUMENTS},
            anchor["selection_decision_ids"],
            "frozen selection decisions",
        )
        same({k: frozen[k] for k in expected}, expected, "pinned native freeze")
        same(
            [
                frozen["files"]["configs/search_spaces.yaml"],
                frozen["files"]["research/PROTOCOL.md"],
            ],
            [reg.search_id, reg.protocol_id],
            "captured protocol and search",
        )
        environment = frozen["environment"]
        packages = ("numpy", "scipy", "pandas", "scikit-learn", "lightgbm", "skops", "joblib")
        same(
            [environment["packages"][name] for name in packages],
            [version(name) for name in packages],
            "installed serialization packages",
        )
        same(
            [
                environment["python"].split()[0],
                environment["implementation"],
                environment["architecture"],
            ],
            [platform.python_version(), platform.python_implementation(), platform.machine()],
            "installed runtime",
        )
    else:
        same(raw["inputs"]["scope"], "test_hand_mechanics", "hand fixture scope")
        same(raw["inputs"]["registration"], reg.identity, "hand fixture registration")
        same(
            raw["inputs"]["runtime"],
            dict(python=platform.python_version(), pandas=pd.__version__),
            "installed hand-fixture runtime",
        )
    inputs.store.load_registration(reg)
    binding = StageInput(
        "controls",
        "fixture-input-binding",
        digest(
            "fixture-input-binding", [reg.identity, pin.companion_sha256, pin.freeze_container_sha]
        ),
    )
    status = inputs.store.inspect_stage(reg, binding)
    expected = _evidence("controls", inputs.companion)
    require(
        status is not None
        and status.receipt is not None
        and status.counts == AttemptCounts()
        and status.receipt.reference == inputs.binding
        and status.receipt.outputs == (expected,)
        and inputs.store.read_evidence(expected) == inputs.companion,
        "Missing or inconsistent completed fixture binding",
    )


def _evidence(kind, data):
    return ArtifactRef("evidence", digest("stage-evidence", evidence_record(kind, data)))
