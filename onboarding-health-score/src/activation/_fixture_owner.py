"""Verify the owner of a temporary fixture installation that has already been set up."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import os
import sys

from temporal_ml._artifact_json import decode, encode, keys, require, same
from temporal_ml._fixture_binding import _CapturePin, _OwnerInputs, _checked, _evidence
from temporal_ml._research_source import current_source
from temporal_ml._stage_context import digest
from temporal_ml._stage_files import directory, lock, owned_path, publish, read
from temporal_ml._stage_records import AttemptCounts, ReceiptRef, StageInput
from temporal_ml.research_freeze import SELECTION_DOCUMENTS, _runtime, _source
from temporal_ml.stage_store import StageHandle, StageStore

from ._fixture_metadata import COMPANION, NativeOwnerMetadata


def identity(fd):
    info = os.fstat(fd)
    return [info.st_dev, info.st_ino]


def exact(fd, name):
    value = read(fd, name, sync=True)
    require(type(value) is bytes, "Missing retained capture member")
    return value


def immutable(fd, pending, name, data):
    publish(fd, pending, name, data)
    require(exact(fd, name) == data, "Conflicting immutable fixture member")


@dataclass(frozen=True)
class _Owner:
    authority: Path
    authority_id: tuple
    store: StageStore

    @contextmanager
    def open(self):
        with owned_path(self.authority) as fd:
            same(identity(fd), self.authority_id, "fixture authority directory")
            yield fd


def _locate(source=None):
    with owned_path(Path(sys.prefix)) as parent:
        data = read(parent, "activation-fixture-owner.json", optional=True)
    require(data is not None, "Missing preprovisioned fixture owner locator")
    assert data is not None
    locator = decode(data)
    keys(locator, ("checkout", "authority", "store"))
    for record in locator.values():
        keys(record, ("path", "identity"))
    roots = [Path(locator[k]["path"]) for k in ("authority", "store", "checkout")]
    for path in roots:
        require(path.is_absolute() and ".." not in path.parts, "Invalid fixture owner path")
    for i, path in enumerate((*roots, Path(sys.prefix))):
        require(
            all(
                not (path.is_relative_to(other) or other.is_relative_to(path))
                for other in roots[:i]
            ),
            "Overlapping fixture owner paths",
        )
    with owned_path(roots[0]) as authority:
        same(identity(authority), locator["authority"]["identity"], "fixture authority directory")
    if source is not None:
        loc = locator["checkout"]
        require(str(source.root) == loc["path"], "Unprovisioned fixture checkout")
        with owned_path(source.root) as fd:
            same(identity(fd), loc["identity"], "fixture checkout directory")
    store = StageStore(Path(locator["store"]["path"]))
    same(store._root_identity, locator["store"]["identity"], "fixture store directory")
    return _Owner(
        Path(locator["authority"]["path"]), tuple(locator["authority"]["identity"]), store
    )


def _capture_inputs(fd):
    pin = _CapturePin(**decode(exact(fd, "capture-pin.json")))
    metadata = NativeOwnerMetadata(
        exact(fd, "freeze.json"), exact(fd, "companion.json"), exact(fd, "quick.yaml"), pin
    )
    reg, cfg, record = metadata.verify()
    return metadata, reg, cfg, record


def _verify_checkout(source, metadata, record):
    anchor = decode(metadata.companion)
    captured = json.loads(record.json)["inputs"]
    for name, expected in (
        (record.relative_path, metadata.freeze),
        (COMPANION, metadata.companion),
    ):
        literal = source.root / name
        require(
            literal.resolve() == literal
            and literal.is_file()
            and not source._git("status", "--porcelain", "--", name)
            and source._git("show", f"HEAD:{name}").encode() == expected
            and literal.read_bytes() == expected,
            "Fixture product differs from independent capture",
        )
    for rev in (anchor["source_commit"], source._git("rev-parse", "HEAD").strip()):
        same(
            _source(source, rev, "quick"),
            captured["files"],
            "original and current scientific source",
        )
    same(
        source.decision_hashes(SELECTION_DOCUMENTS),
        anchor["selection_decision_ids"],
        "live decisions",
    )
    same(_runtime(), captured["environment"], "live native runtime")
    source.check()


def load_owner(source=None):
    owner = _locate(source)
    with owner.open() as fd:
        metadata, reg, cfg, record = _capture_inputs(fd)
        if source is not None:
            _verify_checkout(source, metadata, record)
        receipt = ReceiptRef(**decode(exact(fd, "binding.json")))
        inputs = _OwnerInputs(
            owner.store, reg, cfg, metadata.companion, metadata.pin, receipt, metadata.freeze
        )
        _checked(inputs)
        return inputs


def bind(source):
    source = current_source("activation", source)
    channel = source._epoch.registered_fixture_channel
    require(channel.adapter.action == "registered-bind", "Missing fixed fixture binder action")
    owner = _locate(source)
    with owner.open() as fd, lock(fd, "owner.lock"), directory(fd, "pending") as pending:
        metadata, reg, cfg, record = _capture_inputs(fd)
        _verify_checkout(source, metadata, record)
        store, pin = owner.store, metadata.pin
        previous = read(fd, "binding.json", optional=True)
        if previous is not None:
            retained = ReceiptRef(**decode(previous))
            _checked(
                _OwnerInputs(store, reg, cfg, metadata.companion, pin, retained, metadata.freeze)
            )
            return asdict(retained)
        binding = StageInput(
            "controls",
            "fixture-input-binding",
            digest(
                "fixture-input-binding",
                [reg.identity, pin.companion_sha256, pin.freeze_container_sha],
            ),
        )
        expected = _evidence("controls", metadata.companion)
        store.register(reg)
        claim = store.begin_stage(reg, binding, expected_outputs=(expected,))
        if isinstance(claim, StageHandle):
            ref = store.publish_evidence("controls", metadata.companion)
            require(ref == expected, "Conflicting binding evidence")
            receipt = claim.complete((ref,), expected_counts=AttemptCounts())
        else:
            receipt = claim
        inputs = _OwnerInputs(
            store, reg, cfg, metadata.companion, pin, receipt.reference, metadata.freeze
        )
        _checked(inputs)
        immutable(fd, pending, "binding.json", encode(asdict(receipt.reference)))
        return asdict(receipt.reference)
