"""Check the original owner, match the release to its registration and load the saved model."""

from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from temporal_ml._artifact_json import encode
from temporal_ml._stage_context import (
    Registration,
    FeatureContext,
    TargetContext,
    decode_registration,
    digest as stage_digest,
    registration_record,
)
from temporal_ml._stage_records import ArtifactRef, TestRequest, evidence_record
from temporal_ml.artifacts import (
    FittedProvenance,
    TrainingLineage,
    read_fitted_recipe,
    write_fitted_recipe,
)
from temporal_ml.dataset import TargetSpec
from temporal_ml.research_freeze import digest
from temporal_ml.stage_store import StageStore
from .modeling import churn_contract
from .study_data import calendar, encoded


def bind(path, raw):
    """Write a file once. Accept an identical file so setup can resume after an interruption."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = tmp.name
        tmp.write(raw)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        try:
            os.link(name, path)
        except FileExistsError:
            if path.read_bytes() != raw:
                raise ValueError("Existing owner binding conflicts")
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(name).unlink()


def owner(root):
    locator = json.loads((root / "models/owner.json").read_text())
    directory = Path(locator["location"])
    if (
        not directory.is_absolute()
        or json.loads((directory / "identity.json").read_text()) != locator
    ):
        raise ValueError("Expected original study owner identity")
    stat = (directory / "store").stat()
    if (stat.st_dev, stat.st_ino) != (locator["store_device"], locator["store_inode"]):
        raise ValueError("Study store has been replaced")
    return directory, StageStore(directory / "store")


def register(data, ds, frozen, controls):
    return Registration(
        "churn",
        "full",
        "primary",
        "A",
        7741,
        19,
        TargetContext.from_target(data.target),
        FeatureContext.from_contract(churn_contract()),
        data.manifest.tables,
        ds.identity,
        ds.feature_identity,
        calendar(data.cfg),
        digest(frozen["protocol"]),
        digest(frozen["search"]),
        digest(frozen["config"]),
        digest(frozen["files"]),
        digest(frozen["runtime"]),
        frozen["generator"],
        digest(controls),
    )


def initial_registration(directory, store, registration):
    path = directory / "registration.json"
    if path.exists():
        current = load_registration(directory, store)
        if current != registration:
            raise ValueError("Conflicting existing sample registration")
    else:
        if (
            any((directory / "store" / "registrations").iterdir())
            or (directory / "release.json").exists()
        ):
            raise ValueError("Original registration pin is missing")
        # Save the expected identity first so a missing registration can't be replaced silently.
        bind(path, encoded(registration_record(registration)))
        store.register(registration)


def load_registration(directory, store):
    reg = decode_registration(json.loads((directory / "registration.json").read_text()))
    return store.load_registration(reg)


def snapshot(model, view, reg, freeze_id, location, version):
    req = view.request
    train = TrainingLineage(
        req.identity,
        view.version,
        req.row_start.isoformat(),
        req.row_end.isoformat(),
        req.label_as_of.isoformat(),
    )
    fit_id = digest([freeze_id, asdict(model.spec), train.version, None, model.audit])
    provenance = FittedProvenance(
        fit_id, freeze_id, reg.dev_dataset_id, TargetSpec(**asdict(reg.target)), train
    )
    artifact = write_fitted_recipe(
        model,
        location,
        expected_contract=churn_contract(),
        provenance=provenance,
        snapshot_key=f"{version}-{model.spec.family}",
    )
    entry = dict(content_id=artifact.content_id, provenance=asdict(provenance))
    loaded = reload_model(location, entry)
    return loaded, entry


def reload_model(location, entry):
    prov = entry["provenance"].copy()
    prov["target"] = TargetSpec(**prov["target"])
    prov["training"] = TrainingLineage(**prov["training"])
    cid = entry["content_id"]
    return read_fitted_recipe(
        location / "objects" / cid,
        expected_contract=churn_contract(),
        expected_id=cid,
        expected_provenance=FittedProvenance(**prov),
    )


def request_for(bundle, release, amendment=None):
    """Rebuild the expected request for comparison before writing anything to the store."""
    models = release["models"]
    maps = release["maps"]
    map_ids = tuple(digest({"family": n, "map": maps[n]}) for n in ("logistic", "recency"))
    return TestRequest(
        bundle.content_id,
        models["logistic"]["content_id"],
        (models["recency"]["content_id"],),
        map_ids,
        digest({"population": "native monthly active >=60d", "window": release["test_window"]}),
        digest(
            {
                "keep": "original role mature evaluable keys",
                "missing": "retain reason and denominator",
            }
        ),
        (
            bundle,
            *(ArtifactRef("fitted", models[n]["content_id"]) for n in ("logistic", "recency")),
            *((amendment,) if amendment is not None else ()),
        ),
    )


def read_request(directory, store):
    active = json.loads((directory / "release.json").read_bytes())
    if set(active) != {"schema", "history_sha256", "consumer"} or active["schema"] != 2:
        raise ValueError("Expected the fixed amended TEST request envelope")
    history = (directory / "release-v1-history.json").read_bytes()
    if sha256(history).hexdigest() != active["history_sha256"]:
        raise ValueError("Original TEST request history checksum mismatch")
    return _original_request(json.loads(history), store)


def _original_request(pin, store):
    raw = pin["request"].copy()
    raw["dependencies"] = tuple(ArtifactRef(**v) for v in raw["dependencies"])
    for n in ("calibration_ids", "comparator_ids"):
        raw[n] = tuple(raw[n])
    req = TestRequest(**raw)
    req.validate()
    bundle = ArtifactRef("evidence", req.bundle_id)
    release = json.loads(store.read_evidence(bundle))
    if digest(release) != pin["release_id"]:
        raise ValueError("Release differs from durable original pin")
    expected_bundle = ArtifactRef(
        "evidence", stage_digest("stage-evidence", evidence_record("bundle", encode(release)))
    )
    if req != request_for(expected_bundle, release):
        raise ValueError("Original TEST request disagrees with the verified release")
    return req, release


CONSUMER_FILES = (
    "src/churn/study.py",
    "src/churn/study_data.py",
    "src/churn/study_store.py",
    "src/churn/study_methods.py",
)


def execution_amendment(original, observed, reg, release, request):
    """Record the four consumer files that changed after training."""
    if digest(original) != release["freeze_id"] or reg.code_id != digest(original["files"]):
        raise ValueError("Original registered training freeze mismatch")
    changes = {
        name: {"old": original["files"][name], "new": observed["files"][name]}
        for name in CONSUMER_FILES
    }
    amended_files = {**original["files"], **{n: c["new"] for n, c in changes.items()}}
    if observed != {**original, "files": amended_files} or any(
        c["new"] == c["old"] for c in changes.values()
    ):
        raise ValueError("Unexpected differences outside the consumer amendment")
    return {
        "schema": 1,
        "purpose": "churn_final_consumer_round1",
        "registration_id": reg.identity,
        "release_id": digest(release),
        "original_request": digest(asdict(request)),
        "training_freeze": release["freeze_id"],
        "execution_freeze": digest(observed),
        "source_transitions": changes,
    }


def amended_request(root, directory, store, reg, original_request, release, observed):
    """Check both saved identifiers and the current input files before reserving TEST."""
    original = json.loads((root / "models/sample_v1/freeze.json").read_bytes())
    amendment = execution_amendment(original, observed, reg, release, original_request)
    published = json.loads((directory / "release.json").read_bytes())
    declared = json.loads((root / "models/final-consumer.json").read_bytes())
    if published != declared or declared["consumer"]["amendment"] != amendment:
        raise ValueError("Unapproved final consumer amendment or altered executable")
    declared = declared["consumer"]
    ref = ArtifactRef("evidence", declared["amendment_id"])
    if store.read_evidence(ref) != encode(amendment):
        raise ValueError("Amendment does not match its durable evidence")
    req = request_for(ArtifactRef("evidence", original_request.bundle_id), release, ref)
    if encode(asdict(req)) != encode(declared["request"]):
        raise ValueError("Amended TEST request differs from the approved complete dependency set")
    return req
