"""Match the release and its registration to the original owner."""

from dataclasses import asdict
from pathlib import Path
import re
from uuid import uuid4

from temporal_ml._artifact_json import encode
from temporal_ml._stage_context import (
    FeatureContext,
    Registration,
    TargetContext,
    decode_registration,
    registration_record,
    scientific_test_key,
)
from temporal_ml._stage_records import ArtifactRef, TestRequest
from temporal_ml.research_freeze import digest
from temporal_ml.stage_store import StageStore

from .study_data import CONTRACT, REPORTS, ROOT, file_sha, read_json, role_calendar, save


def owner_dir():
    cfg = read_json(ROOT / "configs/study_owner.json")
    return Path(cfg["directory"])


def registration(frozen, access, ds):
    return Registration(
        "activation",
        "full",
        "primary",
        "A",
        7741,
        19,
        TargetContext.from_target(access.target),
        FeatureContext.from_contract(CONTRACT),
        access.manifest.tables,
        ds.identity,
        ds.feature_identity,
        role_calendar(access.cfg),
        frozen["protocol"],
        digest(frozen["search"]),
        digest(frozen["config"]),
        digest(frozen["code"]),
        digest(frozen["runtime"]),
        frozen["generator"],
        digest(frozen["controls"]),
    )


def provision(reg):
    home = owner_dir()
    known = REPORTS / "owner-identity.json"
    if known.exists() or home.exists():
        raise FileExistsError("Study owner was previously provisioned or is incomplete")
    home.mkdir(mode=0o700)
    store = StageStore.create(home / "store")
    store.register(reg)
    save(home / "registration.json", registration_record(reg))
    pin = dict(
        sample="activation-A-7741-d14-v1",
        owner_id=uuid4().hex,
        registration=reg.identity,
        scientific_test_key=scientific_test_key(reg),
        store_inode=(home / "store").stat().st_ino,
    )
    save(home / "identity.json", pin)
    save(known, pin)
    return pin


def open_owner():
    home = owner_dir()
    expected = read_json(REPORTS / "owner-identity.json")
    if (
        read_json(home / "identity.json") != expected
        or (home / "store").stat().st_ino != expected["store_inode"]
    ):
        raise ValueError("Original controller owner identity differs")
    reg = decode_registration(read_json(home / "registration.json"))
    if (
        reg.identity != expected["registration"]
        or scientific_test_key(reg) != expected["scientific_test_key"]
    ):
        raise ValueError("Original registration identity differs")
    store = StageStore(home / "store")
    store.load_registration(reg)
    return store, reg


def test_entries():
    return {
        str(p.relative_to(owner_dir() / "store")): file_sha(p)
        for sub in ("tests", "test_results")
        for p in (owner_dir() / "store" / sub).iterdir()
    }


def version_name(version):
    if not isinstance(version, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", version):
        raise ValueError("Invalid activation release version")
    return version


def bind_release(store, version, release):
    version_name(version)
    ref = store.publish_evidence("bundle", encode(release))
    save(owner_dir() / f"release-{version}.json", asdict(ref))
    return ref


def verified_release(directory, version):
    version_name(version)
    store, reg = open_owner()
    ref = ArtifactRef(**read_json(owner_dir() / f"release-{version}.json"))
    release = read_json(directory / "release.json")
    if (
        store.read_evidence(ref) != encode(release)
        or release["registration_id"] != reg.identity
        or release["version"] != version
    ):
        raise ValueError("Release differs from independent owner binding")
    for name, sha in release["files"].items():
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or (directory / name).is_symlink()
            or file_sha(directory / name) != sha
        ):
            raise ValueError(f"Release asset differs: {name}")
    for state in release["models"].values():
        store.verify_artifact(ArtifactRef("fitted", state["content_id"]))
    return store, reg, release, ref


def request_for(store, release, bundle):
    models = release["models"]
    cals = tuple(digest([f, release["maps"][f]]) for f in ("logistic", "checklist"))
    refs = tuple(ArtifactRef("fitted", models[f]["content_id"]) for f in ("logistic", "checklist"))
    return TestRequest(
        bundle.content_id,
        digest(models),
        (models["checklist"]["content_id"],),
        cals,
        digest(["original physical signup role", release["registration_id"]]),
        digest(["native maturity and incident exclusion", "both roles on same keys"]),
        (bundle, *refs),
    )
