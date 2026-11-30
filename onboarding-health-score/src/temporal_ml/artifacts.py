"""Immutable fitted recipe snapshots. A trusted caller separately authorizes scientific use."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
import fcntl
from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
import platform
import re
import stat
from tempfile import TemporaryDirectory

import skops.io as sio

from ._artifact_audit import audit_state
from ._artifact_components import (
    KINDS,
    estimator,
    load_object,
    native_booster,
    roots,
    same_objects,
    transform,
)
from ._artifact_custom import custom_state
from ._artifact_json import clock, decode, encode, integer, keys, require, same, sha
from .dataset import TargetSpec
from .models import FittedRecipe, _lightgbm
from .preprocessing import FeatureContract
from .research_freeze import digest


@dataclass(frozen=True)
class TrainingLineage:
    request: str
    version: str
    row_start: str
    row_end: str
    label_as_of: str


@dataclass(frozen=True)
class FittedProvenance:
    fit_id: str
    freeze_id: str
    dataset_id: str
    target: TargetSpec
    training: TrainingLineage
    stop: TrainingLineage | None = None


@dataclass(frozen=True)
class FittedArtifact:
    path: Path
    content_id: str
    provenance: FittedProvenance


_DOMAIN = "temporal-ml/fitted-recipe/v1"
_MEMBERS = {
    "recipe.json",
    "booster.txt",
    "encoder.skops",
    "imputer.skops",
    "scaler.skops",
    "estimator.skops",
}


def _runtime():
    packages = ("numpy", "scipy", "pandas", "scikit-learn", "lightgbm", "skops", "joblib")
    return {p: version(p) for p in packages} | {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "system": platform.system(),
    }


def _lineage(raw, audit):
    keys(raw, [f.name for f in fields(TrainingLineage)])
    sha(raw["request"])
    sha(raw["version"])
    require(
        clock(raw["row_start"])
        <= clock(audit["first_cutoff"])
        <= clock(audit["last_cutoff"])
        < clock(raw["row_end"])
        and clock(audit["last_cutoff"]) <= clock(raw["label_as_of"]),
        "Inconsistent optimizer/stop historical clocks",
    )
    return TrainingLineage(**raw)


def _provenance(raw, spec, contract, audit):
    keys(raw, [f.name for f in fields(FittedProvenance)])
    for name in ("fit_id", "freeze_id", "dataset_id"):
        sha(raw[name])
    data = raw["target"]
    keys(data, [f.name for f in fields(TargetSpec)])
    for k, v in data.items():
        if k not in ("project", "exclude_incidents"):
            integer(v, 0 if k in ("lag", "grace") else 1)
    target = TargetSpec(**data)
    require(
        target.project == contract.project
        and type(target.exclude_incidents) is bool
        and target.min_active_weeks <= target.outcome_weeks
        and target.d <= target.outcome_start_day
        and (
            contract.variant.rpartition(":d")[2] == str(target.d)
            if target.project == "activation"
            else target.exclude_incidents
        ),
        "Target differs from expected feature contract",
    )
    train = _lineage(raw["training"], audit["optimizer"])
    require((raw["stop"] is None) == (audit["stop"] is None), "Inconsistent stopping provenance")
    stop = _lineage(raw["stop"], audit["stop"]) if raw["stop"] is not None else None
    fid = digest(
        [raw["freeze_id"], asdict(spec), train.version, stop.version if stop else None, audit]
    )
    same(raw["fit_id"], fid, "mathematical fit identity")
    return FittedProvenance(fid, raw["freeze_id"], raw["dataset_id"], target, train, stop)


def _state(raw, contract):
    has_transform = raw["spec"]["family"] in KINDS
    keys(
        raw,
        {"schema_version", "spec", "contract", "positive_class", "class_order", "custom", "audit"}
        | ({"transform"} if has_transform else set()),
    )
    same(
        [raw["schema_version"], raw["positive_class"], raw["class_order"]],
        [1, 1, [0, 1]],
        "model schema or classes",
    )
    same(raw["contract"], asdict(contract), "expected feature contract")
    spec = audit_state(raw, contract)
    custom = custom_state(spec, raw["custom"], contract, raw["audit"])
    return spec, custom


def _recipe(state, spec, custom, objs, native, contract):
    expected = roots(contract, spec.family)
    keys(objs, expected)
    for key, cls in expected.items():
        require(type(objs[key]) is cls, "Wrong fitted component class")
    audit = state["audit"]
    trans = (
        transform(state["transform"], contract, objs, spec.family, audit["optimizer"]["rows"])
        if spec.family in KINDS
        else None
    )
    est = None
    require((native is not None) == (spec.family == "lightgbm"), "Inconsistent native component")
    if trans is not None:
        est = (
            native_booster(native, trans, audit)
            if native is not None
            else estimator(objs["estimator"], spec, audit, len(trans.names))
        )
    return FittedRecipe(spec, contract, trans, est, custom, audit, native, _packaged=True)


def _hash(data):
    return sha256(data).hexdigest()


def _id(manifest):
    return _hash(encode([_DOMAIN, manifest]))


def _directory(path):
    # Follow no caller-selected symlink, including ancestors of the content directory.
    require(
        ".." not in path.parts and not any(p.is_symlink() for p in (path, *path.parents)),
        "Symlink or traversal in artifact directory",
    )


@contextmanager
def _dirfd(path):
    _directory(path)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield fd
    finally:
        os.close(fd)


def _read(directory, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as f:
        require(stat.S_ISREG(os.fstat(f.fileno()).st_mode), "Expected regular artifact member")
        return f.read()


def _open_artifact(path, contract, expected_id, expected_provenance=None):
    sha(expected_id)
    require(path.name == expected_id, "Artifact path and independent expected ID differ")
    with _dirfd(path) as fd:
        manifest = decode(_read(fd, "manifest.json"))
        keys(manifest, ("schema_version", "files", "runtime", "provenance", "content_id"))
        same(manifest.pop("content_id"), expected_id, "content ID")
        same(_id(manifest), expected_id, "manifest digest")
        same(manifest["schema_version"], 1, "artifact version")
        same(manifest["runtime"], _runtime(), "serialization runtime")
        members = manifest["files"]
        require(
            type(members) is dict
            and "recipe.json" in members
            and members.keys() <= _MEMBERS
            and set(os.listdir(fd)) == {"manifest.json", *members},
            "Unexpected or missing artifact files",
        )
        payload = {}
        for name, entry in members.items():
            keys(entry, ("size", "sha256"))
            data = _read(fd, name)
            same(entry, {"size": len(data), "sha256": _hash(data)}, "file size or digest")
            payload[name] = data
    state = decode(payload["recipe.json"])
    spec, custom = _state(state, contract)
    provenance = _provenance(manifest["provenance"], spec, contract, state["audit"])
    if expected_provenance is not None:
        same(manifest["provenance"], asdict(expected_provenance), "independent expected provenance")
    expected = roots(contract, spec.family)
    require(
        payload.keys()
        == (
            {"recipe.json"}
            | {f"{k}.skops" for k in expected}
            | ({"booster.txt"} if spec.family == "lightgbm" else set())
        ),
        "Incorrect component set for model/feature blocks",
    )
    objs = {
        k: load_object(payload[k + ".skops"], cls, k, spec.family) for k, cls in expected.items()
    }
    native = payload["booster.txt"].decode("utf8") if "booster.txt" in payload else None
    return FittedArtifact(path, expected_id, provenance), _recipe(
        state, spec, custom, objs, native, contract
    )


def read_fitted_recipe(
    path: Path,
    *,
    expected_contract: FeatureContract,
    expected_id: str,
    expected_provenance: FittedProvenance | None = None,
) -> FittedRecipe:
    """Verify exact bytes against the caller's expected ID before reconstructing any component."""
    try:
        return _open_artifact(Path(path), expected_contract, expected_id, expected_provenance)[1]
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Invalid fitted artifact data") from exc


@contextmanager
def _producer_lock(root, key):
    lock = os.open(root / "locks" / key, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        require(stat.S_ISREG(os.fstat(lock).st_mode), "Invalid producer lock")
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
    finally:
        os.close(lock)


@contextmanager
def _commit(root, key, payload, manifest):
    cid = _id(manifest)
    dest = root / "objects" / cid
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / cid
        stage.mkdir()
        for name, data in payload.items():
            (stage / name).write_bytes(data)
        (stage / "manifest.json").write_bytes(encode(manifest | {"content_id": cid}))
        # The caller verifies staged bytes before either success path becomes visible.
        yield stage, dest, cid
        with _producer_lock(root, "content-" + cid):
            if os.path.lexists(dest):
                with _dirfd(dest) as fd:
                    require(
                        set(os.listdir(fd)) == set(p.name for p in stage.iterdir())
                        and all(_read(fd, p.name) == p.read_bytes() for p in stage.iterdir()),
                        "Different existing content at immutable ID",
                    )
            else:
                stage.rename(dest)
        link = Path(temp) / "binding"
        link.write_bytes(encode({"schema_version": 1, "snapshot_key": key, "content_id": cid}))
        os.link(link, root / "snapshots" / key)


def _write(recipe, root, contract, provenance, key):
    require(
        isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", key),
        "Invalid producer snapshot key",
    )
    _directory(root)
    root.mkdir(parents=True, exist_ok=True)
    for sub in ("objects", "snapshots", "locks"):
        directory = root / sub
        _directory(directory)
        directory.mkdir(exist_ok=True)
    with _producer_lock(root, "producer-" + key):
        components = recipe.export_components()
        state_bytes = encode(components["state"])
        state = decode(state_bytes)
        spec, custom = _state(state, contract)
        prov = _provenance(asdict(provenance), spec, contract, state["audit"])
        if recipe.transform is not None:
            same(list(recipe.transform.vocab), contract.categorical, "active categorical order")
            same(
                list(recipe.transform.reference.measures),
                contract.venue_measures,
                "active venue order",
            )
            same(asdict(recipe.transform.contract), asdict(contract), "active transform contract")
        native = components["lightgbm"]
        if spec.family == "lightgbm":
            require(type(recipe.estimator) is _lightgbm().Booster, "Invalid active booster")
            active = recipe.estimator.model_to_string()
            require(active == native, "Active booster and recorded native model differ")
            native = active
        objs = components["sklearn"]
        _recipe(state, spec, custom, objs, native, contract)

        def matches(ref, loaded):
            frozen = loaded.export_components()
            require(
                ref.provenance == prov
                and encode(frozen["state"]) == state_bytes
                and frozen["lightgbm"] == native
                and same_objects(objs, frozen["sklearn"]),
                "Producer snapshot conflicts with supplied fitted state/provenance",
            )

        with _dirfd(root / "snapshots") as fd:
            try:
                binding = _read(fd, key)
            except FileNotFoundError:
                binding = None
        if binding is not None:
            parsed = decode(binding)
            cid = sha(parsed["content_id"])
            same(
                parsed,
                {"schema_version": 1, "snapshot_key": key, "content_id": cid},
                "snapshot binding",
            )
            ref, loaded = _open_artifact(root / "objects" / cid, contract, cid)
            matches(ref, loaded)
            return ref
        payload = {
            "recipe.json": state_bytes,
            **{k + ".skops": sio.dumps(v) for k, v in objs.items()},
        }
        if native is not None:
            payload["booster.txt"] = native.encode("utf8")
        manifest = {
            "schema_version": 1,
            "runtime": _runtime(),
            "provenance": asdict(prov),
            "files": {k: {"size": len(v), "sha256": _hash(v)} for k, v in payload.items()},
        }
        with _commit(root, key, payload, manifest) as (stage, dest, cid):
            matches(*_open_artifact(stage, contract, cid))
        return FittedArtifact(dest, cid, prov)


def write_fitted_recipe(
    recipe: FittedRecipe,
    output_root: Path,
    *,
    expected_contract: FeatureContract,
    provenance: FittedProvenance,
    snapshot_key: str,
) -> FittedArtifact:
    """Publish once per producer key, reusing verified bytes only for the same learned state."""
    try:
        return _write(recipe, Path(output_root), expected_contract, provenance, snapshot_key)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Invalid fitted recipe or snapshot store") from exc
