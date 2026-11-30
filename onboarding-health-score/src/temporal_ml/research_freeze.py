"""Committed, content-addressed research authority for one local development dataset."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import sys

from threadpoolctl import threadpool_info

from ._research_source import ResearchAuthorityError, ResearchSource, committed_tree, current_source
from .config import Config
from .dataset import DevelopmentDataset
from .models import _lightgbm, load_manifest
from .preprocessing import FeatureContract

SELECTION_DOCUMENTS = (
    "docs/superpowers/plans/task04-detail/SELECTION_DECISIONS.md",
    "docs/superpowers/plans/task04-detail/SELECTION_PLAN_REVIEW.md",
)
CALIBRATION_DOCUMENTS = tuple(
    f"docs/superpowers/plans/task04-detail/{name}.md"
    for name in (
        "CALIBRATION_DECISIONS",
        "CALIBRATION_PLAN_REVIEW",
        "CALIBRATION_SUPPORT_DECISIONS",
        "CALIBRATION_SUPPORT_PLAN_REVIEW",
    )
)
REQUIRED_FILES = (
    *CALIBRATION_DOCUMENTS,
    *SELECTION_DOCUMENTS,
    "research/PROTOCOL.md",
    "research/GENERATOR_FREEZE.json",
    "reports/controls/generator-proxies/SUMMARY.json",
    "reports/controls/generator-full-development-k4000.json",
    "reports/controls/generator-full-activation-d7.json",
    "reports/controls/generator-full-development-k1000.json",
    "reports/controls/generator-secondary-seed3109-medium.json",
    "configs/search_spaces.yaml",
    "pyproject.toml",
    "uv.lock",
)
_PACKAGES = (
    "numpy",
    "scipy",
    "pandas",
    "pyarrow",
    "duckdb",
    "scikit-learn",
    "skops",
    "joblib",
    "lightgbm",
    "optuna",
    "imbalanced-learn",
    "threadpoolctl",
    "pyyaml",
)


def canonical(value) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


DECISION_FILES = (
    *(
        f"docs/superpowers/plans/task04-detail/{name}.md"
        for name in (
            "ENGINE_CONTRACT",
            "DATASET_CONTRACT",
            "INNER_SPLIT_DECISION",
            "INNER_SPLIT_REVIEW",
            "METRICS_CONTRACT",
        )
    ),
    "docs/superpowers/plans/task05-detail/PERSISTENCE_DECISIONS.md",
    *(
        f"docs/superpowers/plans/task05-detail/{name}.md"
        for name in (
            "DURABLE_AUTHORITY_PLAN",
            "DURABLE_AUTHORITY_BINDINGS",
            "REGISTERED_STAGE_PLAN",
        )
    ),
)
LOWER_DECISION = "docs/superpowers/plans/task05-detail/LOWER_MODE_DECISIONS.md"


def _source(source: ResearchSource, commit: str, mode: str) -> dict[str, str]:
    required = (
        *REQUIRED_FILES,
        *DECISION_FILES,
        "scripts/research_worker.py",
        *((LOWER_DECISION,) if mode in {"quick", "medium"} else ()),
    )
    packages = ("temporal_ml", source.project, "saas_sim", "sim_diagnostics")
    paths = (*required, "configs", *(f"src/{p}" for p in packages))
    guides = tuple(
        f":(exclude,glob){d}/**/*.{e}" for d in ("src", "configs") for e in ("md", "rst")
    )
    if source._git("status", "--porcelain", "--untracked-files=all", "--", *paths, *guides):
        raise ResearchAuthorityError(
            "Uncommitted relevant source, configuration or control evidence"
        )
    hashes = committed_tree(source, commit, paths)
    mandatory = {
        *required,
        *(f"src/{p}/__init__.py" for p in packages),
        f"src/{source.project}/registry.py",
        f"src/{source.project}/research.py",
        "src/temporal_ml/models.py",
        *(f"configs/{name}.yaml" for name in ("full", "quick", "medium", "world_a", "world_b")),
        "src/saas_sim/defaults/world_a.yaml",
        "src/saas_sim/defaults/world_b.yaml",
        "src/temporal_ml/defaults/search_spaces.yaml",
    }
    if not mandatory.issubset(hashes):
        raise ResearchAuthorityError("Incomplete registered research source")
    if (
        hashes["configs/search_spaces.yaml"]
        != hashes["src/temporal_ml/defaults/search_spaces.yaml"]
    ):
        raise ResearchAuthorityError("Packaged search space differs from configuration")
    try:
        control = json.loads((source.root / "research/GENERATOR_FREEZE.json").read_bytes())
        summary_hash = control["project_proxy_summary_sha256"]
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise ResearchAuthorityError("Invalid generator-control evidence") from exc
    if summary_hash != hashes["reports/controls/generator-proxies/SUMMARY.json"]:
        raise ResearchAuthorityError("Frozen generator-control checksum mismatch")
    return hashes


def _runtime() -> dict:
    lgb = _lightgbm()
    pools = threadpool_info()
    libraries = {Path(p["filepath"]) for p in pools}
    libraries.add(Path(lgb.basic._LIB._name))
    binaries = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(libraries)}
    env = {
        k: os.getenv(k)
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
        )
    }
    return {
        "packages": {p: version(p) for p in _PACKAGES},
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "threads": env,
        "native_pools": sorted(pools, key=lambda p: p["filepath"]),
        "native_binaries": binaries,
    }


@dataclass(frozen=True)
class ResearchFreeze:
    """Exact finite JSON to commit under relative_path before invoking the engine."""

    json: str

    @property
    def identity(self) -> str:
        return digest(json.loads(self.json)["inputs"])

    @property
    def relative_path(self) -> str:
        # The container also binds its historical source-commit claim.
        return f"research/freezes/{hashlib.sha256(self.json.encode()).hexdigest()}.json"


def _capture_freeze(
    dataset: DevelopmentDataset,
    config: Config,
    contract: FeatureContract,
    *,
    source: ResearchSource,
    training_seed: int = 19,
    purpose: str = "selection",
) -> ResearchFreeze:
    source.native(dataset)
    dataset.verify_bindings(config, contract)
    if type(training_seed) is not int or training_seed not in load_manifest()["training_seeds"]:
        raise ValueError("Unknown training seed")
    if purpose not in {"selection", "resource_profile"} or (
        purpose == "resource_profile" and training_seed != 19
    ):
        raise ValueError("Invalid research freeze purpose/seed")
    parent = dataset.request("final_dev", purpose=purpose)
    head = source._git("rev-parse", "HEAD").strip()
    paths = _source(source, head, config.mode)
    if paths["research/PROTOCOL.md"] != parent.protocol_digest or parent.purpose != purpose:
        raise ValueError("Protocol or purpose differs from issued dataset")
    inputs = {
        "schema": 3,
        "producer_scope": source.producer_scope,
        "project": contract.project,
        "mode": config.mode,
        "world": config.world,
        "data_seed": config.seed,
        "training_seed": training_seed,
        "purpose": purpose,
        "dataset": dataset.identity,
        "features": dataset.feature_identity,
        "target": asdict(parent.target),
        "tables": dict(parent.source.tables),
        "config": parent.config_digest,
        "contract": asdict(contract),
        "registry": contract.registry_digest,
        "files": paths,
        "environment": _runtime(),
    }
    return ResearchFreeze(canonical({"inputs": inputs, "source_commit": head}))


def _verify_freeze(
    record: ResearchFreeze,
    dataset: DevelopmentDataset,
    config: Config,
    contract: FeatureContract,
    *,
    source: ResearchSource,
    training_seed: int = 19,
    purpose: str = "selection",
) -> str:
    source.native(dataset)
    dataset.verify_bindings(config, contract)
    if not isinstance(record, ResearchFreeze):
        raise ValueError("A committed research freeze is required")
    path = record.relative_path
    if (
        source._git("status", "--porcelain", "--", path)
        or source._git("show", f"HEAD:{path}") != record.json
        or (source.root / path).resolve() != source.root / path
        or (source.root / path).read_bytes() != record.json.encode()
    ):
        raise ValueError(
            "Expected clean committed research freeze matching supplied and working bytes"
        )
    fresh = _capture_freeze(
        dataset, config, contract, source=source, training_seed=training_seed, purpose=purpose
    )
    saved = json.loads(record.json)
    commit = saved["source_commit"]
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
        raise ValueError("Invalid frozen source commit")
    if (
        fresh.identity != record.identity
        or _source(source, commit, config.mode) != saved["inputs"]["files"]
        or set(saved) != {"inputs", "source_commit"}
        or canonical(saved) != record.json
    ):
        raise ValueError("Frozen source, runtime or requested research inputs differ")
    return record.identity


def capture_freeze(
    dataset: DevelopmentDataset,
    config: Config,
    contract: FeatureContract,
    *,
    training_seed: int = 19,
    purpose: str = "selection",
    source: ResearchSource | None = None,
) -> ResearchFreeze:
    try:
        owner = current_source(contract.project, source)
        return _capture_freeze(
            dataset, config, contract, source=owner, training_seed=training_seed, purpose=purpose
        )
    except ResearchAuthorityError:
        raise
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as exc:
        raise ResearchAuthorityError(str(exc)) from exc


def verify_freeze(
    record: ResearchFreeze,
    dataset: DevelopmentDataset,
    config: Config,
    contract: FeatureContract,
    *,
    training_seed: int = 19,
    purpose: str = "selection",
    source: ResearchSource | None = None,
) -> str:
    try:
        owner = current_source(contract.project, source)
        return _verify_freeze(
            record,
            dataset,
            config,
            contract,
            source=owner,
            training_seed=training_seed,
            purpose=purpose,
        )
    except ResearchAuthorityError:
        raise
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as exc:
        raise ResearchAuthorityError(str(exc)) from exc
