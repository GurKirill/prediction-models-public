"""Open the verified churn data and resolve cohorts on the fixed study calendar."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import pandas as pd

from saas_sim.config import config_dict, resolve
from saas_sim.simulator import fingerprint, generate
from temporal_ml._calibration_features import build_cohort
from temporal_ml._calibration_roles import resolve_role
from temporal_ml._calibration_store import Window
from temporal_ml._stage_context import CalendarWindow, RoleCalendar
from temporal_ml.config import Config
from temporal_ml.dataset import DevelopmentDataset, SourceIdentity, TargetSpec, _row_keys
from temporal_ml.io import read_warehouse
from temporal_ml.pit import PITLoader, PUBLIC_TABLES
from temporal_ml.splits import make_role_splits
from .features import build_features
from .modeling import churn_contract


def repository():
    root = Path.cwd().resolve()
    if not (root / "research/STUDY_PROTOCOL.md").is_file():
        raise ValueError("Run from the churn repository root")
    return root


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def checksum(path):
    with Path(path).open("rb") as stream:
        h = sha256()
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def write(path, value):
    path.write_bytes(encoded(value))


def config(root):
    return replace(
        Config.from_yaml(root / "configs/full.yaml"),
        world="A",
        organizations=1024,
        seed=7741,
        history_months=48,
    )


def source_root(root):
    return root / "data/study-7741"


def generate_source(root):
    if not (root / "models/source.json").is_file():
        raise FileNotFoundError("Generating study data requires the original source manifest")
    dest = source_root(root)
    if (dest / "warehouse").exists() or (dest / "private").exists():
        raise FileExistsError("Existing sample source or private diagnostics")
    generate(config(root), dest / "warehouse", dest / "private")
    verify_source(root)


def verify_source(root):
    directory = source_root(root) / "warehouse"
    expected = json.loads((root / "models/source.json").read_text())
    observed = {n: checksum(directory / f"{n}.parquet") for n in sorted(PUBLIC_TABLES)}
    if (
        observed != expected["public_sha256"]
        or fingerprint(resolve(config(root))) != expected["generator"]
    ):
        raise ValueError(
            "Fixed study inputs differ from the registered generator or file hashes"
        )
    return SourceIdentity(tuple(observed.items()))


def freeze(root, manifest):
    docs = [
        "research/STUDY_PROTOCOL.md",
        "research/PROTOCOL.md",
        "reports/reviews/study-plan/STUDY_IMPLEMENTATION_BINDINGS.md",
        "reports/reviews/study-plan/STUDY_TIE_ACK.md",
        "docs/superpowers/specs/2026-11-28-bigquery-cloud-delivery.md",
    ]
    files = sorted(p for p in (root / "src").rglob("*") if p.suffix in (".py", ".yaml", ".sql"))
    files.extend(
        [
            root / "scripts/churn_cloud_retrain.py",
            root / "scripts/churn_study.py",
            root / "scripts/churn_cloud_deploy.py",
            root / "pyproject.toml",
            root / "uv.lock",
        ]
    )
    packages = (
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "scikit-learn",
        "lightgbm",
        "skops",
        "imbalanced-learn",
        "onnx",
        "onnxruntime",
        "joblib",
        "threadpoolctl",
        "pyyaml",
    )
    return dict(
        protocol={n: checksum(root / n) for n in docs},
        config=config_dict(resolve(config(root))),
        search=dict(
            Cs=[0.1, 1.0, 10.0], pref=[1.0, 0.1, 10.0], folds=[3, 4], l1_ratio=0.0, seed=19
        ),
        files={p.relative_to(root).as_posix(): checksum(p) for p in files},
        runtime={
            "python": platform.python_version(),
            "machine": platform.machine(),
            "os": platform.system(),
            **{n: version(n) for n in packages},
        },
        public=dict(manifest.tables),
        generator=fingerprint(resolve(config(root))),
    )


@dataclass
class Access:
    cfg: Config
    manifest: SourceIdentity
    loader: PITLoader
    tables: dict

    def source(self):
        return self.loader

    @property
    def target(self):
        return TargetSpec.from_config("churn", self.cfg)

    def dev(self, protocol):
        return DevelopmentDataset(
            self.loader,
            self.cfg,
            "churn",
            self.target,
            self.manifest,
            churn_contract(),
            build_features,
            protocol_digest=protocol,
        )

    def role(self, name, registration):
        if name not in ("calibration_fit", "calibration_check", "calibration_refit"):
            raise ValueError("Ordinary sample access only resolves calibration roles")
        window = Window(name, **asdict(getattr(registration.roles, name)))
        role = resolve_role(self.source, self.cfg, self.target, window, {}, registration.identity)
        return self.cohort(role)

    def cohort(self, role):
        """Build features after the owner has resolved the population and labels."""
        labels = role.labels.loc[role.labels.label.notna()].reset_index(drop=True)
        if labels.empty:
            return None, labels, {"role": asdict(role.summary), "batches": []}
        cohort = build_cohort(role, self, churn_contract(), build_features)
        return cohort.x, cohort.labels, cohort.proof


def open_data(root):
    manifest = verify_source(root)
    tables = read_warehouse(source_root(root) / "warehouse", dict(manifest.tables))
    return Access(config(root), manifest, PITLoader(tables), tables)


def calendar(cfg):
    empty = pd.DataFrame(
        {k: pd.Series(dtype="datetime64[ns, UTC]") for k in ("signup_ts", "cutoff_ts")}
    )
    allocated = make_role_splits(empty, cfg, "churn")
    return RoleCalendar(
        **{
            name: CalendarWindow(
                block.row_start.isoformat(),
                block.row_end.isoformat(),
                block.label_as_of.isoformat(),
            )
            for name, block in allocated.items()
        }
    )


def leakage_check(access, block):
    """Rebuild a DEV row after changing a future event and a late arrival. Its features should stay the same."""
    meta = block.metadata
    activity = access.tables["activity_daily"]
    for cutoff, held in meta.groupby("cutoff_ts", sort=True):
        candidates = activity.loc[
            activity.org_id.isin(held.org_id)
            & activity.date.lt(cutoff)
            & activity.ingested_ts.gt(cutoff)
        ]
        if not candidates.empty:
            late = candidates.iloc[0]
            future = activity.loc[
                activity.org_id.eq(late.org_id)
                & activity.date.ge(cutoff)
                & activity.date.lt(block.request.row_end)
            ]
            if not future.empty:
                break
    else:
        raise ValueError("Fixed DEV cohort has no late/future witness")
    org = late.org_id
    future_row = future.iloc[0]
    # Keep the selected organization's history and the shared tables with historical versions.
    tables = {
        n: (f.loc[f.org_id.eq(org)].copy() if "org_id" in f else f.copy())
        for n, f in access.tables.items()
    }
    pop = held.loc[held.org_id.eq(org), ["org_id", "cutoff_ts"]].reset_index(drop=True)
    org_at_cutoff, _ = access.loader.read("organizations", cutoff, org_ids=[org])
    pop = pop.merge(org_at_cutoff[["org_id", "signup_ts"]], on="org_id", validate="one_to_one")

    def replay(t):
        return build_features(pop, None, PITLoader(t), retry_days=access.cfg.retry_days)

    base = replay(tables)
    actual = block.x.loc[[int(held.index[held.org_id.eq(org)][0])]].reset_index(drop=True)
    pd.testing.assert_frame_equal(base, actual, check_flags=False)
    if base.attrs["row_keys"] != _row_keys(pop):
        raise ValueError("Witness key drift")
    control = {}
    for name, row in (("future", future_row), ("late_ingestion", late)):
        edited = tables["activity_daily"].copy()
        mask = pd.Series(True, index=edited.index)
        for k in ("org_id", "user_id", "date", "event_type", "platform", "batch_id"):
            mask &= edited[k].eq(row[k])
        edited.loc[mask, "event_count"] += 73
        if not mask.any():
            raise ValueError("Empty witness perturbation")
        result = replay({**tables, "activity_daily": edited})
        pd.testing.assert_frame_equal(base, result)
        if base.attrs["read_audits"] != result.attrs["read_audits"]:
            raise ValueError("Own-clock PIT audits changed")
        control[name] = dict(
            occurrence=row.date.isoformat(),
            ingested=row.ingested_ts.isoformat(),
            changed_rows=int(mask.sum()),
            delta_count=73,
        )
    trap = {**tables, "org_profile_current": pd.DataFrame({"org_id": [org], "future_label": [999]})}
    pd.testing.assert_frame_equal(base, replay(trap))
    try:
        PITLoader(trap).read("org_profile_current", cutoff)
    except PermissionError:
        pass
    else:
        raise ValueError("Current-profile trap was readable")
    return dict(
        org_id=org,
        cutoff=cutoff.isoformat(),
        feature_count=base.shape[1],
        reads=[r.table for r in base.attrs["read_audits"]],
        current_profile_read="denied",
        **control,
    )
