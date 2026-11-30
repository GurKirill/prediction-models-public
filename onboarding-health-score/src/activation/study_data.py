"""Load verified onboarding data and check when features and labels became available."""

from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
import json
from pathlib import Path
import platform

import pandas as pd
from saas_sim.config import config_dict, resolve
from saas_sim.simulator import fingerprint, generate
from temporal_ml._calibration_features import FeatureCohort, build_cohort
from temporal_ml._calibration_roles import resolve_role as _resolve_role
from temporal_ml._calibration_store import Window
from temporal_ml._stage_context import CalendarWindow, RoleCalendar
from temporal_ml.config import Config
from temporal_ml.dataset import DevelopmentDataset, SourceIdentity, TargetSpec, key_digest
from temporal_ml.io import read_warehouse
from temporal_ml.pit import PITLoader, PUBLIC_TABLES
from temporal_ml.splits import make_role_splits

from .features import build_features
from .modeling import activation_contract

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
REPORTS = ROOT / "reports/study"
WAREHOUSE = ROOT / "data/study_7741/public"
CONTRACT = activation_contract(d=14, variant="production")
FOLDS = (3, 4)
GRID = (0.1, 1.0, 10.0)
DELAY = pd.Timedelta(days=14)


def file_sha(path):
    with path.open("rb") as stream:
        import hashlib

        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def configuration():
    return replace(Config.from_yaml(ROOT / "configs/full.yaml"), organizations=1024, seed=7741)


def generate_public():
    """Rebuild the warehouse if missing. Check its files against the committed manifest."""
    if not (REPORTS / "source.json").is_file():
        raise FileNotFoundError("Generating study data requires the original source manifest")
    if WAREHOUSE.parent.exists():
        raise FileExistsError(WAREHOUSE.parent)
    generate(configuration(), WAREHOUSE, WAREHOUSE.parent / "private")
    verify_source()


def verify_source():
    pin = read_json(REPORTS / "source.json")
    cfg = configuration()
    files = {name: file_sha(WAREHOUSE / (name + ".parquet")) for name in sorted(PUBLIC_TABLES)}
    if files != pin["tables"] or fingerprint(resolve(cfg)) != pin["generator"]:
        raise ValueError("Public source bytes or generator differ from the registered sample")
    return SourceIdentity(tuple(sorted(files.items())))


def freeze():
    cfg = configuration()
    code = sorted(
        p
        for part in ("activation", "temporal_ml", "saas_sim")
        for p in (ROOT / "src" / part).rglob("*")
        if p.suffix in (".py", ".yaml", ".sql")
    )
    code += sorted((ROOT / "scripts").glob("activation_*.py"))
    packages = (
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "scikit-learn",
        "lightgbm",
        "skops",
        "joblib",
        "onnx",
        "onnxruntime",
        "threadpoolctl",
        "pyyaml",
        "imbalanced-learn",
    )
    return dict(
        protocol=file_sha(ROOT / "research/STUDY_PROTOCOL.md"),
        source=asdict(verify_source()),
        generator=fingerprint(resolve(cfg)),
        config=config_dict(cfg),
        config_yaml=file_sha(ROOT / "configs/full.yaml"),
        mechanism=file_sha(ROOT / "src/saas_sim/defaults/world_a.yaml"),
        search=dict(
            folds=FOLDS,
            grid=GRID,
            tie=[1.0, 0.1, 10.0],
            training_seed=19,
            l1_ratio=0,
            space=file_sha(ROOT / "configs/search_spaces.yaml"),
        ),
        runtime={p: version(p) for p in packages}
        | dict(
            python=platform.python_version(),
            system=platform.system(),
            machine=platform.machine(),
            lock=file_sha(ROOT / "uv.lock"),
        ),
        code={str(p.relative_to(ROOT)): file_sha(p) for p in code},
        controls=dict(
            calendar="original signup; cutoff signup+14d",
            min_train=2,
            min_valid=1,
            cal_distinct_per_class=5,
            final="empty/single-class complete; operational consumed",
            leakage=["future_attendance", "late_ingestion", "org_profile_current"],
        ),
    )


def role_calendar(cfg):
    empty = pd.DataFrame(
        {n: pd.Series(dtype="datetime64[ns, UTC]") for n in ("signup_ts", "cutoff_ts")}
    )
    roles = make_role_splits(empty, cfg, "activation")
    return RoleCalendar(
        **{
            n: CalendarWindow(
                b.row_start.isoformat(), b.row_end.isoformat(), b.label_as_of.isoformat()
            )
            for n, b in roles.items()
        }
    )


@dataclass
class Access:
    cfg: Config
    manifest: SourceIdentity
    tables: dict
    loader: PITLoader

    @classmethod
    def open(cls):
        manifest = verify_source()
        tables = read_warehouse(WAREHOUSE, dict(manifest.tables))
        return cls(configuration(), manifest, tables, PITLoader(tables))

    def source(self):
        return self.loader

    @property
    def target(self):
        return TargetSpec.from_config("activation", self.cfg)

    def development(self, protocol):
        return DevelopmentDataset(
            self.loader,
            self.cfg,
            "activation",
            self.target,
            self.manifest,
            CONTRACT,
            build_features,
            protocol_digest=protocol,
        )


def cohort(access, name, window, registration_id):
    """Check that the role and cutoff belong to the historical calibration windows before opening data."""
    if name not in (
        "calibration_fit",
        "calibration_check",
        "calibration_refit",
    ) or window != getattr(role_calendar(configuration()), name):
        raise ValueError("Only the fixed historical CAL window can be resolved here")
    return _resolved_cohort(access, name, window, registration_id)


def _resolved_cohort(access, name, window, registration_id):
    resolved = _resolve_role(
        access.source,
        access.cfg,
        access.target,
        Window(name, **asdict(window)),
        {},
        registration_id,
    )
    if not resolved.summary.evaluable:
        labels = resolved.labels.iloc[:0].copy()
        return FeatureCohort(
            pd.DataFrame(columns=CONTRACT.columns),
            labels,
            {
                "role": asdict(resolved.summary),
                "cohort_id": key_digest(labels),
                "batches": [],
                "empty": True,
            },
        )
    return build_cohort(resolved, access, CONTRACT, build_features)


def leakage_controls(access, keys):
    # Add recognizable attendance events to one DEV organization for this leakage check.
    key = keys.iloc[:1].reset_index(drop=True)
    org, cutoff = key.iloc[0]
    tables = {
        name: (frame.loc[frame.org_id.eq(org)].copy() if "org_id" in frame else frame)
        for name, frame in access.tables.items()
    }
    base = build_features(key, None, PITLoader(tables))
    activity = tables["activity_daily"]
    template = access.tables["activity_daily"].iloc[:1].copy()
    observations = {}
    for name, day, ingested in (
        ("future_attendance", cutoff, cutoff),
        ("late_ingestion", cutoff - pd.Timedelta(days=1), cutoff + DELAY),
        ("visible_positive_control", cutoff - pd.Timedelta(days=1), cutoff),
    ):
        injected = template.assign(
            org_id=org,
            date=day,
            ingested_ts=ingested,
            platform="web",
            batch_id="study-control",
            event_type="attendance_recorded",
            event_count=97,
        )
        variant = tables | {"activity_daily": pd.concat([activity, injected], ignore_index=True)}
        x = build_features(key, None, PITLoader(variant))
        changed = [c for c in base if not base[c].equals(x[c])]
        if bool(changed) != (name == "visible_positive_control"):
            raise ValueError(f"Feature leakage control failed: {name}")
        observations[name] = dict(
            changed=changed, occurrence=day.isoformat(), known=ingested.isoformat()
        )
    trap = PITLoader(
        tables | {"org_profile_current": pd.DataFrame({"org_id": [org], "secret": [19]})}
    )
    try:
        trap.read("org_profile_current", cutoff)
    except PermissionError:
        pass
    else:
        raise ValueError("Current profile was readable")
    pd.testing.assert_frame_equal(base, build_features(key, None, trap))
    return dict(
        org_id=org,
        cutoff=cutoff.isoformat(),
        columns=len(base.columns),
        org_profile_current="forbidden; all feature values equal",
        trials=observations,
    )
