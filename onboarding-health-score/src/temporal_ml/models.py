"""Portable single-fit recipes. The caller owns label maturity and nested allocation."""

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.tree import DecisionTreeClassifier
import yaml

from .config import utc_series
from .preprocessing import FeatureContract, FittedTransform, TransformKind
from .sampling import Treatment, correct_probability, sample_training
from .scorecard import card_scores, fit_scorecard

Mode = Literal["quick", "medium", "full"]
Stage = Literal["default", "inner_search", "outer", "refit", "resource_profile", "ratio_selection"]
CountMethod = Literal["fixed", "candidate", "early_stopping"]
Family = Literal[
    "prevalence",
    "recency",
    "rule",
    "checklist",
    "scorecard",
    "logistic",
    "forest",
    "tree",
    "lightgbm",
]


def skops_extra_types(component: str, family: Family) -> tuple[str, ...]:
    """Extra trusted types for objects produced by the local fitting pipeline."""
    if component == "estimator" and family in ("forest", "tree"):
        return ("sklearn.tree._tree.Tree",)
    if component in ("imputer", "encoder", "scaler"):
        return ("numpy.dtype",)
    return ()


RANK = {"recency", "rule", "checklist"}
FAMILIES = {
    "churn": {"prevalence", "recency", "rule", "logistic", "forest", "lightgbm"},
    "activation": {"checklist", "scorecard", "logistic", "tree", "lightgbm", "prevalence"},
}


@dataclass(frozen=True)
class RecipeSpec:
    project: str
    registry_digest: str
    family: Family
    data_seed: int
    training_seed: int
    mode: Mode = "full"
    stage: Stage = "default"
    tree_count_method: CountMethod = "fixed"
    fixed_count: int | None = None
    params: dict = field(default_factory=dict)
    treatment: Treatment = "none"
    ratio: float | None = None


@dataclass(frozen=True)
class StopBlock:
    x: pd.DataFrame
    y: pd.Series
    row_keys: pd.DataFrame


class FamilySpace(TypedDict):
    defaults: dict
    search: dict
    fixed: NotRequired[dict]


class SearchManifest(TypedDict):
    version: int
    budgets: dict[str, int]
    training_seeds: list[int]
    primary_training_seed: int
    sampling_ratios: list[float]
    ratio_tie: str
    boosting: dict
    families: dict[str, FamilySpace]


def _within_space(value, space):
    if space["kind"] == "categorical":
        return any(type(value) is type(v) and value == v for v in space["choices"])
    return (
        space["kind"] in ("float", "log_float")
        and type(value) in (float, int)
        and space["low"] <= value <= space["high"]
    )


def load_manifest(path: Path | None = None) -> SearchManifest:
    source = path or files("temporal_ml").joinpath("defaults/search_spaces.yaml")
    with source.open(encoding="utf8") as f:
        m: SearchManifest = yaml.safe_load(f)
    if (
        m["version"] != 1
        or set(m["budgets"]) != {"quick", "medium", "full"}
        or any(type(v) is not int or v < 1 for v in m["budgets"].values())
    ):
        raise ValueError("Invalid search manifest version or budgets")
    for family, space in m["families"].items():
        if space["defaults"].keys() != space["search"].keys() or any(
            not _within_space(v, space["search"][n]) for n, v in space["defaults"].items()
        ):
            raise ValueError(f"Invalid typed defaults for {family}")
    return m


def suggest_parameters(trial, family: Family, mode: Mode):
    """FixedTrial and study trials share this typed dispatch; count goes in spec.fixed_count."""
    m = load_manifest()
    if mode not in m["budgets"] or family not in m["families"]:
        raise ValueError("Unknown search family/mode")
    result = {}
    for name, s in m["families"][family]["search"].items():
        if s["kind"] == "categorical":
            result[name] = trial.suggest_categorical(name, s["choices"])
        else:
            result[name] = trial.suggest_float(
                name, s["low"], s["high"], log=s["kind"] == "log_float"
            )
    if family == "lightgbm" and mode != "full":
        result["fixed_count"] = trial.suggest_categorical(
            "fixed_count", m["boosting"]["candidates"][mode]
        )
    return result


def _parameters(spec, manifest):
    f = manifest["families"][spec.family]
    params = f["defaults"] | spec.params
    for name, value in spec.params.items():
        if name not in f["search"]:
            raise ValueError(f"Unexpected parameter {name}")
        space = f["search"][name]
        if not _within_space(value, space):
            raise ValueError(f"Outside typed search space {name}")
    return params


def _check_spec(spec, c, stopping, m):
    if (
        spec.project != c.project
        or spec.registry_digest != c.registry_digest
        or spec.family not in FAMILIES.get(c.project, set())
    ):
        raise ValueError("Recipe and contract project, registry or family mismatch")
    if (
        spec.mode not in m["budgets"]
        or spec.stage
        not in ("default", "inner_search", "outer", "refit", "resource_profile", "ratio_selection")
        or type(spec.data_seed) is not int
        or spec.data_seed < 0
        or type(spec.training_seed) is not int
        or spec.training_seed not in m["training_seeds"]
    ):
        raise ValueError("Invalid fit provenance")
    if (spec.family not in ("logistic", "forest", "lightgbm") or spec.project != "churn") and (
        spec.treatment != "none" or spec.ratio is not None
    ):
        raise ValueError("Treatment inapplicable to this family/project")
    if spec.stage == "resource_profile" and (spec.mode != "medium" or spec.family != "lightgbm"):
        raise ValueError("Resource profile requires a medium-source boosted fit")
    if spec.stage == "ratio_selection" and spec.treatment not in ("under", "over", "smotenc"):
        raise ValueError("Ratio selection requires a sampled treatment")
    fixed = spec.fixed_count
    if fixed is not None and (type(fixed) is not int or not 1 <= fixed <= m["boosting"]["cap"]):
        raise ValueError("Invalid fixed count")
    if spec.family != "lightgbm":
        if stopping is not None or fixed is not None or spec.tree_count_method != "fixed":
            raise ValueError("Boosting count/stop supplied for another family")
        return None
    inner = spec.stage in ("inner_search", "resource_profile")
    early = inner and spec.mode == "full"
    if early:
        if stopping is None or fixed is not None or spec.tree_count_method != "early_stopping":
            raise ValueError("Full-style boosted search requires a separate stopping block")
        return m["boosting"]["cap"]
    if stopping is not None:
        raise ValueError("Stopping block forbidden for fixed-count fitting")
    if inner:
        if (
            spec.tree_count_method != "candidate"
            or fixed not in m["boosting"]["candidates"][spec.mode]
        ):
            raise ValueError("Lower-mode search requires its typed candidate count")
    elif spec.tree_count_method != "fixed" or (
        spec.stage in ("outer", "refit", "ratio_selection") and fixed is None
    ):
        raise ValueError("Outer/refit requires an explicitly selected fixed tree count")
    return fixed or m["boosting"]["default_count"]


def _ordered_json(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode(
        "utf8", errors="surrogatepass"
    )


def _feature_hash(x, contract):
    """Frame-length each column and payload. No categorical factorization or float coercion."""
    digest = sha256(b"recipe-raw-features-v2")

    def chunk(data):
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)

    chunk(str(len(x)).encode())
    for name in contract.columns:
        s = x[name]
        chunk(name.encode("utf8", errors="surrogatepass"))
        if name in contract.categorical:
            chunk(b"string")
            # A JSON string is always quoted, even when its contents spell null.
            chunk(_ordered_json([v if isinstance(v, str) else None for v in s]))
        else:
            # Hash logical observations independently of sparse fill/storage choices.
            if isinstance(s.dtype, pd.SparseDtype):
                s = s.sparse.to_dense()
            # Preserve integer widths and signed zero. Missing payloads are canonical zeros.
            dtype = np.dtype(getattr(s.dtype, "numpy_dtype", s.dtype)).newbyteorder("<")
            if dtype.hasobject:
                # Arrow decimal values have an object-backed NumPy representation.
                chunk(str(s.dtype).encode())
                chunk(_ordered_json([None if pd.isna(v) else str(v) for v in s]))
                continue
            chunk(dtype.str.encode())
            chunk(np.packbits(s.isna().to_numpy()).tobytes())
            chunk(s.to_numpy(dtype=dtype, na_value=0).tobytes())
    return digest.hexdigest()


def _inspect_inputs(x, y, keys, c):
    c.validate(x)
    if not (isinstance(y, pd.Series) and x.index.equals(y.index) and x.index.equals(keys.index)):
        raise ValueError("X, labels and keys must have identical positional indexes")
    if not len(y) or not y.isin([0, 1]).all():
        raise ValueError("Expected finite, defined binary targets")
    if "org_id" not in keys or any(not isinstance(v, str) or not v.strip() for v in keys["org_id"]):
        raise ValueError("org_id must be a stable nonempty string")
    if "cutoff_ts" not in keys:
        raise ValueError("Row keys must include cutoff_ts")
    normalized = pd.DataFrame(
        {
            "org_id": keys.org_id.reset_index(drop=True),
            "cutoff_ts": utc_series(keys.cutoff_ts.reset_index(drop=True), midnight=True),
        }
    )
    tuples = tuple(
        (org, ts.isoformat()) for org, ts in normalized.itertuples(index=False, name=None)
    )
    if len(set(tuples)) != len(tuples):
        raise ValueError("Duplicate (org_id, cutoff_ts) rows")
    if isinstance(x.index, pd.MultiIndex) and {"org_id", "cutoff_ts"} <= set(x.index.names):
        index_orgs = x.index.get_level_values("org_id")
        index_times = utc_series(pd.Series(x.index.get_level_values("cutoff_ts")), midnight=True)
        if tuples != tuple(
            (org, t.isoformat()) for org, t in zip(index_orgs, index_times, strict=True)
        ):
            raise ValueError("Key-bearing index disagrees with supplied keys")
    for obj in (x, y):
        if "row_keys" in obj.attrs and tuple(obj.attrs["row_keys"]) != tuples:
            raise ValueError("Attached row provenance disagrees with supplied keys")
    digest = sha256(_ordered_json(tuples)).hexdigest()
    labels = y.to_numpy(dtype=int)
    feature_hash = _feature_hash(x, c)
    audit = {
        "rows": len(y),
        "orgs": len(set(normalized.org_id)),
        "key_hash": digest,
        "feature_hash": feature_hash,
        "class_counts": np.bincount(labels, minlength=2).tolist(),
        "first_cutoff": normalized.cutoff_ts.min().isoformat(),
        "last_cutoff": normalized.cutoff_ts.max().isoformat(),
        "label_hash": sha256(labels.astype(np.uint8).tobytes()).hexdigest(),
    }
    return labels, normalized, tuples, audit


def _binding(key_hash, content_hash):
    return sha256(bytes.fromhex(key_hash) + bytes.fromhex(content_hash)).hexdigest()


def bind_recipe_rows(
    x: pd.DataFrame, y: pd.Series, row_keys: pd.DataFrame, contract: FeatureContract
):
    """Bind an already aligned allocation while retaining duplicate display indices.

    At the trusted allocation boundary, slice both inputs and their row_keys attrs
    together first. This function returns new objects and leaves the originals intact.
    """
    _, _, identities, audit = _inspect_inputs(x, y, row_keys, contract)
    bound_x = x.copy(deep=False)
    bound_y = y.copy(deep=False)
    for obj, hash_name in ((bound_x, "feature_hash"), (bound_y, "label_hash")):
        obj.attrs["row_keys"] = identities
        obj.attrs["recipe_row_binding_v1"] = _binding(audit["key_hash"], audit[hash_name])
    return bound_x, bound_y


def _aligned(x, y, keys, c):
    labels, normalized, _, audit = _inspect_inputs(x, y, keys, c)
    for obj, hash_name in ((x, "feature_hash"), (y, "label_hash")):
        binding = obj.attrs.get("recipe_row_binding_v1")
        if not obj.index.is_unique and ("row_keys" not in obj.attrs or binding is None):
            raise ValueError(
                "Duplicate display indices require ordered keys and a checked row binding"
            )
        if binding is not None and binding != _binding(audit["key_hash"], audit[hash_name]):
            raise ValueError("Row binding disagrees with supplied keys or ordered content")
    return labels, normalized, audit


def _lightgbm():
    try:
        import lightgbm
    except OSError as exc:
        if "libomp.dylib" not in str(exc):
            raise
        raise RuntimeError(
            "LightGBM requires the documented OpenMP runtime. On macOS set "
            "DYLD_LIBRARY_PATH before starting .venv/bin/python directly."
        ) from exc
    return lightgbm


def _boost(spec, params, fixed, count, transform, train, stopping, stop_y, configuration):
    lgb = _lightgbm()

    p = (
        fixed
        | params
        | {
            "seed": spec.training_seed,
            "feature_fraction_seed": spec.training_seed,
            "bagging_seed": spec.training_seed,
            "data_random_seed": spec.training_seed,
        }
    )
    # Safe feature aliases support any business schema; the actual ordered names are exported.
    data = lgb.Dataset(
        transform.transform(train.x),
        label=train.y,
        weight=train.weights,
        categorical_feature=list(transform.categorical_positions),
    )
    kw: dict[str, Any] = {}
    if stopping is not None:
        valid = lgb.Dataset(transform.transform(stopping.x), label=stop_y, reference=data)

        def corrected_loss(native, dataset):
            natural = correct_probability(native, train.audit["offset"])
            return (
                "natural_log_loss",
                float(log_loss(dataset.get_label(), natural, labels=[0, 1])),
                False,
            )

        kw = dict(
            valid_sets=[valid],
            valid_names=["stop"],
            feval=corrected_loss,
            callbacks=[
                lgb.early_stopping(
                    configuration["patience"],
                    first_metric_only=True,
                    min_delta=configuration["min_delta"],
                    verbose=False,
                )
            ],
        )
    booster = lgb.train(p, data, num_boost_round=count, **kw)
    best = booster.best_iteration if stopping is not None else None
    # Some datasets have no eligible split; the library physically stores only one tree.
    text = booster.model_to_string(num_iteration=best or -1)
    deployed = lgb.Booster(model_str=text)
    return deployed, best, text


def _baseline(spec, x, c, prior):
    if spec.family == "prevalence":
        return {"probability": prior}
    if spec.family in ("recency", "checklist"):
        n = c.baseline[spec.family]
        return {
            "feature": n,
            "censoring": "feature builder substitutes elapsed time since signup"
            if spec.family == "recency"
            else None,
        }
    terms = []
    for role, q, op in (
        ("recency", 0.75, "ge"),
        ("activity_change", 0.25, "le"),
        ("breadth", 0.25, "le"),
        ("past_payment_trouble", 0.75, "gt"),
    ):
        name = c.baseline[role]
        v = x[name].dropna().to_numpy(dtype=float)
        threshold = (
            float(np.quantile(v, q, method="linear")) if len(v) and v.min() != v.max() else None
        )
        terms.append({"name": name, "quantile": q, "operator": op, "threshold": threshold})
    return {"terms": terms}


@dataclass
class FittedRecipe:
    spec: RecipeSpec
    contract: FeatureContract
    transform: FittedTransform | None
    estimator: Any
    custom: dict
    audit: dict
    native_model: str | None = None

    _packaged: bool = field(default=False, repr=False, compare=False)

    def _validate_input(self, x: pd.DataFrame):
        self.contract.validate(x)
        if self._packaged:
            for name in self.contract.categorical:
                for value in x[name].dropna():
                    value.encode("utf8", errors="strict")

    def predict_native_probability(self, x: pd.DataFrame):
        self._validate_input(x)
        if self.spec.family in RANK:
            return None
        if self.spec.family == "prevalence":
            return np.full(len(x), self.custom["probability"])
        if self.spec.family == "scorecard":
            return card_scores(self.custom, x)["probability"]
        assert self.transform is not None
        matrix = self.transform.transform(x)
        if self.spec.family == "lightgbm":
            return self.estimator.predict(matrix, num_threads=1)
        return self.estimator.predict_proba(matrix)[:, 1]

    def predict_proba(self, x: pd.DataFrame):
        native = self.predict_native_probability(x)
        if native is None:
            return None
        return correct_probability(native, self.audit["treatment"]["offset"])

    def predict_raw(self, x: pd.DataFrame):
        self._validate_input(x)
        if self.spec.family == "scorecard":
            return card_scores(self.custom, x)["exact_points"]
        if self.spec.family in ("recency", "checklist"):
            v = x[self.custom["feature"]].to_numpy(dtype=float, na_value=np.nan)
            if not np.isfinite(v).all() or (
                self.spec.family == "checklist" and not np.isin(v, [0, 1, 2, 3, 4]).all()
            ):
                raise ValueError("Invalid checklist count or missing baseline recency")
            return v
        if self.spec.family == "rule":
            points = np.zeros(len(x), dtype=int)
            for term in self.custom["terms"]:
                v = x[term["name"]]
                if term["threshold"] is not None:
                    points += (
                        getattr(v, term["operator"])(term["threshold"])
                        .fillna(False)
                        .to_numpy(dtype=int)
                    )
            return points
        return self.predict_proba(x)

    def export_components(self):
        t = self.transform
        state = {
            "schema_version": 1,
            "spec": asdict(self.spec),
            "contract": asdict(self.contract),
            "positive_class": 1,
            "class_order": [0, 1],
            "custom": self.custom,
            "audit": self.audit,
        }
        objects = {}
        if t is not None:
            state["transform"] = {
                "kind": t.kind,
                "numeric": t.numeric,
                "names": t.names,
                "categorical_positions": t.categorical_positions,
                "vocab": t.vocab,
                "category_policy": {"missing": "M", "unknown": "U", "known_prefix": "V"},
                "venue_reference": asdict(t.reference),
            }
            objects = {
                n: getattr(t, n)
                for n in ("imputer", "scaler", "encoder")
                if getattr(t, n) is not None
            }
        if self.estimator is not None and self.spec.family != "lightgbm":
            objects["estimator"] = self.estimator
        return {"state": state, "sklearn": objects, "lightgbm": self.native_model}


def fit_recipe(
    spec: RecipeSpec,
    x: pd.DataFrame,
    y: pd.Series,
    row_keys: pd.DataFrame,
    contract: FeatureContract,
    *,
    stopping: StopBlock | None = None,
) -> FittedRecipe:
    spec, contract = deepcopy(spec), deepcopy(contract)
    m = load_manifest()
    requested = _check_spec(spec, contract, stopping, m)
    params = _parameters(spec, m)
    config = m["families"][spec.family]
    labels, keys, opt_audit = _aligned(x, y, row_keys, contract)
    trainable = spec.family not in RANK | {"prevalence"}
    if trainable and min(opt_audit["class_counts"]) < 2:
        raise ValueError("Trainable optimizer needs two rows per class")
    stop_audit = stop_y = None
    if stopping is not None:
        stop_y, stop_keys, stop_audit = _aligned(
            stopping.x, stopping.y, stopping.row_keys, contract
        )
        if (
            keys.cutoff_ts.max() >= stop_keys.cutoff_ts.min()
            or set(keys.org_id) & set(stop_keys.org_id)
            or stop_audit["orgs"] < 100
            or min(stop_audit["class_counts"]) < 20
        ):
            raise ValueError(
                "Stopping block requires later cutoffs, disjoint orgs and adequate support"
            )
    custom: dict = {}
    transform = estimator = native = best = None
    if trainable:
        if spec.family != "scorecard":
            kind: TransformKind = (
                "native"
                if spec.family == "lightgbm"
                else "linear"
                if spec.family == "logistic"
                else "tree"
            )
            transform = FittedTransform.fit(x, contract, kind)
        train = sample_training(x, labels, contract, spec.treatment, spec.ratio, spec.training_seed)
        treatment = train.audit
        if spec.treatment == "balanced" and spec.family != "logistic":
            treatment["approximation"] = "weighted_tree"
        if spec.family == "scorecard":
            custom = fit_scorecard(x, labels, contract, params["C"], spec.training_seed)
        elif spec.family == "lightgbm":
            estimator, best, native = _boost(
                spec,
                params,
                config["fixed"],
                requested,
                transform,
                train,
                stopping,
                stop_y,
                m["boosting"],
            )
        else:
            settings = config.get("fixed", {}) | params | {"random_state": spec.training_seed}
            if spec.family == "forest":
                settings["max_features"] = {"sqrt": "sqrt", "half": 0.5, "all": 1.0}[
                    params["max_features"]
                ]
            model_type = {
                "logistic": LogisticRegression,
                "forest": RandomForestClassifier,
                "tree": DecisionTreeClassifier,
            }[spec.family]
            assert transform is not None
            estimator = model_type(**settings).fit(
                transform.transform(train.x), train.y, sample_weight=train.weights
            )
    else:
        prior = float(labels.mean())
        custom = _baseline(spec, x, contract, prior)
        treatment = {
            "method": "none",
            "offset": 0.0,
            "natural_prior": prior,
            "effective_prior": prior,
            "natural_counts": opt_audit["class_counts"],
            "achieved_counts": opt_audit["class_counts"],
            "requested_counts": opt_audit["class_counts"],
            "class_weights": [1.0, 1.0],
            "class_weight_ratio": 1.0,
            "requested_ratio": None,
            "observed_prior": prior,
            "seed": spec.training_seed,
            "clip": None,
            "approximation": "none",
            "no_op": False,
        }
    units = {
        "recency": "days",
        "checklist": "completed_steps",
        "rule": "risk_terms",
        "scorecard": "exact_activation_points",
    }.get(spec.family, "natural_positive_probability")

    def state_hash(value):
        return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    natural_scope = {"key_hash": opt_audit["key_hash"], "rows": len(x)}
    stages = {}
    if transform is not None:
        stages["scoring_transform"] = natural_scope
    if spec.family == "scorecard":
        stages["binning_and_shortlist"] = natural_scope
    if spec.treatment in ("over", "under", "smotenc"):
        stages["sampler"] = natural_scope
    if trainable:
        stages["estimator"] = {
            "source_key_hash": opt_audit["key_hash"],
            "rows": sum(treatment["achieved_counts"]),
        }
    else:
        stages["baseline"] = natural_scope
    if stop_audit is not None:
        stages["stopping_metric"] = {"key_hash": stop_audit["key_hash"], "rows": stop_audit["rows"]}
    audit = {
        "fit_stages": stages,
        "manifest_hash": state_hash(m),
        "contract_hash": state_hash(asdict(contract)),
        "optimizer": opt_audit,
        "stop": stop_audit,
        "treatment": treatment,
        "parameters": params,
        "fixed_parameters": config.get("fixed", {}),
        "raw_units": units,
        "requested_iterations": requested,
        "best_iteration": best,
        "actual_iterations": estimator.num_trees() if native and estimator is not None else None,
        "count_method": spec.tree_count_method,
        "stage": spec.stage,
        "mode": spec.mode,
        "training_seed": spec.training_seed,
        "data_seed": spec.data_seed,
    }
    model = FittedRecipe(spec, contract, transform, estimator, custom, audit, native)
    if stopping is not None:
        audit["stop_log_loss"] = float(
            log_loss(stop_y, model.predict_proba(stopping.x), labels=[0, 1])
        )
    return model
