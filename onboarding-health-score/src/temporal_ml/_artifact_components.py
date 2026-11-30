"""Source-controlled component allowlists and reconstruction of fitted numerical state."""

from io import BytesIO
import json
import math
import re
import stat
import zipfile

import numpy as np
import skops.io as sio
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.preprocessing._data import _is_constant_feature
from sklearn.tree import DecisionTreeClassifier, _tree

from ._artifact_custom import venue
from ._artifact_json import _scalars, integer, keys, require, same, unique_fields
from .models import _lightgbm, skops_extra_types
from .preprocessing import FittedTransform, TransformKind

ESTIMATORS = {
    "logistic": LogisticRegression,
    "forest": RandomForestClassifier,
    "tree": DecisionTreeClassifier,
}
KINDS: dict[str, TransformKind] = {
    "logistic": "linear",
    "forest": "tree",
    "tree": "tree",
    "lightgbm": "native",
}


def roots(contract, family):
    result = {}
    kind = KINDS.get(family)
    if kind:
        if kind != "native" and contract.numeric:
            result["imputer"] = SimpleImputer
            if kind == "linear":
                result["scaler"] = StandardScaler
        if contract.categorical:
            result["encoder"] = OrdinalEncoder if kind == "native" else OneHotEncoder
        if family in ESTIMATORS:
            result["estimator"] = ESTIMATORS[family]
    return result


# Closed node shapes emitted by skops 0.16.0 (protocol 2) for this component matrix.
_NODE_FIELDS = {
    "ObjectNode": {"content"},
    "TreeNode": {"content", "__reduce__"},
    "DTypeNode": {"content"},
    "JsonNode": {"content", "is_json"},
    "ListNode": {"content"},
    "TupleNode": {"content"},
    "DictNode": {"content", "key_types"},
    "TypeNode": set(),
}


def _array_members(node, *, root=False):
    loader = node["__loader__"]
    if loader == "NdArrayNode":
        require(node["type"] in ("numpy", "json"), "Unsupported skops array encoding")
        fields = {"file", "type"} if node["type"] == "numpy" else {"shape", "content", "type"}
    else:
        require(loader in _NODE_FIELDS, "Unsupported skops node")
        fields = _NODE_FIELDS[loader]
    fields = fields | {"__class__", "__module__", "__loader__", "__id__"}
    if root:
        fields |= {"protocol", "_skops_version"}
        same(
            [node["protocol"], node["_skops_version"], loader],
            [2, "0.16.0", "ObjectNode"],
            "skops root format",
        )
    keys(node, fields)
    integer(node["__id__"], 1)
    if "file" in fields:
        name = node["file"]
        require(
            isinstance(name, str) and re.fullmatch(r"[0-9]+\.npy", name),
            "Unexpected skops array member name",
        )
        yield name
    elif loader == "JsonNode":
        require(
            node["is_json"] is True and type(node["content"]) is str, "Invalid skops JSON scalar"
        )
        value = json.loads(node["content"], object_pairs_hook=unique_fields)
        require(
            value is None or type(value) in (str, int, bool, float), "Invalid skops JSON scalar"
        )
        _scalars(value)
    elif loader in ("ListNode", "TupleNode", "NdArrayNode"):
        require(type(node["content"]) is list, "Invalid skops sequence")
        for item in node["content"]:
            yield from _array_members(item)
        if loader == "NdArrayNode":
            yield from _array_members(node["shape"])
    elif loader == "DictNode":
        content = node["content"]
        key_types = node["key_types"]
        require(
            type(content) is dict
            and key_types["__loader__"] == "ListNode"
            and len(content) == len(key_types["content"]),
            "Invalid skops dictionary",
        )
        yield from _array_members(key_types)
        for item in content.values():
            yield from _array_members(item)
    elif loader != "TypeNode":
        yield from _array_members(node["content"])
        if loader == "TreeNode":
            keys(node["__reduce__"], ("args",))
            yield from _array_members(node["__reduce__"]["args"])


def load_object(data, cls, key, family):
    with zipfile.ZipFile(BytesIO(data)) as archive:
        entries = archive.namelist()
        require(
            len(set(entries)) == len(entries)
            and all("/" not in n and "\\" not in n for n in entries),
            "Invalid skops archive members",
        )
        header = json.loads(
            archive.read("schema.json").decode("utf8"), object_pairs_hook=unique_fields
        )
        _scalars(header)
        require(
            set(entries) == {"schema.json", *_array_members(header, root=True)}
            and all(not stat.S_ISLNK(info.external_attr >> 16) for info in archive.infolist()),
            "Unexpected or missing skops array member",
        )
        require(
            header["__module__"] == cls.__module__ and header["__class__"] == cls.__name__,
            "Unexpected skops root class",
        )
    allowed = skops_extra_types(key, family)
    require(set(sio.get_untrusted_types(data=data)).issubset(allowed), "Unexpected skops type")
    obj = sio.loads(data, trusted=list(allowed))
    require(type(obj) is cls, "Wrong loaded skops root")
    return obj


def same_objects(a, b):
    """Exact semantic comparison, excluding irrelevant ndarray strides and tree struct padding."""
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            return False
        if a.dtype.names:
            return all(same_objects(a[n], b[n]) for n in a.dtype.names)
        if a.dtype.hasobject:
            return same_objects(a.tolist(), b.tolist())
        return a.tobytes() == b.tobytes()
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_objects(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same_objects(x, y) for x, y in zip(a, b))
    if type(a) is _tree.Tree:
        return same_objects(a.__getstate__(), b.__getstate__())
    if isinstance(
        a,
        (
            StandardScaler,
            SimpleImputer,
            OneHotEncoder,
            OrdinalEncoder,
            LogisticRegression,
            RandomForestClassifier,
            DecisionTreeClassifier,
        ),
    ):
        return same_objects(vars(a), vars(b))
    if isinstance(a, float) and np.isnan(a):
        return np.isnan(b)
    return a == b


def _vector(a, shape):
    require(
        type(a) is np.ndarray
        and a.shape == shape
        and a.dtype.kind in "iuf"
        and np.isfinite(a).all(),
        "Unexpected or nonfinite fitted array",
    )


# The package versions are checked before loading. Unknown attributes are not serialized.
_LEARNED = {
    SimpleImputer: "n_features_in_ _fit_dtype _fill_dtype indicator_ statistics_",
    StandardScaler: "n_features_in_ n_samples_seen_ mean_ var_ scale_",
    OneHotEncoder: "n_features_in_ feature_names_in_ _infrequent_enabled categories_ "
    "_n_features_outs drop_idx_ _drop_idx_after_grouping",
    OrdinalEncoder: "n_features_in_ feature_names_in_ _infrequent_enabled categories_ _missing_indices",
    LogisticRegression: "n_features_in_ classes_ n_iter_ coef_ intercept_",
    DecisionTreeClassifier: "classes_ max_features_ n_classes_ n_features_in_ n_outputs_ tree_",
    RandomForestClassifier: "n_features_in_ n_outputs_ classes_ n_classes_ _n_samples "
    "_sample_weight _n_samples_bootstrap estimator_ estimators_",
}


def _params(obj, expected):
    keys(vars(obj), set(vars(expected)) | set(_LEARNED[type(expected)].split()))
    require(
        same_objects(obj.get_params(deep=False), expected.get_params(deep=False)),
        "Inconsistent fitted component parameters",
    )


def transform(state, contract, obj, family, rows):
    kind = KINDS[family]
    keys(
        state,
        (
            "kind",
            "numeric",
            "names",
            "categorical_positions",
            "vocab",
            "category_policy",
            "venue_reference",
        ),
    )
    same(state["kind"], kind, "transform kind")
    same(
        state["category_policy"],
        dict(missing="M", unknown="U", known_prefix="V"),
        "category policy",
    )
    ref = venue(state["venue_reference"], contract, rows)
    numeric = (*contract.numeric, *(r["derived"] for r in ref.measures.values()))
    names = list(numeric)
    keys(state["vocab"], contract.categorical)
    vocab = {n: state["vocab"][n] for n in contract.categorical}
    for n, levels in vocab.items():
        require(
            type(levels) is list
            and all(type(s) is str for s in levels)
            and sorted(set(levels)) == levels,
            "Invalid learned category levels",
        )
    if ref.group is not None:
        for r in ref.measures.values():
            keys(r["groups"], vocab[ref.group])
    imp, scaler, enc = (obj.get(n) for n in ("imputer", "scaler", "encoder"))
    w = len(numeric)
    if imp is not None:
        _params(imp, SimpleImputer(strategy="median", keep_empty_features=True))
        require(
            imp._fit_dtype == np.dtype("float64")
            and imp._fill_dtype == np.dtype("float64")
            and imp.n_features_in_ == w
            and imp.indicator_ is None,
            "Invalid imputer width/indicator",
        )
        _vector(imp.statistics_, (w,))
        names.extend("missing__" + n for n in numeric)
    if scaler is not None:
        _params(scaler, StandardScaler())
        require(
            scaler.n_features_in_ == w and scaler.n_samples_seen_ == rows, "Invalid scaler support"
        )
        for a in (scaler.scale_, scaler.mean_, scaler.var_):
            _vector(a, (w,))
        require((scaler.var_ >= 0).all(), "Invalid scaler variance")
        constant = _is_constant_feature(scaler.var_, scaler.mean_, scaler.n_samples_seen_)
        expected_scale = np.where(constant, 1.0, np.sqrt(scaler.var_))
        require(np.array_equal(scaler.scale_, expected_scale), "Inconsistent fitted scaler scale")
    positions: tuple[int, ...] = ()
    if enc is not None:
        categories = [["M", "U", *["V" + s for s in levels]] for levels in vocab.values()]
        require(
            enc.feature_names_in_.tolist() == list(vocab)
            and enc.n_features_in_ == len(vocab)
            and [a.tolist() for a in enc.categories_] == categories
            and not enc._infrequent_enabled,
            "Inconsistent encoder levels/names",
        )
        if kind == "native":
            _params(enc, OrdinalEncoder(categories=categories, dtype=np.int32))
            require(enc._missing_indices == {}, "Invalid ordinal missing indices")
            positions = tuple(range(w, w + len(vocab)))
            names.extend(vocab)
        else:
            _params(enc, OneHotEncoder(categories=categories, sparse_output=False, dtype=float))
            require(
                enc.drop_idx_ is None
                and enc._drop_idx_after_grouping is None
                and enc._n_features_outs == list(map(len, categories)),
                "Invalid one-hot expansion",
            )
            names.extend(
                f"category__{n}__{i}"
                for n, cats in zip(vocab, categories, strict=True)
                for i in range(len(cats))
            )
    same(
        [state["numeric"], state["names"], state["categorical_positions"]],
        [numeric, names, positions],
        "transformed column layout",
    )
    require(len(names) == len(set(names)), "Duplicate transform name")
    return FittedTransform(
        contract, kind, ref, vocab, numeric, tuple(names), positions, imp, scaler, enc
    )


def _binary(obj, width):
    require(
        obj.n_features_in_ == width
        and not hasattr(obj, "feature_names_in_")
        and obj.classes_.shape == (2,)
        and np.array_equal(obj.classes_, [0, 1]),
        "Invalid estimator width/classes",
    )


def _tree_state(tree, width):
    _binary(tree, width)
    t = tree.tree_
    n = t.node_count
    require(
        type(t) is _tree.Tree
        and t.n_features == width
        and t.n_outputs == 1
        and t.n_classes.tolist() == [2]
        and n > 0
        and tree.n_outputs_ == 1
        and tree.n_classes_ == 2,
        "Invalid binary tree dimensions",
    )
    _vector(t.value, (n, 1, 2))
    require(
        (t.value >= 0).all() and np.allclose(t.value.sum(axis=2), 1),
        "Invalid tree class proportions",
    )
    left, right = t.children_left, t.children_right
    internal = left != _tree.TREE_LEAF
    children = np.r_[left[internal], right[internal]]
    require(
        np.array_equal(internal, right != _tree.TREE_LEAF)
        and np.array_equal(np.sort(children), np.arange(1, n))
        and (left[internal] > np.nonzero(internal)[0]).all()
        and (right[internal] > np.nonzero(internal)[0]).all()
        and (t.feature[internal] >= 0).all()
        and (t.feature[internal] < width).all(),
        "Invalid fitted tree structure",
    )


def estimator(obj, spec, audit, width):
    cls = ESTIMATORS[spec.family]
    params = audit["fixed_parameters"] | audit["parameters"] | {"random_state": spec.training_seed}
    if spec.family == "forest":
        params["max_features"] = {"all": 1.0, "half": 0.5, "sqrt": "sqrt"}[params["max_features"]]
    _params(obj, cls(**params))
    _binary(obj, width)
    if spec.family == "logistic":
        _vector(obj.coef_, (1, width))
        _vector(obj.intercept_, (1,))
        _vector(obj.n_iter_, (1,))
        require(0 < obj.n_iter_[0] <= obj.max_iter, "Invalid solver iteration count")
    elif spec.family == "tree":
        _tree_state(obj, width)
    else:
        require(
            obj.n_outputs_ == 1
            and obj.n_classes_ == 2
            and len(obj.estimators_) == obj.n_estimators,
            "Invalid forest tree count or output",
        )
        template = DecisionTreeClassifier()
        require(
            same_objects(obj.estimator, template)
            and same_objects(obj.estimator_, template)
            and obj.estimator_params == cls().estimator_params,
            "Invalid forest template",
        )
        rows = sum(audit["treatment"]["achieved_counts"])
        require(obj._n_samples == obj._n_samples_bootstrap == rows, "Invalid forest sample count")
        if audit["treatment"]["method"] == "balanced":
            _vector(obj._sample_weight, (rows,))
            require(
                np.isin(obj._sample_weight, audit["treatment"]["class_weights"]).all(),
                "Invalid training weights for balanced forest",
            )
        else:
            require(obj._sample_weight is None, "Unexpected forest weights")
        seeds = np.random.RandomState(spec.training_seed).randint(
            np.iinfo(np.int32).max, size=obj.n_estimators
        )
        for tree, seed in zip(obj.estimators_, seeds, strict=True):
            require(type(tree) is DecisionTreeClassifier, "Unexpected forest member")
            settings = {p: getattr(obj, p) for p in obj.estimator_params}
            _params(tree, DecisionTreeClassifier(**(settings | {"random_state": int(seed)})))
            _tree_state(tree, width)
    return obj


def _native_integers(fields, name, size):
    result = list(map(int, fields[name].split()))
    require(len(result) == size, f"Invalid native integer field {name}")
    return result


def _native_numbers(body, count, width):
    # Validate the learned numeric fields before passing text to LightGBM's C API.
    tree_text, end, _ = body.partition("\nend of trees\n")
    trees = [part.strip() for part in tree_text.split("\n\n") if part.strip()]
    require(end and len(trees) == count, "Invalid native tree section")
    for i, tree in enumerate(trees):
        pairs = [line.split("=", 1) for line in tree.splitlines()]
        fields = dict(pairs)
        require(
            len(fields) == len(pairs) and fields["Tree"] == str(i) and fields["is_linear"] == "0",
            "Invalid native tree header",
        )
        leaves = integer(int(fields["num_leaves"]), 1)
        splits = leaves - 1
        cat = integer(int(fields["num_cat"]))
        require(cat <= splits, "Invalid native category split count")
        for name in ("left_child", "right_child"):
            children = _native_integers(fields, name, splits)
            require(all(-leaves <= v < splits for v in children), "Invalid native child index")
        for name, size in (("leaf_count", leaves), ("internal_count", splits)):
            require(
                all(v >= 0 for v in _native_integers(fields, name, size)), "Invalid native support"
            )
        features = _native_integers(fields, "split_feature", splits)
        require(all(0 <= v < width for v in features), "Invalid native feature index")
        if cat:
            bounds = _native_integers(fields, "cat_boundaries", cat + 1)
            require(
                bounds[0] == 0 and all(a < b for a, b in zip(bounds, bounds[1:])),
                "Invalid native categorical split boundaries",
            )
            masks = _native_integers(fields, "cat_threshold", bounds[-1])
            require(all(0 <= v < 2**32 for v in masks), "Invalid native category mask")
        else:
            require(
                "cat_boundaries" not in fields and "cat_threshold" not in fields,
                "Unexpected native category mask",
            )
        sizes = {
            "leaf_value": leaves,
            "leaf_weight": leaves,
            "internal_value": splits,
            "internal_weight": splits,
            "split_gain": splits,
            "shrinkage": 1,
        }
        if leaves == 1 and not fields["leaf_weight"]:
            sizes["leaf_weight"] = 0
        for name, size in sizes.items():
            numbers = fields[name].split()
            require(
                len(numbers) == size and all(math.isfinite(float(v)) for v in numbers),
                f"Invalid native numeric field {name}",
            )
        thresholds = fields["threshold"].split()
        decisions = _native_integers(fields, "decision_type", splits)
        require(
            all(0 <= v <= 11 for v in decisions) and sum(v & 1 for v in decisions) == cat,
            "Invalid native split decisions",
        )
        require(len(thresholds) == len(decisions) == splits, "Invalid native split count")
        for token, decision in zip(thresholds, decisions, strict=True):
            # A numeric missing-only split uses infinity to put all finite values on one side.
            missing_split = decision in (8, 10)
            require(
                math.isfinite(float(token)) or (token in ("inf", "-inf") and missing_split),
                "Invalid native numeric threshold",
            )


def native_booster(text, trans, audit):
    width = len(trans.names)
    aliases = [f"Column_{i}" for i in range(width)]
    header, _, body = text.partition("\n\n")
    items = header.splitlines()
    expected = {
        "version": "v4",
        "num_class": "1",
        "num_tree_per_iteration": "1",
        "label_index": "0",
        "max_feature_idx": str(width - 1),
        "objective": "binary sigmoid:1",
        "feature_names": " ".join(aliases),
    }
    fields = dict(line.split("=", 1) for line in items[1:])
    require(
        items[0] == "tree"
        and len(fields) == len(items) - 1
        and all(fields.get(k) == v for k, v in expected.items())
        and body.count("\nTree=") + int(body.startswith("Tree=")) == audit["actual_iterations"],
        "Incompatible native text header/trees",
    )
    infos = fields["feature_infos"].split()
    require(len(infos) == width, "Wrong native feature info width")
    for position, info in enumerate(infos):
        if info == "none":
            continue
        if position in trans.categorical_positions:
            column = trans.names[position]
            levels = list(map(int, info.split(":")))
            require(
                levels[0] == -1
                and len(set(levels)) == len(levels)
                and all(0 <= v < 2 + len(trans.vocab[column]) for v in levels[1:]),
                "Inconsistent native category levels",
            )
        else:
            require(
                info.startswith("[") and info.endswith("]"), "Invalid native numeric feature info"
            )
    _native_numbers(body, audit["actual_iterations"], width)
    booster = _lightgbm().Booster(model_str=text)
    params = booster.params
    require(
        booster.feature_name() == aliases
        and booster.num_feature() == width
        and booster.num_model_per_iteration() == 1
        and booster.num_trees() == audit["actual_iterations"]
        and params["num_iterations"] == audit["requested_iterations"]
        and params.get("categorical_feature", []) == list(trans.categorical_positions)
        and params["objective"] == "binary"
        and params["sigmoid"] == 1
        and params["num_class"] == 1
        and params["boosting"] == "gbdt"
        and params["deterministic"]
        and params["force_col_wise"]
        and params["num_threads"] == 1
        and params["metric"] == ["custom"],
        "Incompatible native booster parameters",
    )
    for key in ("seed", "feature_fraction_seed", "bagging_seed", "data_random_seed"):
        require(params[key] == audit["training_seed"], "Inconsistent booster seed")
    names = {
        "min_child_samples": "min_data_in_leaf",
        "reg_alpha": "lambda_l1",
        "reg_lambda": "lambda_l2",
    }
    for key, value in audit["parameters"].items():
        # LightGBM emits its text parameters with six significant digits.
        require(
            params[names.get(key, key)] == float(format(value, ".6g")),
            "Inconsistent native fit parameters",
        )
    return booster
