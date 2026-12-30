"""Tree ensembles in one common format (Section 3.1).

The loaders read a trained LightGBM, XGBoost or scikit-learn random forest
model. The model itself is never changed or retrained. All values are stored in
single precision, as described in Section 3.6.
"""
import json
from dataclasses import dataclass

import numpy as np


@dataclass
class Tree:
    """One decision tree. Node 0 is the root."""
    feature: np.ndarray       # split feature of each node, -1 for a leaf
    threshold: np.ndarray     # float32 split threshold
    left: np.ndarray          # child for a true split condition
    right: np.ndarray         # child for a false split condition
    default_left: np.ndarray  # True if a missing value goes left
    leaf: np.ndarray          # index into `values`, -1 for a split node
    values: np.ndarray        # float32 leaf values, shape (leaves, 1) or (leaves, classes)


@dataclass
class Ensemble:
    kind: str                 # "multiclass", "binary" or "forest"
    trees: list
    tree_class: np.ndarray    # class index of each boosted tree (0 for the other kinds)
    base_score: np.ndarray    # b_c, one value per score
    strict: bool              # split condition is x < t (True) or x <= t (False)
    classes: np.ndarray       # class labels in ascending order
    n_features: int
    model: object = None      # the model of the library

    @property
    def n_scores(self):
        return len(self.base_score)

    def class_trees(self):
        """Tree numbers of every class in their original order. A forest has one shared list."""
        n_lists = 1 if self.kind == "forest" else self.n_scores
        return [np.flatnonzero(self.tree_class == c) for c in range(n_lists)]


class _TreeBuilder:
    """Collects the nodes of one tree in depth-first order."""

    def __init__(self):
        self.feature, self.threshold, self.left, self.right = [], [], [], []
        self.default_left, self.leaf, self.values = [], [], []

    def _add(self, feature, threshold, default_left, leaf):
        self.feature.append(feature)
        self.threshold.append(threshold)
        self.default_left.append(default_left)
        self.leaf.append(leaf)
        self.left.append(-1)
        self.right.append(-1)
        return len(self.feature) - 1

    def add_split(self, feature, threshold, default_left):
        return self._add(feature, threshold, default_left, -1)

    def add_leaf(self, value):
        self.values.append(value)
        return self._add(-1, 0.0, False, len(self.values) - 1)

    def build(self, round_threshold):
        return Tree(
            feature=np.array(self.feature, dtype=np.int32),
            threshold=round_threshold(np.array(self.threshold, dtype=np.float64)),
            left=np.array(self.left, dtype=np.int32),
            right=np.array(self.right, dtype=np.int32),
            default_left=np.array(self.default_left, dtype=bool),
            leaf=np.array(self.leaf, dtype=np.int32),
            values=np.array(self.values, dtype=np.float32).reshape(-1, 1),
        )


def load_ensemble(model):
    """Read a trained LightGBM, XGBoost or scikit-learn random forest model."""
    if hasattr(model, "estimators_"):
        return load_random_forest(model)
    if hasattr(model, "get_booster") or type(model).__module__.startswith("xgboost"):
        return load_xgboost(model)
    return load_lightgbm(model)


def _nearest_float32(a):
    return a.astype(np.float32)


def _floor_float32(a):
    """Round down, so that x <= t gives the same result for every float32 x."""
    out = a.astype(np.float32)
    too_high = out.astype(np.float64) > a
    out[too_high] = np.nextafter(out[too_high], np.float32(-np.inf))
    return out


def _lightgbm_missing_left(node):
    """True if a missing value goes to the left child."""
    kind = node.get("missing_type", "None")
    if kind == "None":            # LightGBM then treats a missing value as zero
        return 0.0 <= node["threshold"]
    if kind == "NaN":
        return bool(node["default_left"])
    raise ValueError("LightGBM models trained with zero_as_missing=True are not supported")


def load_lightgbm(model):
    """Read a LightGBM Booster or LGBMClassifier.

    LightGBM replaces inputs with an absolute value of at most 1e-35 by zero before the
    prediction. The engine compares them as they are.
    """
    booster = getattr(model, "booster_", model)
    dump = booster.dump_model()
    n_scores = dump["num_tree_per_iteration"]
    binary = n_scores == 1

    trees = []
    for info in dump["tree_info"]:
        builder = _TreeBuilder()

        def visit(node):
            if "split_index" not in node:
                return builder.add_leaf(node["leaf_value"])
            if node["decision_type"] != "<=":
                raise ValueError("Categorical features are not supported")
            u = builder.add_split(node["split_feature"], node["threshold"], _lightgbm_missing_left(node))
            builder.left[u] = visit(node["left_child"])
            builder.right[u] = visit(node["right_child"])
            return u

        visit(info["tree_structure"])
        trees.append(builder.build(_floor_float32))

    return Ensemble(
        kind="binary" if binary else "multiclass",
        trees=trees,
        tree_class=np.arange(len(trees)) % n_scores,
        base_score=np.zeros(n_scores),
        strict=False,
        classes=np.asarray(getattr(model, "classes_", np.arange(2 if binary else n_scores))),
        n_features=booster.num_feature(),
        model=booster,
    )


def load_xgboost(model):
    """Read an XGBoost Booster or XGBClassifier."""
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    if getattr(model, "early_stopping_rounds", None):
        booster = booster[:model.best_iteration + 1]      # the trees used by model.predict
    column = {name: k for k, name in enumerate(booster.feature_names or [])}
    learner = json.loads(booster.save_config())["learner"]
    binary = learner["objective"]["name"].startswith("binary")
    n_scores = 1 if binary else int(learner["learner_model_param"]["num_class"])

    trees = []
    for text in booster.get_dump(dump_format="json"):
        builder = _TreeBuilder()

        def visit(node):
            if "leaf" in node:
                return builder.add_leaf(node["leaf"])
            name = str(node["split"])
            feature = column[name] if name in column else int(name.removeprefix("f"))
            u = builder.add_split(feature, node["split_condition"],
                                  node.get("missing", node["yes"]) == node["yes"])
            child = {c["nodeid"]: c for c in node["children"]}
            builder.left[u] = visit(child[node["yes"]])
            builder.right[u] = visit(child[node["no"]])
            return u

        visit(json.loads(text))
        trees.append(builder.build(_nearest_float32))

    ensemble = Ensemble(
        kind="binary" if binary else "multiclass",
        trees=trees,
        tree_class=np.arange(len(trees)) % n_scores,
        base_score=np.zeros(n_scores),
        strict=True,
        classes=np.asarray(getattr(model, "classes_", np.arange(2 if binary else n_scores))),
        n_features=booster.num_features(),
        model=booster,
    )
    base = np.ravel(json.loads(str(learner["learner_model_param"]["base_score"]))).astype(np.float64)
    if binary:                    # stored as a probability
        base = np.log(base / (1.0 - base))
    ensemble.base_score[:] = base
    difference = np.abs(ensemble.base_score - _xgboost_base_score(booster, ensemble)).max()
    if difference > 1e-4:
        raise ValueError(f"The base score of the XGBoost model was not read correctly ({difference})")
    return ensemble


def _xgboost_base_score(booster, ensemble):
    """Margin of an all-zero input minus the sum of its leaf values."""
    import xgboost

    zero = np.zeros((1, ensemble.n_features), dtype=np.float32)
    data = xgboost.DMatrix(zero, feature_names=booster.feature_names)
    margin = booster.predict(data, output_margin=True).reshape(-1)
    leaf_sum = np.zeros(ensemble.n_scores)
    for tree, c in zip(ensemble.trees, ensemble.tree_class):
        u = 0
        while tree.feature[u] >= 0:
            u = tree.left[u] if 0.0 < tree.threshold[u] else tree.right[u]
        leaf_sum[c] += float(tree.values[tree.leaf[u], 0])
    return margin.astype(np.float64) - leaf_sum


def load_random_forest(model):
    """Read a scikit-learn RandomForestClassifier (version 1.3 or newer)."""
    trees = []
    for estimator in model.estimators_:
        t = estimator.tree_
        is_leaf = t.children_left == -1
        leaf = np.where(is_leaf, np.cumsum(is_leaf) - 1, -1)
        values = t.value[is_leaf, 0, :]
        values = values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
        trees.append(Tree(
            feature=np.where(is_leaf, -1, t.feature),
            threshold=_floor_float32(t.threshold),
            left=t.children_left,
            right=t.children_right,
            default_left=np.asarray(t.missing_go_to_left, dtype=bool),
            leaf=leaf,
            values=values.astype(np.float32),
        ))
    return Ensemble(
        kind="forest",
        trees=trees,
        tree_class=np.zeros(len(trees), dtype=int),
        base_score=np.zeros(len(model.classes_)),
        strict=False,
        classes=np.asarray(model.classes_),
        n_features=model.n_features_in_,
        model=model,
    )
