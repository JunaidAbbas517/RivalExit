"""Tests with artificial data. No dataset is needed.

    python tests/test_rivalexit.py        or        python -m pytest tests
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rivalexit import VERSIONS, build_engine, load_ensemble
from rivalexit.data import split_distinct
from rivalexit.timing import time_engine

MODELS = {
    "lightgbm": lambda: LGBMClassifier(n_estimators=20, num_leaves=15, random_state=0, verbose=-1),
    "xgboost": lambda: XGBClassifier(n_estimators=20, max_depth=4, random_state=0),
    "random_forest": lambda: RandomForestClassifier(n_estimators=20, max_depth=8, random_state=0),
}


def check_versions(name, n_classes):
    """Every version returns the class of the full engine, also for inputs next to split thresholds."""
    X, y = make_classification(4000, 12, n_informative=8, n_classes=n_classes, n_clusters_per_class=1,
                               random_state=1)
    X = X.astype(np.float32)
    model = MODELS[name]().fit(X[:2000], y[:2000])
    ensemble = load_ensemble(model)
    test = np.vstack([X[2000:], threshold_inputs(ensemble, 2000)])

    engines = {}
    for version, (kinds, _) in VERSIONS.items():
        if ensemble.kind in kinds:
            folder = tempfile.mkdtemp(prefix="rivalexit_test_")
            engines[version] = build_engine(ensemble, X[:2000], y[:2000], folder, num_regions=8, block_size=4,
                                            version=version)
    expected = engines["full_engine"].predict(test)
    changed = np.sum(expected[:2000] != model.predict(test[:2000]))
    allowed = 2 if ensemble.kind == "forest" else 0      # the best classes of a forest can be tied
    assert changed <= allowed, f"the full engine differs from {name}"
    for version, engine in engines.items():
        assert np.array_equal(engine.predict(test), expected), version
        assert np.array_equal(time_engine(engine, test, 256, 100)[1], expected[100:]), version
        trees = engine.count_trees(test)
        assert trees.min() >= 0 and trees.max() <= len(ensemble.trees), version
    assert engines["rivalexit"].count_trees(test).mean() < len(ensemble.trees)
    if ensemble.kind == "multiclass":        # Proposition 2: no tree of a beaten class is evaluated
        assert np.array_equal(engines["rivalexit"].count_trees(test),
                              engines["explicit_elimination"].count_trees(test))


def threshold_inputs(ensemble, n):
    """Inputs with values equal to split thresholds or next to them."""
    random = np.random.default_rng(0)
    columns = []
    for f in range(ensemble.n_features):
        used = np.concatenate([tree.threshold[tree.feature == f] for tree in ensemble.trees] + [np.zeros(1)])
        value = random.choice(used.astype(np.float32), n)
        side = random.integers(-1, 2, n)
        columns.append(np.where(side == 0, value, np.nextafter(value, np.float32(np.inf) * np.where(side < 0, -1, 1))))
    return np.stack(columns, axis=1).astype(np.float32)


def test_lightgbm_multiclass():
    check_versions("lightgbm", 5)


def test_lightgbm_binary():
    check_versions("lightgbm", 2)


def test_xgboost_multiclass():
    check_versions("xgboost", 5)


def test_xgboost_binary():
    check_versions("xgboost", 2)


def test_random_forest_multiclass():
    check_versions("random_forest", 5)


def test_random_forest_binary():
    check_versions("random_forest", 2)


def test_split_keeps_copies_together():
    random = np.random.default_rng(0)
    z = random.integers(0, 12, (20_000, 3)).astype(np.float32)
    y = (z[:, 0] > 5).astype(int)
    part = split_distinct(z, y)
    for p in range(3):
        for q in range(p):
            assert not set(map(tuple, z[part == p])) & set(map(tuple, z[part == q]))
    assert np.allclose(np.bincount(part) / len(z), (0.7, 0.1, 0.2), atol=0.01)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"passed  {name}", flush=True)
