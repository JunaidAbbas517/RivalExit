"""Small example with artificial data. It needs no dataset and runs in about a minute.

    python examples/quickstart.py
"""
import sys
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rivalexit import build_engine
from rivalexit.timing import time_engine

X, y = make_classification(20_000, 20, n_informative=12, n_classes=10, n_clusters_per_class=1,
                           class_sep=2.0, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X.astype(np.float32), y, test_size=0.5, random_state=0)
model = LGBMClassifier(n_estimators=100, num_leaves=15, random_state=0, verbose=-1).fit(X_train, y_train)

rival = build_engine(model, X_train, y_train, "output/quickstart/rivalexit", num_regions=32, block_size=8)
full = build_engine(model, build_dir="output/quickstart/full_engine", version="full_engine")

changed = np.sum(rival.predict(X_test) != model.predict(X_test))
print(f"Answers that differ from LightGBM: {changed} of {len(X_test)}")
print(f"Evaluated trees: {rival.count_trees(X_test).mean():.0f} of {rival.n_trees}")
print(f"Time per input: {time_engine(rival, X_test)[0]:.2f} us, "
      f"full engine: {time_engine(full, X_test)[0]:.2f} us")
