"""Input regions for the region-conditioned bounds (Section 3.5)."""
from dataclasses import dataclass

import numpy as np
from sklearn.tree import DecisionTreeClassifier


@dataclass
class Regions:
    """Shallow tree whose leaves are the regions, and the box of each region.

    Region g contains the inputs with low[g, f] <= x[f] <= high[g, f] for every
    feature f. A missing value of feature f is possible only if nan[g, f] is True.
    """
    feature: np.ndarray    # split feature of each node, -1 for a leaf
    threshold: np.ndarray  # float32, an input goes left if x <= t
    left: np.ndarray
    right: np.ndarray
    region: np.ndarray     # region number of a leaf, -1 for a split node
    low: np.ndarray
    high: np.ndarray
    nan: np.ndarray

    @property
    def count(self):
        return len(self.low)


def fit_regions(X, y, num_regions, seed=2026):
    """Divide the input space into at most `num_regions` boxes."""
    n_features = X.shape[1]
    if num_regions <= 1:
        return single_region(n_features)

    model = DecisionTreeClassifier(
        max_leaf_nodes=num_regions,
        min_samples_leaf=max(50, len(y) // (4 * num_regions)),
        random_state=seed + 777,
    ).fit(X, y)
    t = model.tree_
    is_leaf = t.children_left == -1
    count = int(is_leaf.sum())
    regions = Regions(
        feature=np.where(is_leaf, -1, t.feature),
        threshold=t.threshold.astype(np.float32),
        left=t.children_left,
        right=t.children_right,
        region=np.where(is_leaf, np.cumsum(is_leaf) - 1, -1),
        low=np.empty((count, n_features)),
        high=np.empty((count, n_features)),
        nan=np.empty((count, n_features), dtype=bool),
    )

    def visit(u, low, high, nan):
        if regions.feature[u] < 0:
            g = regions.region[u]
            regions.low[g], regions.high[g], regions.nan[g] = low, high, nan
            return
        f, threshold = regions.feature[u], float(regions.threshold[u])

        left_high, left_nan = high.copy(), nan.copy()
        left_high[f] = min(high[f], threshold)
        left_nan[f] = False                        # a missing value goes right
        visit(regions.left[u], low, left_high, left_nan)

        right_low = low.copy()
        right_low[f] = max(low[f], np.nextafter(threshold, np.inf))
        visit(regions.right[u], right_low, high, nan)

    whole = single_region(n_features)
    visit(0, whole.low[0], whole.high[0], whole.nan[0])
    return regions


def single_region(n_features):
    """One region that covers every input. The bounds then hold for the whole input space."""
    return Regions(
        feature=np.array([-1]), threshold=np.zeros(1, dtype=np.float32),
        left=np.array([-1]), right=np.array([-1]), region=np.array([0]),
        low=np.full((1, n_features), -np.inf),
        high=np.full((1, n_features), np.inf),
        nan=np.ones((1, n_features), dtype=bool),
    )
