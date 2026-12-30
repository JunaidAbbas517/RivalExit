"""Bounds of the scores of the trees that are not evaluated yet (Sections 3.3, 3.5 and 3.6)."""
from fractions import Fraction

import numpy as np


# ---------------------------------------------------------------- RivalExit

def leaf_bounds(ensemble, regions):
    """Smallest and largest leaf value of every tree that is reachable in every region (Algorithm 2).

    Returns two arrays of shape (regions, trees, values per leaf). With a single
    region, they hold for the whole input space.
    """
    width = ensemble.trees[0].values.shape[1]
    shape = (regions.count, len(ensemble.trees), width)
    smallest, largest = np.full(shape, np.inf), np.full(shape, -np.inf)
    low, high, nan = regions.low.copy(), regions.high.copy(), regions.nan.copy()

    def visit(tree, j, u, reached):
        """`reached` marks the regions that contain an input arriving at node u."""
        if not reached.any():
            return
        f = tree.feature[u]
        if f < 0:
            value = tree.values[tree.leaf[u]].astype(np.float64)
            smallest[reached, j] = np.minimum(smallest[reached, j], value)
            largest[reached, j] = np.maximum(largest[reached, j], value)
            return

        threshold = float(tree.threshold[u])
        if ensemble.strict:    # left: x < t, right: x >= t
            left_max, right_min = np.nextafter(threshold, -np.inf), threshold
        else:                  # left: x <= t, right: x > t
            left_max, right_min = threshold, np.nextafter(threshold, np.inf)
        old_low, old_high, old_nan = low[:, f].copy(), high[:, f].copy(), nan[:, f].copy()

        high[:, f] = np.minimum(old_high, left_max)
        nan[:, f] = old_nan & tree.default_left[u]
        visit(tree, j, tree.left[u], reached & ((low[:, f] <= high[:, f]) | nan[:, f]))
        high[:, f] = old_high

        low[:, f] = np.maximum(old_low, right_min)
        nan[:, f] = old_nan & ~tree.default_left[u]
        visit(tree, j, tree.right[u], reached & ((low[:, f] <= high[:, f]) | nan[:, f]))
        low[:, f], nan[:, f] = old_low, old_nan

    for j, tree in enumerate(ensemble.trees):
        visit(tree, j, 0, np.ones(regions.count, dtype=bool))
    return smallest, largest


def residual_bounds(ensemble, smallest, largest, block_size):
    """Residual bounds R^- and R^+ after q = 0, ..., Q blocks, shape (regions, classes, Q + 1).

    Every operation is rounded outward, so a stored bound always encloses the exact one.
    """
    lists = ensemble.class_trees()
    n_max = max(len(ids) for ids in lists)
    shape = (smallest.shape[0], ensemble.n_scores, n_max + 1)
    lower, upper = np.zeros(shape), np.zeros(shape)
    for c in range(ensemble.n_scores):
        ids, column = (lists[0], c) if ensemble.kind == "forest" else (lists[c], 0)
        for k in range(len(ids) - 1, -1, -1):
            lower[:, c, k] = np.nextafter(lower[:, c, k + 1] + smallest[:, ids[k], column], -np.inf)
            upper[:, c, k] = np.nextafter(upper[:, c, k + 1] + largest[:, ids[k], column], np.inf)

    boundary = block_boundaries(n_max, block_size)
    with np.errstate(over="ignore"):    # infinite only in a region that no input can enter
        lower32 = np.nextafter(lower[:, :, boundary].astype(np.float32), np.float32(-np.inf))
        upper32 = np.nextafter(upper[:, :, boundary].astype(np.float32), np.float32(np.inf))
    return lower32, upper32


def tolerance(ensemble):
    """epsilon = max(1e-6, 40 delta) with delta = (n + 3)^2 u w_max."""
    n = max(np.bincount(ensemble.tree_class))
    w_max = max(1.0, np.abs(ensemble.base_score).max(),
                max(np.abs(tree.values).max() for tree in ensemble.trees))
    delta = (n + 3) ** 2 * 2.0 ** -53 * float(w_max)
    return max(1e-6, 40.0 * delta)


def block_boundaries(n_trees, block_size):
    """Number of evaluated trees after 0, 1, 2, ... blocks."""
    n_blocks = -(-n_trees // block_size)
    return np.minimum(np.arange(n_blocks + 1) * block_size, n_trees)


# ---------------------------------------------------------------- compared methods

def shared_bound(ensemble, block_size):
    """LazyGBM: one bound on the absolute contribution of the remaining trees of any class."""
    lists = ensemble.class_trees()
    n_max = max(len(ids) for ids in lists)
    largest = np.zeros(n_max)
    for ids in lists:
        values = np.array([np.abs(ensemble.trees[j].values).max() for j in ids], dtype=np.float64)
        largest[:len(ids)] = np.maximum(largest[:len(ids)], values)
    rest = np.zeros(n_max + 1)
    total = 0.0
    for k in range(n_max - 1, -1, -1):
        total += largest[k]
        rest[k] = np.nextafter(total, np.inf)
    return _round_up(rest[block_boundaries(n_max, block_size)])


def joint_exit_bounds(ensemble, interval):
    """Joint exit: bounds and rounding allowance of every class after each interval of trees.

    The sums are exact and only the results are rounded outward. The allowance of a
    class with r remaining trees is (r + 4) u M, where M is the smallest power of two
    that is at least twice the largest possible absolute score.
    """
    n_trees, n_scores = len(ensemble.trees), ensemble.n_scores
    values = [tree.values.astype(np.float64) for tree in ensemble.trees]
    largest_score = float(sum(Fraction(float(np.abs(v).max())) for v in values))
    largest_score += float(np.abs(ensemble.base_score).max())
    m = 2.0 ** np.ceil(np.log2(max(2.0 * largest_score, 1e-30)))

    boundary = block_boundaries(n_trees, interval)[1:]
    shape = (len(boundary), n_scores)
    lower, upper = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    allowance = np.zeros(shape)
    low, high, rest = [Fraction(0)] * n_scores, [Fraction(0)] * n_scores, np.zeros(n_scores)
    t = n_trees
    for q in range(len(boundary) - 1, -1, -1):
        while t > boundary[q]:
            t -= 1
            c = ensemble.tree_class[t]
            low[c] += Fraction(float(values[t].min()))
            high[c] += Fraction(float(values[t].max()))
            rest[c] += 1
        for c in range(n_scores):
            lower[q, c] = _fraction_to_float32(low[c], -np.inf)
            upper[q, c] = _fraction_to_float32(high[c], np.inf)
        allowance[q] = (rest + 4) * 2.0 ** -53 * m
    return lower, upper, allowance


def _round_up(a):
    out = a.astype(np.float32)
    too_low = out.astype(np.float64) < a
    out[too_low] = np.nextafter(out[too_low], np.float32(np.inf))
    return out


def _fraction_to_float32(value, direction):
    """Round to single precision in the given direction."""
    out = np.float32(float(value))
    wrong_side = Fraction(float(out)) > value if direction < 0 else Fraction(float(out)) < value
    return np.nextafter(out, np.float32(direction)) if wrong_side else out
