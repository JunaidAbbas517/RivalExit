"""Tables of QuickScorer for `c/quickscorer.c`."""
import numpy as np

MAX_MASK_WORDS = 4      # trees with more than 256 leaves store the range of the cleared bits


def quickscorer_tables(ensemble):
    """Return the definitions for model.h and the tables of the splits, trees and leaves."""
    most_leaves = max(len(tree.values) for tree in ensemble.trees)
    mask_words = -(-most_leaves // 64)
    if mask_words > MAX_MASK_WORDS or ensemble.kind == "forest":
        mask_words = 0

    splits = [[] for _ in range(ensemble.n_features)]     # one list per feature
    tree_word, tree_leaf, leaf_values = [0], [0], []
    for tree in ensemble.trees:
        order = []                                        # leaves from left to right
        first_word = tree_word[-1]

        def visit(u):
            if tree.feature[u] < 0:
                order.append(tree.leaf[u])
                return
            first = len(order)
            visit(tree.left[u])
            last = len(order) - 1
            splits[tree.feature[u]].append(
                (float(tree.threshold[u]), first_word, first, last, not tree.default_left[u]))
            visit(tree.right[u])

        visit(0)
        leaf_values.append(tree.values[order])
        tree_leaf.append(tree_leaf[-1] + len(order))
        tree_word.append(first_word + (mask_words or -(-len(order) // 64)))

    rows = [row for feature in splits for row in sorted(feature, key=lambda row: row[0])]
    threshold, word, first, last, nan_is_false = (np.array(column) for column in zip(*rows))
    masks = None
    if mask_words:
        masks = np.full((len(rows), mask_words), np.iinfo(np.uint64).max, dtype=np.uint64)
        for k, (a, b) in enumerate(zip(first, last)):
            bits = (1 << int(b) + 1) - (1 << int(a))
            for w in range(mask_words):
                masks[k, w] = ~(bits >> 64 * w) & 0xFFFFFFFFFFFFFFFF
    tables = [
        np.cumsum([0] + [len(feature) for feature in splits]).astype(np.int32),
        threshold.astype(np.float32),
        word.astype(np.int32),
        masks,
        (word * 64 + first).astype(np.int32),
        (word * 64 + last).astype(np.int32),
        nan_is_false.astype(np.uint8),
        np.array(tree_word, dtype=np.int32),
        np.array(tree_leaf, dtype=np.int32),
        ensemble.tree_class.astype(np.int32),
        np.ascontiguousarray(np.concatenate(leaf_values), dtype=np.float32),
    ]
    return [f"#define MASK_WORDS {mask_words}", f"#define N_WORDS {tree_word[-1]}"], tables
