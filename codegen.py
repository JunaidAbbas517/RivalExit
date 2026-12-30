"""Generation of the C code of a model (Section 3.6).

The generated files are
    model.h    constants, bounds, tables and the region of an input
    trees_*.c  the trees as nested if-else statements
They are compiled together with one of the engines in the folder `c`.
"""
from pathlib import Path

import numpy as np

KINDS = ("multiclass", "binary", "forest")
ORDERS = ("round_robin", "leader_first", "eliminate")
LINES_PER_FILE = 10_000


def write_model(build_dir, ensemble, definitions, functions):
    """Write all generated files and return the paths of the C files.

    definitions   lines for model.h, made with the functions below
    functions     compiled trees as pairs (signature, body)
    """
    header = [
        "#pragma once",
        "#include <math.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        *(f"#define {name.upper()} {i}" for i, name in enumerate(KINDS)),
        *(f"#define {name.upper()} {i}" for i, name in enumerate(ORDERS)),
        f"#define KIND {ensemble.kind.upper()}",
        f"#define STRICT {int(ensemble.strict)}",
        f"#define N_FEATURES {ensemble.n_features}",
        f"#define N_CLASSES {ensemble.n_scores}",
        f"#define N_TREES {len(ensemble.trees)}",
        array("double", "BASE_SCORE[N_CLASSES]", ensemble.base_score),
        *(f"{signature};" for signature, _ in functions),
        *definitions,
    ]
    build_dir = Path(build_dir)
    (build_dir / "model.h").write_text("\n".join(header) + "\n")
    return _write_functions(build_dir, functions)


# ---------------------------------------------------------------- trees

def tree_blocks(ensemble, block_size):
    """One function per block of a class. It adds the leaf values of its trees to the score s.

    Returns the functions and their tables for model.h.
    """
    functions, sizes, n_blocks = [], [], []
    for c, ids in enumerate(ensemble.class_trees()):
        starts = range(0, len(ids), block_size)
        n_blocks.append(len(starts))
        for q, start in enumerate(starts):
            block = ids[start:start + block_size]
            sizes.append(len(block))
            body = [line for j in block for line in _add_tree(ensemble, j)]
            functions.append((f"double block_{c}_{q}(const float *restrict x, double s)",
                              [*body, "  return s;"]))
    names = [f"block_{c}_{q}" for c, n in enumerate(n_blocks) for q in range(n)]
    tables = [
        "typedef double (*block_function)(const float *restrict x, double s);",
        f"#define MAX_BLOCKS {max(n_blocks)}",
        array("int32_t", "N_BLOCKS[N_CLASSES]", n_blocks),
        array("int32_t", "FIRST_BLOCK[N_CLASSES]", np.cumsum([0] + n_blocks[:-1])),
        array("int32_t", f"BLOCK_TREES[{len(names)}]", sizes),
        f"static const block_function BLOCKS[{len(names)}] = {{{','.join(names)}}};",
    ]
    return functions, tables


def all_blocks(ensemble, block_size=32):
    """All trees of all classes one after another, for the full engine."""
    functions, _ = tree_blocks(ensemble, block_size)
    calls = []
    for signature, _ in functions:
        name = signature.split("(")[0].split()[-1]
        c = name.split("_")[1]
        calls.append(f"  score[{c}] = {name}(x, score[{c}]);")
    tables = ["static inline void evaluate_all_blocks(const float *restrict x, double *restrict score) {",
              *calls, "}"]
    return functions, tables


def tree_chunks(ensemble, interval):
    """One function per `interval` consecutive trees of the library order, for the joint exit."""
    functions = []
    for q, start in enumerate(range(0, len(ensemble.trees), interval)):
        ids = np.arange(start, min(start + interval, len(ensemble.trees)))
        body = []
        for c in np.unique(ensemble.tree_class[ids]):
            body.append(f"  {{ double s = score[{c}];")
            for j in ids[ensemble.tree_class[ids] == c]:
                body += _add_tree(ensemble, j)
            body.append(f"  score[{c}] = s; }}")
        functions.append((f"void chunk_{q}(const float *restrict x, double *restrict score)", body))
    names = ",".join(f"chunk_{q}" for q in range(len(functions)))
    tables = [
        "typedef void (*chunk_function)(const float *restrict x, double *restrict score);",
        f"#define INTERVAL {interval}",
        f"#define N_CHUNKS {len(functions)}",
        f"static const chunk_function CHUNKS[N_CHUNKS] = {{{names}}};",
    ]
    return functions, tables


def forest_trees(ensemble, block_size):
    """One function per tree. It returns the row of the leaf in the table of leaf values."""
    functions, first = [], 0
    for j, tree in enumerate(ensemble.trees):
        body = _if_else(tree, ensemble.strict, lambda leaf, first=first: f"return {first + leaf};")
        functions.append((f"int32_t tree_{j}(const float *restrict x)", body))
        first += len(tree.values)
    names = ",".join(f"tree_{j}" for j in range(len(functions)))
    tables = [
        "typedef int32_t (*tree_function)(const float *restrict x);",
        f"#define BLOCK_SIZE {block_size}",
        f"static const tree_function TREES[N_TREES] = {{{names}}};",
    ]
    return functions, tables


def _add_tree(ensemble, j):
    tree = ensemble.trees[j]
    return _if_else(tree, ensemble.strict,
                    lambda leaf: f"s += {float(tree.values[leaf, 0]).hex()};")


def _if_else(tree, strict, leaf_code):
    lines = []

    def visit(u, indent):
        if tree.feature[u] < 0:
            lines.append(indent + leaf_code(tree.leaf[u]))
            return
        x, t = f"x[{tree.feature[u]}]", _float32(tree.threshold[u])
        # Comparisons with NaN are false, so the negated form sends NaN to the left.
        if tree.default_left[u]:
            condition = f"!({x} {'>=' if strict else '>'} {t})"
        else:
            condition = f"{x} {'<' if strict else '<='} {t}"
        lines.append(f"{indent}if ({condition}) {{")
        visit(tree.left[u], indent + " ")
        lines.append(f"{indent}}} else {{")
        visit(tree.right[u], indent + " ")
        lines.append(f"{indent}}}")

    visit(0, "  ")
    return lines


def _write_functions(build_dir, functions):
    """Spread the functions over several files to keep compilation fast."""
    files, text = [], []

    def flush():
        if text:
            file = build_dir / f"trees_{len(files)}.c"
            file.write_text("#include <stdint.h>\n" + "\n".join(text) + "\n")
            files.append(file)

    for signature, body in functions:
        text += [signature + " {", *body, "}"]
        if len(text) >= LINES_PER_FILE:
            flush()
            text = []
    flush()
    return files


# ---------------------------------------------------------------- tables

def region_function(regions):
    """The shallow tree that returns the region of an input."""
    lines = ["static inline int32_t region_of(const float *restrict x) {"]

    def visit(u, indent):
        if regions.feature[u] < 0:
            lines.append(f"{indent}return {regions.region[u]};")
            return
        lines.append(f"{indent}if (x[{regions.feature[u]}] <= {_float32(regions.threshold[u])}) {{")
        visit(regions.left[u], indent + " ")
        lines.append(f"{indent}}} else {{")
        visit(regions.right[u], indent + " ")
        lines.append(f"{indent}}}")

    visit(0, "  ")
    return "\n".join(lines + ["}"])


def array(ctype, declaration, values):
    form = {"float": _float32, "double": lambda v: float(v).hex(), "int32_t": lambda v: str(int(v))}
    text = ",".join(form[ctype](v) for v in np.ravel(values))
    return f"static const {ctype} {declaration} = {{{text}}};"


def _float32(value):
    value = float(np.float32(value))
    if np.isinf(value):
        return "INFINITY" if value > 0 else "-INFINITY"
    return value.hex() + "f"
