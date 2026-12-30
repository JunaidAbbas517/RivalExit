"""Exact early-exit engine for trained tree ensembles.

    from rivalexit import build_engine

    engine = build_engine(model, X_train, y_train, build_dir="build")
    labels = engine.predict(X)

`model` is a trained LightGBM, XGBoost or scikit-learn random forest classifier.
A C compiler is needed. The default is the compiler of the package ziglang. Another
one with the options of GCC can be set with the environment variable RIVALEXIT_CC,
for example RIVALEXIT_CC=gcc.
"""
import ctypes
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .bounds import joint_exit_bounds, leaf_bounds, residual_bounds, shared_bound, tolerance
from .codegen import (all_blocks, array, forest_trees, region_function, tree_blocks, tree_chunks,
                      write_model)
from .ensemble import Ensemble, load_ensemble
from .quickscorer import quickscorer_tables
from .regions import fit_regions, single_region

FLAGS = ("-O3", "-march=native", "-fno-fast-math")
SOURCES = Path(__file__).resolve().parent / "c"

BOOSTING, ALL = ("multiclass", "binary"), ("multiclass", "binary", "forest")

# Name of a version: kinds of models, and whether it uses regions.
# The names follow Section 4.2 (methods) and Section 4.5 (ablation) of the paper.
VERSIONS = {
    "rivalexit": (ALL, True),
    # methods that evaluate all trees
    "full_engine": (ALL, False),
    "quickscorer": (ALL, False),
    # exact early exit of other authors
    "shared_bound": (ALL, False),             # LazyGBM
    "joint_exit": (BOOSTING, False),
    # steps from the full engine to RivalExit
    "class_wise_bounds": (ALL, False),
    "test_every_block": (("multiclass",), False),
    "highest_upper_bound": (("multiclass",), False),
    # RivalExit with one part changed
    "round_robin": (("multiclass",), True),
    "leader_first": (("multiclass",), True),
    "explicit_elimination": (("multiclass",), True),
}


class Engine:
    """Compiled engine of one model."""

    def __init__(self, library, ensemble):
        self.path = Path(library)
        self.classes = ensemble.classes
        self.n_features = ensemble.n_features
        self.n_trees = len(ensemble.trees)
        self.library = ctypes.CDLL(str(library))
        pointer, integer = ctypes.c_void_p, ctypes.c_int32
        self.library.predict.argtypes = [pointer, integer, pointer]
        self.library.predict.restype = None
        self.library.predict_and_count.argtypes = [pointer, integer, pointer, pointer]
        self.library.predict_and_count.restype = None
        self._tables = []         # keeps the memory of the tables alive

    def predict(self, X):
        """Class labels of the inputs X."""
        X = self._check(X)
        out = np.empty(len(X), dtype=np.int64)
        self.library.predict(X.ctypes.data, len(X), out.ctypes.data)
        return self.classes[out]

    def count_trees(self, X):
        """Number of trees that are evaluated for each input."""
        X = self._check(X)
        out, trees = np.empty(len(X), dtype=np.int64), np.empty(len(X), dtype=np.int32)
        self.library.predict_and_count(X.ctypes.data, len(X), out.ctypes.data, trees.ctypes.data)
        return trees

    def _check(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"X must have shape (inputs, {self.n_features})")
        return X

    def _set_leaf_values(self, values):
        values = np.ascontiguousarray(values, dtype=np.float32)
        self._tables = [values]
        self.library.set_leaf_values.argtypes = [ctypes.c_void_p]
        self.library.set_leaf_values.restype = None
        self.library.set_leaf_values(values.ctypes.data)

    def _set_tables(self, tables):
        self._tables = tables
        pointers = (ctypes.c_void_p * len(tables))(*(None if t is None else t.ctypes.data for t in tables))
        self.library.set_tables.argtypes = [ctypes.c_void_p]
        self.library.set_tables.restype = None
        self.library.set_tables(pointers)


def build_engine(model, X_train=None, y_train=None, build_dir="build", num_regions=32, block_size=8,
                 version="rivalexit", seed=2026):
    """Build the engine of a trained model.

    X_train, y_train   training data for the regions and the order of the classes. They
                       influence the speed of the engine but never its answers.
    num_regions        maximum number of regions G (1 = bounds for the whole input space)
    block_size         number of trees B between two tests. For "joint_exit", it is the
                       number of trees of all classes between two tests.
    version            one of VERSIONS
    """
    ensemble = model if isinstance(model, Ensemble) else load_ensemble(model)
    kinds, uses_regions = VERSIONS[version]
    if ensemble.kind not in kinds:
        raise ValueError(f'version "{version}" is not defined for {ensemble.kind} models')
    needs_data = version not in ("full_engine", "quickscorer", "shared_bound", "joint_exit")
    if needs_data and (X_train is None or y_train is None):
        raise ValueError(f'version "{version}" needs X_train and y_train')

    build_dir = Path(build_dir).resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    tables = None
    if version == "quickscorer":
        functions, definitions, tables = [], *quickscorer_tables(ensemble)
        source = "quickscorer.c"
    elif version == "joint_exit":
        functions, definitions = tree_chunks(ensemble, block_size)
        lower, upper, allowance = joint_exit_bounds(ensemble, block_size)
        definitions += [array("float", "LOWER[N_CHUNKS][N_CLASSES]", lower),
                        array("float", "UPPER[N_CHUNKS][N_CLASSES]", upper),
                        array("double", "ALLOWANCE[N_CHUNKS][N_CLASSES]", allowance)]
        source = "joint_exit.c"
    else:
        if ensemble.kind == "forest":
            functions, definitions = forest_trees(ensemble, block_size)
        elif version == "full_engine":
            functions, definitions = all_blocks(ensemble)
        else:
            functions, definitions = tree_blocks(ensemble, block_size)
        source = "full.c"
        if version == "shared_bound":
            bound = shared_bound(ensemble, block_size)
            definitions.append(array("float", f"R[{len(bound)}]", bound))
            source = "shared_bound.c"
        elif version != "full_engine":
            X_train = np.asarray(X_train, dtype=np.float32)
            y_train = np.asarray(y_train)
            regions = (fit_regions(X_train, y_train, num_regions, seed) if uses_regions
                       else single_region(ensemble.n_features))
            definitions += _bound_definitions(ensemble, regions, y_train, block_size)
            source, order = _early_exit_source(ensemble.kind, version)
            definitions.append(f"#define ORDER {order}")

    generated = write_model(build_dir, ensemble, definitions, functions)
    library = compile_library(build_dir, [SOURCES / source, *generated], "engine")
    engine = Engine(library, ensemble)
    if tables is not None:
        engine._set_tables(tables)
    elif ensemble.kind == "forest":
        engine._set_leaf_values(np.concatenate([tree.values for tree in ensemble.trees]))
    return engine


def _early_exit_source(kind, version):
    """C file and value of ORDER for RivalExit and its ablation versions."""
    if kind != "multiclass":          # nothing to schedule, so only the regions differ
        return f"{kind}.c", "ROUND_ROBIN"
    return {
        "rivalexit": ("multiclass.c", "ROUND_ROBIN"),              # ORDER is not used
        "highest_upper_bound": ("multiclass.c", "ROUND_ROBIN"),    # ORDER is not used
        "class_wise_bounds": ("class_wise.c", "ROUND_ROBIN"),
        "test_every_block": ("class_orders.c", "ROUND_ROBIN"),
        "round_robin": ("class_orders.c", "ROUND_ROBIN"),
        "leader_first": ("class_orders.c", "LEADER_FIRST"),
        "explicit_elimination": ("class_orders.c", "ELIMINATE"),
    }[version]


def _bound_definitions(ensemble, regions, y_train, block_size):
    lower, upper = residual_bounds(ensemble, *leaf_bounds(ensemble, regions), block_size)
    order = np.arange(ensemble.n_scores)
    if ensemble.kind == "multiclass":     # the most frequent training class comes first
        counts = np.array([np.sum(y_train == label) for label in ensemble.classes])
        order = np.argsort(-counts, kind="stable")
    shape = "[N_REGIONS][N_CLASSES][N_CHECKPOINTS]"
    return [
        f"#define N_REGIONS {lower.shape[0]}",
        f"#define N_CHECKPOINTS {lower.shape[2]}",
        f"#define EPSILON {tolerance(ensemble).hex()}",
        array("int32_t", "CLASS_ORDER[N_CLASSES]", order),
        array("float", f"LOWER{shape}", lower),
        array("float", f"UPPER{shape}", upper),
        region_function(regions),
    ]


def compile_library(build_dir, sources, name, extra_objects=()):
    """Compile C files into one shared library and return its path."""
    compiler = (shlex.split(os.environ["RIVALEXIT_CC"], posix=os.name != "nt")
                if os.environ.get("RIVALEXIT_CC") else [sys.executable, "-m", "ziglang", "cc"])

    def run(arguments):
        result = subprocess.run([*compiler, *map(str, arguments)], cwd=build_dir,
                                capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"The C compiler failed:\n{result.stderr[-4000:]}")

    windows = sys.platform == "win32"
    position = () if windows else ("-fPIC",)
    objects = [f"{Path(source).stem}.o" for source in sources]
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        list(pool.map(lambda pair: run([*FLAGS, *position, "-I", ".", "-c", pair[0], "-o", pair[1]]),
                      zip(sources, objects)))
    library = Path(build_dir) / (name + (".dll" if windows else ".so"))
    run(["-shared", *objects, *extra_objects, "-o", library.name])
    return library
