"""tl2cgen and lleaves, two public compilers for tree ensembles (Section 4.2).

They are optional. Install them with
    pip install -r requirements-baselines.txt
Both use the same trees as RivalExit. tl2cgen generates C code that is compiled with
the same compiler and options as RivalExit, and lleaves compiles the LightGBM model
with its default settings in single precision.
"""
import ctypes
from pathlib import Path

import numpy as np

from .engine import compile_library
from .ensemble import Ensemble, load_ensemble


class LibraryEngine:
    """Compiled library of tl2cgen or lleaves. `interface` selects the call in c/timer.c."""

    def __init__(self, path, symbol, interface, outputs, ensemble):
        self.path = Path(path)
        self.library = ctypes.CDLL(str(path))
        self.function = getattr(self.library, symbol)
        self.interface, self.outputs = interface, outputs
        self.classes = ensemble.classes

    def predict(self, X):
        from .timing import time_engine
        return time_engine(self, X, batch_size=256, warmup=0)[1]


def build_tl2cgen(model, build_dir):
    import tl2cgen
    from treelite.model_builder import Metadata, ModelBuilder, PostProcessorFunc, TreeAnnotation

    ensemble = model if isinstance(model, Ensemble) else load_ensemble(model)
    n_trees, outputs, forest = len(ensemble.trees), ensemble.n_scores, ensemble.kind == "forest"
    binary = ensemble.kind == "binary"
    builder = ModelBuilder(
        threshold_type="float32",
        leaf_output_type="float32",
        metadata=Metadata(
            num_feature=ensemble.n_features,
            task_type="kBinaryClf" if binary else "kMultiClf",
            average_tree_output=forest,
            num_target=1,
            num_class=[outputs],
            leaf_vector_shape=(1, outputs) if forest else (1, 1),
        ),
        tree_annotation=TreeAnnotation(
            num_tree=n_trees,
            target_id=[0] * n_trees,
            class_id=[-1] * n_trees if forest else [int(c) for c in ensemble.tree_class],
        ),
        postprocessor=PostProcessorFunc(name="identity" if binary else "identity_multiclass"),
        base_scores=[float(b) for b in ensemble.base_score],
    )
    for tree in ensemble.trees:
        builder.start_tree()
        for u in range(len(tree.feature)):
            builder.start_node(u)
            if tree.feature[u] < 0:
                value = tree.values[tree.leaf[u]]
                builder.leaf([float(v) for v in value] if forest else float(value[0]))
            else:
                builder.numerical_test(
                    feature_id=int(tree.feature[u]),
                    threshold=float(tree.threshold[u]),
                    default_left=bool(tree.default_left[u]),
                    opname="<" if ensemble.strict else "<=",
                    left_child_key=int(tree.left[u]),
                    right_child_key=int(tree.right[u]),
                )
            builder.end_node()
        builder.end_tree()

    build_dir = Path(build_dir).resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    n_nodes = sum(len(tree.feature) for tree in ensemble.trees)
    if forest:                            # number of C files, only affects the compilation
        files = n_trees if n_nodes > 100_000 else min(n_trees, 24 if n_nodes > 20_000 else 8)
    else:
        files = 8 if n_trees >= 1000 else 4 if n_trees >= 200 else 0
    tl2cgen.generate_c_code(builder.commit(), dirpath=str(build_dir), params={"parallel_comp": files})
    path = compile_library(build_dir, sorted(build_dir.glob("*.c")), "tl2cgen")
    return LibraryEngine(path, "predict", 2, outputs, ensemble)


def build_lleaves(model, build_dir):
    """Only for LightGBM models."""
    import lleaves

    ensemble = model if isinstance(model, Ensemble) else load_ensemble(model)
    build_dir = Path(build_dir).resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    text, compiled = build_dir / "model.txt", build_dir / "model.o"
    ensemble.model.save_model(str(text))
    lleaves.Model(model_file=str(text)).compile(cache=str(compiled), use_fp64=False)
    wrapper = build_dir / "wrapper.c"
    wrapper.write_text(
        "#include <stdint.h>\n"
        "#ifdef _WIN32\n"
        "int _fltused = 0x9875;\n"
        "__declspec(dllexport)\n"
        "#endif\n"
        "void lleaves_scores(const float *x, float *out, int32_t start, int32_t end) {\n"
        "    extern void forest_root(const float *, float *, int32_t, int32_t);\n"
        "    forest_root(x, out, start, end);\n"
        "}\n")
    path = compile_library(build_dir, [wrapper], "lleaves", extra_objects=[compiled])
    return LibraryEngine(path, "lleaves_scores", 1, ensemble.n_scores, ensemble)
