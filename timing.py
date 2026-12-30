"""Running time of compiled engines and selection of their settings (Section 4.2)."""
import ctypes
import tempfile
from pathlib import Path

import numpy as np

from .engine import SOURCES, VERSIONS, build_engine, compile_library
from .ensemble import Ensemble, load_ensemble

REGIONS = (1, 8, 16, 32)
BLOCK_SIZES = (1, 2, 4, 8, 16, 32)
INTERVALS = (8, 16, 32, 64, 128, 256, 512)      # joint exit
_timer = None


def time_engine(engine, X, batch_size=1, warmup=512):
    """Mean time per input in microseconds. The first `warmup` inputs are not counted.

    Returns the time and the class labels of the other inputs.
    """
    X = np.ascontiguousarray(X, dtype=np.float32)
    n = len(X) - warmup
    if n < 1:
        raise ValueError(f"More than {warmup} inputs are needed")
    out = np.empty(max(n, warmup), dtype=np.int64)
    seconds = _load_timer()(getattr(engine, "interface", 0), engine_function(engine), X.ctypes.data,
                            X.shape[1], getattr(engine, "outputs", 1), warmup, n, batch_size, out.ctypes.data)
    if seconds < 0:
        raise MemoryError("not enough memory for the timing")
    return seconds * 1e6 / n, engine.classes[out[:n]]


def engine_function(engine):
    return ctypes.cast(getattr(engine, "function", None) or engine.library.predict, ctypes.c_void_p)


def distinct_inputs(X, seed=0):
    """All distinct inputs in random order."""
    rows = np.unique(X, axis=0, return_index=True)[1]
    return X[np.random.default_rng(seed).permutation(np.sort(rows))]


def select_settings(model, X_train, y_train, X_validation, version="rivalexit", repetitions=7,
                    max_inputs=4096, seed=2026):
    """Fastest number of regions and block size on validation inputs (batch size 1)."""
    ensemble = model if isinstance(model, Ensemble) else load_ensemble(model)
    X = distinct_inputs(np.asarray(X_validation, dtype=np.float32), seed)[:max_inputs]
    warmup = min(512, len(X) // 4)
    regions = REGIONS if VERSIONS[version][1] else (1,)
    blocks = INTERVALS if version == "joint_exit" else BLOCK_SIZES
    # The files stay in the temporary folder, because Windows does not delete a loaded library.
    folder = Path(tempfile.mkdtemp(prefix="rivalexit_"))
    engines = {(g, b): build_engine(ensemble, X_train, y_train, folder / f"{g}_{b}", g, b, version, seed)
               for g in regions for b in blocks}
    times = {key: [] for key in engines}
    order = np.random.default_rng(seed)
    for _ in range(repetitions):
        for key in order.permutation(list(engines)):
            key = tuple(int(v) for v in key)
            times[key].append(time_engine(engines[key], X, warmup=warmup)[0])
    best = min(times, key=lambda key: np.median(times[key]))
    return {"num_regions": best[0], "block_size": best[1]}


def _load_timer():
    global _timer
    if _timer is None:
        folder = tempfile.mkdtemp(prefix="rivalexit_timer_")
        library = ctypes.CDLL(str(compile_library(folder, [SOURCES / "timer.c"], "timer")))
        _timer = library.time_engine
        pointer, integer = ctypes.c_void_p, ctypes.c_int
        _timer.argtypes = [integer, pointer, pointer, integer, integer, integer, integer, integer, pointer]
        _timer.restype = ctypes.c_double
    return _timer
