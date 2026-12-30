"""Data of the paper (Section 4.1).

The folder `splits` lists the rows of the raw CSV files that form the training,
validation and test sets, so the exact sets are rebuilt from the public datasets.
`split_distinct` is the procedure that produced the parts. It can be used for other data.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT / "configs" / "settings.json").read_text(encoding="utf-8"))
SEEDS = (2026, 2027, 2028, 2029, 2030)
CHUNK_ROWS = 100_000


def load_data(raw_folder, dataset, seed, task, cache="output/data"):
    """Training, validation and test set of one seed as pairs (X, y), and the class names.

    raw_folder   folder with the CSV files of the dataset, also in subfolders
    task         "multiclass" or "binary" (0 = normal traffic, 1 = attack)
    cache        the selected rows are stored here, because reading the raw files is slow
    """
    source = SETTINGS["datasets"][dataset]
    split = json.loads((ROOT / "splits" / f"{dataset}.json").read_text(encoding="utf-8"))
    file = Path(cache) / f"{dataset}.npz"
    if not file.exists():
        _collect(Path(raw_folder), dataset, source, split, file)

    sets = []
    with np.load(file) as stored:
        for name in (f"train_{seed}", f"validation_{seed}", "test"):
            sets.append((standardize(stored[f"{name}_x"], split["mean"], split["scale"]),
                         stored[f"{name}_y"].astype(np.int64)))
    names = source["classes"]
    if task == "binary":
        benign = names.index(source["benign"])
        sets = [(X, (y != benign).astype(np.int64)) for X, y in sets]
        names = ["normal", "attack"]
    return (*sets, names)


def signed_log(frame):
    """sign(z) log(1 + |z|) in single precision. Text and infinite values become missing."""
    z = frame.apply(pd.to_numeric, errors="coerce").to_numpy(np.float64, copy=True)
    z[~np.isfinite(z)] = np.nan
    z = (np.sign(z) * np.log1p(np.abs(z))).astype(np.float32)
    z[z == 0] = 0.0                      # no negative zero
    z[np.isnan(z)] = np.float32(np.nan)  # one form of NaN
    return z


def standardize(z, mean, scale):
    """Standardize, set missing values to zero and add one missing flag per feature."""
    missing = ~np.isfinite(z)
    x = (z - np.asarray(mean, np.float32)) / np.asarray(scale, np.float32)
    x[missing] = 0.0
    return np.ascontiguousarray(np.hstack([x, missing]), dtype=np.float32)


def _collect(raw_folder, dataset, source, split, output):
    """Read the rows of all sets from the raw files."""
    with np.load(ROOT / "splits" / f"{dataset}.npz") as z:
        rows = {name: z[name] for name in z.files}
    sets = [name[:-len("_row")] for name in rows if name.endswith("_row")]
    n_features = len(source["features"])
    x = {s: np.empty((len(rows[f"{s}_row"]), n_features), dtype=np.float32) for s in sets}
    y = {s: np.full(len(rows[f"{s}_row"]), -1, dtype=np.int16) for s in sets}
    code = {name: c for c, name in enumerate(source["classes"])}

    for k, entry in enumerate(split["files"]):
        path = _find(raw_folder, entry)
        print(f"   reading {path.name} ({k + 1} of {len(split['files'])})", flush=True)
        start = 0
        columns = source["features"] + [source["label"]]
        for frame in pd.read_csv(path, usecols=columns, chunksize=CHUNK_ROWS, low_memory=False):
            for s in sets:
                row = rows[f"{s}_row"]
                target = np.flatnonzero((rows[f"{s}_file"] == k) & (row >= start) & (row < start + len(frame)))
                if len(target):
                    part = frame.iloc[row[target] - start]
                    x[s][target] = signed_log(part[source["features"]])
                    y[s][target] = part[source["label"]].astype(str).map(code).fillna(-1).to_numpy(np.int16)
            start += len(frame)

    counts = np.bincount(y["test"][y["test"] >= 0], minlength=len(code)).tolist()
    if counts != list(split["test_inputs_per_class"].values()) or any((v < 0).any() for v in y.values()):
        raise ValueError(f"The rows of {dataset} do not have the expected classes. "
                         "Please check that the raw files are the original ones.")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **{f"{s}_x": v for s, v in x.items()}, **{f"{s}_y": v for s, v in y.items()})


def _find(folder, entry):
    matches = sorted(folder.rglob(entry["name"]))
    if not matches:
        raise FileNotFoundError(f"{entry['name']} was not found in {folder}")
    digest = hashlib.sha256()
    with matches[0].open("rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    if digest.hexdigest() != entry["sha256"]:
        print(f"   WARNING: {entry['name']} is not identical to the file used in the paper")
    return matches[0]


# ---------------------------------------------------------------- splitting of other data

def split_distinct(z, y, shares=(0.7, 0.1, 0.2), seed=202700):
    """Assign every input to a part (0, 1, 2, ...), so that all copies stay in the same part.

    Within each class, the distinct inputs are taken from the most to the least frequent
    one, and each goes to the part that is furthest below its share.
    """
    y = np.asarray(y)
    prints = pd.util.hash_pandas_object(pd.DataFrame(z), index=False).to_numpy(np.uint64)
    distinct, inverse, counts = np.unique(prints, return_inverse=True, return_counts=True)
    table = pd.DataFrame({"input": inverse, "label": y}).value_counts().reset_index(name="count")
    table = table.sort_values(["input", "count", "label"], ascending=[True, False, True])
    label = table.drop_duplicates("input")["label"].to_numpy()     # most frequent label of an input

    part = np.empty(len(distinct), dtype=np.int64)
    tie = _mix(distinct, seed)
    for c in np.unique(label):
        ids = np.flatnonzero(label == c)
        ids = ids[np.lexsort((tie[ids], -counts[ids]))]
        inputs, groups = [0.0] * len(shares), [0.0] * len(shares)
        for i in ids:
            filled = [m / s + 1e-3 * (g / s) for m, g, s in zip(inputs, groups, shares)]
            p = filled.index(min(filled))
            part[i] = p
            inputs[p] += float(counts[i])
            groups[p] += 1.0
    return part[inverse]


def _mix(values, seed):
    """SplitMix64, a fixed pseudo-random order of the inputs."""
    v = values ^ np.uint64(seed)
    v = (v ^ (v >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    v = (v ^ (v >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return v ^ (v >> np.uint64(31))
