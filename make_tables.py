"""Recompute the tables of Sections 4.3 to 4.5 from the measurements in `results`.

    python make_tables.py

The tables are printed and saved in output/tables. No dataset is needed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
OUTPUT = Path("output/tables")
FULL = ["full_engine", "quickscorer", "tl2cgen", "lleaves"]          # implementations that evaluate all trees
METHODS = FULL + ["shared_bound", "joint_exit", "rivalexit"]
STEPS = ["full_engine", "shared_bound", "class_wise_bounds", "test_every_block", "highest_upper_bound",
         "rivalexit", "round_robin", "leader_first", "explicit_elimination"]
CASE = ["task", "dataset", "model", "batch_size"]
MODELS = ["lightgbm", "xgboost", "small_lightgbm", "small_xgboost", "random_forest"]
DATASETS = ["TON_IoT", "X_IIoTID", "Edge_IIoTset", "CICIoT2023"]


def main():
    times = {name: read_times(name) for name in ("distinct", "natural", "new")}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save("times", times_table(times["distinct"]))
    save("summary", pd.concat([summary_table(t, name) for name, t in times.items()]))
    save("exactness", exactness_table())
    save("quality", quality_table())
    save("ablation", ablation_table(times["distinct"]))
    save("ablation_steps", step_table(times["distinct"]))


def read_times(name):
    """One row per case, seed and session, one column per version."""
    raw = pd.read_csv(RESULTS / f"timing_{name}.csv")
    return raw.pivot(index=CASE + ["seed", "session"], columns="version", values="us_per_input")


def speedup(times, reference):
    """Median of the 25 paired speedups of RivalExit over a reference, for each case."""
    if isinstance(reference, str):
        reference = times[reference]
    return (reference / times["rivalexit"]).dropna().groupby(CASE).median()


def geometric_mean(values):
    return np.exp(np.log(values).mean())


def group(cases):
    """Boosting or random forest."""
    forest = cases.get_level_values("model") == "random_forest"
    return np.where(forest, "forest", "boosting")


def times_table(times):
    table = times[METHODS].groupby(CASE).median()
    table["speedup"] = speedup(times, times[FULL].min(axis=1))
    table = table.xs(1, level="batch_size").reset_index()
    return ordered(table).set_index(["task", "dataset", "model"]).map(lambda v: float(f"{v:.3g}"))


def summary_table(times, inputs):
    columns = {"fastest full": speedup(times, times[FULL].min(axis=1)),
               "shared_bound": speedup(times, "shared_bound"), "joint_exit": speedup(times, "joint_exit")}
    rows = []
    for name, eta in columns.items():
        for key, values in eta.groupby([group(eta.index), "task", "batch_size"]):
            rows.append((inputs, *key, name, geometric_mean(values), values.min(), values.max(),
                         f"{(values > 1).sum()}/{len(values)}"))
    table = pd.DataFrame(rows, columns=["inputs", "models", "task", "batch", "reference", "mean", "min", "max", "wins"])
    return table.set_index(["inputs", "models", "task", "batch", "reference"]).round(2)


def exactness_table():
    data = pd.read_csv(RESULTS / "exactness.csv")
    data["trained_model"] = data[["task", "dataset", "model", "seed"]].astype(str).agg("/".join, axis=1)
    table = data.groupby("version").agg(models=("trained_model", "nunique"), answers=("answers", "sum"),
                                        changed_vs_engine=("changed_vs_engine", "sum"),
                                        changed_vs_library=("changed_vs_library", "sum"))
    return table.loc[METHODS]


def quality_table():
    data = pd.read_csv(RESULTS / "quality.csv")
    table = data[data["inputs"] == "test"].groupby(["task", "dataset", "model"]).agg(
        f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"), accuracy=("accuracy", "mean"),
        false_alarm_rate=("false_alarm_rate", "mean"))
    return ordered((100 * table).round(1).reset_index()).set_index(["task", "dataset", "model"])


def ablation_table(times):
    trees = pd.read_csv(RESULTS / "evaluated_trees.csv")
    trees = trees[(trees["inputs"] == "test") & (trees.blocks == "eight")]
    share = (100 * trees.mean_trees / trees.total_trees).groupby(
        [trees.version, trees.task, trees.dataset, trees.model]).mean()
    single = times.xs(1, level="batch_size", drop_level=False)
    columns = {}
    for models in ("boosting", "forest"):
        for task in ("multiclass", "binary"):
            for version in STEPS:
                s = share.xs((version, task), level=("version", "task"))
                s = s[group(s.index) == models]
                gain = (single["full_engine"] / single[version]).dropna().groupby(CASE).median()
                gain = gain[(group(gain.index) == models) & (gain.index.get_level_values("task") == task)]
                if len(s):
                    columns.setdefault((models, task, "trees %"), {})[version] = round(s.mean(), 1)
                    columns.setdefault((models, task, "speedup"), {})[version] = round(geometric_mean(gain), 2)
    return pd.DataFrame(columns).reindex(STEPS)


def step_table(times):
    """Time without a step divided by the time with it, for multiclass boosting and batch size 1."""
    single = times.xs((1, "multiclass"), level=("batch_size", "task"))
    single = single[group(single.index) == "boosting"]
    pairs = list(zip(STEPS[:5], STEPS[1:6])) + [(v, "rivalexit") for v in STEPS[6:] + ["earlier_version"]]
    rows = []
    for before, after in pairs:
        ratio = (single[before] / single[after]).groupby(["dataset", "model"]).median()
        rows.append((before, after, geometric_mean(ratio), ratio.min(), ratio.max(), f"{(ratio > 1).sum()}/{len(ratio)}"))
    return pd.DataFrame(rows, columns=["version", "compared with", "mean", "min", "max", "faster"]).set_index(
        ["version", "compared with"]).round(2)


def ordered(table):
    order = {name: k for k, name in enumerate(["multiclass", "binary"] + DATASETS + MODELS)}
    return table.sort_values(["task", "dataset", "model"], key=lambda column: column.map(order))


def save(name, table):
    print(f"\n{name}\n{table.to_string()}")
    table.to_csv(OUTPUT / f"{name}.csv")


if __name__ == "__main__":
    main()
