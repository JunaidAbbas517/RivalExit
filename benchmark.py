"""Compare RivalExit with the other methods and with its ablation versions.

Example:
    python benchmark.py --dataset TON_IoT --data path/to/TON_IoT --model lightgbm

Every version is built for the same trained model with the settings of the paper. The
test inputs are distinct. The versions are timed on one thread in random order, and the
script reports the median over the repetitions. For final numbers, close other programs
and keep the computer connected to the mains.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rivalexit import VERSIONS, build_engine, load_ensemble
from rivalexit.data import SEEDS, SETTINGS, load_data
from rivalexit.libraries import build_lleaves, build_tl2cgen
from rivalexit.timing import distinct_inputs, time_engine
from rivalexit.train import MODELS, model_parameters, train_model

WARMUP = 512


def main():
    args = parse_arguments()
    (X_train, y_train), _, (X_test, _), _ = load_data(
        args.data, args.dataset, args.seed, args.task, args.output / "data")
    params = model_parameters(args.dataset, args.model, args.task, args.seed)
    model = train_model(args.model, params, X_train, y_train, args.seed)
    ensemble = load_ensemble(model)

    folder = args.output / "benchmark" / f"{args.task}_{args.dataset}_{args.model}_seed{args.seed}"
    versions = args.versions or [v for v, (kinds, _) in VERSIONS.items() if ensemble.kind in kinds]
    engines = {}
    for version in versions:
        print(f"building {version}", flush=True)
        if version == "tl2cgen":
            engines[version] = build_tl2cgen(ensemble, folder / version)
        elif version == "lleaves":
            engines[version] = build_lleaves(ensemble, folder / version)
        else:
            settings = SETTINGS["engines"][args.task][args.dataset][args.model].get(version, {})
            engines[version] = build_engine(ensemble, X_train, y_train, folder / version,
                                            version=version, seed=args.seed, **settings)

    X = distinct_inputs(X_test, args.seed)
    random = np.random.default_rng(args.seed)
    expected = np.asarray(model.predict(X))
    rows = []
    for repetition in range(args.repetitions):
        chosen = random.permutation(len(X))[:WARMUP + args.inputs]
        for k in random.permutation(2 * len(engines)):
            version, batch = list(engines)[k // 2], (1, 256)[k % 2]
            time, answer = time_engine(engines[version], X[chosen], batch, WARMUP)
            rows.append((version, batch, repetition, time, int(np.sum(answer != expected[chosen[WARMUP:]]))))
    raw = pd.DataFrame(rows, columns=["version", "batch_size", "repetition", "us_per_input", "changed_answers"])
    raw.to_csv(folder / "times.csv", index=False)
    print(summary(raw).to_string())
    print(f"Saved: {folder / 'times.csv'}")


def summary(raw):
    """Median times, and the speedup of RivalExit over the other versions."""
    times = raw.pivot_table(index=["version"], columns="batch_size", values="us_per_input", aggfunc="median",
                            sort=False)
    table = pd.DataFrame({f"us (batch {b})": times[b].round(3) for b in times})
    if "rivalexit" in times.index:
        for b in times:
            table[f"RivalExit speedup (batch {b})"] = (times[b] / times.loc["rivalexit", b]).round(2)
    table["changed answers"] = raw.groupby("version").changed_answers.sum()
    return table


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="folder with the raw CSV files of the dataset")
    parser.add_argument("--dataset", required=True, choices=list(SETTINGS["datasets"]))
    parser.add_argument("--task", default="multiclass", choices=("multiclass", "binary"))
    parser.add_argument("--model", default="lightgbm", choices=MODELS)
    parser.add_argument("--seed", type=int, default=SEEDS[0], choices=SEEDS)
    parser.add_argument("--versions", nargs="+", choices=[*VERSIONS, "tl2cgen", "lleaves"],
                        help="default: all versions of this package")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--inputs", type=int, default=4096, help="test inputs per repetition")
    parser.add_argument("--output", type=Path, default=Path("output"))
    return parser.parse_args()


if __name__ == "__main__":
    main()
