"""Complete run from the raw data to the predicted classes.

    raw CSV files -> training and test sets -> trained model -> RivalExit -> predictions.csv

Example:
    python run.py --dataset TON_IoT --data path/to/TON_IoT --model lightgbm

The training and test sets, the hyperparameters and the settings of the engine are
those of the paper. --select chooses the settings of the engine again by timing
on the validation set.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from rivalexit import build_engine, load_ensemble
from rivalexit.data import SEEDS, SETTINGS, load_data
from rivalexit.timing import select_settings
from rivalexit.train import MODELS, model_parameters, train_model


def main():
    args = parse_arguments()
    output = args.output / f"{args.task}_{args.dataset}_{args.model}_seed{args.seed}"

    print("1. Loading the data")
    (X_train, y_train), (X_validation, _), (X_test, y_test), names = load_data(
        args.data, args.dataset, args.seed, args.task, args.output / "data")
    print(f"   {len(X_train)} training and {len(X_test)} test inputs, {len(names)} classes")

    print("2. Training the model")
    params = model_parameters(args.dataset, args.model, args.task, args.seed)
    model = train_model(args.model, params, X_train, y_train, args.seed)
    ensemble = load_ensemble(model)
    print(f"   {len(ensemble.trees)} trees")

    print("3. Building the engine")
    settings = SETTINGS["engines"][args.task][args.dataset][args.model]["rivalexit"]
    if args.select:
        settings = select_settings(ensemble, X_train, y_train, X_validation, seed=args.seed)
    print(f"   regions G = {settings['num_regions']}, block size B = {settings['block_size']}")
    engine = build_engine(ensemble, X_train, y_train, output / "build", seed=args.seed, **settings)

    print("4. Predicting the test inputs")
    predicted = engine.predict(X_test)
    names = np.array(names)
    file = output / "predictions.csv"
    pd.DataFrame({"true_class": names[y_test], "predicted_class": names[predicted]}).to_csv(
        file, index_label="input")
    present = np.unique(y_test)
    print(f"   Accuracy: {np.mean(predicted == y_test):.4f}")
    print(f"   F1 score: {f1_score(y_test, predicted, labels=present, average='macro', zero_division=0):.4f}")
    print(f"   Evaluated trees: {np.mean(engine.count_trees(X_test)) / len(ensemble.trees):.1%}")
    print(f"   Answers that differ from the original model: {np.sum(predicted != model.predict(X_test))}")
    print(f"   Saved: {file}")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="folder with the raw CSV files of the dataset")
    parser.add_argument("--dataset", required=True, choices=list(SETTINGS["datasets"]))
    parser.add_argument("--task", default="multiclass", choices=("multiclass", "binary"))
    parser.add_argument("--model", default="lightgbm", choices=MODELS)
    parser.add_argument("--seed", type=int, default=SEEDS[0], choices=SEEDS)
    parser.add_argument("--select", action="store_true", help="select G and B on the validation set")
    parser.add_argument("--output", type=Path, default=Path("output"))
    return parser.parse_args()


if __name__ == "__main__":
    main()
