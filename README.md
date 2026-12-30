# RivalExit

Code and results for the paper

> **RivalExit: Provably Exact Early Exit for Tree Ensembles via Adaptive Class Scheduling and Region-Conditioned Bounds**
> Syed Ijlal Hussain and Junaid Abbas (submitted)

RivalExit makes trained tree ensembles faster without changing their answers. It turns a
LightGBM, XGBoost or random forest classifier into C code that stops as soon as no other
class can still win. In multiclass boosting, it always evaluates the next trees of the
class with the highest upper bound. The returned class is always the class of the compiled
model with all trees evaluated.

## Quick start

Python 3.11 is recommended. A C compiler is included in the requirements (`ziglang`).

```
pip install -r requirements.txt
python examples/quickstart.py
```

The example uses artificial data and prints the number of changed answers (0), the
evaluated trees and the time per input.

Use with your own model:

```python
from rivalexit import build_engine

model = LGBMClassifier(...).fit(X_train, y_train)
engine = build_engine(model, X_train, y_train, build_dir="build", num_regions=32, block_size=8)
labels = engine.predict(X)
```

The training data are only used to place the regions and to set the order of the classes.
They never affect the answers. `rivalexit.timing.select_settings` chooses `num_regions` and
`block_size` by timing on validation inputs.

Supported models: `LGBMClassifier` and LightGBM boosters, `XGBClassifier` with trees, and
`RandomForestClassifier`, all with numeric features.

## Run on the datasets of the paper

1. Download the raw files from the dataset authors. They are not included here.

   | Name | Files | Reference |
   |---|---|---|
   | `TON_IoT` | `train_test_network.csv` | [10.1016/j.scs.2021.102994](https://doi.org/10.1016/j.scs.2021.102994) |
   | `X_IIoTID` | `X-IIoTID dataset.csv` | [10.1109/JIOT.2021.3102056](https://doi.org/10.1109/JIOT.2021.3102056) |
   | `Edge_IIoTset` | `DNN-EdgeIIoT-dataset.csv` | [10.1109/ACCESS.2022.3165809](https://doi.org/10.1109/ACCESS.2022.3165809) |
   | `CICIoT2023` | 169 files `part-00000-...csv` to `part-00168-...csv` | [10.3390/s23135941](https://doi.org/10.3390/s23135941) |

2. Run everything from the raw data to the predicted classes:

   ```
   python run.py --dataset TON_IoT --data path/to/TON_IoT --model lightgbm
   ```

   The predictions are written to `output/multiclass_TON_IoT_lightgbm_seed2026/predictions.csv`.

3. Compare RivalExit with the other methods and with its ablation versions:

   ```
   python benchmark.py --dataset TON_IoT --data path/to/TON_IoT --model lightgbm
   ```

Options of both scripts:

| Option | Values |
|---|---|
| `--task` | `multiclass` (default), `binary` |
| `--model` | `lightgbm`, `xgboost`, `small_lightgbm`, `small_xgboost`, `random_forest` |
| `--seed` | 2026 (default) to 2030 |

The rows of the training, validation and test sets are stored in `splits`, so the scripts
rebuild the sets of the paper. They warn if a raw file is not identical to ours. The
hyperparameters and the settings of all engines are stored in `configs/settings.json`.

tl2cgen and lleaves are optional. Install `requirements-baselines.txt` and add for example
`--versions rivalexit full_engine tl2cgen lleaves`.

## Recompute the tables of the paper

```
python make_tables.py
```

This needs no dataset. It computes the times, speedups, changed answers, scores and the
ablation study from the raw measurements in `results`.

## Folders

| Path | Content |
|---|---|
| `rivalexit/ensemble.py` | reads trained models |
| `rivalexit/bounds.py` | class-wise score bounds and tolerance for rounding |
| `rivalexit/regions.py` | regions of the input space |
| `rivalexit/codegen.py`, `rivalexit/engine.py` | generation and compilation of the C code |
| `rivalexit/c/multiclass.c` | online algorithm with class scheduling |
| `rivalexit/c/binary.c`, `rivalexit/c/forest.c` | binary boosting and random forests |
| `rivalexit/c`, other files | comparison methods, ablation versions and timer |
| `rivalexit/data.py`, `rivalexit/train.py` | data preparation and training |
| `rivalexit/timing.py`, `rivalexit/libraries.py` | timing and the optional libraries |
| `configs`, `splits` | settings and rows of the datasets |
| `results` | raw measurements ([description](results/README.md)) |
| `tests` | tests with artificial data |

## Names of the versions

| Name in the code | Name in the paper |
|---|---|
| `rivalexit` | RivalExit |
| `full_engine` | full engine |
| `quickscorer` | QuickScorer |
| `shared_bound` | LazyGBM, shared bound |
| `joint_exit` | joint exit |
| `class_wise_bounds` | class-wise bounds |
| `test_every_block` | test every block |
| `highest_upper_bound` | highest upper bound |
| `round_robin`, `leader_first`, `explicit_elimination` | versions with one part changed |

LazyGBM, joint exit and QuickScorer are our implementations of the published methods. They
use the same code generator as RivalExit.

## Notes on reproduction

- This is a cleaned version of the research code that produced the measurements in
  `results`. The algorithms are the same.
- Compiling a large model with many classes can take several minutes. It is done once per model.
- Running times depend on the computer. The paper uses one thread of an Intel Core
  i7-13650HX under Windows. Small models take less than one microsecond per input, so other
  programs can disturb the timing.
- `benchmark.py` is a compact version of the timing in the paper. It uses distinct inputs of
  the test set and one process, while the paper uses five processes. For Edge-IIoTset, the
  paper draws the inputs from the whole test part.
- The rows of the additional new inputs of X-IIoTID and CICIoT2023 are not included. Their
  measurements are in `results`.
- LightGBM treats inputs with an absolute value of at most 1e-35 as zero. The engine compares
  them as they are.
- Another C compiler with the options of GCC can be used by setting the environment variable
  `RIVALEXIT_CC`, for example to `gcc`.

## Tests

```
python tests/test_rivalexit.py
```

The tests build all versions for six small models and compare every answer with the full
engine, also for inputs that lie on split thresholds or next to them.

## Citation

Please cite the paper if you use this code. The details are in `CITATION.cff`.

## License

MIT, see `LICENSE`. The datasets are not part of this repository and have their own terms.
