# Measurements

`python make_tables.py` computes the tables of the paper from these files.

| File | Content |
|---|---|
| `timing_distinct.csv` | main measurement with distinct test inputs |
| `timing_natural.csv` | random test inputs with their natural frequency, including copies |
| `timing_new.csv` | distinct new inputs of X-IIoTID and CICIoT2023 |
| `exactness.csv` | answers that differ from the full engine and from the original library |
| `evaluated_trees.csv` | number of evaluated trees per input |
| `quality.csv` | F1 score, accuracy and false alarm rate of the models |

`exactness.csv`, `evaluated_trees.csv` and `quality.csv` contain a column `inputs` with the
values `test` and `new`.

Columns of the timing files:

| Column | Meaning |
|---|---|
| `seed`, `session` | trained model and process, 5 x 5 values per case |
| `version` | implementation, see the main README |
| `num_regions`, `block_size` | settings G and B. For the joint exit, the interval between two tests. 0: not used |
| `inputs` | number of timed inputs, after 512 inputs that are not counted |
| `us_per_input` | mean time per input in microseconds |
| `changed_vs_engine`, `changed_vs_library` | changed answers during the timing |

In `evaluated_trees.csv`, `blocks` is `selected` for the settings used in the timing and
`eight` for blocks of eight trees in all versions.

The macro F1 score in `quality.csv` is the mean over the classes that occur in the test set.

Versions that the code in this repository does not build:

- `earlier_version`: an earlier version of the engine with explicit elimination and sorted trees
- `joint_exit_every_block`: a joint exit that tests after every block of trees

`joint_exit_8` is the joint exit with a fixed interval of 8.
