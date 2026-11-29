# PPI rank aggregation

![Pipeline](pipeline.png)

Each predictor drops pairs below its own score threshold. Robust Rank Aggregation then orders the pairs that remain. Thresholds are chosen on the `validation` organisms and kept fixed on `test`.

## Run

From this directory, with Python 3.10 and pandas, numpy, scipy, PyYAML, and matplotlib installed:

```
python main.py
```

`main.py` reads `config.yaml`. It writes `results/thresholds.json`, `results/tables/<organism>/` (`metrics.csv`, `roc_curves.csv`, `at_k_curves.csv`), and `results/figures/`.

## Your own data

```
data/scores/<predictor>/<organism>.csv    p1, p2, score
data/labels/<organism>.csv                p1, p2, label
```

`label` is 0 or 1. Names in `predictors`, `validation`, and `test` must match these folders and files. Pairs are undirected: the code sorts `p1` and `p2`. An empty score file is skipped. Validation organisms cannot share pairs.

`k` is the list of cutoffs drawn on the figures. An empty `k_max` uses the length of each list.
