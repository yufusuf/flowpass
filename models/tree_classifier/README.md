# Tree classifier

XGBoost trees that classify a flow from the lengths of its first packets, and
the exporter that turns a trained model into the files the Arm runtime
(`arm/gbdt.c`) loads. `repro/a_model.sh` runs these scripts for every number in
the paper; this page describes them one by one.

Run everything from the repository root in an environment with
`repro/requirements.txt` installed. Add `--device cpu` to any training command
on a machine without an NVIDIA GPU.

| File | What it does |
|---|---|
| `features.py` | Reads the pcaps and builds the per-flow features; shared by every script here |
| `train.py` | Trains a grid of models (learning rates × tree counts) on CSTNET-TLS 1.3 or similar class folders |
| `train_sugar_flow.py` | Trains on SUGAR's published flow-level splits (Table I) |
| `export_gbdt.py` | Writes a trained vector-leaf model as fp32, fp16 and int8 Arm files and checks them against XGBoost |
| `export_depth_trees.sh` | Exports every model of the depth × tree-count study |
| `tabulate_depth_trees.py` | Collects that study's training, export and Arm-bench results into CSVs and `depth_trees.md` |
| `eval_short_flows.py` | Scores a saved model on test flows shorter than K packets |
| `eval_precision_recall.py` | Per-class precision and recall of a saved model |
| `duplicates_1nn.py` | Counts duplicate length sequences and runs a 1-nearest-neighbour baseline on them |

## Features

The default features (`--features sidechannel` in `train.py`, saved in models
as `len_stats`) use only packet lengths: the signed IPv4 total length of each
of the first K packets (negative for the side that sent first, positive for its
peer) plus 12 summary statistics of those lengths. Missing packets of short
flows are NaN. No timing, addresses, ports or payload are used.

Other feature sets, which the deployed model doesn't use:
- `train_sugar_flow.py --features lengths_headers` adds the raw IP and TCP
  header fields of each packet (TOS, ID, flags, TTL, sequence and ACK numbers,
  data offset, TCP flags, window). Table I's header-field row uses it.
- `train.py --features packet_bytes` uses length, IP TTL, TCP window and
  relative TCP ACK per packet.
- `train.py --features periodic` adds sine/cosine features of each length.

## Training

```sh
python models/tree_classifier/train.py \
  --dataset models/data/CSTNET-TLS-1.3/pcaps/raw \
  --k 12 --depth 6 --lrs 0.2 --trees 300 --out results/model/my_run
```

- **Split:** random 80/10/10 within each class, seed 0.
- **Grid:** every combination of `--lrs` and `--trees` is trained. Without
  `--out`, results go to `results/model/tree_<time>`. An existing output folder
  is never overwritten.
- **`--until-convergence`:** trains until validation log-loss hasn't improved
  for 50 rounds (`--early-stopping-rounds`) and keeps the best round, instead of
  a fixed tree count.
- **`--multi-strategy`:** `multi_output_tree` (default) gives each leaf a
  vector of class scores; the exporter and Arm runtime need this.
  `one_output_per_tree` is standard XGBoost multiclass, one tree per class per
  round (Table III's per-class row).
- **`--dataset-type npy`:** reads existing train/valid/test NumPy splits
  instead of pcaps.

Each run writes the trained models, `result.json` (settings, scores, class
names) and `RESULTS.md` (the models sorted by validation macro-F1).

`train_sugar_flow.py` does the same on SUGAR's splits
(`models/data/sugar/flow-level-classification`): it trains on each of SUGAR's
three train/validation splits and scores the shared test set. The default is
K = 5, as in SUGAR's Table 9.

## Export

```sh
python models/tree_classifier/export_gbdt.py \
  --model results/model/my_run/gbdt_len_stats_k12_d6_lr0.2_t300.json \
  --out results/exports/my_run --verify
```

- Reads K and the feature set from the model. Only vector-leaf models can be
  exported.
- Writes one file per leaf format (fp32, fp16, int8); the format is described
  in `arm/gbdt-blob-format.md`.
- `--verify` rebuilds the test inputs from the dataset, checks that the fp32
  file reproduces XGBoost's outputs, picks the int8 scale on the validation
  split, and writes `golden_k<K>.bin` for `gbdt_bench --verify` on the
  BlueField.
- Use one output folder per model, because the golden file depends on the model.

## Evaluation scripts

These rebuild `train.py`'s split, load a saved model and retrain nothing.
`eval_short_flows.py` and `eval_precision_recall.py` default to the deployed
model, `results/model/depths_fixed/d6`, which level A's `depths` step trains.
