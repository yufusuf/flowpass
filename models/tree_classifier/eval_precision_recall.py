#!/usr/bin/env python
"""Precision and recall of a saved XGBoost model on the train.py test split."""
import argparse
from pathlib import Path

import numpy as np

from features import prepare_captures, sidechannel_features

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = (HERE.parent.parent / "results" / "model" / "depths_fixed" / "d6"
                 / "gbdt_len_stats_k12_d6_lr0.2_t300.json")
DEFAULT_DATASET = HERE.parent / "data" / "CSTNET-TLS-1.3" / "pcaps" / "raw"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--k", type=int, default=12)
    parser.add_argument("--csv", type=Path, default=None, help="Write per-class scores here")
    args = parser.parse_args()

    import xgboost as xgb
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    # Same loader, seed and features as train.py, so this is the same test split.
    manifest, data = prepare_captures(args.dataset, seed=0, workers=8, k=args.k)
    test = data["test"]
    X, names = sidechannel_features(test["lengths"], k=args.k)
    y = test["y"]
    classes = manifest["classes"]
    labels = np.arange(len(classes))

    model = xgb.Booster(model_file=str(args.model))
    model.set_param({"device": "cpu", "nthread": 8})
    pred = model.predict(xgb.DMatrix(X, feature_names=list(names), nthread=8)).argmax(1)

    print(f"\n{args.model.name}  test flows: {len(y)}  classes: {len(classes)}")
    print(f"accuracy {100 * accuracy_score(y, pred):.2f}")
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, average=avg, zero_division=0)
        print(f"{avg:<8}  precision {100 * p:.2f}  recall {100 * r:.2f}  F1 {100 * f:.2f}")

    p, r, f, n = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    print(f"\nclasses below 50% / 70% / 90%:  precision {(p < .5).sum()} / {(p < .7).sum()} / {(p < .9).sum()}"
          f"   recall {(r < .5).sum()} / {(r < .7).sum()} / {(r < .9).sum()}")
    print(f"test flows per class: min {n.min()}  median {int(np.median(n))}  max {n.max()}")

    print("\n15 worst classes by F1:")
    print(f"  {'class':<30} {'prec':>6} {'recall':>6} {'F1':>6} {'flows':>6}")
    for i in np.argsort(f)[:15]:
        print(f"  {classes[i]:<30} {100 * p[i]:6.1f} {100 * r[i]:6.1f} {100 * f[i]:6.1f} {n[i]:6d}")

    if args.csv:
        rows = ["class,precision,recall,f1,test_flows"]
        rows += [f"{c},{p[i]:.4f},{r[i]:.4f},{f[i]:.4f},{n[i]}" for i, c in enumerate(classes)]
        args.csv.write_text("\n".join(rows) + "\n")
        print(f"\nper-class scores -> {args.csv}")


if __name__ == "__main__":
    main()
