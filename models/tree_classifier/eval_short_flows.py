#!/usr/bin/env python
"""Score a saved CSTNET-TLS-1.3 k=12 tree on test flows shorter than k packets vs full flows.

Also masks the full test flows to their first n packets (n = 1..k) and scores those prefixes.
Rebuilds train.py's test split (pcaps, class-stratified 80/10/10, seed 0) and scores the saved model on it.
Nothing is retrained. Default model: results/model/depths_fixed/d6, 300 trees.
"""
import argparse
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score

from features import prepare_captures, sidechannel_features
from train import SPLIT_SEED, WORKERS

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path,
                        default=HERE.parent.parent / 'results/model/depths_fixed/d6/gbdt_len_stats_k12_d6_lr0.2_t300.json')
    parser.add_argument('--dataset', type=Path, default=HERE.parent / 'data/CSTNET-TLS-1.3/pcaps/raw')
    parser.add_argument('--k', type=int, default=12)
    args = parser.parse_args()

    _, data = prepare_captures(args.dataset, seed=SPLIT_SEED, workers=WORKERS, k=args.k)
    test = data['test']
    X, names = sidechannel_features(test['lengths'], k=args.k)
    model = xgb.Booster(model_file=str(args.model))
    model.set_param({'device': 'cpu'})
    pred = model.predict(xgb.DMatrix(X, feature_names=names)).argmax(1)
    y, packets = test['y'], test['packet_count']
    short = packets < args.k

    print(f'\n{args.model.name}: {len(y)} test flows, {short.sum()} shorter than {args.k} packets '
          f'({100 * short.mean():.1f}%)')
    for group, mask in (('short', short), ('full', ~short), ('all', np.ones_like(short))):
        acc = accuracy_score(y[mask], pred[mask])
        f1 = f1_score(y[mask], pred[mask], labels=np.unique(y[mask]), average='macro')
        print(f'  {group:5s} {mask.sum():5d} flows   accuracy {100 * acc:.1f}   macro-F1 {100 * f1:.1f}')

    print('accuracy by packet count:')
    for n in range(1, args.k):
        mask = packets == n
        if mask.any():
            print(f'  {n:2d} packets: {mask.sum():5d} flows, accuracy {100 * (pred[mask] == y[mask]).mean():.1f}')

    full = ~short
    y_full, labels = y[full], np.unique(y[full])
    print(f'\nmasked prefixes: the {full.sum()} full test flows, packets after the first n set to zero')
    for n in range(1, args.k + 1):
        lengths = test['lengths'][full].copy()
        lengths[:, n:] = 0
        X, names = sidechannel_features(lengths, k=args.k)
        pred_n = model.predict(xgb.DMatrix(X, feature_names=names)).argmax(1)
        acc = accuracy_score(y_full, pred_n)
        f1 = f1_score(y_full, pred_n, labels=labels, average='macro')
        print(f'  first {n:2d} packets: accuracy {100 * acc:.1f}   macro-F1 {100 * f1:.1f}')


if __name__ == '__main__':
    main()
