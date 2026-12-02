#!/usr/bin/env python
"""Duplicate length sequences and leave-one-out 1-NN on all CSTNET-TLS-1.3 flows.

Input per flow: signed IPv4 total length of the first K raw packets in arrival
order (first sender negative, peer positive), extracted by features.read_capture
through features.prepare_captures. Missing slots of short flows are 0, which
is both the duplicate-key sentinel and the 1-NN fill value (a real IPv4 total
length is never 0). Splits are ignored: all labelled flows are pooled.

1-NN: exact L1 over all other flows (sklearn brute force). Ties at the minimum
distance go to the majority label of the tied flows, then to the lowest class id.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, pairwise_distances_chunked

from features import SPLITS, prepare_captures
from train import SPLIT_SEED

HERE = Path(__file__).resolve().parent


def duplicate_stats(lengths, y):
    _, key, size = np.unique(lengths, axis=0, return_inverse=True, return_counts=True)
    key = key.ravel()
    n_keys, n_classes = len(size), int(y.max()) + 1
    per_key = np.zeros((n_keys, n_classes), np.int64)
    np.add.at(per_key, (key, y), 1)
    mixed = (per_key > 0).sum(1) > 1
    shared = size[key] > 1
    return {"flows": len(y), "keys": n_keys,
            "shared": int(shared.sum()),
            "shared_same_label_only": int((shared & ~mixed[key]).sum()),
            "shared_other_label": int(mixed[key].sum()),
            "ceiling": per_key.max(1).sum() / len(y)}


def nearest_label(X, y, n_jobs, queries=None):
    """Exact L1 1-NN label for each query against the reference flows X (labels y).

    queries=None runs leave-one-out over X itself. Returns predicted labels,
    the minimum distance, and how many reference flows sit at that distance.
    """
    n_classes = int(y.max()) + 1
    X = X.astype(np.float64)  # integer-valued, so L1 sums and ties are exact
    Q = None if queries is None else queries.astype(np.float64)

    def reduce(D, start):
        if Q is None:
            rows = np.arange(len(D))
            D[rows, start + rows] = np.inf  # leave the query flow out
        dmin = D.min(1)
        r, c = np.nonzero(D == dmin[:, None])
        votes = np.zeros((len(D), n_classes), np.int64)
        np.add.at(votes, (r, y[c]), 1)
        return votes.argmax(1), dmin, votes.sum(1)  # argmax picks the lowest id on ties

    first, second = (X, None) if Q is None else (Q, X)
    parts = list(pairwise_distances_chunked(first, second, metric="manhattan", reduce_func=reduce, n_jobs=n_jobs))
    return tuple(np.concatenate(p) for p in zip(*parts))


def loo_1nn(X, y, n_jobs):
    pred, dmin, tied = nearest_label(X, y, n_jobs)
    return {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
            "nearest_at_zero": int((dmin == 0).sum()), "multi_neighbour": int((tied > 1).sum())}


def pct(count, total):
    return f"{100 * count / total:.2f}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=HERE.parent / "data/CSTNET-TLS-1.3/pcaps/raw")
    parser.add_argument("--k", type=int, default=12)
    parser.add_argument("--workers", type=int, default=32, help="pcap extraction processes")
    parser.add_argument("--n-jobs", type=int, default=-1, help="threads for the distance search")
    parser.add_argument("--out", type=Path, default=HERE.parent.parent / "results/model/duplicates_and_1nn.md")
    args = parser.parse_args()

    manifest, data = prepare_captures(args.dataset, seed=SPLIT_SEED, workers=args.workers, k=args.k)
    lengths = np.concatenate([data[s]["lengths"] for s in SPLITS])
    y = np.concatenate([data[s]["y"] for s in SPLITS]).astype(np.int64)
    n = len(y)
    print(f"{n} flows, {len(manifest['classes'])} classes, {manifest['short_prefixes']} shorter than k={args.k}")

    dup = duplicate_stats(lengths, y)
    print(dup)
    direction = np.sign(lengths)  # -1 first sender, +1 peer, 0 missing
    variants = {"V1: K signed lengths": lengths,
                "V2: K unsigned sizes + K directions (+/-1)": np.concatenate((np.abs(lengths), direction), axis=1)}
    nn = {}
    for name, X in variants.items():
        nn[name] = loo_1nn(X, y, args.n_jobs)
        print(name, nn[name], flush=True)

    command = f"cd models/tree_classifier && python {' '.join(sys.argv)}"
    lines = [
        f"# Duplicate length sequences and 1-NN on CSTNET-TLS 1.3 (K={args.k})",
        "",
        f"All {n} labelled flows, {len(manifest['classes'])} classes, pooled across splits. "
        f"{manifest['short_prefixes']} flows have fewer than {args.k} packets.",
        "",
        f"Input: signed IPv4 total length of the first {args.k} packets, both directions, arrival order. "
        "Negative = first sender, positive = peer. No timing, ports, addresses, other headers or payload. "
        "Missing slots = 0 (duplicate-key sentinel and 1-NN fill).",
        "",
        "## Step 1: duplicate keys",
        "",
        "Key = the exact tuple of the signed lengths.",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Unique keys | {dup['keys']} of {n} flows |",
        f"| Flows sharing their key with another flow | {pct(dup['shared'], n)} ({dup['shared']}) |",
        f"| ... only with flows of the same label | {pct(dup['shared_same_label_only'], n)} ({dup['shared_same_label_only']}) |",
        f"| ... with at least one flow of a different label | {pct(dup['shared_other_label'], n)} ({dup['shared_other_label']}) |",
        f"| Accuracy ceiling (majority label per key) | {100 * dup['ceiling']:.2f}% |",
        "",
        "## Step 2: leave-one-out 1-NN",
        "",
        "Exact L1 search over all other flows (sklearn brute force, `metric='manhattan'`). "
        "Ties at the minimum distance: majority label of the tied flows, then lowest class id. No tuning.",
        "",
        "| Variant | Accuracy | Macro-F1 | Nearest flow at distance 0 | Queries with tied nearest flows |",
        "|---|---|---|---|---|",
        *(f"| {name} | {100 * r['accuracy']:.2f}% | {100 * r['macro_f1']:.2f}% | "
          f"{pct(r['nearest_at_zero'], n)} | {pct(r['multi_neighbour'], n)} |" for name, r in nn.items()),
        "",
        "## Commands",
        "",
        "Environment: `~/miniconda3/envs/trex` (numpy, scikit-learn). Lengths are re-extracted from the pcaps by "
        "`features.prepare_captures` / `features.read_capture`.",
        "",
        "```",
        command,
        "```",
        "",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
