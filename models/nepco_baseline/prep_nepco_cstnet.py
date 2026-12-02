#!/usr/bin/env python
"""Rebuild Nepco's own CSTNET split (their E1 release) from the raw CSTNET-TLS 1.3 pcaps.

CSTNET-120: Nepco's released test set (4,637 flows) is 10% of the 46,372 raw pcaps, encoded as up to 32
packets x 96 bytes (their "96-byte variant"). CSTNET-20: the first 20 classes in name order
(models/data/CSTNET-20 links to them), 32 packets x 128 bytes; pass --packet-bytes 128. This script
  1. encodes every raw pcap that way (prep_sugar_tsv.encode),
  2. matches Nepco's released test rows to pcaps by content,
  3. replays Nepco's split for each candidate seed (generate_finetune_dataset.py: per class, sorted paths
     shuffled by random.seed(seed) + random.sample; then StratifiedShuffleSplit 8:1:1 with random_state
     41 and 42) and keeps a seed whose test set equals Nepco's,
  4. writes train/valid/test TSVs for that split.
If no seed reproduces their test set, the test set is the pcaps matched to their rows and the rest is split
8:1 (stratified, random_state 42); the script says which happened.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from pathlib import Path
import random

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from prep_sugar_tsv import encode, write_tsv

HERE = Path(__file__).resolve().parent
csv.field_size_limit(1 << 30)


def nepco_split(paths_by_class, encoded, seed):
    """Nepco's ordering and 8:1:1 split; returns (train, valid, test) lists of (label, path)."""
    rows = []
    for label, files in enumerate(paths_by_class):
        random.seed(seed)
        rows += [(label, p) for p in random.sample(files, len(files)) if encoded[p] is not None]
    y = np.array([label for label, _ in rows])
    train, rest = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=41).split(np.ones((len(y), 1)), y))
    test, valid = next(StratifiedShuffleSplit(1, test_size=0.5, random_state=42).split(np.ones((len(rest), 1)), y[rest]))
    return [rows[i] for i in train], [rows[i] for i in rest[valid]], [rows[i] for i in rest[test]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pcaps', type=Path, default=HERE.parent / 'data/CSTNET-TLS-1.3/pcaps/raw')
    parser.add_argument('--nepco-test', type=Path, required=True, help="Nepco's released test_dataset.tsv")
    parser.add_argument('--packet-bytes', type=int, default=96, help='Bytes kept per packet (CSTNET-120: 96, CSTNET-20: 128)')
    parser.add_argument('--out', type=Path, default=HERE / 'data/nepco-cstnet120')
    parser.add_argument('--seeds', type=int, default=1000, help='Try seeds 0..N-1')
    parser.add_argument('--workers', type=int, default=64)
    args = parser.parse_args()

    classes = sorted(p.name for p in args.pcaps.iterdir() if p.is_dir())
    paths_by_class = [sorted(f'{args.pcaps}/{c}/{f.name}' for f in (args.pcaps / c).iterdir() if f.is_file())
                      for c in classes]
    paths = [p for files in paths_by_class for p in files]
    with ProcessPoolExecutor(args.workers) as pool:
        encoded = dict(zip(paths, pool.map(partial(encode, packets=32, packet_hex_chars=2 * args.packet_bytes), paths, chunksize=64)))
    print(f'{len(paths)} pcaps, {sum(v is None for v in encoded.values())} empty')

    theirs = list(csv.reader(open(args.nepco_test, encoding='utf-8'), delimiter='\t'))[1:]
    their_texts = Counter(text for _, text in theirs)
    by_text = {}
    for label, files in enumerate(paths_by_class):
        for p in files:
            if encoded[p] is not None:
                by_text.setdefault(encoded[p], []).append((label, p))
    matched = [by_text.get(text, []) for _, text in theirs]
    print(f'their test rows: {len(theirs)}; matched to a pcap: {sum(bool(m) for m in matched)}; '
          f'to more than one: {sum(len(m) > 1 for m in matched)}; '
          f'label agrees: {sum(any(str(l) == lab for l, _ in m) for (lab, _), m in zip(theirs, matched))}')

    best = (-1, None)
    for seed in range(args.seeds):
        train, valid, test = nepco_split(paths_by_class, encoded, seed)
        overlap = sum((Counter(encoded[p] for _, p in test) & their_texts).values())
        best = max(best, (overlap, seed))
        if overlap == len(theirs) == len(test):
            print(f'seed {seed} reproduces their test set exactly')
            break
    else:
        print(f'no seed in 0..{args.seeds - 1} reproduces their test set; best: seed {best[1]} '
              f'with {best[0]}/{len(theirs)} rows. Using matched pcaps as test, rest split 8:1.')
        test_paths = {p for m in matched for _, p in m[:1]}
        rest = [(l, p) for l, files in enumerate(paths_by_class) for p in files
                if p not in test_paths and encoded[p] is not None]
        y = np.array([l for l, _ in rest])
        tr, va = next(StratifiedShuffleSplit(1, test_size=1 / 9, random_state=42).split(np.ones((len(y), 1)), y))
        train, valid = [rest[i] for i in tr], [rest[i] for i in va]
        test = [m[0] for m in matched if m]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'classes.txt').write_text('\n'.join(classes) + '\n')
    for name, rows in (('train', train), ('valid', valid), ('test', test)):
        write_tsv(args.out / f'{name}_dataset.tsv', [(l, encoded[p]) for l, p in rows])
        print(f'{name}: {len(rows)} flows')


if __name__ == '__main__':
    main()
