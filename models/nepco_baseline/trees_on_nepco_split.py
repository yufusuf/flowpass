#!/usr/bin/env python
"""Train our trees (tree_classifier/train.py) on Nepco's exact CSTNET train/valid/test split.

train.py's pcap mode splits 80/10/10 with its own seed. Here its split function is replaced by Nepco's
(prep_nepco_cstnet.nepco_split); --nepco-seed is the seed prep_nepco_cstnet.py found to reproduce Nepco's
released test set exactly (CSTNET-120: 10, CSTNET-20: 8). Features, model and everything else in train.py
are unchanged. All other arguments go to train.py as they are.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tree_classifier'))


def nepco_parts(root, labels, seed):
    """train.py's capture order (sorted classes, sorted *.pcap) -> Nepco's split as index arrays."""
    from prep_nepco_cstnet import nepco_split
    classes = sorted(p.name for p in root.iterdir() if p.is_dir() and any(p.glob('*.pcap')))
    order = {str(p): i for i, p in enumerate(p for c in classes for p in sorted((root / c).glob('*.pcap')))}
    paths_by_class = [sorted(f'{root}/{c}/{f.name}' for f in (root / c).iterdir() if f.is_file()) for c in classes]
    splits = nepco_split(paths_by_class, {p: True for files in paths_by_class for p in files}, seed)
    parts = {}
    for name, rows in zip(('train', 'valid', 'test'), splits):
        idx = np.array([order[p] for _, p in rows])
        if not np.array_equal(labels[idx], [label for label, _ in rows]):
            raise ValueError(f'{name}: Nepco labels differ from train.py labels')
        parts[name] = np.sort(idx)
    print('Nepco split: ' + ', '.join(f'{k} {len(v)}' for k, v in parts.items()), flush=True)
    return parts


if __name__ == '__main__':
    import features
    import train

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--nepco-seed', type=int, required=True)
    ours, rest = parser.parse_known_args()
    root = ours.dataset.resolve()
    features.split_captures = lambda labels, seed: nepco_parts(root, labels, ours.nepco_seed)
    train.SPLIT_SEED = f'Nepco split (seed {ours.nepco_seed})'
    sys.argv = [sys.argv[0], '--dataset', str(ours.dataset)] + rest
    train.main()
