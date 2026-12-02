#!/usr/bin/env python
"""Length-only trees on SUGAR's published flow-level splits (Zhao et al., SIGCOMM'25, Table 9).

SUGAR releases one pcap per flow under <root>/<dataset>/{test, train_val_split_{0,1,2}/{train,val}}/<class>/.
The test set is shared; each split's train part is class-balanced by undersampling to the minority class.
Two training modes, both scored on the same shared test set and averaged over the three splits:
  balanced - train/val exactly as published (SUGAR's own training data; the comparable row)
  full     - every distinct published train/val flow outside the split's val set (all labelled data SUGAR ships)
Flows are deduplicated by file content, so 'full' only adds flows the three balanced draws did not share.

Features on the first k TCP/UDP IPv4 packets (first sender negative); non-IPv4 frames and non-first fragments
are skipped. No timing, ports, addresses or payload.
  lengths      - features.sidechannel_features: k signed IPv4 total lengths plus 12 summaries (default)
  packet_bytes - features.packet_bytes_features: per packet length, IP TTL, TCP window, relative TCP ACK
                 (window and ACK are NaN for UDP)
  lengths_headers - lengths, plus raw header fields of each of the k packets: IP TOS, ID, flags (the 3-bit
                 reserved/DF/MF field), TTL; TCP seq, ack, data offset (4-bit field, 32-bit words), flags
                 (9 bits), window. As read off the wire: no relative or normalised values. TCP fields are NaN
                 for UDP. Addresses, ports, checksums, urgent pointer and payload stay out (as in NePCO's
                 byte model, which zeroes addresses and ports).
Trees: depth 6, at most 300 rounds (the deployed shape), budget chosen on val.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import time
from types import SimpleNamespace

import numpy as np

from features import SELECTED_FIELDS, atomic_json, make_splits, packet_bytes_features, sidechannel_features
from train import evaluate_test, fit_models

HERE = Path(__file__).resolve().parent
SPLITS = 3
# Offset of the IPv4 header for the link types seen in public captures.
LINK_OFFSET = {1: 14, 101: 0, 228: 0, 113: 16, 276: 20}
HEADER_FIELDS = ('ip_tos', 'ip_id', 'ip_flags', 'ip_ttl', 'tcp_seq', 'tcp_ack', 'tcp_doff', 'tcp_flags', 'tcp_window')
# Frames passed over before the k-th kept packet, by reason; short_tcp_header packets are kept with NaN TCP fields.
PARSE_ISSUES = ('non_ipv4', 'not_tcp_udp', 'ip_fragment', 'bad_ip_length', 'short_tcp_header')


def read_flow(path, k):
    """Signed IPv4 total lengths, packet_bytes features and raw header fields of the first k TCP/UDP packets,
    plus a content hash, the packet count and per-reason counts of passed-over frames."""
    from scapy.utils import RawPcapReader

    lengths = np.zeros(k, np.int32)
    # float64 holds 32-bit seq/ack exactly; XGBoost casts to float32 later.
    headers = np.full((k, len(HEADER_FIELDS)), np.nan)
    issues = np.zeros(len(PARSE_ISSUES), np.int64)
    packets = []
    first, n = None, 0
    with RawPcapReader(str(path)) as reader:
        for frame, meta in reader:
            offset = LINK_OFFSET[getattr(meta, 'linktype', None) or reader.linktype]
            if offset == 14:
                proto = struct.unpack_from('!H', frame, 12)[0]
                while proto in (0x8100, 0x88A8):
                    proto = struct.unpack_from('!H', frame, offset + 2)[0]
                    offset += 4
                if proto != 0x0800:
                    issues[0] += 1
                    continue
            if len(frame) < offset + 20 or frame[offset] >> 4 != 4:
                issues[0] += 1
                continue
            ihl = (frame[offset] & 15) * 4
            total, ip_id, frag = struct.unpack_from('!HHH', frame, offset + 2)
            if frame[offset + 9] not in (6, 17):
                issues[1] += 1
                continue
            if frag & 0x1FFF:
                issues[2] += 1
                continue
            # Total length 0 marks a TSO frame captured before segmentation; features.parse_packet drops it too.
            if total < ihl + 8 or len(frame) < offset + ihl + 4:
                issues[3] += 1
                continue
            sport, dport = struct.unpack_from('!HH', frame, offset + ihl)
            src = (frame[offset + 12:offset + 16], sport)
            first = first or src
            lengths[n] = -total if src == first else total
            headers[n, :4] = frame[offset + 1], ip_id, frag >> 13, frame[offset + 8]
            packet = {'ip_ttl': frame[offset + 8], 'seq': 0, 'ack': 0, 'tcp_flags': 0, 'tcp_window': np.nan}
            if frame[offset + 9] == 6 and len(frame) >= offset + ihl + 16:
                seq, ack, ctl, window = struct.unpack_from('!IIHH', frame, offset + ihl + 4)
                packet.update(seq=seq, ack=ack, tcp_flags=ctl & 0x1FF, tcp_window=window)
                headers[n, 4:] = seq, ack, ctl >> 12, ctl & 0x1FF, window
            elif frame[offset + 9] == 6:
                issues[4] += 1
            packets.append(packet)
            n += 1
            if n == k:
                break
    return (lengths, packet_bytes_features(packets, lengths, k=k), hashlib.sha1(Path(path).read_bytes()).hexdigest(),
            n, headers, issues)


def list_flows(root, classes):
    """{part: [(class index, path)]} for test and every split's train/val."""
    parts = {'test': root / 'test'}
    for i in range(SPLITS):
        for s in ('train', 'val'):
            parts[f'{s}{i}'] = root / f'train_val_split_{i}' / s
    out = {}
    for name, folder in parts.items():
        found = sorted(p.name for p in folder.iterdir() if p.is_dir())
        if found != classes:
            raise ValueError(f'{folder}: classes differ from test')
        out[name] = [(c, p) for c, cls in enumerate(classes) for p in sorted((folder / cls).glob('*.pcap'))]
    return out


def extract(root, classes, k, workers, cache):
    """Read every listed pcap once; returns per-part (labels, lengths, packet_bytes, hashes, packet counts)."""
    listed = list_flows(root, classes)
    paths = sorted({p for rows in listed.values() for _, p in rows})
    keys = ('lengths', 'selected', 'hashes', 'packets', 'headers', 'issues')
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if (saved['k'] == k and saved['paths'].tolist() == [str(p) for p in paths]
                    and set(keys) <= set(saved.files)):
                table = dict(zip(saved['paths'].tolist(), zip(*(saved[key] for key in keys))))
                return {name: _part(rows, table) for name, rows in listed.items()}
    print(f'EXTRACT first {k} packets of {len(paths)} flow pcaps', flush=True)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(read_flow, paths, [k] * len(paths), chunksize=256))
    columns = [np.asarray(v) for v in zip(*rows)]
    np.savez_compressed(cache, k=k, paths=np.asarray([str(p) for p in paths]), **dict(zip(keys, columns)))
    table = dict(zip([str(p) for p in paths], zip(*columns)))
    return {name: _part(rows, table) for name, rows in listed.items()}


def _part(rows, table):
    values = [table[str(p)] for _, p in rows]
    return {'y': np.asarray([c for c, _ in rows], np.int32), 'lengths': np.stack([v[0] for v in values]),
            'selected': np.stack([v[1] for v in values]), 'hash': np.asarray([v[2] for v in values]),
            'packets': np.asarray([v[3] for v in values]), 'headers': np.stack([v[4] for v in values]),
            'issues': np.stack([v[5] for v in values]),
            'source': np.asarray([str(p) for _, p in rows])}


def gain_by_field(model_path, names):
    """Share of total split gain (sum of loss_changes over split nodes, all trees) per field type."""
    trees = json.loads(Path(model_path).read_text())['learner']['gradient_booster']['model']['trees']
    gain = np.zeros(len(names))
    for tree in trees:
        split = np.asarray(tree['left_children']) != -1
        np.add.at(gain, np.asarray(tree['split_indices'])[split], np.asarray(tree['loss_changes'])[split])
    fields = [name.rsplit('_', 1)[0] for name in names]
    fields = [f if f in HEADER_FIELDS else 'length_stats' for f in fields]
    return {f: float(gain[[g == f for g in fields]].sum() / gain.sum()) for f in ('length_stats',) + HEADER_FIELDS}


def concat(*parts):
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def select(part, mask):
    return {key: value[mask] for key, value in part.items()}


def training_sets(data, i, mode):
    """Train/val parts for split i; 'full' pools every distinct published train/val flow outside val i."""
    val = data[f'val{i}']
    if mode == 'balanced':
        return data[f'train{i}'], val
    pool = concat(*(data[f'{s}{j}'] for j in range(SPLITS) for s in ('train', 'val')))
    _, first = np.unique(pool['hash'], return_index=True)
    pool = select(pool, np.isin(np.arange(len(pool['hash'])), first) & ~np.isin(pool['hash'], val['hash']))
    return pool, val


def run_split(args, dataset, classes, data, i, mode):
    train, val = training_sets(data, i, mode)
    test = data['test']
    leaked = int(np.isin(test['hash'], np.concatenate([train['hash'], val['hash']])).sum())
    if args.features in ('lengths', 'lengths_headers'):
        X, names = sidechannel_features(np.concatenate([train['lengths'], val['lengths'], test['lengths']]), k=args.k)
        if args.features == 'lengths_headers':
            headers = np.concatenate([train['headers'], val['headers'], test['headers']])
            # Field-major, like packet_bytes: ip_tos_0 .. ip_tos_{k-1}, ip_id_0, ...
            X = np.concatenate([X.astype(np.float64), headers.transpose(0, 2, 1).reshape(len(headers), -1)], axis=1)
            names = names + [f'{field}_{j}' for field in HEADER_FIELDS for j in range(args.k)]
    else:
        X = np.concatenate([train['selected'], val['selected'], test['selected']])
        names = [f'{field}_{j}' for field in SELECTED_FIELDS for j in range(args.k)]
    n_train, n_val = len(train['y']), len(val['y'])
    parts = {'train': np.arange(n_train), 'valid': np.arange(n_train, n_train + n_val),
             'test': np.arange(n_train + n_val, len(X))}
    y = np.concatenate([train['y'], val['y'], test['y']])
    sources = np.concatenate([train['source'], val['source'], test['source']])
    split = make_splits(X, y, names, sources, parts)
    out = args.out / dataset / mode / f'split{i}'
    out.mkdir(parents=True)
    schema = {'lengths': 'len_stats', 'packet_bytes': 'selected4', 'lengths_headers': 'len_stats_headers'}[args.features]
    manifest = {'feature_schema': schema, 'classes': classes, 'source_type': 'sugar_flow_pcap',
                'direction': 'first_sender_negative'}
    settings = SimpleNamespace(k=args.k, depth=args.depth, lrs=args.lrs, rounds=args.trees,
                               until_convergence=args.until_convergence, early_stopping_rounds=args.patience,
                               multi_strategy='multi_output_tree', device=args.device, out=out)
    rows = fit_models(settings, manifest, split)
    evaluate_test(settings, rows, len(classes), split['test'])
    best = sorted(rows, key=lambda r: (-r['valid']['macro_f1'], r['trees'], r['lr']))[0]
    result = {'dataset': dataset, 'mode': mode, 'split': i, 'model': best['tag'], 'trees': best['trees'],
              'sizes': {s: len(v) for s, v in parts.items()}, 'test_flows_in_train_or_val': leaked,
              'valid_macro_f1': best['valid']['macro_f1'], 'test_macro_f1': best['test']['macro_f1'],
              'test_accuracy': best['test']['accuracy']}
    if args.features == 'lengths_headers':
        result['gain_share'] = gain_by_field(best['model'], names)
    atomic_json(out / 'result.json', {'summary': result, 'models': rows})
    print(f'{dataset} {mode} split{i}: {best["tag"]}  test macro-F1 {100 * result["test_macro_f1"]:.1f}%  '
          f'accuracy {100 * result["test_accuracy"]:.1f}%  train {n_train}  leaked {leaked}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=HERE.parent / 'data/sugar/flow-level-classification')
    parser.add_argument('--datasets', nargs='+', default=['vpn-app', 'tls'])
    parser.add_argument('--modes', nargs='+', choices=('balanced', 'full'), default=['balanced', 'full'])
    parser.add_argument('--features', choices=('lengths', 'packet_bytes', 'lengths_headers'), default='lengths')
    parser.add_argument('--k', type=int, default=5, help='Packets per flow (default 5, as SUGAR Table 9)')
    parser.add_argument('--depth', type=int, default=6)
    parser.add_argument('--trees', nargs='+', type=int, default=[50, 100, 200, 300],
                        help='Tree budgets saved from one fit; validation macro-F1 picks among them')
    parser.add_argument('--lrs', nargs='+', type=float, default=[0.2])
    parser.add_argument('--until-convergence', action='store_true',
                        help='Ignore --trees; train until validation log-loss stops improving')
    parser.add_argument('--patience', type=int, default=50, help='Early-stopping patience in rounds (default 50)')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    args.out = (args.out or HERE.parent.parent / 'results' / 'model' / time.strftime(f'sugar_flow_{args.features}_k{args.k}_d{args.depth}{"_conv" if args.until_convergence else ""}_%Y%m%d_%H%M%S')).resolve()
    args.out.mkdir(parents=True, exist_ok=False)

    results, notes = [], []
    for dataset in args.datasets:
        root = args.root / dataset
        classes = sorted(p.name for p in (root / 'test').iterdir() if p.is_dir())
        data = extract(root, classes, args.k, args.workers, args.out / f'{dataset}_lengths.npz')
        short = int((data['test']['packets'] < args.k).sum())
        print(f'{dataset}: {len(classes)} classes, {len(data["test"]["y"])} test flows ({short} shorter than k)', flush=True)
        if args.features == 'lengths_headers':
            # Over distinct pcaps: the splits list many flows more than once.
            pool = concat(*data.values())
            _, first = np.unique(pool['source'], return_index=True)
            issues, headers, present = pool['issues'][first].sum(0), pool['headers'][first], pool['lengths'][first] != 0
            udp = int((present & np.isnan(headers[:, :, 4])).sum()) - int(issues[-1])
            seqack = headers[:, :, 4:6][~np.isnan(headers[:, :, 4:6])]
            inexact = int((seqack.astype(np.float32) != seqack).sum())
            notes += [f'{dataset}: {len(first)} distinct flow pcaps, {int(present.sum())} packets kept, {udp} of them UDP '
                      f'(TCP fields NaN). Frames passed over before the k-th packet: '
                      + ', '.join(f'{name} {int(count)}' for name, count in zip(PARSE_ISSUES, issues)) + '.',
                      f'{dataset}: {inexact} of {seqack.size} TCP seq/ack values ({100 * inexact / max(seqack.size, 1):.1f}%) '
                      'are not exact in float32, so XGBoost sees them rounded (to 2^(e-23) for values ≥ 2^24).']
            print('\n'.join(notes[-2:]), flush=True)
        for mode in args.modes:
            results += [run_split(args, dataset, classes, data, i, mode) for i in range(SPLITS)]

    budget = f'until convergence (patience {args.patience})' if args.until_convergence else f'at most {max(args.trees)} trees'
    lines = [f'{args.features} trees on SUGAR flow-level splits: first {args.k} packets, depth {args.depth}, {budget}. '
             f'Mean ± std over the {SPLITS} published splits; shared test set.', '',
             '| Dataset | Training | Train flows (mean) | Trees (mean) | Test flows | Test macro-F1 | Test accuracy |',
             '|---|---|---:|---:|---:|---:|---:|']
    for dataset in args.datasets:
        for mode in args.modes:
            rows = [r for r in results if r['dataset'] == dataset and r['mode'] == mode]
            f1, acc = (100 * np.asarray([r[key] for r in rows]) for key in ('test_macro_f1', 'test_accuracy'))
            lines.append(f"| {dataset} | {mode} | {np.mean([r['sizes']['train'] for r in rows]):.0f} | "
                         f"{np.mean([r['trees'] for r in rows]):.0f} | "
                         f"{rows[0]['sizes']['test']} | {f1.mean():.1f} ± {f1.std():.1f} | {acc.mean():.1f} ± {acc.std():.1f} |")
    leaked = sum(r['test_flows_in_train_or_val'] for r in results)
    lines += ['', f'Test flows whose pcap also appears in a training or validation set: {leaked} (summed over runs).']
    if args.features == 'lengths_headers':
        fields = ('length_stats',) + HEADER_FIELDS
        lines += ['', 'Share of total training gain per field type (selected model of each split):', '',
                  '| Dataset | Training | Split | Trees | ' + ' | '.join(fields) + ' |',
                  '|---|---|---:|---:|' + '---:|' * len(fields)]
        lines += [f"| {r['dataset']} | {r['mode']} | {r['split']} | {r['trees']} | "
                  + ' | '.join(f"{100 * r['gain_share'][f]:.1f}%" for f in fields) + ' |' for r in results]
        lines += [''] + notes
    atomic_json(args.out / 'result.json', {'features': args.features, 'k': args.k, 'depth': args.depth, 'trees': args.trees, 'results': results})
    (args.out / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'COMPLETE {args.out}')


if __name__ == '__main__':
    main()
