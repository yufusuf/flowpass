#!/usr/bin/env python
"""Write SUGAR's flow-level splits as Nepco fine-tuning TSVs.

Input: SUGAR's one-pcap-per-flow tree <root>/<dataset>/{test, train_val_split_{0,1,2}/{train,val}}/<class>/,
the same splits train_sugar_flow.py scores trees on. Nepco's own split (random 8:1:1) is not used.

Encoding follows Nepco's get_feature_packet (scripts/1_input_data_processing/generate_finetune_dataset.py):
first 5 packets, MACs, IPv4 addresses and TCP ports zeroed, first 128 bytes (256 hex chars) of each packet,
4-hex-char tokens, packets joined into one sequence. Checksums are left as captured, as Nepco does. Two
differences, both to match what Nepco's BF3 receiver sees on the wire:
  - raw-IP packets (ISCX's VPN captures, link type 228) get a zeroed Ethernet header, so every flow has
    the same framing; otherwise the presence of an Ethernet header gives away the capture setup per class
  - UDP ports are zeroed too, as Nepco's receiver does (its training script only zeroes TCP ports)
Nepco's script also imports only scapy.utils, so scapy never loads its protocol layers, reads every packet
as Raw and zeroes nothing; importing scapy.all here avoids that.

Output per dataset:
  <out>/<dataset>/classes.txt                 one class name per line; line number = label
  <out>/<dataset>/test_dataset.tsv            shared test set
  <out>/<dataset>/split<i>/train_dataset.tsv  SUGAR's balanced train part of split i
  <out>/<dataset>/split<i>/valid_dataset.tsv  SUGAR's val part of split i
Empty pcaps are dropped and counted.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

from scapy.all import IP, TCP, UDP, Ether, PcapReader, conf

HERE = Path(__file__).resolve().parent
SPLITS = 3
PACKETS = 5
PACKET_HEX_CHARS = 256
TOKEN_NIBBLES = 4
ZERO_MAC = '00:00:00:00:00:00'


def encode(path, packets=PACKETS, packet_hex_chars=PACKET_HEX_CHARS):
    conf.verb = 0
    tokens = []
    with PcapReader(str(path)) as reader:
        for n, packet in enumerate(reader):
            if n == packets:
                break
            if Ether not in packet:
                packet = Ether() / packet
            packet[Ether].src = packet[Ether].dst = ZERO_MAC
            if IP in packet:
                packet[IP].src = packet[IP].dst = '0.0.0.0'
            for layer in (TCP, UDP):
                if layer in packet:
                    packet[layer].sport = packet[layer].dport = 0
            hex_string = bytes(packet).hex()[:packet_hex_chars]
            usable = len(hex_string) - len(hex_string) % TOKEN_NIBBLES
            tokens += [hex_string[i:i + TOKEN_NIBBLES] for i in range(0, usable, TOKEN_NIBBLES)]
    return ' '.join(tokens) or None


def list_parts(root):
    classes = sorted(p.name for p in (root / 'test').iterdir() if p.is_dir())
    parts = {'test': root / 'test'}
    for i in range(SPLITS):
        parts[f'split{i}/train'] = root / f'train_val_split_{i}' / 'train'
        parts[f'split{i}/valid'] = root / f'train_val_split_{i}' / 'val'
    listed = {}
    for name, folder in parts.items():
        found = sorted(p.name for p in folder.iterdir() if p.is_dir())
        if found != classes:
            raise ValueError(f'{folder}: classes differ from test')
        listed[name] = [(c, p) for c, cls in enumerate(classes) for p in sorted((folder / cls).glob('*.pcap'))]
    return classes, listed


def write_tsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['label', 'text_a'])
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=HERE.parent / 'data/sugar/flow-level-classification')
    parser.add_argument('--datasets', nargs='+', default=['vpn-app', 'tls'])
    parser.add_argument('--out', type=Path, default=HERE / 'data')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    for dataset in args.datasets:
        classes, listed = list_parts(args.root / dataset)
        paths = sorted({p for rows in listed.values() for _, p in rows})
        with ProcessPoolExecutor(args.workers) as pool:
            encoded = dict(zip(paths, pool.map(encode, paths, chunksize=64)))

        out = args.out / dataset
        out.mkdir(parents=True, exist_ok=True)
        (out / 'classes.txt').write_text('\n'.join(classes) + '\n')
        for name, rows in listed.items():
            kept = [(c, encoded[p]) for c, p in rows if encoded[p] is not None]
            write_tsv(out / ('test_dataset.tsv' if name == 'test' else f'{name}_dataset.tsv'), kept)
            print(f'{dataset} {name}: {len(kept)} flows written, {len(rows) - len(kept)} dropped')


if __name__ == '__main__':
    main()
