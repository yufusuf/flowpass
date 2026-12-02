#!/usr/bin/env python3
"""Replay the CSTNET-TLS-1.3 test flows through the DPU classifier and check its verdicts.

Correctness only, not load: flows go out one after another, slowly.

build: takes the seed-0 test split exactly as train.py makes it and writes one pcap
       of each test flow's first 12 packets, plus a manifest.
       Packets keep their order and their IPv4 total length; payload is dropped
       (frames are headers only, padded to 60 bytes), since the DPU reads only the
       IP length field. Addresses are rewritten so each flow is unique and carries
       its own identity:
           first sender -> 10.<class>.<index >> 8>.<index & 255>
           peer         -> 11.0.0.1
       Ports stay as captured. 10.x < 11.x, so the DPU's flow key "lo" is always
       the first sender.
score: reads the classifier's --verdicts file, recomputes the offline features and
       XGBoost predictions, and compares them flow by flow.
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "models" / "tree_classifier"))
from features import parse_packet, sidechannel_features, split_captures  # noqa: E402

K = 12
SPLIT_SEED = 0  # train.py SPLIT_SEED
DATASET = ROOT / "models/data/CSTNET-TLS-1.3/pcaps/raw"
MODEL = ROOT / ("models/tree_classifier/models_log/paper_results/depths_fixed/d6/"
                "gbdt_len_stats_k12_d6_lr0.2_t300.json")
PEER_IP = 0x0B000001  # 11.0.0.1


def ip_str(ip):
    return ".".join(str((ip >> s) & 255) for s in (24, 16, 8, 0))


def ipv4_checksum(header):
    total = sum(struct.unpack(f"!{len(header) // 2}H", header))
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return ~total & 0xFFFF


def test_split(root):
    """Same class order, file order and split as features.prepare_captures."""
    classes = sorted(p.name for p in root.iterdir() if p.is_dir() and any(p.glob("*.pcap")))
    paths, labels = [], []
    for label, name in enumerate(classes):
        captures = sorted((root / name).glob("*.pcap"))
        paths.extend(captures)
        labels.extend([label] * len(captures))
    parts = split_captures(np.asarray(labels, np.int32), SPLIT_SEED)
    return classes, [(paths[i], labels[i]) for i in parts["test"]]


def flow_frames(path, label, index, src_mac, dst_mac):
    """First K packets of one capture, rewritten; same packet walk as read_capture."""
    from scapy.utils import RawPcapReader

    first_ip = (10 << 24) | (label << 16) | index
    frames, lengths, endpoints = [], [], None
    with RawPcapReader(str(path)) as reader:
        for frame, _ in reader:
            p = parse_packet(frame, reader.linktype)
            if p["ip_flags"] & 1:
                raise ValueError(f"{path}: fragmented IPv4 packet in raw prefix")
            pair = p["src"], p["dst"]
            if endpoints is None:
                endpoints = pair
            if pair not in (endpoints, endpoints[::-1]):
                raise ValueError(f"{path}: multiple TCP flows in raw prefix")
            forward = pair == endpoints
            # Skip any VLAN tags: parse_packet accepted them.
            offset = 14
            while struct.unpack_from("!H", frame, offset - 2)[0] in (0x8100, 0x88A8):
                offset += 4
            ihl = p["ip_header_len"]
            tcp_hlen = (frame[offset + ihl + 12] >> 4) * 4
            ip = bytearray(frame[offset:offset + ihl])
            tcp = frame[offset + ihl:offset + ihl + tcp_hlen]
            if len(tcp) < tcp_hlen:
                raise ValueError(f"{path}: TCP header truncated by the capture")
            src, dst = (first_ip, PEER_IP) if forward else (PEER_IP, first_ip)
            struct.pack_into("!II", ip, 12, src, dst)
            struct.pack_into("!H", ip, 10, 0)
            struct.pack_into("!H", ip, 10, ipv4_checksum(bytes(ip)))
            out = dst_mac + src_mac + b"\x08\x00" + bytes(ip) + tcp
            frames.append(out.ljust(60, b"\0"))
            lengths.append(p["ip_total_len"] * (-1 if forward else 1))
            if len(frames) == K:
                break
    if not frames:
        raise ValueError(f"{path}: empty capture")
    return frames, lengths


def write_pcap(path, packets):
    """packets: (time in ns, frame). Nanosecond pcap, Ethernet."""
    with open(path, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B23C4D, 2, 4, 0, 0, 65535, 1))
        for t, frame in packets:
            f.write(struct.pack("<IIII", t // 1_000_000_000, t % 1_000_000_000, len(frame), len(frame)))
            f.write(frame)


def mac_bytes(text):
    return bytes(int(x, 16) for x in text.split(":"))


def build(args):
    import yaml

    traffic = yaml.safe_load(open(HERE / "test_config.yaml"))["traffic"]
    src_mac, dst_mac = mac_bytes(traffic["src_mac"]), mac_bytes(traffic["dst_mac"])
    classes, flows = test_split(args.dataset)
    if len(flows) > 1 << 16 or len(classes) > 256:
        raise ValueError("flow index or class does not fit the address encoding")
    packets, manifest = [], []
    for index, (path, label) in enumerate(flows):
        frames, lengths = flow_frames(path, label, index, src_mac, dst_mac)
        start = index * args.flow_gap_us * 1000
        packets.extend((start + i * args.packet_gap_us * 1000, frame) for i, frame in enumerate(frames))
        manifest.append({"index": index, "label": label,
                         "source": str(path.relative_to(args.dataset)), "lengths": lengths})
    # Flows overlap in time once a flow lasts longer than the flow gap: write in
    # time order (stable, so equal stamps keep flow order).
    packets.sort(key=lambda p: p[0])
    write_pcap(args.out, packets)
    meta = {"dataset": str(args.dataset), "split_seed": SPLIT_SEED, "k": K, "classes": classes,
            "flow_gap_us": args.flow_gap_us, "packet_gap_us": args.packet_gap_us, "flows": manifest}
    manifest_path = args.out.with_suffix(".json")
    manifest_path.write_text(json.dumps(meta))
    short = sum(len(m["lengths"]) < K for m in manifest)
    print(f"{len(manifest)} test flows ({short} with fewer than {K} packets), {len(packets)} packets, "
          f"{packets[-1][0] / 1e9:.1f} s at speedup 1")
    print(f"pcap:     {args.out}")
    print(f"manifest: {manifest_path}")


def read_verdicts(path, n_features):
    """{flow index: (class in address, complete, class, features)}, and counts of lines skipped."""
    rows, stray, repeated, cut = {}, 0, 0, 0
    for line in open(path):
        parts = line.split()
        if len(parts) != 4 + n_features:
            cut += 1  # a line cut off when the file was not closed cleanly
            continue
        lo, hi = int(parts[0], 16), int(parts[1], 16)
        first_ip, peer_ip = lo >> 16, hi >> 16
        if first_ip >> 24 != 10 or peer_ip != PEER_IP:
            stray += 1
            continue
        index = first_ip & 0xFFFF
        if index in rows:
            repeated += 1
        x = np.asarray([float(v) for v in parts[4:4 + n_features]], np.float32)
        rows[index] = ((first_ip >> 16) & 255, int(parts[2]), int(parts[3]), x)
    return rows, stray, repeated, cut


def score(args):
    import xgboost as xgb

    meta = json.loads(args.manifest.read_text())
    flows = meta["flows"]
    lengths = np.zeros((len(flows), K), np.int64)
    for m in flows:
        lengths[m["index"], :len(m["lengths"])] = m["lengths"]
    labels = np.asarray([m["label"] for m in sorted(flows, key=lambda m: m["index"])])
    X, names = sidechannel_features(lengths, k=K)
    booster = xgb.Booster(model_file=str(args.model))
    booster.set_param({"device": "cpu"})
    offline = booster.predict(xgb.DMatrix(X, feature_names=names)).argmax(1)

    rows, stray, repeated, cut = read_verdicts(args.verdicts, X.shape[1])
    seen = np.asarray(sorted(rows))
    missing = len(flows) - len(seen)

    label_bad = [i for i in seen if rows[i][0] != labels[i]]
    feat_bad, pred_bad, incomplete_long = [], [], []
    for i in seen:
        _, complete, pred, x = rows[i]
        same = (x == X[i]) | (np.isnan(x) & np.isnan(X[i]))
        if not same.all():
            feat_bad.append(i)
        if pred != offline[i]:
            pred_bad.append(i)
        if not complete and len(flows[i]["lengths"]) == K:
            incomplete_long.append(i)

    dpu = np.asarray([rows[i][2] for i in seen])
    print(f"flows sent {len(flows)} | DPU verdicts {len(seen)} | missing {missing} | "
          f"seen twice {repeated} | not from the replay {stray} | cut-off lines {cut}")
    print(f"class in address wrong: {len(label_bad)}")
    print(f"12-packet flows the DPU closed early (idle timeout): {len(incomplete_long)}")
    print(f"features differ from offline: {len(feat_bad)} of {len(seen)}")
    print(f"prediction differs from offline: {len(pred_bad)} of {len(seen)}")
    print(f"accuracy on these flows: DPU {np.mean(dpu == labels[seen]):.4%}, "
          f"offline {np.mean(offline[seen] == labels[seen]):.4%} "
          f"(offline over all {len(flows)}: {np.mean(offline == labels):.4%})")
    for i in feat_bad[:args.show]:
        diff = np.flatnonzero(~((rows[i][3] == X[i]) | (np.isnan(rows[i][3]) & np.isnan(X[i]))))
        print(f"  features #{i} {flows[i]['source']} lengths {flows[i]['lengths']}")
        for j in diff:
            print(f"    {names[j]}: DPU {rows[i][3][j]!r} offline {X[i][j]!r}")
    for i in pred_bad[:args.show]:
        print(f"  prediction #{i} {flows[i]['source']}: DPU {rows[i][2]} offline {offline[i]} label {labels[i]}")
    if missing:
        absent = sorted(set(range(len(flows))) - set(seen.tolist()))[:args.show]
        for i in absent:
            print(f"  missing #{i} {ip_str((10 << 24) | (labels[i] << 16) | i)} {flows[i]['source']} "
                  f"lengths {flows[i]['lengths']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the test-flow pcap and its manifest")
    b.add_argument("--dataset", type=Path, default=DATASET)
    b.add_argument("--out", type=Path, required=True, help="pcap path; the manifest goes next to it as .json")
    b.add_argument("--flow-gap-us", type=int, default=1000, help="start of one flow to the next")
    b.add_argument("--packet-gap-us", type=int, default=10, help="between packets of a flow")
    s = sub.add_parser("score", help="compare the classifier's --verdicts file with the offline model")
    s.add_argument("--manifest", type=Path, required=True)
    s.add_argument("--verdicts", type=Path, required=True)
    s.add_argument("--model", type=Path, default=MODEL)
    s.add_argument("--show", type=int, default=5, help="examples printed per kind of mismatch")
    args = parser.parse_args()
    build(args) if args.cmd == "build" else score(args)


if __name__ == "__main__":
    main()
