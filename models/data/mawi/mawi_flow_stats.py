#!/usr/bin/env python3
"""Packets-per-flow and packet-size histograms of the IPv4/TCP flows in a trace.

Flows are the canonical endpoint pair (both directions together), as in the
classifier. Packet size is the IP total length, so MAWI's 96-byte truncation
does not matter; add 14 bytes (+4 per VLAN tag) for the Ethernet frame.

The capture host merged consecutive segments into packets of up to ~23 KB.
Each one is split back into 1500-byte packets plus a remainder, keeping its
IP + TCP header on every piece.

A scan flow starts with a bare SYN, never carries payload, and has at most
3 packets (SYN retries, SYN/RST, SYN/SYN-ACK/RST). Scans are counted but
kept out of the histograms; every other flow, including 1-packet ones, stays.

--json-clean also writes histograms of "clean" flows only: flows that start
with a data-free SYN inside the capture, are seen in both directions, and
start at least --tail seconds before it ends. This drops capture artefacts
(flows cut by the window, one-way routing) and SYN floods carrying data.

--port keeps only flows with that port on either side (443 for TLS). The
side using it is the server, so packet sizes are also split client -> server
(c2s) and server -> client (s2c); without --port the first sender is the
client. MAWI strips payloads, so the port is the only sign of the protocol.
Flow duration is last packet minus first packet; --long sets the cutoff for
the "longer than" count, and flow_duration_ds in the JSON is a 0.1 s histogram.

--examples prints that many random non-scan flows as signed size sequences.

Standard library only. Prints a summary and writes exact histograms as JSON.
"""

import argparse
import json
import random
import struct
import subprocess
import sys
from array import array
from collections import Counter

MAGICS = {b"\xd4\xc3\xb2\xa1": ("<", 1e-6), b"\xa1\xb2\xc3\xd4": (">", 1e-6),
          b"\x4d\x3c\xb2\xa1": ("<", 1e-9), b"\xa1\xb2\x3c\x4d": (">", 1e-9)}
MTU = 1500


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pcap", help="classic pcap, optionally .gz (decompressed with pigz)")
    p.add_argument("--json", required=True, help="write histograms here")
    p.add_argument("--json-clean", help="also write histograms of clean flows only")
    p.add_argument("--tail", type=float, default=30,
                   help="clean flows must start this many seconds before the capture ends")
    p.add_argument("--seconds", type=float, default=0, help="stop after N trace seconds")
    p.add_argument("--port", type=int, default=0, help="keep only flows using this TCP port")
    p.add_argument("--long", type=float, default=5,
                   help="report flows lasting longer than this many seconds")
    p.add_argument("--examples", type=int, default=0,
                   help="print this many random flows as size sequences (+c2s, -s2c)")
    args = p.parse_args()

    if args.pcap.endswith(".gz"):
        proc = subprocess.Popen(["pigz", "-dc", args.pcap], stdout=subprocess.PIPE,
                                bufsize=1 << 20)
        f = proc.stdout
    else:
        f = open(args.pcap, "rb")
    ghdr = f.read(24)
    if ghdr[:4] not in MAGICS:
        sys.exit("not a classic pcap")
    endian, tick = MAGICS[ghdr[:4]]
    rec = struct.Struct(endian + "IIII")
    u16, u32 = struct.Struct(">H"), struct.Struct(">I")

    # key -> [packets, starts with bare SYN, carries payload]
    flows = {}
    pkt_key = array("q")
    pkt_len = array("H")
    pkt_c2s = array("b")
    total = tcp = kept = merged = 0
    t0 = ts = None

    while True:
        h = f.read(16)
        if len(h) < 16:
            break
        sec, frac, cap, _ = rec.unpack(h)
        fr = f.read(cap)
        if len(fr) < cap:
            break
        ts = sec + frac * tick
        if t0 is None:
            t0 = ts
        if args.seconds and ts - t0 > args.seconds:
            break
        total += 1

        off = 14
        proto = u16.unpack_from(fr, 12)[0] if cap >= 14 else 0
        while proto in (0x8100, 0x88A8) and cap >= off + 4:
            proto = u16.unpack_from(fr, off + 2)[0]
            off += 4
        if proto != 0x0800 or cap < off + 20 or fr[off] >> 4 != 4 or fr[off + 9] != 6:
            continue
        ihl = (fr[off] & 15) * 4
        if u16.unpack_from(fr, off + 6)[0] & 0x3FFF or ihl < 20 or cap < off + ihl + 14:
            continue
        iplen = u16.unpack_from(fr, off + 2)[0]
        sip, dip = u32.unpack_from(fr, off + 12)[0], u32.unpack_from(fr, off + 16)[0]
        sp, dp = u16.unpack_from(fr, off + ihl)[0], u16.unpack_from(fr, off + ihl + 2)[0]
        thl = (fr[off + ihl + 12] >> 4) * 4
        flags = fr[off + ihl + 13]
        payload = iplen - ihl - thl
        tcp += 1
        if args.port and args.port not in (sp, dp):
            continue
        kept += 1

        a, b = (sip << 16) | sp, (dip << 16) | dp
        key = hash((a, b) if a <= b else (b, a))

        if iplen > MTU and payload > 0:
            merged += 1
            seg = MTU - ihl - thl
            full, rest = divmod(payload, seg)
            pieces = [MTU] * full + ([rest + ihl + thl] if rest else [])
        else:
            pieces = [iplen]

        fwd = a <= b
        e = flows.get(key)
        if e is None:
            syn = (flags & 0x12) == 0x02
            # [packets, starts with bare SYN, carries payload, first ts,
            #  first sender's direction, directions seen, SYN carried data,
            #  last ts, FIN/RST seen, bare SYN seen after a FIN/RST]
            e = flows[key] = [0, syn, False, ts, fwd, 0, syn and payload > 0,
                              ts, False, False]
        elif e[8] and (flags & 0x12) == 0x02:
            e[9] = True
        e[7] = ts
        if flags & 0x05:
            e[8] = True
        e[0] += len(pieces)
        e[5] |= 1 if fwd == e[4] else 2
        if payload > 0:
            e[2] = True
        c2s = dp == args.port if args.port else fwd == e[4]
        for n in pieces:
            pkt_key.append(key)
            pkt_len.append(n)
            pkt_c2s.append(c2s)

    dur = (ts - t0) if ts is not None else 0
    late = ts - args.tail if ts is not None else 0

    def is_scan(e):
        return e[1] and not e[2] and e[0] <= 3

    def why_not_clean(e):
        """First reason a non-scan flow is not clean, or None."""
        if e[6]:
            return "SYN carrying data"
        if not e[1]:
            return "no SYN start (began before capture, or stray packets)"
        if e[5] != 3:
            return "one direction only"
        if e[3] > late:
            return f"started in the last {args.tail:g} s"
        return None

    ppf_scan = Counter()
    hist = {"all": Counter(), "clean": Counter()}
    dur_hist = {"all": Counter(), "clean": Counter()}  # 0.1 s bins
    long_flows = {"all": [0, 0], "clean": [0, 0]}     # [> --long s, of which port reuse suspected]
    single = Counter()         # 1-packet non-scan flows by kind
    dropped = Counter()        # non-scan flows left out of "clean", by reason
    dropped_short = Counter()  # ... of which under 12 packets
    for e in flows.values():
        if is_scan(e):
            ppf_scan[e[0]] += 1
            continue
        hist["all"][e[0]] += 1
        if e[0] == 1:
            single["SYN carrying data" if e[6] else
                   "data packet" if e[2] else "no payload"] += 1
        r = why_not_clean(e)
        d = e[7] - e[3]
        for k in ("all", "clean") if r is None else ("all",):
            dur_hist[k][int(d * 10)] += 1
            if d > args.long:
                long_flows[k][0] += 1
                long_flows[k][1] += e[9]
        if r is None:
            hist["clean"][e[0]] += 1
        else:
            dropped[r] += 1
            dropped_short[r] += e[0] < 12

    rng = random.Random(0)
    picks = [k for k, e in flows.items() if not is_scan(e)]
    examples = {k: [] for k in rng.sample(picks, min(args.examples, len(picks)))}
    del picks

    # Packet sizes, overall and keyed by the flow's length, per subset;
    # dir_* split the same by direction (index 1 = c2s, 0 = s2c).
    sizes = {k: Counter() for k in hist}
    sizes_by_ppf = {k: {} for k in hist}
    dir_sizes = {k: (Counter(), Counter()) for k in hist}
    dir_by_ppf = {k: ({}, {}) for k in hist}
    for key, n, c2s in zip(pkt_key, pkt_len, pkt_c2s):
        e = flows[key]
        if is_scan(e):
            continue
        if key in examples:
            examples[key].append(n if c2s else -n)
        subsets = ("all", "clean") if why_not_clean(e) is None else ("all",)
        for k in subsets:
            sizes[k][n] += 1
            sizes_by_ppf[k].setdefault(e[0], Counter())[n] += 1
            dir_sizes[k][c2s][n] += 1
            dir_by_ppf[k][c2s].setdefault(e[0], Counter())[n] += 1
    del pkt_key, pkt_len, pkt_c2s

    nscan = sum(ppf_scan.values())
    nscan_pkts = sum(k * v for k, v in ppf_scan.items())
    print(f"trace: {dur:.1f} s, {total} packets, {tcp} IPv4/TCP before splitting, "
          f"{merged} merged packets split")
    if args.port:
        print(f"port {args.port}: {kept} of {tcp} TCP packets "
              f"({100 * kept / max(tcp, 1):.1f}%) before splitting")
    print(f"scan flows: {nscan} ({nscan_pkts} packets), excluded")
    for k in hist:
        nf, npk = sum(hist[k].values()), sum(sizes[k].values())
        short = sum(v for n, v in hist[k].items() if n < 12)
        print(f"{k} flows: {nf} ({npk} packets), {nf / max(dur, 1e-9):.0f} new/s, "
              f"{100 * short / max(nf, 1):.1f}% under 12 packets, "
              f"{100 * hist[k][1] / max(nf, 1):.1f}% single-packet")
        for d, name in ((1, "c2s"), (0, "s2c")):
            h = dir_sizes[k][d]
            pk, by = sum(h.values()), sum(s * c for s, c in h.items())
            print(f"  {name}: {100 * pk / max(npk, 1):.1f}% of packets, "
                  f"mean IP length {by / max(pk, 1):.0f}, "
                  f"{100 * sum(c for s, c in h.items() if s <= 80) / max(pk, 1):.1f}% <= 80 B, "
                  f"{100 * sum(c for s, c in h.items() if s >= 1400) / max(pk, 1):.1f}% >= 1400 B")
        nl, reuse = long_flows[k]
        print(f"  longer than {args.long:g} s: {nl} flows ({100 * nl / max(nf, 1):.1f}%), "
              f"{reuse} of them saw a new SYN after FIN/RST (port reuse suspected)")
    print("left out of clean:")
    for r, c in dropped.most_common():
        print(f"  {r}: {c} flows, {100 * dropped_short[r] / c:.0f}% of them under 12 packets")
    if examples:
        print("example flows (IP lengths, + c2s, - s2c, first 40 packets):")
        for seq in sorted(examples.values(), key=len):
            more = f" ... ({len(seq)} packets)" if len(seq) > 40 else ""
            print(f"  {' '.join(map(str, seq[:40]))}{more}")

    def dump(path, k):
        with open(path, "w") as out:
            json.dump({"subset": k, "port": args.port, "duration_s": dur, "packets": total, "tcp_packets": tcp,
                       "merged_split": merged,
                       "scan_flows": nscan, "scan_packets": nscan_pkts,
                       "scan_packets_per_flow": {str(n): v for n, v in sorted(ppf_scan.items())},
                       "flows": sum(hist[k].values()), "flow_packets": sum(sizes[k].values()),
                       "single_packet_kinds": dict(single) if k == "all" else {},
                       "not_clean": dict(dropped) if k == "clean" else {},
                       "packets_per_flow": {str(n): v for n, v in sorted(hist[k].items())},
                       "flow_duration_ds": {str(n): v for n, v in sorted(dur_hist[k].items())},
                       "ip_len": {str(n): v for n, v in sorted(sizes[k].items())},
                       "ip_len_by_packets_per_flow":
                           {str(n): {str(s): c for s, c in sorted(h.items())}
                            for n, h in sorted(sizes_by_ppf[k].items())},
                       **{f"ip_len_{name}": {str(n): v for n, v in sorted(dir_sizes[k][d].items())}
                          for d, name in ((1, "c2s"), (0, "s2c"))},
                       **{f"ip_len_by_packets_per_flow_{name}":
                              {str(n): {str(s): c for s, c in sorted(h.items())}
                               for n, h in sorted(dir_by_ppf[k][d].items())}
                          for d, name in ((1, "c2s"), (0, "s2c"))}}, out)
        print(f"histograms ({k}): {path}")

    dump(args.json, "all")
    if args.json_clean:
        dump(args.json_clean, "clean")


if __name__ == "__main__":
    main()
