#!/usr/bin/env python3
"""Turn mawi_flow_stats.py histograms into a flow mix for tests/profiles/backbone.py.

Each class is a packets-per-flow range from the trace. Per class:
  weight    share of flows in that range
  c2s, s2c  one entry per direction (client -> server, server -> client):
    packets   that direction's share of the range's mean packets per flow
    ip_len    {IP length: % of packets}, one entry per size band (BANDS); the
              length is the band's mean, so bytes are kept. backbone.py mixes
              them over successive packets, so the ACK / full-packet mix is
              kept, but not its order inside a flow

Needs a JSON written with the per-direction histograms (mawi_flow_stats.py
after the --port change); use --port to define the server side.

backbone.py caps a class at 65536 packets per flow. Longer flows are emitted
as several 65536-packet flows with the same total packets, which adds a
negligible number of flows. Within a class every flow has the same packet
count per direction.

Prints, for each --nfps, the offered load and each class's flow lifetime and
gap between its packets as backbone.py will send them.
"""

import argparse
import json

# Lower edges of the classes; each runs to the next edge minus one.
EDGES = [1, 2, 4, 7, 12, 17, 33, 129, 1025, 16385]
MAX_PACKETS = 65536
ETH = 14
DIRS = ("c2s", "s2c")
# IP-length bands, inclusive: ACKs, small, ..., full-size packets.
BANDS = [(0, 80), (81, 200), (201, 400), (401, 800), (801, 1200), (1201, 1399), (1400, 1500)]


def label(lo, hi):
    return f"{lo}" if lo == hi else (f"{lo}+" if hi is None else f"{lo}-{hi}")


def bands(hist):
    """{band mean IP length: % of packets} for the bands that occur."""
    total = sum(hist.values())
    out = {}
    for lo, hi in BANDS:
        inb = {s: c for s, c in hist.items() if lo <= s <= hi}
        n = sum(inb.values())
        if n:
            out[round(sum(s * c for s, c in inb.items()) / n)] = 100 * n / total
    return out


def frame(ip_len):
    return max(60, ip_len + ETH)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json", help="output of mawi_flow_stats.py --json / --json-clean")
    p.add_argument("-o", "--output", required=True, help="workload YAML to write")
    p.add_argument("--lanes", type=int, default=16, help="concurrent flows per stream")
    p.add_argument("--tx-cores", type=int, default=1, help="for the printed timing only")
    p.add_argument("--duration", type=float, default=35, help="duration + warmup, for the tuple check")
    p.add_argument("--nfps", type=float, nargs="+", default=[2033, 10000, 100000],
                   help="new flows/s to print timing for")
    args = p.parse_args()

    d = json.load(open(args.json))
    ppf = {int(k): v for k, v in d["packets_per_flow"].items()}
    by = {name: {int(n): {int(s): c for s, c in h.items()}
                 for n, h in d[f"ip_len_by_packets_per_flow_{name}"].items()}
          for name in DIRS}
    flows_total = sum(ppf.values())

    classes = []
    for i, lo in enumerate(EDGES):
        hi = EDGES[i + 1] - 1 if i + 1 < len(EDGES) else None
        ns = [n for n in ppf if n >= lo and (hi is None or n <= hi)]
        flows = sum(ppf[n] for n in ns)
        if not flows:
            continue
        pkts = sum(n * ppf[n] for n in ns)
        mean_pkts = pkts / flows
        packets = min(max(1, round(mean_pkts)), MAX_PACKETS)
        # Flows above the cap: same packets, carried by more, capped flows.
        weight = pkts / packets if mean_pkts > MAX_PACKETS else flows
        c = dict(name=f"p{label(lo, hi)}", weight=weight / flows_total * 100)
        hists = {}
        for name in DIRS:
            h = {}
            for n in ns:
                for s, k in by[name].get(n, {}).items():
                    h[s] = h.get(s, 0) + k
            hists[name] = h
        share = sum(hists["c2s"].values()) / pkts
        counts = {"c2s": round(packets * share)}
        counts["s2c"] = packets - counts["c2s"]
        for name in DIRS:
            if counts[name]:
                c[name] = dict(packets=counts[name], ip_len=bands(hists[name]))
        classes.append(c)

    with open(args.output, "w") as f:
        f.write(f"# Flow mix derived from MAWI {d.get('duration_s', 0):.0f} s trace "
                f"({d.get('subset')} flows, port {d.get('port') or 'any'}) by "
                f"models/data/mawi/mawi_workload.py; scans excluded.\n"
                "# Weights are % of NEW FLOWS. Per direction: packets per flow, and\n"
                "# {IP length: % of packets} per size band (frames are +14, min 60).\n"
                f"lanes: {args.lanes}\nclasses:\n")
        for c in classes:
            f.write(f"  - name: {c['name']}\n    weight: {c['weight']:.6g}\n")
            for name in DIRS:
                if name in c:
                    lens = ", ".join(f"{s}: {v:.3g}" for s, v in c[name]["ip_len"].items())
                    f.write(f"    {name}: {{packets: {c[name]['packets']}, ip_len: {{{lens}}}}}\n")

    def dir_wire(c, name):
        """Wire bytes per flow in one direction, incl. FCS, preamble and gap."""
        if name not in c:
            return 0
        mix = c[name]["ip_len"]
        return c[name]["packets"] * (sum(frame(s) * v for s, v in mix.items()) / 100 + 24)

    def flow_pkts(c):
        return sum(c[name]["packets"] for name in DIRS if name in c)

    tw = sum(c["weight"] for c in classes)
    mean_pkts = sum(c["weight"] * flow_pkts(c) for c in classes) / tw
    wire = sum(c["weight"] * (dir_wire(c, "c2s") + dir_wire(c, "s2c")) for c in classes) / tw
    print(f"wrote {args.output}: {len(classes)} classes")
    print(f"mean packets/flow {mean_pkts:.1f} (trace {d['flow_packets'] / d['flows']:.1f}), "
          f"mean wire bytes/packet {wire / mean_pkts:.0f}")
    print(f"{'class':>12} {'% flows':>9} {'c2s pkts':>9} {'s2c pkts':>9} "
          f"{'c2s frame':>10} {'s2c frame':>10} {'% packets':>10}")
    for c in classes:
        mf = {name: dir_wire(c, name) / c[name]["packets"] - 24 if name in c else 0
              for name in DIRS}
        print(f"{c['name']:>12} {c['weight']:9.4f} "
              f"{c.get('c2s', {}).get('packets', 0):9} {c.get('s2c', {}).get('packets', 0):9} "
              f"{mf['c2s']:10.0f} {mf['s2c']:10.0f} "
              f"{100 * c['weight'] * flow_pkts(c) / (tw * mean_pkts):10.2f}")

    streams = args.tx_cores
    for nfps in args.nfps:
        print(f"\nnfps {nfps:g}: {nfps * mean_pkts / 1e6:.3f} Mpps, "
              f"{nfps * wire * 8 / 1e9:.2f} Gbps on the wire")
        print(f"{'class':>12} {'flow life s':>12} {'gap ms':>9} {'tuples ok':>10}")
        for c in classes:
            fps = nfps * c["weight"] / tw / streams        # flows/s per stream
            life = args.lanes / fps                         # one generation of lanes
            gap = life / flow_pkts(c) * 1e3
            gens = fps * args.duration / args.lanes
            print(f"{c['name']:>12} {life:12.3g} {gap:9.3g} "
                  f"{'yes' if gens + 1 < 65536 - 1024 else 'NO':>10}")


if __name__ == "__main__":
    main()
