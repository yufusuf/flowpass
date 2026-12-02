#!/usr/bin/env python3
"""Plot the histograms written by mawi_flow_stats.py.

Writes PDF (for the paper) and PNG files:
  packets_per_flow   share of flows and of packets, by packets per flow
  packets_per_flow_cdf  cumulative share of flows and of packets
  packet_size        IP total length of all packets
  size_by_flow_length  packet size distribution for each flow-length group
and prints the counts behind them.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

FLOW_K = 12
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#222222", "#777777"
GREEN = "#1baf7a"
SEQ = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

# Flow-length groups for the histogram: 1..12 one by one, then doubling.
EDGES = list(range(1, FLOW_K + 2)) + [2 ** i + 1 for i in range(4, 21)]
# Coarser groups for the size heatmap rows.
ROWS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 12), (13, 32), (33, 128),
        (129, 1024), (1025, 10 ** 9)]


def style(width):
    plt.rcParams.update({
        "figure.figsize": (width, width * 0.62), "font.size": 8,
        "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
        "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300})


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def mark_k(ax, label=True, y=0.97):
    ax.axvline(FLOW_K, color=INK, lw=0.8, ls="--", zorder=1)
    if label:
        ax.text(FLOW_K * 1.08, y, f"{FLOW_K} packets\n(features complete)",
                transform=ax.get_xaxis_transform(), va="top", fontsize=6.5, color=INK)


def cdf(values, weights):
    """Sorted values and their cumulative % of the total weight."""
    order = np.argsort(values)
    v = np.asarray(values, dtype=float)[order]
    w = np.asarray(weights, dtype=float)[order]
    return v, np.cumsum(w) / w.sum() * 100


def trace_vs_workload(d, workload, out, width, handshake=0):
    """Paper figure: cumulative share of flows and of packets by flow length,
    for the trace (solid) and the TRex flow mix built from it (dashed; the
    caption says which is which). The dots on the K line mark the flows that
    end before K packets."""
    import yaml

    classes = yaml.safe_load(open(workload))["classes"]
    fig, ax = plt.subplots(figsize=(width, width * 0.55))

    ppf = {int(k): v for k, v in d["packets_per_flow"].items()}
    k = np.array(sorted(ppf))
    nf = np.array([ppf[x] for x in k], dtype=float)
    # Each workload class sends the same packet count in every flow.
    wk = [c["c2s"]["packets"] + c["s2c"]["packets"] for c in classes]
    ww = [c["weight"] for c in classes]
    # With a handshake in front, the 12th counted packet is packet FLOW_K + handshake.
    cut = FLOW_K + handshake
    short = k < cut
    share = {}
    for weights, wweights, color, lab in ((nf, ww, BLUE, "flows"),
                                          (nf * k, np.multiply(ww, wk), ORANGE, "packets")):
        ax.step(*cdf(k, weights), where="post", color=color, lw=1.4)
        ax.step(*cdf(wk, wweights), where="post", color=color, lw=1.2, ls="--")
        share[lab] = weights[short].sum() / weights.sum() * 100
        ax.plot(cut, share[lab], "o", color=color, ms=4, zorder=3)
    ax.set_xscale("log")
    ax.set_ylim(0, 100)
    ax.set_xlabel("Packets per flow")
    ax.set_ylabel("Cumulative %")
    ax.axvline(cut, color=MUTED, lw=0.8, ls=":", zorder=1)
    # Curve labels.
    ax.text(1.5e5, 95, "flows", color=BLUE, fontsize=7, va="top")
    ax.text(2.5e5, 52, "packets", color=ORANGE, fontsize=7, va="center")
    # Without a handshake, label the K line and give its numbers in the empty
    # middle of the plot. With one, the line is left bare (the paper text gives
    # the numbers).
    if not handshake:
        ax.text(cut * 0.92, 97, f"K={FLOW_K}", ha="right", va="top", fontsize=6.5, color=MUTED)
        tx = 130
        ax.text(tx, 76, "Flows shorter than K:", color=MUTED, fontsize=6.5, va="center")
        ax.text(tx, 66, f"{share['flows']:.0f}% of flows", color=BLUE, fontsize=6.5, va="center")
        ax.text(tx, 56, f"{share['packets']:.1f}% of packets", color=ORANGE, fontsize=6.5,
                va="center")
        ax.annotate("", (cut * 1.1, 8), xytext=(tx * 0.9, 56),
                    arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.6))
    fig.tight_layout()
    save(fig, out, "trace_vs_workload")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json", help="output of mawi_flow_stats.py --json")
    p.add_argument("--out", default=None, help="output directory (default: <json stem>_plots)")
    p.add_argument("--width", type=float, default=3.5, help="figure width in inches")
    p.add_argument("--workload", help="flow mix from mawi_workload.py; adds trace_vs_workload")
    p.add_argument("--handshake", type=int, default=0,
                   help="packets before the first counted one (5 in the TRex handshake)")
    args = p.parse_args()

    d = json.load(open(args.json))
    out = Path(args.out or Path(args.json).with_suffix("").as_posix() + "_plots")
    out.mkdir(parents=True, exist_ok=True)
    style(args.width)
    if args.workload:
        trace_vs_workload(d, args.workload, out, args.width, args.handshake)

    ppf = {int(k): v for k, v in d["packets_per_flow"].items()}
    k = np.array(sorted(ppf))
    nf = np.array([ppf[x] for x in k], dtype=float)
    npk = nf * k
    flows, pkts = nf.sum(), npk.sum()

    # --- packets per flow: share of flows and share of packets -------------
    lo = np.array(EDGES[:-1])
    hi = np.array(EDGES[1:])
    keep = lo <= k.max()
    lo, hi = lo[keep], hi[keep]
    idx = np.searchsorted(hi, k, side="right")
    f_bin = np.bincount(idx, weights=nf, minlength=len(lo))[:len(lo)] / flows * 100
    p_bin = np.bincount(idx, weights=npk, minlength=len(lo))[:len(lo)] / pkts * 100

    fig, (a1, a2) = plt.subplots(2, 1, sharex=True,
                                 figsize=(args.width, args.width * 0.9))
    for ax, y, c, lab in ((a1, f_bin, BLUE, "% of flows"), (a2, p_bin, ORANGE, "% of packets")):
        # Bars span [lo, hi) on a log axis, with a small gap between them.
        ax.bar(lo * 1.03, y, width=hi * 0.97 - lo * 1.03, align="edge", color=c, lw=0)
        ax.set_ylabel(lab)
        mark_k(ax, label=ax is a1)
    a1.set_xscale("log")
    a2.set_xlabel("packets per flow")
    a1.annotate(f"{f_bin[0]:.0f}%", (2.0, f_bin[0]), xytext=(2, -2),
                textcoords="offset points", fontsize=6.5, color=INK, va="top")
    fig.align_ylabels()
    save(fig, out, "packets_per_flow")

    # --- cumulative shares ---------------------------------------------------
    fig, ax = plt.subplots()
    ax.step(k, np.cumsum(nf) / flows * 100, where="post", color=BLUE, lw=1.4, label="flows")
    ax.step(k, np.cumsum(npk) / pkts * 100, where="post", color=ORANGE, lw=1.4, label="packets")
    ax.set_xscale("log")
    ax.set_ylim(0, 100)
    ax.set_xlabel("packets per flow")
    ax.set_ylabel("cumulative %")
    mark_k(ax, y=0.5)
    ax.legend(loc="lower right", frameon=False)
    save(fig, out, "packets_per_flow_cdf")

    # --- packet size ---------------------------------------------------------
    sizes = {int(s): c for s, c in d["ip_len"].items()}
    s = np.array(sorted(sizes))
    c = np.array([sizes[x] for x in s], dtype=float)
    bins = np.arange(0, 1500 + 20, 20)
    h, _ = np.histogram(s, bins=bins, weights=c)
    fig, ax = plt.subplots()
    ax.bar(bins[:-1], h / c.sum() * 100, width=18, align="edge", color=BLUE, lw=0)
    ax.set_yscale("log")
    ax.set_xlim(0, 1520)
    ax.set_xlabel("IP packet length (bytes, 20-byte bins)")
    ax.set_ylabel("% of packets (log)")
    save(fig, out, "packet_size")

    # --- packet size by flow length -----------------------------------------
    by = {int(n): {int(x): v for x, v in hh.items()}
          for n, hh in d["ip_len_by_packets_per_flow"].items()}
    cols = np.arange(0, 1500 + 100, 100)
    grid, labels, means, shares = [], [], [], []
    for rlo, rhi in ROWS:
        acc = {}
        for n, hh in by.items():
            if rlo <= n <= rhi:
                for x, v in hh.items():
                    acc[x] = acc.get(x, 0) + v
        if not acc:
            continue
        xs = np.array(list(acc))
        vs = np.array(list(acc.values()), dtype=float)
        row, _ = np.histogram(np.minimum(xs, 1500), bins=cols, weights=vs)
        grid.append(row / vs.sum() * 100)
        labels.append(str(rlo) if rlo == rhi else (f">{rlo - 1}" if rhi >= 10 ** 9
                                                    else f"{rlo}-{rhi}"))
        means.append((xs * vs).sum() / vs.sum())
        shares.append(vs.sum() / pkts * 100)
    grid = np.array(grid)
    fig, ax = plt.subplots(figsize=(args.width, args.width * 0.75))
    im = ax.imshow(grid, aspect="auto", cmap=SEQ, vmin=0, vmax=100, origin="lower",
                   extent=(0, 1500, -0.5, len(grid) - 0.5))
    ax.grid(False)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("IP packet length (bytes, 100-byte bins)")
    ax.set_ylabel("packets per flow")
    for i, (m, sh) in enumerate(zip(means, shares)):
        ax.text(1515, i, f"{m:.0f} B | {sh:.0f}%", va="center", fontsize=6, color=INK)
    ax.text(1515, len(grid) - 0.3, "mean | pkts", fontsize=6, color=MUTED)
    cb = fig.colorbar(im, ax=ax, pad=0.24, fraction=0.05)
    cb.set_label("% of the row's packets")
    cb.outline.set_visible(False)
    save(fig, out, "size_by_flow_length")

    # --- the numbers behind the plots ---------------------------------------
    print(f"trace {d['duration_s']:.0f} s, {d['packets']} packets, {d['tcp_packets']} IPv4/TCP "
          f"({100 * d['tcp_packets'] / d['packets']:.1f}%), {d['merged_split']} merged packets split")
    print(f"scan flows: {d['scan_flows']} ({d['scan_packets']} packets) excluded")
    print(f"other flows: {int(flows)} ({int(pkts)} packets), "
          f"{flows / d['duration_s']:.0f} new flows/s, {pkts / d['duration_s']:.0f} packets/s")
    print(f"1-packet flows: {ppf.get(1, 0)} ({100 * ppf.get(1, 0) / flows:.1f}% of flows): "
          + ", ".join(f"{a} {b}" for a, b in d["single_packet_kinds"].items()))
    ge = k >= FLOW_K
    print(f"flows with >= {FLOW_K} packets: {int(nf[ge].sum())} "
          f"({100 * nf[ge].sum() / flows:.1f}% of flows, {100 * npk[ge].sum() / pkts:.1f}% of packets)")
    for q in (0.5, 0.9, 0.99, 0.999):
        print(f"  packets per flow p{q * 100:g}: {k[np.searchsorted(np.cumsum(nf), q * flows)]}")
    print("packets per flow | % flows | % packets")
    for a, b, f_, p_ in zip(lo, hi, f_bin, p_bin):
        print(f"  {a if b - a == 1 else f'{a}-{b - 1}':>12} {f_:8.2f} {p_:9.2f}")
    print(f"plots: {out}")


if __name__ == "__main__":
    main()
