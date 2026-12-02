"""Interleaved synthetic TCP flows, with configurable flow-count proportions.

A class is either {packets, pkt_size} (one direction, one frame size) or has
c2s and/or s2c entries {packets, ip_len: {IP length: % of packets}}: client ->
server and server -> client packets of the same flows, sent by two streams
with mirrored tuples that start each generation together. Successive packets
of a stream cycle through SIZE_SLOTS lengths in those proportions, spread
evenly; frames are IP length + 14, at least 60.

With handshake: true in the workload (or in a class, which overrides the
workload's value), every flow also sends a TCP and TLS handshake: client SYN, ACK, Client Hello and server SYN-ACK, ACK, Server Hello
(HANDSHAKE). The Server Hello is the first of the class's s2c packets, so the
s2c data stream sends one packet fewer. Each direction's handshake comes from
its own stream, one generation ahead of the data streams, so a flow's
handshake is sent before its data; the server's stream runs one slot behind
the client's, so the SYN comes first and the Server Hello follows the Client
Hello. Handshake packets other than the Hellos have IP length 40 and, with no
TCP options, no payload.
"""

from pathlib import Path
import math
import random

import yaml

DEFAULT_WORKLOAD = Path(__file__).parents[1] / "backbone_workload.yaml"
DIRS = ("c2s", "s2c")
SIZE_SLOTS = 1009  # prime, so it never lines up with the lanes
SRC_BASE = 0x0A800000  # 10.128.0.0/9
PORT_FIRST = 1024
PORT_COUNT = 65536 - PORT_FIRST
# (TCP flags, IP length) per handshake packet, in order.
HANDSHAKE = {"c2s": ((0x02, 40), (0x10, 40), (0x18, 569)),   # SYN, ACK, Client Hello
             "s2c": ((0x12, 40), (0x10, 40), (0x10, 1500))}  # SYN-ACK, ACK, Server Hello
# Handshake bursts with gap_ms (see the module docstring).
# Burst rate. Fixed and high, so a burst's timing does not depend on how TRex
# counts its length: one packet gap is 6.7 us, ~3 ms over the ~460 bursts of
# the shortest class in a 55 s run. Bursts last lanes / HS_BURST_PPS (0.3-20 ms
# at 108k new flows/s).
HS_BURST_PPS = 150000
HS_STEP_S = 0.020    # from one packet type's burst to the next
HS_S2C_S = 0.010     # server bursts after the client's: SYN, SYN-ACK, ACK, ... 10 ms apart
HS_MARGIN_S = 0.010  # last burst's end to the generation's first data packet
IDLE_TIMEOUT_S = 0.100  # the classifier's flow idle timeout


def load_workload(path=None):
    with open(path or DEFAULT_WORKLOAD) as f:
        cfg = yaml.safe_load(f)
    classes = cfg["classes"]
    if not classes:
        raise ValueError("workload must contain at least one class")
    for c in classes:
        if not math.isfinite(c["weight"]) or c["weight"] <= 0:
            raise ValueError("class weights must be finite and positive")
        if "packets" in c:
            if not isinstance(c["pkt_size"], int) or not 60 <= c["pkt_size"] <= 1514:
                raise ValueError("class pkt_size must be in [60, 1514], excluding FCS")
            # Pad to pkt_size; ip_len only sets the frame size here.
            c["c2s"] = {"packets": c["packets"], "ip_len": {c["pkt_size"] - 14: 100}}
        if not any(d in c for d in DIRS):
            raise ValueError("class needs packets/pkt_size or c2s/s2c")
        for d in DIRS:
            if d not in c:
                continue
            n, mix = c[d]["packets"], c[d]["ip_len"]
            if not isinstance(n, int) or not 1 <= n <= 65536:
                raise ValueError("class packets must be in [1, 65536]")
            if not mix or not all(isinstance(s, int) and 40 <= s <= 1500 and v > 0
                                  for s, v in mix.items()):
                raise ValueError("ip_len must map IP lengths in [40, 1500] to positive %")
            c[d]["ip_lens"] = spread(mix)
    if not isinstance(cfg["lanes"], int) or cfg["lanes"] < 2:
        raise ValueError("lanes must be an integer >= 2")
    for c in classes:
        c["handshake"] = bool(c.get("handshake", cfg.get("handshake", False)))
        if c["handshake"] and not (all(d in c for d in DIRS) and c["s2c"]["packets"] >= 2):
            raise ValueError(f"class {c['name']}: handshake needs c2s and s2c, s2c packets >= 2")
        if c["handshake"] and "gap_ms" in cfg and \
                cfg["gap_ms"] / 1e3 + HS_MARGIN_S >= IDLE_TIMEOUT_S:
            raise ValueError("handshake with gap_ms needs gap_ms + HS_MARGIN_S below the idle timeout")
    return cfg


def frame(ip_len):
    return max(60, ip_len + 14)


def spread(mix):
    """SIZE_SLOTS lengths in the proportions of mix, each length evenly spaced."""
    if len(mix) == 1:
        return list(mix)
    total = sum(mix.values())
    exact = {s: v / total * SIZE_SLOTS for s, v in mix.items()}
    slots = {s: int(x) for s, x in exact.items()}
    # Largest remainders take the slots left over.
    for s in sorted(exact, key=lambda s: exact[s] - slots[s], reverse=True)[
            :SIZE_SLOTS - sum(slots.values())]:
        slots[s] += 1
    return [s for _, s in sorted(((i + 0.5) / k, s) for s, k in slots.items()
                                 for i in range(k))]


def stream_lanes(cfg, tx_cores):
    return max(2, round(cfg["lanes"] / tx_cores))


def class_lanes(cfg, c, nfps, tx_cores):
    """Concurrent flows of one class per stream.

    With gap_ms and max_life_s in the workload, a class's flows last
    gap_ms * packets of the busier direction, capped at max_life_s, which sets
    how many flows are active at once. Keep gap_ms below the classifier's idle
    timeout (100 ms). Without them, every class uses the workload's lanes.
    """
    if "gap_ms" not in cfg:
        return stream_lanes(cfg, tx_cores)
    total_weight = sum(x["weight"] for x in cfg["classes"])
    fps = nfps * c["weight"] / total_weight / tx_cores
    # Busier direction: gap_ms then bounds the gap between a flow's packets.
    # Data packets only: with a handshake the Server Hello is sent apart.
    n = max(c[d]["packets"] - (c["handshake"] and d == "s2c") for d in DIRS if d in c)
    life = min(cfg["gap_ms"] / 1e3 * n, cfg["max_life_s"])
    return max(2, round(fps * life))


def describe(nfps, tx_cores, duration, warmup, workload=None):
    cfg = load_workload(workload)
    if not math.isfinite(nfps) or nfps <= 0 or tx_cores < 1:
        raise ValueError("nfps and tx_cores must be positive")
    if duration <= 0 or warmup < 0:
        raise ValueError("duration must be positive and warmup nonnegative")
    per_class = [class_lanes(cfg, c, nfps, tx_cores) for c in cfg["classes"]]
    if tx_cores * sum(per_class) > 1 << 23:
        raise ValueError("lane addresses exceed the 10.128.0.0/9 range")
    total_weight = sum(c["weight"] for c in cfg["classes"])
    # (weight, data packets, mean wire bytes per data packet) per direction.
    dirs = [(c["weight"], c[d]["packets"] - (c["handshake"] and d == "s2c"),
             sum(map(frame, c[d]["ip_lens"])) / len(c[d]["ip_lens"]) + 24)
            for c in cfg["classes"] for d in DIRS if d in c]
    hs_weight = sum(c["weight"] for c in cfg["classes"] if c["handshake"]) / total_weight
    hs_packets = hs_weight * sum(len(v) for v in HANDSHAKE.values())
    hs_bytes = hs_weight * sum(frame(n) + 24 for v in HANDSHAKE.values() for _, n in v)
    mean_packets = sum(w * n for w, n, _ in dirs) / total_weight + hs_packets
    wire_bytes = sum(w * n * b for w, n, b in dirs) / total_weight + hs_bytes
    for c, lanes in zip(cfg["classes"], per_class):
        # Each stream owns lanes distinct IPs and advances the source port
        # after a whole generation. Refuse a run that would reuse a tuple.
        generations = nfps * c["weight"] / total_weight * (duration + warmup) / (
            tx_cores * lanes)
        # Handshake streams run one generation ahead.
        if generations + 1 + c["handshake"] >= PORT_COUNT:
            raise ValueError("run would reuse flow tuples; increase lanes/cores or shorten it")
    return cfg, {"offered_nfps": nfps, "mean_packets_per_flow": mean_packets,
                 "offered_pps": nfps * mean_packets,
                 "offered_gbps_l1": nfps * wire_bytes * 8 / 1e9,
                 "concurrent_lanes": tx_cores * sum(per_class)}


def get_streams(nfps=10000, tx_cores=1, duration=30, warmup=0, workload=None,
                dst_ip="10.10.10.10", dst_port=80, src_mac=None, dst_mac=None,
                latency_pps=0, **kwargs):
    from trex_stl_lib.api import (STLStream, STLPktBuilder, STLTXCont, STLTXMultiBurst, STLVM,
                                  CTRexVmInsFixHwCs)
    from scapy.layers.l2 import Ether
    from scapy.layers.inet import IP, TCP

    if latency_pps:
        raise ValueError("backbone requires latency_pps=0 for unambiguous load accounting")
    cfg, _ = describe(nfps, tx_cores, duration, warmup, workload)
    total_weight = sum(c["weight"] for c in cfg["classes"])

    def make_stream(name, core, d, lo, lanes, n, pos, pps, lens, flags=None):
        """One direction's stream over lanes concurrent flows of n packets.

        pos is the stream's first slot, counted from slot 0 of epoch
        PORT_FIRST. Each packet steps lens (and flags) by one value.
        """
        epoch, start = PORT_FIRST + pos // (lanes * n), pos % (lanes * n)
        lane, packet = start % lanes, start // lanes
        # TRex starts a chained var one step before its init_value; the
        # first packet steps the head var (lane), which carries into the
        # next only when it wraps. So packet and epoch show init - 1 unless
        # the carry reaches them. Pick inits that make the first packet
        # (lane, packet, epoch). A value_list var starts at its entry 0.
        if lane != 0:
            packet_init, epoch_init = (packet + 1) % n, epoch + 1
        elif packet != 0:
            packet_init, epoch_init = packet, epoch + 1
        else:
            packet_init, epoch_init = 0, epoch
        if epoch_init > 65535:
            epoch_init = PORT_FIRST
        # The client is the lane address and the epoch port; s2c
        # writes them to the destination side of the same flow.
        client_ip, client_port = ("IP.src", "TCP.sport") if d == "c2s" else \
            ("IP.dst", "TCP.dport")
        vm = STLVM()
        # One packet from every concurrent lane, then the next packet
        # of each flow; only after packets rounds start new tuples.
        # A var with min == max never wraps, so with one packet per flow the
        # packet var would never carry and the port would repeat every
        # generation; then the lane carries straight into the epoch. The
        # inits above still hold (packet is 0).
        vm.var(name="lane", min_value=lo, max_value=lo + lanes - 1,
               init_value=lo + lane,
               size=4, op="inc", split_to_cores=False, next_var="packet" if n > 1 else "epoch")
        if n > 1:
            vm.var(name="packet", min_value=0, max_value=n - 1,
                   init_value=packet_init,
                   size=2, op="inc", split_to_cores=False, next_var="epoch")
        vm.var(name="epoch", min_value=PORT_FIRST, max_value=65535, init_value=epoch_init,
               size=2, op="inc", split_to_cores=False)
        vm.write(fv_name="lane", pkt_offset=client_ip)
        vm.write(fv_name="epoch", pkt_offset=client_port)
        if len(lens) > 1:
            # Outside the chain, so both step every packet, in lockstep.
            vm.var(name="frame", min_value=None, max_value=None, size=2, op="inc",
                   value_list=[frame(x) for x in lens], split_to_cores=False)
            vm.var(name="ip_len", min_value=None, max_value=None, size=2, op="inc",
                   value_list=lens, split_to_cores=False)
            vm.trim(fv_name="frame")
            vm.write(fv_name="ip_len", pkt_offset="IP.len")
        if flags is not None:
            vm.var(name="flags", min_value=None, max_value=None, size=1, op="inc",
                   value_list=flags, split_to_cores=False)
            # TCP flags byte: 5 bytes past the start of the 4-byte ACK field.
            vm.write(fv_name="flags", pkt_offset="TCP.ack", offset_fixup=5)
        vm.fix_chksum_hw(l3_offset="IP", l4_offset="TCP",
                         l4_type=CTRexVmInsFixHwCs.L4_TYPE_TCP)
        l3 = (IP(dst=dst_ip) / TCP(sport=PORT_FIRST, dport=dst_port, flags="A",
                                   window=65535)
              if d == "c2s" else
              IP(src=dst_ip) / TCP(sport=dst_port, dport=PORT_FIRST, flags="A",
                                   window=65535))
        pkt = (Ether(src=src_mac, dst=dst_mac) / l3 /
               (b"\0" * (max(map(frame, lens)) - 54)))
        return STLStream(name=name, core_id=core,
                         packet=STLPktBuilder(pkt=pkt, vm=vm),
                         mode=STLTXCont(pps=pps))

    def make_hs_burst(name, core, d, lo, lanes, epoch, flags, ip_len, isg_s, period_s, count):
        """One handshake packet type, one packet per flow per burst.

        Bursts of lanes packets at HS_BURST_PPS, every period_s from isg_s;
        burst i carries epoch + i. The lane var heads the chain and starts at
        its minimum, so its first step carries and epoch starts at init_value.
        """
        client_ip, client_port = ("IP.src", "TCP.sport") if d == "c2s" else \
            ("IP.dst", "TCP.dport")
        vm = STLVM()
        vm.var(name="lane", min_value=lo, max_value=lo + lanes - 1, init_value=lo,
               size=4, op="inc", split_to_cores=False, next_var="epoch")
        vm.var(name="epoch", min_value=PORT_FIRST, max_value=65535, init_value=epoch,
               size=2, op="inc", split_to_cores=False)
        vm.write(fv_name="lane", pkt_offset=client_ip)
        vm.write(fv_name="epoch", pkt_offset=client_port)
        vm.fix_chksum_hw(l3_offset="IP", l4_offset="TCP",
                         l4_type=CTRexVmInsFixHwCs.L4_TYPE_TCP)
        l3 = (IP(dst=dst_ip, len=ip_len) / TCP(sport=PORT_FIRST, dport=dst_port, flags=flags,
                                               window=65535)
              if d == "c2s" else
              IP(src=dst_ip, len=ip_len) / TCP(sport=dst_port, dport=PORT_FIRST, flags=flags,
                                               window=65535))
        pkt = Ether(src=src_mac, dst=dst_mac) / l3 / (b"\0" * (frame(ip_len) - 54))
        pps = HS_BURST_PPS
        # TRex starts the gap after the burst's last packet, (lanes - 1) / pps
        # after its first, so a burst repeats every (lanes - 1) / pps + ibg.
        # Leaving the last packet's slot out of ibg made the bursts creep one
        # packet earlier per generation (~3.6 ms/s for p7-11 at 108k), until
        # handshakes outlived the idle timeout.
        return STLStream(name=name, core_id=core, isg=isg_s * 1e6,
                         packet=STLPktBuilder(pkt=pkt, vm=vm),
                         mode=STLTXMultiBurst(pps=pps, pkts_per_burst=lanes,
                                              ibg=(period_s - (lanes - 1) / pps) * 1e6,
                                              count=count))

    streams = []
    next_src = SRC_BASE
    rng = random.Random(0)
    for c in cfg["classes"]:
        per_stream_fps = nfps * c["weight"] / total_weight / tx_cores
        lanes = class_lanes(cfg, c, nfps, tx_cores)
        for core in range(tx_cores):
            lo = next_src
            next_src += lanes
            # Fraction of a generation already sent at start. Shared by c2s
            # and s2c, which must stay at the same point of each generation.
            phase = rng.random()
            first_slot = {}
            for d in DIRS:
                if d not in c:
                    continue
                # With a handshake, the Server Hello is the first s2c packet.
                n = c[d]["packets"] - (c["handshake"] and d == "s2c")
                first_slot[d] = (int(phase * lanes * n), n)
                streams.append(make_stream(f"{c['name']}_{d}_{core}", core, d, lo, lanes, n,
                                           first_slot[d][0], per_stream_fps * n,
                                           c[d]["ip_lens"]))
            if c["handshake"] and "gap_ms" in cfg:
                period = lanes / per_stream_fps  # one generation
                lead = 2 * HS_STEP_S + HS_S2C_S + lanes / HS_BURST_PPS + HS_MARGIN_S
                # Generation k of the data streams (epoch PORT_FIRST + k)
                # starts when the earlier direction reaches slot k * lanes * n.

                def start(k):
                    return min((k * lanes * n - slot) / (per_stream_fps * n)
                               for slot, n in first_slot.values())
                k = 0
                while start(k) < lead:
                    k += 1
                count = int((duration + warmup) / period) + 2
                for d in DIRS:
                    # The server's bursts HS_S2C_S after the client's, well
                    # beyond TRex's timing jitter between streams.
                    offset = 0 if d == "c2s" else HS_S2C_S
                    for i, (flags, ip_len) in enumerate(HANDSHAKE[d]):
                        isg = start(k) - lead + i * HS_STEP_S + offset
                        streams.append(make_hs_burst(f"{c['name']}_{d}_hs{i}_{core}", core, d, lo,
                                                     lanes, PORT_FIRST + k, flags, ip_len, isg,
                                                     period, count))
            elif c["handshake"]:
                n = len(HANDSHAKE["c2s"])
                # One generation ahead of the data, and at least one slot
                # past the data streams' start, so a flow's last handshake
                # packet is sent before its first data packet.
                pos_c2s = lanes * n + int(phase * lanes * n) + 1
                for d, pos in (("c2s", pos_c2s), ("s2c", pos_c2s - 1)):
                    # Per-slot values, rotated so entry 0 is the first slot sent.
                    slot = [HANDSHAKE[d][((pos + j) % (lanes * n)) // lanes]
                            for j in range(lanes * n)]
                    streams.append(make_stream(f"{c['name']}_{d}_hs_{core}", core, d, lo,
                                               lanes, n, pos, per_stream_fps * n,
                                               [x[1] for x in slot], [x[0] for x in slot]))
    return streams


def register():
    return {"name": "backbone", "type": "stl", "get_streams": get_streams}
