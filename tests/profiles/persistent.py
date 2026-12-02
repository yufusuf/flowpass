"""Finite-lived TCP flows: keep sending beyond classification, then replace them.

Each flow sends num_pkts packets at flow_pps. Staggered cohorts recycle to NEW
source ports after those packets, sustaining NFPS and a bounded live population.
Each run sends from a /16 of 10.128.0.0/9 picked by start time, so consecutive
sweep steps never share tuples (a block repeats only after ~17 minutes).
"""
import math
import time

SRC_BASE = 0x0A800000
PORT_FIRST = 1024
MAX_STREAMS = 8000
SRC_BLOCK_SIZE = 1 << 16
SRC_BLOCKS = (1 << 23) // SRC_BLOCK_SIZE
# One value per process; run_test.py starts a new process for every sweep step.
SRC_BLOCK = int(time.time()) // 8 % SRC_BLOCKS


def describe(nfps, tx_cores, duration, warmup=5, pkt_size=512, flow_pps=100,
             num_pkts=100):
    if not all(math.isfinite(v) and v > 0 for v in (nfps, duration, flow_pps)):
        raise ValueError("nfps, duration and flow_pps must be finite and positive")
    if not math.isfinite(warmup) or warmup < 0:
        raise ValueError("warmup must be nonnegative")
    if not isinstance(tx_cores, int) or tx_cores < 1:
        raise ValueError("tx_cores must be a positive integer")
    if not isinstance(pkt_size, int) or not 60 <= pkt_size <= 1514:
        raise ValueError("pkt_size must be in [60, 1514], excluding FCS")
    if not isinstance(num_pkts, int) or not 12 <= num_pkts <= 65536:
        raise ValueError("num_pkts must be in [12, 65536]")
    per_cohort = nfps / flow_pps
    if not per_cohort.is_integer():
        raise ValueError("nfps/flow_pps must be an integer")
    per_cohort = int(per_cohort)
    if not 2 <= per_cohort <= SRC_BLOCK_SIZE:
        raise ValueError("need >=2 flows per cohort and addresses must fit in one /16 source block")
    src_first = SRC_BASE + SRC_BLOCK * SRC_BLOCK_SIZE
    if num_pkts > MAX_STREAMS or tx_cores > num_pkts:
        raise ValueError("num_pkts must be >= tx_cores and <= stream limit")
    lifetime = num_pkts / flow_pps
    if warmup < lifetime:
        raise ValueError("warmup must cover one flow lifetime (num_pkts/flow_pps)")
    ports_per_cohort = (65536 - PORT_FIRST) // num_pkts
    if (duration + warmup) / lifetime + 1 >= ports_per_cohort:
        raise ValueError("run would reuse flow tuples; shorten duration or reduce flow_pps")
    plan = []
    for cohort in range(num_pkts):
        # One stream per cohort, pinned round-robin across TX cores. Each stream
        # already represents many flows; replicating it per core is unnecessary.
        sport = PORT_FIRST + cohort * ports_per_cohort
        plan.append(dict(start_s=cohort / flow_pps, core=cohort % tx_cores,
                         src_first=src_first, count=per_cohort,
                         sport=sport, sport_last=sport + ports_per_cohort - 1))
    return plan, dict(offered_nfps=nfps, flow_pps=flow_pps,
                      mean_packets_per_flow=num_pkts, flow_lifetime_s=lifetime,
                      traffic_duration_s=duration + warmup, warmup_s=warmup,
                      pkt_size=pkt_size, src_block=SRC_BLOCK,
                      target_steady_flows=nfps * lifetime,
                      offered_pps=nfps * num_pkts,
                      offered_gbps_l1=nfps * num_pkts * (pkt_size + 24) * 8 / 1e9,
                      scheduled_streams=len(plan))


def offered_at(elapsed, stats):
    """Ideal schedule, independent of achieved TX; time is client-side approximate."""
    active_cohorts = min(max(math.floor(elapsed * stats["flow_pps"]) + 1, 0),
                         stats["mean_packets_per_flow"])
    transmitting = 0 <= elapsed < stats["traffic_duration_s"]
    target_pps = active_cohorts * stats["offered_nfps"] if transmitting else 0
    return dict(traffic_elapsed_s=elapsed,
                target_active_flows=(min(max(elapsed, 0), stats["flow_lifetime_s"]) *
                                     stats["offered_nfps"] if transmitting else 0),
                target_tx_pps=target_pps,
                target_tx_bps=target_pps * (stats["pkt_size"] + 4) * 8)


def get_streams(nfps=100000, tx_cores=1, duration=30, warmup=5, pkt_size=512,
                flow_pps=100, num_pkts=100, dst_ip="10.10.10.10", dst_port=80,
                src_mac=None, dst_mac=None, latency_pps=0, **kwargs):
    from trex_stl_lib.api import STLStream, STLPktBuilder, STLTXCont, STLVM, CTRexVmInsFixHwCs
    from scapy.layers.l2 import Ether
    from scapy.layers.inet import IP, TCP
    from ipaddress import IPv4Address

    if latency_pps:
        raise ValueError("persistent requires latency_pps=0 for unambiguous load accounting")
    plan, _ = describe(nfps, tx_cores, duration, warmup, pkt_size, flow_pps, num_pkts)
    streams = []
    for group in plan:
        vm = STLVM()
        vm.var(name="flow", min_value=group["src_first"],
               max_value=group["src_first"] + group["count"] - 1,
               size=4, op="inc", split_to_cores=False, next_var="packet")
        vm.var(name="packet", min_value=0, max_value=num_pkts - 1,
               size=2, op="inc", split_to_cores=False, next_var="epoch")
        vm.var(name="epoch", min_value=group["sport"], max_value=group["sport_last"],
               size=2, op="inc", split_to_cores=False)
        vm.write(fv_name="flow", pkt_offset="IP.src")
        vm.write(fv_name="epoch", pkt_offset="TCP.sport")
        vm.fix_chksum_hw(l3_offset="IP", l4_offset="TCP",
                        l4_type=CTRexVmInsFixHwCs.L4_TYPE_TCP)
        packet = (Ether(src=src_mac, dst=dst_mac) /
                  IP(src=str(IPv4Address(group["src_first"])), dst=dst_ip) /
                  TCP(sport=group["sport"], dport=dst_port, flags="A", window=65535) /
                  (b"\0" * (pkt_size - 54)))
        streams.append(STLStream(
            name=f"alive_{group['sport']}_{group['core']}", core_id=group["core"],
            isg=group["start_s"] * 1e6,
            packet=STLPktBuilder(pkt=packet, vm=vm),
            mode=STLTXCont(pps=group["count"] * flow_pps)))
    return streams


def register():
    return {"name": "persistent", "type": "stl", "get_streams": get_streams}
