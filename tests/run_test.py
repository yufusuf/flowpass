#!/usr/bin/env python3
"""Test runner for TRex traffic generation + stats collection."""

import argparse
import importlib
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from stats import StatsCollector, EthtoolStats

DEFAULT_CONFIG = Path(__file__).parent / "test_config.yaml"


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def run_pcap(args, collector):
    """Replay a pcap stored on the TRex server, with its own timing / speedup."""
    from trex_stl_lib.api import STLClient

    client = STLClient(server=args.trex_server)
    client.connect()
    client.acquire(force=True, sync_streams=False)
    client.reset()

    port = args.tx_port
    client.set_port_attr(ports=[port], promiscuous=True)
    client.set_service_mode(ports=[port], enabled=True)
    collector.add_trex(client, mode="stl")

    try:
        print(f"Replaying {args.pcap} at speedup {args.speedup:g}, limit {args.duration}s")
        client.clear_stats()
        # MACs come from the TRex port config, as with the synthetic profiles.
        client.push_remote(args.pcap, ports=[port], speedup=args.speedup,
                           duration=args.duration, force=True)
        collector.start_polling(interval=args.poll_interval)
        client.wait_on_traffic(ports=[port])
        collector.stop_polling()
    except KeyboardInterrupt:
        print("\nInterrupted — stopping traffic on server...")
        collector.stop_polling()
        client.stop(ports=[port])
    finally:
        client.disconnect()


def run_stl(args, collector, traffic_cfg):
    from trex_stl_lib.api import STLClient

    if args.pcap:
        return run_pcap(args, collector)
    profile_mod = importlib.import_module(f"profiles.{args.profile}")
    profile_args = {}
    if args.profile == "backbone":
        if args.rate != "1":
            raise ValueError("backbone uses --nfps; pass --rate 1 to avoid rescaling it")
        profile_args = dict(nfps=args.nfps, workload=args.workload,
                            duration=args.duration, warmup=args.warmup)
        _, workload_stats = profile_mod.describe(tx_cores=args.tx_cores, **profile_args)
        print("Synthetic workload: " + ", ".join(f"{k}={v:g}" for k, v in workload_stats.items()))
        collector.workload_stats = workload_stats
    if args.profile == "persistent":
        if args.rate != "1":
            raise ValueError("persistent uses --nfps and --flow-pps; pass --rate 1")
        profile_args = dict(nfps=args.nfps, flow_pps=args.flow_pps,
                            duration=args.duration, warmup=args.warmup)
        _, workload_stats = profile_mod.describe(tx_cores=args.tx_cores,
                                                 pkt_size=args.pkt_size, num_pkts=args.num_pkts, **profile_args)
        collector.workload_stats = workload_stats
        print("Finite-lived flow workload: " + ", ".join(
            f"{k}={v:g}" for k, v in workload_stats.items()))
    streams = profile_mod.get_streams(
        pkt_size=args.pkt_size,
        num_flows=args.num_flows,
        latency_pps=args.latency_pps,
        num_pkts=args.num_pkts,
        pps=args.pps,
        tx_cores=args.tx_cores,
        **profile_args,
        **traffic_cfg,
    )

    client = STLClient(server=args.trex_server)
    client.connect()
    # reset discards existing streams; avoid downloading their large JSON first.
    client.acquire(force=True, sync_streams=False)
    client.reset()

    port = args.tx_port
    client.set_port_attr(ports=[port], promiscuous=True)
    client.set_service_mode(ports=[port], enabled=True)

    collector.add_trex(client, mode="stl")

    client.add_streams(streams, ports=[port])

    # debug_burst sets its own pps; --rate is a multiplier, so "100%" would scale
    # the burst up to line rate. Run it at 1x, no duration cap, no warmup.
    if args.profile == "debug_burst":
        rate, duration, warmup = "1", -1, 0
    else:
        rate, duration, warmup = args.rate, args.duration, args.warmup

    try:
        continuous = args.profile in ("backbone", "persistent")
        if continuous:
            # Polling starts after the warmup, so the first sample is not the
            # traffic start; the classifier log's clock is matched on this.
            # RPC timing is approximate; actual generator load comes from TX stats.
            traffic_start = time.time()
            collector.workload_stats["traffic_start_timestamp"] = traffic_start
            if args.profile == "persistent":
                collector.workload_sampler = lambda now: profile_mod.offered_at(
                    now - traffic_start, collector.workload_stats)
            client.start(ports=[port], mult=rate, duration=duration + warmup, force=True)
            if warmup:
                print(f"Warmup: {warmup}s within the same flow sequence")
                time.sleep(warmup)
            client.clear_stats()
        elif warmup > 0:
            print(f"Warmup: {warmup}s at {rate}")
            client.start(ports=[port], mult=rate, duration=warmup, force=True)
            client.wait_on_traffic(ports=[port])
            client.clear_stats()

        print(f"Running {duration} seconds ")
        if not continuous:
            client.start(ports=[port], mult=rate, duration=duration, force=True)
        collector.start_polling(interval=args.poll_interval)
        client.wait_on_traffic(ports=[port])
        collector.stop_polling()
    except KeyboardInterrupt:
        print("\nInterrupted — stopping traffic on server...")
        collector.stop_polling()
        client.stop(ports=[port])
    finally:
        client.disconnect()


def run_astf(args, collector, traffic_cfg):
    from trex.astf.api import ASTFClient

    profile_mod = importlib.import_module(f"profiles.{args.profile}")
    cps = args.num_flows / args.duration
    profile = profile_mod.get_profile(
        num_flows=args.num_flows,
        cps=cps,
        **traffic_cfg,
    )

    client = ASTFClient(server=args.trex_server)
    client.connect()
    client.acquire(force=True)
    client.reset()

    collector.add_trex(client, mode="astf")

    client.load_profile(profile)

    try:
        print(f"ASTF running: {args.duration}s, flows={args.num_flows}, cps={cps:.2f}")
        client.start(duration=args.duration, mult=args.mult)
        collector.start_polling(interval=args.poll_interval)
        client.wait_on_traffic()
        collector.stop_polling()
    except KeyboardInterrupt:
        print("\nInterrupted — stopping traffic on server...")
        collector.stop_polling()
        client.stop()
    finally:
        client.disconnect()


def main():
    parser = argparse.ArgumentParser(description="TRex test runner + stats collector")
    parser.add_argument("--mode", choices=["stl", "astf"], required=True)
    parser.add_argument("--profile", required=True, help="Profile module name (e.g. udp_sweep)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to test_config.yaml")
    parser.add_argument("--trex-server", default=None)
    parser.add_argument("--duration", type=int, default=30, help="Test duration (seconds)")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--poll-interval", type=float, default=0.5)
    parser.add_argument("--output-dir", default="results")

    stl_group = parser.add_argument_group("STL options")
    stl_group.add_argument("--pkt-size", type=int, default=64)
    stl_group.add_argument("--num-flows", type=int, default=1)
    stl_group.add_argument("--rate", default="100%", help="TRex rate (e.g. 100%%, 10gbps, 1mpps)")
    stl_group.add_argument("--tx-port", type=int, default=0)
    stl_group.add_argument("--num-pkts", type=int, default=10,
                           help="debug_burst: packet count; persistent: packets per flow (sweep uses 100)")
    stl_group.add_argument("--pps", type=int, default=10,
                           help="debug_burst: send rate in packets/sec")
    stl_group.add_argument("--tx-cores", type=int, default=1,
                           help="TRex TX cores per port; flow_churn emits one pinned "
                                "stream per core over a disjoint flow range. Must match "
                                "the server's -c or per-flow packet counts multiply.")
    stl_group.add_argument("--latency-pps", type=int, default=0,
                           help="Add a dedicated latency stream at this pps (0=off). "
                                "Measures RTT. Scaled by --rate mult.")

    stl_group.add_argument("--nfps", type=float, default=10000,
                           help="backbone/persistent: aggregate offered new flows per second")
    stl_group.add_argument("--workload", default=None,
                           help="backbone: flow mix YAML (default: backbone_workload.yaml)")

    stl_group.add_argument("--flow-pps", type=float, default=100,
                           help="persistent: fixed packets/s per flow until num-pkts packets")

    stl_group.add_argument("--pcap", default=None,
                           help="replay this pcap (full path on the TRex server) instead of a profile; "
                                "--profile only names the CSV")
    stl_group.add_argument("--speedup", type=float, default=1.0,
                           help="pcap replay: divide the trace's packet gaps by this")

    astf_group = parser.add_argument_group("ASTF options")
    astf_group.add_argument("--mult", type=int, default=1, help="ASTF multiplier")

    stats_group = parser.add_argument_group("Stats sources")
    stats_group.add_argument("--p4rt-addr", default=None, help="P4Runtime gRPC address")
    stats_group.add_argument("--p4info", default="../build/p4out/flow_extractor.p4info.txt")
    stats_group.add_argument("--p4-config", default="../build/p4out/flow_extractor.dplconfig")
    stats_group.add_argument("--ethtool-iface", default="enp1s0f0np0", help="NIC interface for ethtool -S stats")

    parser.add_argument("--tag", default="", help="Parameter tag for CSV filename (set by sweep runner)")
    parser.add_argument("--no-save", action="store_true", help="Skip saving results to CSV")

    args = parser.parse_args()

    cfg = load_config(args.config)
    infra = cfg.get("infra", {})
    traffic_cfg = cfg.get("traffic", {})

    if args.trex_server is None:
        args.trex_server = infra.get("trex_server", "127.0.0.1")
    if args.ethtool_iface is None:
        args.ethtool_iface = infra.get("ethtool_iface")
    # if args.p4rt_addr is None:
    #     args.p4rt_addr = infra.get("p4rt_addr")

    csv_path = None
    if not args.no_save:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag_part = f"_{args.tag}" if args.tag else ""
        csv_name = f"{args.profile}_{args.mode}{tag_part}_{timestamp}.csv"
        csv_path = Path(args.output_dir) / csv_name
    collector = StatsCollector(str(csv_path) if csv_path else None)

    # p4rt = None
    # if args.p4rt_addr:
    #     try:
    #         p4rt = P4RuntimeStats(
    #             grpc_addr=args.p4rt_addr,
    #             p4info=args.p4info,
    #             config_blob=args.p4_config,
    #         )
    #         p4rt.connect()
    #         collector.add_p4runtime(p4rt)
    #     except Exception as e:
    #         print(f"WARNING: P4Runtime connection failed ({args.p4rt_addr}): {e}")
    #         print("Continuing without P4Runtime stats.")
    #         p4rt = None

    if args.ethtool_iface:
        collector.add_ethtool(EthtoolStats(args.ethtool_iface))

    try:
        if args.mode == "stl":
            run_stl(args, collector, traffic_cfg)
        else:
            run_astf(args, collector, traffic_cfg)
    finally:
        collector.write_csv()
        # if p4rt:
        #     p4rt.disconnect()

    print("Done.")


if __name__ == "__main__":
    main()
