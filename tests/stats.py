"""Unified stats collection from TRex, P4Runtime, and ethtool."""

import csv
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Thread, Event


@dataclass
class Snapshot:
    timestamp: float
    source: str
    data: dict


class TRexStats:
    """Read stats from a connected TRex client."""

    @staticmethod
    def read(client) -> dict:
        s = client.get_stats()
        result = {
            "tx_pps": s["global"]["tx_pps"],
            "tx_bps": s["global"]["tx_bps"],
            "tx_bps_L1": s["global"].get("tx_bps_L1", 0),
            "rx_pps": s["global"]["rx_pps"],
            "rx_bps": s["global"]["rx_bps"],
            "rx_bps_L1": s["global"].get("rx_bps_L1", 0),
        }
        port = 0
        if port in s:
            ps = s[port]
            result["tx_packets"] = ps.get("opackets", 0)
            result["tx_bytes"] = ps.get("obytes", 0)
            result["tx_errors"] = ps.get("oerrors", 0)
            result["rx_packets"] = ps.get("ipackets", 0)
            result["rx_bytes"] = ps.get("ibytes", 0)
            result["rx_errors"] = ps.get("ierrors", 0)
        return result

    @staticmethod
    def read_latency(client) -> dict:
        """STL latency via get_pgid_stats (usec). Aggregates over all latency
        pg_ids present. NOTE: the STL client has no get_latency_stats() — that
        method only exists on the ASTF client. Values:
          average   low-pass running avg (usec)
          last_max  max in the last ~0.5s server window (instantaneous-ish)
          total_max lifetime peak (monotonic staircase)
        """
        try:
            stats = client.get_pgid_stats()
        except Exception as e:
            print(f"latency read error: {e}")
            return {}
        lat_section = stats.get("latency", {})
        avgs, last_maxes, total_maxes, jitters = [], [], [], []
        for pg_id, pdata in lat_section.items():
            if pg_id == "global":
                continue
            l = pdata.get("latency", {})
            if not l:
                continue
            avgs.append(l.get("average", 0))
            last_maxes.append(l.get("last_max", 0))
            total_maxes.append(l.get("total_max", 0))
            jitters.append(l.get("jitter", 0))
        if not avgs:
            return {}
        return {
            "lat_avg": sum(avgs) / len(avgs),
            "lat_last_max": max(last_maxes) if last_maxes else 0,
            "lat_max": max(total_maxes) if total_maxes else 0,
            "lat_jitter": max(jitters) if jitters else 0,
        }

    @staticmethod
    def read_astf(client) -> dict:
        s = client.get_stats()
        traffic = s.get("traffic", {})
        client_stats = traffic.get("client", {})
        server_stats = traffic.get("server", {})
        return {
            "tcp_connects": client_stats.get("m_active_flows", 0),
            "tcp_tx_bytes": client_stats.get("m_tx_bw_l7_r", 0),
            "tcp_rx_bytes": client_stats.get("m_rx_bw_l7_r", 0),
            "tcp_retrans": client_stats.get("tcps_rexmttimeo", 0),
            "srv_active_flows": server_stats.get("m_active_flows", 0),
        }


class P4RuntimeStats:
    """Read direct counters from P4Runtime."""

    PROTOCOLS = {6: "tcp", 17: "udp", 1: "icmp"}

    def __init__(self, grpc_addr="192.168.100.2:9559", device_id=1000,
                 p4info="p4out/flow_extractor.p4info.txt",
                 config_blob="p4out/flow_extractor.dplconfig"):
        self.grpc_addr = grpc_addr
        self.device_id = device_id
        self.p4info = p4info
        self.config_blob = config_blob
        self._connected = False

    def connect(self):
        import p4runtime_sh.shell as sh
        sh.setup(
            device_id=self.device_id,
            grpc_addr=self.grpc_addr,
            election_id=(0, 1),
            config=sh.FwdPipeConfig(self.p4info, self.config_blob),
        )
        self._connected = True

    def _read_raw(self) -> dict:
        import p4runtime_sh.shell as sh
        result = {}
        try:
            te = sh.TableEntry("flow_extractor.forward_table")
            te.counter_data.packet_count = 0
            te.counter_data.byte_count = 0
            for entry in te.read():
                proto_val = int.from_bytes(
                    entry.match["headers.ipv4.protocol"].exact.value, "big"
                )
                name = self.PROTOCOLS.get(proto_val, f"proto_{proto_val}")
                cd = entry.counter_data
                result[f"p4rt_{name}_pkts"] = cd.packet_count
                result[f"p4rt_{name}_bytes"] = cd.byte_count
        except Exception as e:
            print(f"P4Runtime read error: {e}")
        return result

    def read(self) -> dict:
        if not self._connected:
            return {}
        return self._read_raw()

    def disconnect(self):
        if self._connected:
            try:
                import p4runtime_sh.shell as sh
                sh.teardown()
            except Exception:
                pass
            self._connected = False


class EthtoolStats:
    """Host A's PF: what the BF3 switch delivered to it, per ethtool -S.

    The vport counters count packets as the switch hands them to the PF, before
    the host driver needs a buffer; rx_out_of_buffer counts the ones the host
    then could not take. Kernel rx_bytes would only show what the host kept up
    with, which at 200G is not the DUT's output.
    """

    COUNTERS = [
        "rx_vport_unicast_bytes",
        "rx_vport_unicast_packets",
        "rx_out_of_buffer",
    ]

    def __init__(self, iface: str):
        self.iface = iface
        self._prev = None
        self._prev_time = None

    def _run_ethtool(self) -> dict:
        cmd = ["ethtool", "-S", self.iface]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            if out.returncode != 0:
                return {}
        except Exception:
            return {}
        result = {}
        for line in out.stdout.splitlines():
            line = line.strip()
            if ":" not in line:
                continue
            key, _, val = line.partition(":")
            key = key.strip()
            if key in self.COUNTERS:
                result[key] = int(val.strip())
        return result

    def read(self) -> dict:
        raw = self._run_ethtool()
        if not raw:
            return {}
        now = time.time()
        result = {f"eth_{k}": v for k, v in raw.items()}
        if self._prev is not None and now > self._prev_time and len(raw) == len(self.COUNTERS):
            dt = now - self._prev_time
            d = {k: raw[k] - self._prev[k] for k in self.COUNTERS}
            pps = d["rx_vport_unicast_packets"] / dt
            # Vport bytes taken as excluding FCS, like TRex's; +24 per frame
            # (FCS, preamble, gap) gives L1.
            result["eth_rx_bw_gbps"] = d["rx_vport_unicast_bytes"] * 8 / dt / 1e9
            result["eth_rx_bw_gbps_l1"] = result["eth_rx_bw_gbps"] + pps * 24 * 8 / 1e9
            result["eth_rx_pps"] = pps
            result["eth_rx_out_of_buffer_pps"] = d["rx_out_of_buffer"] / dt
        self._prev, self._prev_time = raw, now
        return result


class StatsCollector:
    """Polls multiple stats sources at a fixed interval, writes CSV."""

    def __init__(self, csv_path: str = None):
        self.csv_path = Path(csv_path) if csv_path else None
        self.snapshots: list[Snapshot] = []
        self._stop = Event()
        self._thread = None
        self._sources = {}
        self.workload_stats = {}
        self.workload_sampler = None

    def add_trex(self, client, mode="stl"):
        self._sources["trex"] = (client, mode)

    def add_p4runtime(self, p4rt: P4RuntimeStats):
        self._sources["p4rt"] = p4rt

    def add_ethtool(self, eth: EthtoolStats):
        self._sources["ethtool"] = eth
        eth.read()

    def poll_once(self) -> dict:
        merged = {"timestamp": time.time()}
        merged.update(self.workload_stats)
        if self.workload_sampler is not None:
            merged.update(self.workload_sampler(merged["timestamp"]))
        if "trex" in self._sources:
            client, mode = self._sources["trex"]
            merged.update(TRexStats.read(client))
            if "mean_packets_per_flow" in self.workload_stats:
                # Estimate from the transmitted mix, not DUT classification throughput.
                merged["tx_nfps_estimate"] = merged["tx_pps"] / self.workload_stats["mean_packets_per_flow"]
            if mode == "stl":
                merged.update(TRexStats.read_latency(client))
            else:
                merged.update(TRexStats.read_astf(client))
        if "p4rt" in self._sources:
            merged.update(self._sources["p4rt"].read())
        if "ethtool" in self._sources:
            merged.update(self._sources["ethtool"].read())
        self.snapshots.append(Snapshot(merged["timestamp"], "all", merged))
        return merged

    def start_polling(self, interval=1.0):
        self._stop.clear()

        def _loop():
            while not self._stop.is_set():
                self.poll_once()
                self._stop.wait(interval)

        self._thread = Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop_polling(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        self.poll_once()

    def write_csv(self):
        if not self.csv_path or not self.snapshots:
            return
        all_keys = {}
        for s in self.snapshots:
            all_keys.update(s.data)
        fieldnames = sorted(all_keys.keys())
        if "timestamp" in fieldnames:
            fieldnames.remove("timestamp")
            fieldnames.insert(0, "timestamp")

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for s in self.snapshots:
                writer.writerow(s.data)
        print(f"Stats written to {self.csv_path} ({len(self.snapshots)} samples)")
