"""Packet features and dataset preparation for tree training."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing
from pathlib import Path
import struct

import numpy as np

SPLITS = ("train", "valid", "test")
SELECTED_FIELDS = ("len", "ip_ttl", "tcp_window", "tcp_rel_ack")
DEFAULT_K = 12
POLICY = "first raw capture records; no packets skipped; first sender negative"
SKIP_CLIENT_HELLO_POLICY = ("first raw capture records, skipping first-sender packets with TCP payload "
                            "before the peer's first payload (the ClientHello); first sender negative")

def _stats(prefix, vals, mask, names, out):
    """sum/mean/std/min/max of `vals` over `mask`; NaN where the mask is empty."""
    cnt = mask.sum(axis=1)
    safe = np.maximum(cnt, 1)

    s = np.where(mask, vals, 0.0).sum(axis=1)
    mean = s / safe
    var = np.where(mask, (vals - mean[:, None]) ** 2, 0.0).sum(axis=1) / safe
    mn = np.where(mask, vals, np.inf).min(axis=1)
    mx = np.where(mask, vals, -np.inf).max(axis=1)

    empty = cnt == 0
    for name, col in (("sum", s), ("mean", mean), ("std", np.sqrt(var)),
                      ("min", mn), ("max", mx)):
        out.append(np.where(empty, np.nan, col))
        names.append(f"{prefix}_{name}")


def build_features(x_len, x_time, k=16):
    """Featurise the first k packets of each flow.
    """
    L = np.asarray(x_len[:, :k], dtype=np.float64)
    T = np.asarray(x_time[:, :k], dtype=np.float64)

    valid = L != 0
    n_pkt = valid.sum(axis=1)

    size = np.abs(L)
    direction = np.sign(L)  # +1 peer, -1 first sender in the PCAP workflow

    iat = np.zeros_like(T)
    iat[:, 1:] = np.diff(T, axis=1)
    iat[:, 0] = 0.0
    iat = np.clip(iat, 0.0, None)  # capture jitter / reordering
    iat[~valid] = 0.0
    log_iat = np.log1p(iat * 1e6)  # microseconds, compressed

    up = valid & (direction > 0)
    dn = valid & (direction < 0)
    after_first = valid & (np.arange(k) > 0)

    names, cols = [], []

    # --- per-packet sequence: exactly what a flow_seq entry carries ---
    for i in range(k):
        cols.append(np.where(valid[:, i], L[:, i], np.nan))
        names.append(f"len_{i}")
    for i in range(k):
        cols.append(np.where(valid[:, i], log_iat[:, i], np.nan))
        names.append(f"logiat_{i}")

    # --- counts ---
    n_up, n_dn = up.sum(axis=1), dn.sum(axis=1)
    for name, col in (("n_pkt", n_pkt), ("n_up", n_up), ("n_dn", n_dn)):
        cols.append(col.astype(np.float64))
        names.append(name)
    cols.append(np.where(n_pkt > 0, n_up / np.maximum(n_pkt, 1), np.nan))
    names.append("frac_pkt_up")

    # --- size distribution, overall and per direction ---
    _stats("size", size, valid, names, cols)
    _stats("size_up", size, up, names, cols)
    _stats("size_dn", size, dn, names, cols)

    # --- timing ---
    _stats("iat", iat, after_first, names, cols)
    dur = np.where(n_pkt > 1, iat.sum(axis=1), np.nan)
    cols.append(dur)
    names.append("duration")
    total_bytes = np.where(valid, size, 0.0).sum(axis=1)
    cols.append(np.where(dur > 0, total_bytes / np.maximum(dur, 1e-9), np.nan))
    names.append("bytes_per_sec")

    # --- byte mix ---
    b_up = np.where(up, size, 0.0).sum(axis=1)
    cols.append(np.where(total_bytes > 0, b_up / np.maximum(total_bytes, 1), np.nan))
    names.append("frac_bytes_up")

    # --- burstiness: direction runs ---
    d = np.where(valid, direction, 0.0)
    switches = ((d[:, 1:] != d[:, :-1]) & valid[:, 1:] & valid[:, :-1]).sum(axis=1)
    cols.append(switches.astype(np.float64))
    names.append("dir_switches")
    cols.append(np.where(n_pkt > 1, switches / np.maximum(n_pkt - 1, 1), np.nan))
    names.append("dir_switch_rate")
    for sign, tag in ((1.0, "up"), (-1.0, "dn")):
        run = np.zeros(len(d))
        cur = np.zeros(len(d))
        for i in range(k):
            hit = valid[:, i] & (direction[:, i] == sign)
            cur = np.where(hit, cur + 1, 0.0)
            run = np.maximum(run, cur)
        cols.append(run)
        names.append(f"max_run_{tag}")

    return np.stack(cols, axis=1).astype(np.float32), names


def sidechannel_features(x_len, k=DEFAULT_K):
    """Signed prefix lengths plus 12 summaries derived only from that prefix.

    Negative lengths denote the first observed sender; positive lengths its
    peer. Zero is trailing padding. Size standard deviation is population
    standard deviation; size summaries for an absent direction are NaN.
    """
    lengths = np.asarray(x_len)
    if k < 1 or lengths.ndim != 2 or lengths.shape[1] < k:
        raise ValueError("expected a 2D length array with at least k slots and k > 0")
    lengths = np.asarray(lengths[:, :k], dtype=np.float64)
    if not np.isfinite(lengths).all():
        raise ValueError("lengths must be finite; use zero for padding")
    valid = lengths != 0
    if np.any(~valid[:, 0]) or np.any(valid[:, 1:] & ~valid[:, :-1]):
        raise ValueError("flows must be nonempty with only trailing zero padding")
    sizes = np.abs(lengths)
    directions = (("first_sender", lengths < 0), ("peer", lengths > 0))
    names = [f"len_{i}" for i in range(k)]
    columns = [np.where(valid[:, i], lengths[:, i], np.nan) for i in range(k)]
    for label, mask in directions:
        names.append(f"n_{label}")
        columns.append(mask.sum(axis=1))
    for label, mask in directions:
        count = mask.sum(axis=1)
        mean = np.where(mask, sizes, 0).sum(axis=1) / np.maximum(count, 1)
        variance = np.where(mask, (sizes - mean[:, None]) ** 2, 0).sum(axis=1) / np.maximum(count, 1)
        maximum = np.where(mask, sizes, 0).max(axis=1)
        for statistic, value in (("mean", mean), ("std", np.sqrt(variance)), ("max", maximum)):
            names.append(f"size_{label}_{statistic}")
            columns.append(np.where(count > 0, value, np.nan))
    switches = ((np.sign(lengths[:, 1:]) != np.sign(lengths[:, :-1]))
                & valid[:, 1:] & valid[:, :-1]).sum(axis=1)
    names.append("dir_switches")
    columns.append(switches)
    for label, mask in directions:
        current = np.zeros(len(lengths), dtype=np.int32)
        longest = np.zeros_like(current)
        for i in range(k):
            current = np.where(mask[:, i], current + 1, 0)
            longest = np.maximum(longest, current)
        names.append(f"max_run_{label}")
        columns.append(longest)
    names.append("frac_bytes_peer")
    columns.append(np.where(lengths > 0, sizes, 0).sum(axis=1) / sizes.sum(axis=1))
    return np.stack(columns, axis=1).astype(np.float32), names


LENGTH_PERIODS = tuple(2 ** power for power in range(1, 13))


def build_periodic_length_features(x_len, k=DEFAULT_K):
    """Append fixed sine/cosine features of absolute packet lengths.

    Same periods and padding mask as the CNN: 2, 4, ..., 4096 bytes.
    Reduce integer lengths modulo each period before evaluating in float64,
    and set cardinal angles exactly. This prevents trees from exploiting
    floating-point residuals (e.g. nonzero sin(pi * integer)). Direction
    remains available in the original signed lengths; padding maps to zero.
    """
    base, names = sidechannel_features(x_len, k=k)
    sizes = np.abs(np.asarray(x_len, dtype=np.float64)[:, :k])
    if np.any(sizes != np.floor(sizes)) or np.any(sizes > 65535):
        raise ValueError("periodic features require integer IPv4 lengths <= 65535")
    valid = sizes != 0
    columns = [base]
    for packet in range(k):
        for period in LENGTH_PERIODS:
            residue = sizes[:, packet] % period
            # Fold into the first quadrant so mathematically equal values
            # also have identical FP32 representations across quadrants.
            folded = np.minimum(residue, period - residue)
            quarter = np.minimum(folded, np.abs(period / 2 - folded))
            angle = quarter * (2 * np.pi / period)
            sine = np.sin(angle) * np.where(residue > period / 2, -1, 1)
            cosine = np.cos(angle) * np.where(folded > period / 4, -1, 1)
            cosine[folded == period / 4] = 0
            for label, values in (("sin", sine), ("cos", cosine)):
                columns.append(np.where(valid[:, packet], values, 0)[:, None])
                names.append(f"len_{packet}_period_{period}_{label}")
    return np.concatenate(columns, axis=1).astype(np.float32), names


def build_refined_length_features(x_len, k=DEFAULT_K, variant="runs"):
    """Length summaries with optional directional byte totals and run bytes.

    ``base`` is the existing k+12 schema; ``totals`` adds two byte totals;
    ``runs`` additionally adds first-run and maximum-run bytes per direction.
    Runs are consecutive packets in the same direction, including ACK-only
    packets. Only the observed prefix counts, including its unfinished last
    run. An absent direction has zero total/run bytes (not a missing value).
    """
    if variant not in ("base", "totals", "runs"):
        raise ValueError(f"unknown length summary variant: {variant}")
    matrix, names = sidechannel_features(x_len, k=k)
    if variant == "base":
        return matrix, names
    lengths = np.asarray(x_len, dtype=np.float64)[:, :k]
    sizes = np.abs(lengths)
    masks = (("first_sender", lengths < 0), ("peer", lengths > 0))
    extra = []
    for label, mask in masks:
        names.append(f"bytes_{label}")
        extra.append(np.where(mask, sizes, 0).sum(axis=1))
    if variant == "runs":
        for label, mask in masks:
            current = np.zeros(len(lengths))
            maximum = np.zeros(len(lengths))
            first = np.zeros(len(lengths))
            started = np.zeros(len(lengths), dtype=bool)
            finished = np.zeros(len(lengths), dtype=bool)
            for i in range(k):
                hit = mask[:, i]
                finished |= started & ~hit
                first += np.where(hit & ~finished, sizes[:, i], 0)
                started |= hit
                current = np.where(hit, current + sizes[:, i], 0)
                maximum = np.maximum(maximum, current)
            names.extend((f"first_run_bytes_{label}", f"max_run_bytes_{label}"))
            extra.extend((first, maximum))
    return np.column_stack([matrix, *extra]).astype(np.float32), names


def parse_packet(frame, linktype=1):
    """Read IPv4/TCP headers without inspecting payload bytes."""
    if linktype != 1:
        raise ValueError(f"unsupported capture link type {linktype}")
    if len(frame) < 14:
        raise ValueError("truncated Ethernet header")
    offset, proto = 14, struct.unpack_from("!H", frame, 12)[0]
    while proto in (0x8100, 0x88A8):
        proto = struct.unpack_from("!H", frame, offset + 2)[0]
        offset += 4
    if proto != 0x0800 or len(frame) < offset + 20:
        raise ValueError("expected IPv4")
    ihl = (frame[offset] & 15) * 4
    total = struct.unpack_from("!H", frame, offset + 2)[0]
    frag = struct.unpack_from("!H", frame, offset + 6)[0]
    if frame[offset] >> 4 != 4 or ihl < 20 or total < ihl + 20:
        raise ValueError("invalid IPv4 header")
    if frame[offset + 9] != 6 or frag & 0x1FFF:
        raise ValueError("expected unfragmented TCP header")
    tcp = offset + ihl
    if len(frame) < tcp + 20:
        raise ValueError("truncated TCP header")
    sport, dport, seq, ack, ctl, window = struct.unpack_from("!HHIIHH", frame, tcp)
    if (ctl >> 12) * 4 < 20 or total < ihl + (ctl >> 12) * 4:
        raise ValueError("invalid TCP header length")
    return {
        "ip_header_len": ihl, "ip_tos": frame[offset + 1],
        "ip_total_len": total, "ip_flags": frag >> 13,
        "ip_ttl": frame[offset + 8], "tcp_flags": ctl & 0x1FF,
        "tcp_window": window, "seq": seq, "ack": ack,
        "payload_len": total - ihl - (ctl >> 12) * 4,
        "src": (frame[offset + 12:offset + 16], sport),
        "dst": (frame[offset + 16:offset + 20], dport),
    }


def packet_bytes_features(packets, lengths, k=DEFAULT_K):
    """Four field-major sequences with causal relative ACK and NaN padding."""
    out = np.full((4, k), np.nan, np.float32)
    bases = {}
    for i, (packet, length) in enumerate(zip(packets, lengths)):
        if i == k or length == 0:
            break
        direction = 1 if length > 0 else -1
        bases.setdefault(direction, packet["seq"])
        ack = np.nan
        if packet["tcp_flags"] & 0x10:
            base = bases.setdefault(-direction, packet["ack"])
            ack = ((packet["ack"] - base + 2**31) % 2**32) - 2**31
        out[:, i] = length, packet["ip_ttl"], packet["tcp_window"], ack
    return out.reshape(-1)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def read_capture(path, k=DEFAULT_K, skip_client_hello=False):
    """Return signed IP lengths, relative seconds, and parsed prefix headers.

    skip_client_hello drops first-sender packets carrying TCP payload before
    the peer sends any payload (the ClientHello), decided from header lengths only.

    Time differences are formed as integers before conversion to seconds.
    Relative ACK origins are established later from this same raw prefix.
    Invalid packets fail the capture instead of silently changing the prefix.
    """
    from scapy.utils import RawPcapReader

    lengths = np.zeros(k, np.int32)
    times = np.zeros(k, np.float64)
    packets = []
    endpoints = None
    first_ns = None
    peer_payload = False
    with RawPcapReader(str(path)) as reader:
        for frame, meta in reader:
            packet = parse_packet(frame, reader.linktype)
            if packet["ip_flags"] & 1:
                raise ValueError("fragmented IPv4 packet in raw prefix")
            pair = packet["src"], packet["dst"]
            if endpoints is None:
                endpoints = pair
            if pair not in (endpoints, endpoints[::-1]):
                raise ValueError("multiple TCP flows in raw prefix")
            if skip_client_hello and not peer_payload and packet["payload_len"] > 0:
                if pair == endpoints:
                    continue
                peer_payload = True
            i = len(packets)
            stamp_ns = int(meta.sec) * 1_000_000_000 + int(meta.usec) * (1 if reader.nano else 1000)
            if first_ns is None:
                first_ns = stamp_ns
            lengths[i] = packet["ip_total_len"] * (-1 if pair == endpoints else 1)
            times[i] = (stamp_ns - first_ns) / 1e9
            packets.append(packet)
            if len(packets) == k:
                break
    if not packets:
        raise ValueError("empty capture")
    return lengths, times, packets


def extract_one(path, k=DEFAULT_K, skip_client_hello=False):
    try:
        lengths, times, packets = read_capture(path, k=k, skip_client_hello=skip_client_hello)
        selected = packet_bytes_features(packets, lengths, k=k)
        return {"lengths": lengths, "times": times, "selected": selected,
                "packets": len(packets)}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def split_captures(labels, seed):
    """Deterministic class-stratified 80/10/10 assignment."""
    rng = np.random.default_rng(seed)
    parts = {split: [] for split in SPLITS}
    for label in np.unique(labels):
        rows = rng.permutation(np.flatnonzero(labels == label))
        if len(rows) < 10:
            raise ValueError(f"class {label}: need at least 10 captures for an 80/10/10 split")
        a, b = int(0.8 * len(rows)), int(0.9 * len(rows))
        for split, indices in zip(SPLITS, (rows[:a], rows[a:b], rows[b:])):
            parts[split].extend(indices.tolist())
    parts = {split: np.asarray(rows, np.int64) for split, rows in parts.items()}
    np.testing.assert_array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(len(labels)))
    return parts


def source_capture_group(source):
    """CipherSpectrum original capture ID, before the extracted TCP-flow suffix."""
    name = Path(source).name
    prefix, marker, suffix = name.partition(".pcap.TCP_")
    if not marker or not prefix or not suffix.endswith(".pcap"):
        raise ValueError(f"cannot identify original capture from filename: {source}")
    return prefix + ".pcap"


def split_source_captures(labels, sources, seed):
    """Approximate stratified 80/10/10 with whole, potentially multiclass captures."""
    from sklearn.model_selection import StratifiedGroupKFold

    groups = np.asarray([source_capture_group(source) for source in sources])
    unique, inverse = np.unique(groups, return_inverse=True)
    group_classes = [set() for _ in unique]
    for label, group in zip(labels, inverse):
        group_classes[group].add(int(label))
    for label in np.unique(labels):
        if len(np.unique(groups[labels == label])) < 10:
            raise ValueError(f"class {label}: need at least 10 original captures")
    # Ten disjoint folds permit an 8/1/1 partition while respecting captures
    # that include connections to multiple website classes.
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = [held for _, held in splitter.split(np.zeros(len(labels)), labels, groups)]
    parts = {"train": np.sort(np.concatenate(folds[:8])), "valid": folds[8], "test": folds[9]}
    np.testing.assert_array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(len(labels)))
    for split, indices in parts.items():
        if set(labels[indices]) != set(labels):
            raise ValueError(f"{split}: grouped split is missing classes")
    group_sets = {split: set(groups[indices]) for split, indices in parts.items()}
    overlaps = {f"{a}_{b}": len(group_sets[a] & group_sets[b])
                for a, b in (("train", "valid"), ("train", "test"), ("valid", "test"))}
    if any(overlaps.values()):
        raise ValueError("original captures overlap between splits")
    audit = {"group_rule": "filename before .pcap.TCP_ plus .pcap; global across class folders",
             "method": "StratifiedGroupKFold(10, shuffle=True); folds 0-7 train, 8 valid, 9 test",
             "groups": len(unique), "multiclass_groups": sum(len(c) > 1 for c in group_classes),
             "split_group_counts": {split: len(group_sets[split]) for split in SPLITS},
             "split_class_counts": {split: {str(int(label)): int(np.sum(labels[indices] == label))
                                           for label in np.unique(labels)}
                                    for split, indices in parts.items()},
             "group_overlap": overlaps}
    return parts, audit


def prepare_captures(root, seed=0, workers=8, limit_per_class=None, k=DEFAULT_K, split_unit="flow",
                     skip_client_hello=False):
    root = Path(root).resolve()
    classes = sorted(p.name for p in root.iterdir() if p.is_dir() and any(p.glob("*.pcap")))
    if not classes:
        raise ValueError(f"no class directories with PCAPs in {root}")
    paths, targets = [], []
    for label, name in enumerate(classes):
        captures = sorted((root / name).glob("*.pcap"))
        if limit_per_class is not None:
            captures = captures[:limit_per_class]
        paths.extend(captures)
        targets.extend([label] * len(captures))
    sources = [str(path.relative_to(root)) for path in paths]
    labels = np.asarray(targets, np.int32)
    if split_unit == "source-capture":
        parts, split_audit = split_source_captures(labels, sources, seed)
        print(f"Grouped split: {split_audit['groups']} original captures; "
              f"{split_audit['multiclass_groups']} span multiple classes; "
              f"overlap={split_audit['group_overlap']}", flush=True)
    elif split_unit == "flow":
        parts, split_audit = split_captures(labels, seed), {}
    else:
        raise ValueError(f"unsupported split unit: {split_unit}")
    print(f"Extracting first {k} raw packets from {len(paths)} captures ({len(classes)} classes)", flush=True)
    results = []
    extract = partial(extract_one, k=k, skip_client_hello=skip_client_hello)
    if workers == 1:
        iterator = map(extract, paths)
        pool = None
    else:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        iterator = pool.map(extract, paths, chunksize=64)
    try:
        for i, result in enumerate(iterator, 1):
            results.append(result)
            if i % 2000 == 0 or i == len(paths):
                print(f"  extracted {i}/{len(paths)}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    errors = [{"source": source, "error": row["error"]}
              for source, row in zip(sources, results) if "error" in row]
    if errors:
        raise ValueError(f"{len(errors)} captures failed; first error: {errors[0]}")
    lengths = np.stack([row["lengths"] for row in results])
    times = np.stack([row["times"] for row in results])
    selected = np.stack([row["selected"] for row in results])
    names = [f"{field}_{i}" for field in SELECTED_FIELDS for i in range(k)]
    packet_counts = np.asarray([row["packets"] for row in results], np.int32)
    data = make_splits(selected, labels, names, sources, parts,
                        lengths=lengths, relative_times=times, packet_count=packet_counts)
    manifest = {"source": str(root), "source_type": "pcap_raw_prefix", "packet_selection": SKIP_CLIENT_HELLO_POLICY if skip_client_hello else POLICY,
                "skip_client_hello": skip_client_hello,
                "feature_schema": "selected4", "k": k, "direction": "first_sender_negative",
                "length": "signed IPv4 total length",
                "timing": "integer timestamp differences in seconds; no absolute timestamps as features",
                "relative_ack": "causal first sequence or first peer ACK origin per direction; signed modular 32-bit",
                "padding": "absent slots are NaN in feature matrices", "payload_used": False,
                "shipped_arrays_loaded": False, "packet_matching_used": False,
                "split": f"class-stratified random 80/10/10 by {split_unit}", "split_seed": seed,
                "split_unit": split_unit, "split_audit": split_audit,
                "classes": classes, "captures": len(paths), "split_sizes": {s: len(parts[s]) for s in SPLITS},
                "short_prefixes": int((packet_counts < k).sum())}
    return manifest, data


def make_splits(matrix, labels, names, sources, parts, **extra):
    """Keep feature arrays in memory for training or export."""
    sources, names = np.asarray(sources), np.asarray(names)
    return {split: {"X": matrix[indices], "y": labels[indices], "names": names,
                    "source": sources[indices],
                    **{key: value[indices] for key, value in extra.items()}}
            for split, indices in parts.items()}


def prepare_npy(root, k=DEFAULT_K):
    """Load length/timestamp arrays, preserving their supplied dataset splits."""
    root = Path(root).resolve()
    lengths, times, targets, sources, parts = [], [], [], [], {}
    offset = 0
    for split in SPLITS:
        length = np.load(root / f"x_len_{split}.npy", mmap_mode="r", allow_pickle=False)
        time = np.load(root / f"x_time_{split}.npy", mmap_mode="r", allow_pickle=False)
        labels = np.load(root / f"y_{split}.npy", allow_pickle=False)
        if (length.ndim != 2 or time.shape != length.shape or length.shape[1] < k
                or labels.shape != (len(length),) or not len(length)):
            raise ValueError(f"{split}: expected nonempty matching length/time matrices with >=k columns and 1D labels")
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"{split}: labels must be integers")
        length = np.asarray(length[:, :k], dtype=np.float64)
        time = np.asarray(time[:, :k], dtype=np.float64)
        if not np.isfinite(length).all() or not np.isfinite(time[length != 0]).all():
            raise ValueError(f"{split}: non-finite packet lengths or timestamps")
        if np.any(length[:, 0] == 0):
            raise ValueError(f"{split}: empty flows or leading padding")
        time = np.where(length != 0, time - time[:, :1], 0.0)
        lengths.append(length)
        times.append(time)
        targets.append(labels)
        sources.extend(f"{split}:{i}" for i in range(len(labels)))
        parts[split] = np.arange(offset, offset + len(labels))
        offset += len(labels)
    labels = np.concatenate(targets)
    classes = np.unique(targets[0])
    if len(classes) < 2 or not np.isin(labels, classes).all():
        raise ValueError("need at least two training classes, and all validation/test labels must occur in training")
    labels = np.searchsorted(classes, labels).astype(np.int32)
    lengths, times = np.concatenate(lengths), np.concatenate(times)
    matrix, names = build_features(lengths, times, k=k)
    data = make_splits(matrix, labels, names, sources, parts,
                        lengths=lengths, relative_times=times, packet_count=(lengths != 0).sum(axis=1))
    manifest = {"source": str(root), "source_type": "npy_supplied_splits",
                "feature_schema": "legacy", "k": k, "direction": "as_stored_in_signed_lengths",
                "packet_selection": "first k supplied slots; zero length means padding",
                "split": "supplied train/valid/test arrays", "classes": classes.tolist(),
                "split_sizes": {s: len(parts[s]) for s in SPLITS},
                "payload_used": False, "packet_matching_used": False}
    print(f"Loaded {len(labels)} flows from NumPy splits ({len(classes)} classes)", flush=True)
    return manifest, data
