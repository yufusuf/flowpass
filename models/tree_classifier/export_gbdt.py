#!/usr/bin/env python
"""Compile a vector-leaf XGBoost model into ARM blobs.

Usage: python export_gbdt.py --model MODEL.json --out EXPORT_DIR
Add --verify for dataset checks, golden inputs, and validation-based INT8 calibration.
"""

import argparse
import json
import os
import struct
import sys

import numpy as np

from features import build_features, sidechannel_features

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

GOLDEN_MAGIC = b"GBDTGLD1"
RAW_GOLDEN_MAGIC = b"GBDTRAW1"

# Mirrors arm/gbdt.h. Kept in sync by the self-check at the bottom of this file:
# if the C runtime and this exporter disagree about the format, the margins will
# not match and the export fails.
NODE_DT = np.dtype([("split", "<f4"), ("left", "<u2"), ("flags", "<u2")])
NODE_LEAF = 0x8000
NODE_DEFLEFT = 0x4000
NODE_PAYLOAD = 0x3FFF

FMT_FP32, FMT_FP16, FMT_INT8 = 0, 1, 2
FMT_NAME = {FMT_FP32: "fp32", FMT_FP16: "fp16", FMT_INT8: "int8"}

# arm/gbdt.h GBDT_MAX_CLASSES: the int8 path keeps its int32 accumulator on the
# stack, so the runtime is built for a bounded class count.
MAX_CLASSES = 128

ALIGN = 64
SELECTED_FIELDS = ("len", "ip_ttl", "tcp_window", "tcp_rel_ack")


def selected_names(k):
    return [f"{field}_{i}" for field in SELECTED_FIELDS for i in range(k)]


def load_feature_split(directory, split, names, n_class):
    path = os.path.join(directory, f"headers_{split}.npz")
    with np.load(path, allow_pickle=False) as z:
        available = z["names"].tolist()
        X, y = z["X"], z["y"]
        if (X.ndim != 2 or X.shape[1] != len(available) or
                len(set(available)) != len(available)):
            sys.exit(f"{path}: invalid feature matrix or duplicate names")
        missing = [name for name in names if name not in available]
        if missing:
            sys.exit(f"{path}: missing model features: {missing[:4]}")
        if (y.shape != (len(X),) or not len(y) or
                not np.issubdtype(y.dtype, np.integer) or
                np.any((y < 0) | (y >= n_class))):
            sys.exit(f"{path}: invalid labels")
        X = np.ascontiguousarray(X[:, [available.index(n) for n in names]], np.float32)
        if np.isinf(X).any():
            sys.exit(f"{path}: infinite features are unsupported")
        return X, y.astype(np.int32)


def rebuild_feature_splits(model_path, k, schema):
    """Rebuild inputs from the dataset and split settings saved with the model."""
    from features import prepare_captures, prepare_npy

    run = os.path.dirname(os.path.abspath(model_path))
    result_path = os.path.join(run, "result.json")
    if os.path.exists(result_path):
        with open(result_path) as stream:
            result = json.load(stream)
        dataset = result["dataset"]
        config = {"dataset": dataset["path"], "dataset_type": dataset["type"], "k": dataset["k"],
                  "split_seed": dataset["split_seed"], "limit_per_class": dataset["limit_per_class"],
                  "workers": 8, "split_unit": dataset.get("split_unit", "flow")}
        pcap_schemas = ("selected4", "len_stats")
        expected = {"classes": dataset["classes"], "split_sizes": dataset["split_sizes"],
                    "feature_schema": (schema if schema in pcap_schemas else "selected4")
                    if dataset["type"] == "pcaps" else "legacy"}
    else:
        with open(os.path.join(run, "experiment.json")) as stream:
            config = json.load(stream)["args"]
        with open(os.path.join(run, "features", "manifest.json")) as stream:
            expected = json.load(stream)
    if config["k"] != k or expected["feature_schema"] != schema:
        raise ValueError("model schema or packet count differs from its training run")
    print(f"rebuilding features from {config['dataset']}")
    if config["dataset_type"] == "pcaps":
        manifest, data = prepare_captures(config["dataset"], seed=config["split_seed"],
                                          workers=config["workers"],
                                          limit_per_class=config.get("limit_per_class"), k=k,
                                          split_unit=config.get("split_unit", "flow"))
    elif config["dataset_type"] == "npy":
        manifest, data = prepare_npy(config["dataset"], k=k)
    else:
        raise ValueError(f"unsupported dataset type: {config['dataset_type']}")
    if manifest["classes"] != expected["classes"]:
        raise ValueError("dataset classes differ from the training run")
    if manifest["split_sizes"] != expected["split_sizes"]:
        raise ValueError("dataset split sizes differ from the training run")
    if schema == "len_stats":
        for values in data.values():
            X, names = sidechannel_features(values["lengths"], k=k)
            values["X"], values["names"] = X, np.asarray(names)
    return data


def classification_metrics(y, arg, n_class):
    counts = np.bincount(y * n_class + arg,
                         minlength=n_class * n_class).reshape(n_class, n_class)
    denom = counts.sum(0) + counts.sum(1)
    f1 = np.divide(2.0 * counts.diagonal(), denom,
                   out=np.zeros(n_class), where=denom != 0)
    return {"accuracy": float((arg == y).mean()), "macro_f1": float(f1.mean())}


# --------------------------------------------------------------- validation
def check_model(learner, k, n_trees_used, schema="legacy"):
    p = learner["learner_model_param"]
    obj = learner["objective"]["name"]

    if obj != "multi:softprob":
        sys.exit(f"objective is {obj!r}, runtime implements multi:softprob only")
    if int(p["num_target"]) != 1:
        sys.exit(f"num_target={p['num_target']}, runtime implements 1")

    n_class = int(p["num_class"])
    if not 0 < n_class <= MAX_CLASSES:
        sys.exit(f"num_class={n_class} exceeds GBDT_MAX_CLASSES={MAX_CLASSES}; "
                 f"raise it in arm/gbdt.h and rebuild")

    # base_score is a per-class vector here. All-zero means the runtime can start
    # its accumulator at zero instead of carrying a base-margin term. XGBoost's
    # intercept estimate can leave float noise (~5e-7) instead of exact zeros;
    # dropping it stays far inside --tol, which --verify checks against XGBoost.
    base = [float(v) for v in p["base_score"].strip("[]").split(",")]
    if any(abs(b) > 1e-6 for b in base):
        sys.exit(f"base_score is not all-zero (max |b| = {max(abs(b) for b in base)}); "
                 f"the runtime has no base-margin term")

    # Vector leaves: every tree is group 0. Per-class trees: XGBoost emits one
    # tree per class each round, so tree t is group t % n_class.
    gb = learner["gradient_booster"]["model"]
    info = gb["tree_info"][:n_trees_used]
    per_class = int(gb["trees"][0]["tree_param"]["size_leaf_vector"]) <= 1
    if per_class:
        if any(g != t % n_class for t, g in enumerate(info)) or n_trees_used % n_class:
            sys.exit("per-class model whose trees do not cycle through the classes "
                     "round by round; the runtime assumes tree t scores class t % n_class")
    elif any(g != 0 for g in info):
        sys.exit("tree_info has multiple groups; expected one vector-leaf tree "
                 "per round (multi_strategy=multi_output_tree)")

    names = learner["feature_names"]
    _, want = build_features(np.zeros((1, k + 1), np.int32),
                             np.zeros((1, k + 1), np.float64), k=k)
    if schema == "selected4":
        want = selected_names(k)
    elif schema == "len_stats":
        _, want = sidechannel_features(np.full((1, k), -1), k=k)
    budget = learner.get("attributes", {}).get("packet_budget")
    if budget is not None and int(budget) != k:
        sys.exit(f"model packet_budget={budget} differs from --k={k}")
    if names != want:
        bad = [(a, b) for a, b in zip(names, want) if a != b]
        sys.exit(f"feature names disagree with {schema} schema (k={k}): "
                 f"{len(names)} vs {len(want)} columns, first mismatch "
                 f"{bad[0] if bad else '(length only)'}. Feature order must match.")

    return n_class, len(names), per_class


# ------------------------------------------------------------------ flatten
def flatten_tree(t, n_features):
    """One XGBoost tree -> (nodes, n_leaves), BFS-renumbered.

    Renumbering exists to make a node's two children adjacent (right == left+1),
    which halves the child field to 16 bits and lands both candidate successors
    on one cacheline. XGBoost's own numbering already happens to satisfy this,
    but the blob format depends on it, so it is enforced rather than trusted.
    """
    left, right = t["left_children"], t["right_children"]
    sidx, scond = t["split_indices"], t["split_conditions"]
    dleft = t["default_left"]
    param = t["tree_param"]

    n = int(param["num_nodes"])
    if int(param["num_deleted"]) != 0:
        sys.exit(f"tree {t['id']} has deleted nodes; exporter assumes a compact tree")
    if t["categories"] or any(s != 0 for s in t["split_type"]):
        sys.exit(f"tree {t['id']} has categorical splits; runtime implements "
                 f"numeric splits only")
    if t["parents"][0] != 2 ** 31 - 1 and t["parents"][0] != -1:
        sys.exit(f"tree {t['id']}: node 0 is not the root")

    # Leaf rows in leaf_weights are ordered by ascending node index -- verified
    # against base_weights[leaf_nodes], which they equal exactly. Note this is
    # NOT split_conditions: for vector-leaf trees that field holds garbage
    # (1e-45) at leaves, and reading it is the obvious way to get this wrong.
    leaf_rank = {}
    for old in range(n):
        if left[old] == -1:
            leaf_rank[old] = len(leaf_rank)

    order = [0]                       # new index -> old index
    nodes = np.zeros(n, NODE_DT)
    qi = 0
    while qi < len(order):
        old = order[qi]
        if left[old] == -1:
            rank = leaf_rank[old]
            if rank > NODE_PAYLOAD:
                sys.exit(f"tree {t['id']}: {len(leaf_rank)} leaves overflows the "
                         f"14-bit leaf ordinal")
            nodes[qi] = (0.0, 0, NODE_LEAF | rank)
        else:
            feat = sidx[old]
            if not 0 <= feat < n_features:
                sys.exit(f"tree {t['id']} node {old}: feature {feat} out of range")
            child = len(order)
            if child + 1 > 0xFFFF:
                sys.exit(f"tree {t['id']}: child index overflows uint16")
            flags = feat | (NODE_DEFLEFT if dleft[old] else 0)
            nodes[qi] = (np.float32(scond[old]), child, flags)
            order.append(left[old])
            order.append(right[old])
        qi += 1

    if len(order) != n:
        sys.exit(f"tree {t['id']}: BFS reached {len(order)} of {n} nodes -- "
                 f"the tree is not connected")

    return nodes, len(leaf_rank)


def flatten(learner, n_class, n_features, n_trees_used, per_class=False):
    """Leaves come back as [n_leaves][width]: width n_class, or 1 per class."""
    gb = learner["gradient_booster"]["model"]
    trees = gb["trees"][:n_trees_used]
    width = 1 if per_class else n_class

    node_chunks, leaf_chunks = [], []
    node_base, leaf_base = [0], [0]

    for t in trees:
        nodes, n_leaves = flatten_tree(t, n_features)
        if per_class:
            # Scalar trees have no leaf_weights. XGBoost predicts from
            # split_conditions at a leaf; base_weights disagrees on leaves made
            # by pruning. Same ascending node order flatten_tree ranks.
            w = np.asarray([t["split_conditions"][i] for i, c in enumerate(t["left_children"])
                            if c == -1], np.float32)
        else:
            w = np.asarray(t["leaf_weights"], np.float32)
        if w.size != n_leaves * width:
            sys.exit(f"tree {t['id']}: {w.size} leaf weights, expected "
                     f"{n_leaves} leaves x {width} values")
        node_chunks.append(nodes)
        leaf_chunks.append(w.reshape(n_leaves, width))
        node_base.append(node_base[-1] + len(nodes))
        leaf_base.append(leaf_base[-1] + n_leaves)

    return (np.concatenate(node_chunks),
            np.concatenate(leaf_chunks),
            np.asarray(node_base, "<u4"),
            np.asarray(leaf_base, "<u4"))


# -------------------------------------------------------------------- write
def _pad(buf):
    if len(buf) % ALIGN:
        buf.extend(b"\0" * (ALIGN - len(buf) % ALIGN))


def encode_leaves(leaves, fmt, clip=None):
    """Encode leaves; INT8 uses a global scale with optional saturation clipping."""
    if fmt == FMT_FP32:
        return leaves.astype("<f4"), 1.0
    if fmt == FMT_FP16:
        return leaves.astype("<f2"), 1.0

    if clip is None:
        clip = max(float(np.abs(leaves).max()), 1e-12)
    scale = max(clip, 1e-12) / 127.0
    q = np.clip(np.rint(leaves / scale), -127, 127).astype("<i1")
    return q, scale


def write_blob(path, nodes, leaves_enc, node_base, leaf_base, fmt, scale,
               n_class, n_features, per_class=False):
    body = bytearray(b"\0" * ALIGN)          # header placeholder

    off_node_base = len(body)
    body.extend(node_base.tobytes())
    _pad(body)

    off_leaf_base = len(body)
    body.extend(leaf_base.tobytes())
    _pad(body)

    off_nodes = len(body)
    body.extend(nodes.tobytes())
    _pad(body)

    off_leaves = len(body)
    body.extend(leaves_enc.tobytes())
    _pad(body)

    # arm/gbdt.h starts directly with leaf_fmt; pad its 52 bytes to 64.
    header = struct.pack(
        "<6If6I", fmt,
        len(node_base) - 1, len(nodes), len(leaves_enc), n_class,
        n_features, scale,
        off_node_base, off_leaf_base, off_nodes, off_leaves, len(body), int(per_class))
    assert len(header) == 52, len(header)
    body[:len(header)] = header

    with open(path, "wb") as f:
        f.write(body)
    return len(body)


def write_golden(path, X, margin, y):
    with open(path, "wb") as f:
        f.write(struct.pack("<8s4I", GOLDEN_MAGIC, len(X), X.shape[1],
                            margin.shape[1], 0))
        f.write(b"\0" * 8)                   # pad the header to 32 bytes
        f.write(np.ascontiguousarray(X, "<f4").tobytes())
        f.write(np.ascontiguousarray(margin, "<f4").tobytes())
        f.write(np.ascontiguousarray(y, "<i4").tobytes())


def write_golden_raw(path, x_len, x_time, X, k):
    L = np.ascontiguousarray(x_len[:, :k], "<i4")
    T = np.ascontiguousarray(x_time[:, :k], "<f8")

    with open(path, "wb") as f:
        f.write(struct.pack("<8s4I", RAW_GOLDEN_MAGIC, len(L), k, X.shape[1], 0))
        f.write(b"\0" * 8)                   # pad the header to 32 bytes
        f.write(L.tobytes())
        f.write(T.tobytes())
        f.write(np.ascontiguousarray(X, "<f4").tobytes())
    return len(L)


# ------------------------------------------------------- reference traversal
def ref_predict(nodes, leaves, node_base, leaf_base, X, n_class):
    """Traverse the flattened blob in NumPy, exactly as arm/gbdt.c will.

    This is the check that matters. It runs on x86 where XGBoost still exists to
    disagree with us, and it exercises the same leaf ordering, NaN routing and
    BFS renumbering the C code will. A bug caught here is a bug not chased on a
    BlueField with no reference implementation available.

    The accumulator takes @leaves' dtype, so passing the int8 table widened to
    int32 reproduces the C int8 path exactly -- integer accumulation across all
    trees, one rescale at the end. Dequantising first and summing in float would
    round differently and disagree on argmax ties.
    """
    n = len(X)
    out = np.zeros((n, n_class), leaves.dtype)
    split, child, flags = nodes["split"], nodes["left"], nodes["flags"]

    is_leaf = (flags & NODE_LEAF) != 0
    payload = (flags & NODE_PAYLOAD).astype(np.int64)
    def_left = (flags & NODE_DEFLEFT) != 0

    for t in range(len(node_base) - 1):
        b, e = int(node_base[t]), int(node_base[t + 1])
        t_leaf, t_pay = is_leaf[b:e], payload[b:e]
        t_split, t_child, t_dl = split[b:e], child[b:e].astype(np.int64), def_left[b:e]

        idx = np.zeros(n, np.int64)
        while True:
            live = np.flatnonzero(~t_leaf[idx])
            if live.size == 0:
                break
            i = idx[live]
            v = X[live, t_pay[i]]
            # v < split is already False for NaN; the default direction only has
            # to be folded in for that case.
            go_left = (v < t_split[i]) | (np.isnan(v) & t_dl[i])
            idx[live] = t_child[i] + ~go_left

        row = leaves[int(leaf_base[t]) + t_pay[idx]]
        if leaves.shape[1] == 1:
            out[:, t % n_class] += row[:, 0]
        else:
            out += row

    return out


def choose_int8_clip(nodes, leaves, node_base, leaf_base, Xv, yv, n_class,
                     candidates):
    """Pick the int8 saturation point on the VALIDATION split.

    Deliberately not on test. Sweeping a quantisation knob and reporting the
    best test number is the same shortcut audit.py spends five checks hunting
    for elsewhere in this project; the clip is a fitted parameter and has to be
    fitted on held-out data that is not the number being reported.
    """
    peak = float(np.abs(leaves).max())
    flat = np.abs(leaves).ravel()
    best = None

    print("int8 saturation point, selected on the validation split:")
    print("    clip      pctile   saturated   valid-acc")
    for p in candidates:
        clip = peak if p >= 100.0 else float(np.percentile(flat, p))
        q, scale = encode_leaves(leaves, FMT_INT8, clip=clip)
        out = ref_predict(nodes, q.astype(np.int32), node_base, leaf_base,
                          Xv, n_class)
        acc = float((out.argmax(1) == yv).mean())
        sat = float((flat > clip).mean())

        print(f"  {clip:8.4f}  {p:8.3f}  {100 * sat:8.4f}%  {100 * acc:8.2f}%")
        if best is None or acc > best[1]:
            best = (clip, acc, p)

    print(f"  -> clip {best[0]:.4f} (p{best[2]:g}), valid accuracy "
          f"{100 * best[1]:.2f}%")
    return best[0]


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="XGBoost JSON from train.py")
    ap.add_argument("--k", type=int, default=None,
                    help="packet budget the model was trained at; must match "
                         "the model's feature names")
    ap.add_argument("--feature-schema", choices=["legacy", "selected4", "len_stats"], default=None)
    ap.add_argument("--verify", action="store_true", help="rebuild dataset inputs for prediction checks, "
                    "golden files, and INT8 calibration")
    ap.add_argument("--features-dir", help="use an older feature cache for checks instead of rebuilding; implies --verify")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(ROOT), "results", "exports"))
    ap.add_argument("--name", default=None, help="blob basename; derived from the model filename if unset")
    ap.add_argument("--formats", nargs="+", default=None, choices=["fp32", "fp16", "int8"],
                    help="default: all three; per-class models export fp32 only")
    ap.add_argument("--tol", type=float, default=1e-5,
                    help="max abs margin error tolerated against XGBoost")
    ap.add_argument("--int8-clip", type=float, default=None,
                    help="INT8 clipping magnitude; default: peak leaf weight, or validation-selected with --verify")
    ap.add_argument("--int8-candidates", type=float, nargs="+",
                    default=[100.0, 99.999, 99.99, 99.95, 99.9, 99.5],
                    help="percentiles of |leaf weight| to try as the clip")
    args = ap.parse_args()
    args.verify = args.verify or args.features_dir is not None
    if args.int8_clip is not None and (not np.isfinite(args.int8_clip) or args.int8_clip <= 0):
        ap.error("--int8-clip must be finite and positive")

    os.makedirs(args.out, exist_ok=True)
    name = args.name or os.path.splitext(os.path.basename(args.model))[0]

    print(f"reading {args.model}")
    with open(args.model) as f:
        model = json.load(f)
    learner = model["learner"]
    attributes = learner.get("attributes", {})
    args.k = args.k if args.k is not None else int(attributes.get("packet_budget", 16))
    args.feature_schema = args.feature_schema or attributes.get("feature_schema", "legacy")
    if args.k <= 0 or args.feature_schema not in ("selected4", "legacy", "len_stats"):
        ap.error("provide a positive --k and --feature-schema selected4, legacy or len_stats")

    # Early stopping keeps trees past the best round; a deployed model ships only
    # the ones prediction uses.
    # best_iteration counts rounds; a per-class model grows num_class trees a round.
    trees = learner["gradient_booster"]["model"]["trees"]
    n_trees_total = len(trees)
    per_round = (int(learner["learner_model_param"]["num_class"])
                 if int(trees[0]["tree_param"]["size_leaf_vector"]) <= 1 else 1)
    best = int(learner["attributes"].get("best_iteration", n_trees_total // per_round - 1))
    n_trees = (best + 1) * per_round
    if n_trees != n_trees_total:
        print(f"  best_iteration={best}: shipping {n_trees} of {n_trees_total} trees")

    n_class, n_features, per_class = check_model(learner, args.k, n_trees, args.feature_schema)
    if args.formats is None:
        args.formats = ["fp32"] if per_class else ["fp32", "fp16", "int8"]
    elif per_class and args.formats != ["fp32"]:
        ap.error("per-class models export fp32 only: each leaf is one value, "
                 "one cache line in any format")
    names = learner["feature_names"]
    nodes, leaves, node_base, leaf_base = flatten(learner, n_class, n_features, n_trees, per_class)
    n_leaves = len(leaves)

    print(f"  {n_trees} trees, {len(nodes)} nodes, {n_leaves} leaves "
          f"x {leaves.shape[1]} values, {n_class} classes, {n_features} features")
    print(f"  nodes {len(nodes) * 8 / 2**20:.2f} MiB   "
          f"leaves {leaves.size * 4 / 2**20:.2f} MiB at fp32 "
          f"({100 * leaves.size * 4 / 2**24:.0f}% of BF3's 16 MB LLC)")

    data = None
    if args.verify and args.features_dir is None:
        try:
            data = rebuild_feature_splits(args.model, args.k, args.feature_schema)
        except (OSError, KeyError, ValueError) as exc:
            ap.error(f"cannot rebuild training inputs: {exc}")
        for split, values in data.items():
            if values["names"].tolist() != names:
                ap.error(f"{split} rebuilt feature order differs from the model")
            if np.any((values["y"] < 0) | (values["y"] >= n_class)):
                ap.error(f"{split} rebuilt labels differ from the model classes")
        del data["train"]

    int8_clip = args.int8_clip
    if "int8" in args.formats and int8_clip is None:
        if args.verify:
            Xv, yv = ((data["valid"]["X"], data["valid"]["y"]) if data is not None else
                      load_feature_split(args.features_dir, "valid", names, n_class))
            int8_clip = choose_int8_clip(nodes, leaves, node_base, leaf_base, Xv, yv,
                                         n_class, args.int8_candidates)
        else:
            int8_clip = max(float(np.abs(leaves).max()), 1e-12)

    report = {"model": os.path.abspath(args.model), "feature_schema": args.feature_schema,
              "features": names, "k": args.k, "n_trees": n_trees, "verified": args.verify,
              "int8_clip": int8_clip, "formats": {}}

    if args.verify:
        # ---- golden set: features, true labels, and XGBoost's own margins -------
        print("loading test split")
        X, y = ((data["test"]["X"], data["test"]["y"]) if data is not None else
                load_feature_split(args.features_dir, "test", names, n_class))
        if args.feature_schema == "legacy":
            if data is not None:
                x_len, x_time = data["test"]["lengths"], data["test"]["relative_times"]
            else:
                with np.load(os.path.join(args.features_dir, "headers_test.npz"), allow_pickle=False) as cached:
                    x_len, x_time = cached["lengths"], cached["relative_times"]
            rebuilt, rebuilt_names = build_features(x_len, x_time, k=args.k)
            if rebuilt_names != names or not np.array_equal(rebuilt, X, equal_nan=True):
                ap.error("legacy feature cache disagrees with its saved lengths/timestamps")
        if X.shape[1] != n_features:
            sys.exit(f"features.build_features(k={args.k}) gives {X.shape[1]} columns, "
                     f"model wants {n_features}")

        import xgboost as xgb
        booster = xgb.Booster()
        booster.load_model(args.model)
        booster.set_param({"device": "cpu", "nthread": 8})
        ref = booster.predict(xgb.DMatrix(X, feature_names=names, nthread=8),
                              output_margin=True, iteration_range=(0, n_trees // per_round))
        print(f"  {len(X)} golden rows, {100 * np.isnan(X).any(1).mean():.1f}% "
              f"contain a missing feature")

        write_golden(os.path.join(args.out, f"golden_k{args.k}.bin"), X, ref, y)
        if args.feature_schema == "legacy":
            write_golden_raw(os.path.join(args.out, f"golden_raw_k{args.k}.bin"),
                             x_len, x_time, X, args.k)
        elif args.feature_schema == "len_stats" and data is not None:
            # Lengths plus features.py's output, to check a C feature extractor against.
            write_golden_raw(os.path.join(args.out, f"golden_raw_k{args.k}.bin"),
                             data["test"]["lengths"], data["test"]["relative_times"], X, args.k)

        # ---- fp32 must reproduce XGBoost, or nothing below is meaningful --------
        mine = ref_predict(nodes, leaves, node_base, leaf_base, X, n_class)
        err = float(np.abs(mine - ref).max())
        print(f"\nfp32 blob vs XGBoost: max abs margin error {err:.3g}", end="  ")
        if err > args.tol:
            bad = np.unravel_index(np.abs(mine - ref).argmax(), mine.shape)
            sys.exit(f"FAIL (> {args.tol:g})\n  worst at row {bad[0]} class {bad[1]}: "
                     f"{mine[bad]:.6g} vs {ref[bad]:.6g}")
        print("OK")

        ref_arg = ref.argmax(1)
        ref_acc = float((ref_arg == y).mean())
        print(f"  reference accuracy on the golden rows: {100 * ref_acc:.2f}%")

        report.update(test_rows=len(y), reference=classification_metrics(y, ref_arg, n_class),
                      raw_feature_golden=args.feature_schema == "legacy" or
                      (args.feature_schema == "len_stats" and data is not None))

    # ---- emit each encoding and price it -----------------------------------
    print()
    for fmt_name in args.formats:
        fmt = {"fp32": FMT_FP32, "fp16": FMT_FP16, "int8": FMT_INT8}[fmt_name]
        enc, scale = encode_leaves(leaves, fmt,
                                   clip=int8_clip if fmt == FMT_INT8 else None)

        path = os.path.join(args.out, f"{name}_{fmt_name}.blob")
        size = write_blob(path, nodes, enc, node_base, leaf_base, fmt, scale,
                          n_class, n_features, per_class)

        report["formats"][fmt_name] = {
            "path": os.path.abspath(path), "bytes": size, "MiB": size / 2**20, "scale": scale}
        print(f"{fmt_name}: {size / 2**20:6.2f} MiB total, leaves {enc.nbytes / 2**20:5.2f} MiB")
        if args.verify:
            if fmt == FMT_INT8:
                got = ref_predict(nodes, enc.astype(np.int32), node_base, leaf_base,
                                  X, n_class).astype(np.float32) * scale
            else:
                got = ref_predict(nodes, enc.astype(np.float32), node_base,
                                  leaf_base, X, n_class)
            arg = got.argmax(1)
            report["formats"][fmt_name].update(
                max_margin_error=float(np.abs(got - ref).max()),
                argmax_agreement=float((arg == ref_arg).mean()),
                **classification_metrics(y, arg, n_class))
            print(f"      max |margin - xgboost| {np.abs(got - ref).max():.3g}   "
                  f"argmax agrees {100 * (arg == ref_arg).mean():6.2f}%   "
                  f"accuracy {100 * (arg == y).mean():5.2f}% "
                  f"({100 * ((arg == y).mean() - ref_acc):+.2f} pt)")
        if fmt == FMT_INT8:
            print(f"      global scale {scale:.6g}, clip {int8_clip:.6g} "
                  f"(peak leaf weight {float(np.abs(leaves).max()):.6g}, "
                  f"{100 * float((np.abs(leaves) > int8_clip).mean()):.4f}% "
                  f"of leaves saturate)")
        print(f"      -> {path}")

    if args.verify:
        print(f"\ngolden     -> {os.path.join(args.out, f'golden_k{args.k}.bin')}")
        if args.feature_schema == "legacy" or (args.feature_schema == "len_stats" and data is not None):
            print(f"golden raw -> {os.path.join(args.out, f'golden_raw_k{args.k}.bin')}")
        else:
            print("selected4: golden validates inference; live packet feature builder is not covered")
    with open(os.path.join(args.out, f"{name}_export.json"), "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
