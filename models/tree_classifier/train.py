#!/usr/bin/env python
"""Train XGBoost trees from PCAPs or NumPy dataset splits."""
import argparse
from pathlib import Path
import time

import numpy as np

if __package__:
    from .features import (atomic_json, prepare_captures, prepare_npy, sidechannel_features,
                           build_periodic_length_features)
else:
    from features import (atomic_json, prepare_captures, prepare_npy, sidechannel_features,
                          build_periodic_length_features)

HERE = Path(__file__).resolve().parent
THREADS = 8
WORKERS = 8
SPLIT_SEED = 0


def parameters(depth, lr, classes, device, threads, strategy):
    return {"objective": "multi:softprob", "num_class": classes,
            "multi_strategy": strategy, "eval_metric": "mlogloss",
            "tree_method": "hist", "device": device, "max_depth": depth,
            "eta": lr, "subsample": 0.8, "colsample_bytree": 0.8,
            "min_child_weight": 2.0, "reg_lambda": 1.0, "seed": 0, "nthread": threads}


def scores(y, probability, classes):
    from sklearn.metrics import accuracy_score, f1_score
    prediction = probability.argmax(1)
    return {"n": len(y), "accuracy": float(accuracy_score(y, prediction)),
            "macro_f1": float(f1_score(y, prediction, labels=np.arange(classes), average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, prediction, average="weighted", zero_division=0))}


def model_cost(booster, best_iteration, n_class=120):
    """Estimate FP32 leaf and node storage for the deployed tree prefix."""
    vector_leaf = "multi_output_tree" in str(booster.save_config())

    # Count only the exported tree prefix.
    dump = booster.get_dump(dump_format="json")
    per_round = 1 if vector_leaf else n_class
    dump = dump[:(best_iteration + 1) * per_round]
    n_trees = len(dump)

    # Counted by token, not by json.loads: XGBoost elides the middle of a
    # vector leaf with a literal "..." ([0.059, -0.078, ..., 0.064]), which is
    # not valid JSON, so multi-target dumps cannot be parsed as such.
    n_nodes = n_leaves = widest = 0
    for t in dump:
        nodes = t.count('"nodeid"')
        n_nodes += nodes
        n_leaves += t.count('"leaf"')
        widest = max(widest, nodes)

    per_leaf = n_class if vector_leaf else 1
    leaf_bytes = n_leaves * per_leaf * 4          # float32 leaf values
    node_bytes = (n_nodes - n_leaves) * 12        # feature id + threshold + child
    total_mb = (leaf_bytes + node_bytes) / 2 ** 20

    return {"n_trees": n_trees, "n_nodes": n_nodes, "n_leaves": n_leaves,
            "max_nodes_per_tree": widest, "vector_leaf": vector_leaf,
            "floats_per_leaf": per_leaf,
            "est_model_mb": round(total_mb, 2),
            "frac_of_bf3_llc": round(total_mb / 16.0, 3)}


def lightgbm_parameters(depth, lr, classes, threads, defaults=False):
    if defaults:
        # LightGBM's own defaults: 31 leaves, unlimited depth, no bagging or
        # feature subsampling, no L2, min_data_in_leaf=20.
        return {"objective": "multiclass", "num_class": classes, "metric": "multi_logloss",
                "learning_rate": lr, "seed": 0, "num_threads": threads, "verbosity": -1}
    # Mirrors parameters(): depth-limited trees, same row/column sampling and
    # L2; min_sum_hessian_in_leaf is LightGBM's min_child_weight.
    return {"objective": "multiclass", "num_class": classes, "metric": "multi_logloss",
            "max_depth": depth if depth else -1, "num_leaves": 2 ** depth if depth else 31,
            "learning_rate": lr, "bagging_fraction": 0.8, "bagging_freq": 1,
            "feature_fraction": 0.8, "min_sum_hessian_in_leaf": 2.0, "lambda_l2": 1.0,
            "seed": 0, "num_threads": threads, "verbosity": -1}


def lightgbm_cost(booster, rounds, n_class):
    """FP32 leaf and node storage for the first `rounds` rounds (one tree per class per round)."""
    trees = booster.dump_model(num_iteration=rounds)["tree_info"]
    leaves = [t["num_leaves"] for t in trees]
    n_leaves, n_nodes = sum(leaves), sum(2 * n - 1 for n in leaves)
    total_mb = (n_leaves * 4 + (n_nodes - n_leaves) * 12) / 2 ** 20
    return {"n_trees": len(trees), "n_nodes": n_nodes, "n_leaves": n_leaves,
            "max_nodes_per_tree": max(2 * n - 1 for n in leaves), "vector_leaf": False,
            "floats_per_leaf": 1, "est_model_mb": round(total_mb, 2),
            "frac_of_bf3_llc": round(total_mb / 16.0, 3)}


def fit_lightgbm(args, manifest, data):
    import lightgbm as lgb
    family = manifest["feature_schema"]
    classes = len(manifest["classes"])
    names = data["train"]["names"].tolist()
    if data["valid"]["names"].tolist() != names:
        raise ValueError("feature orders differ")
    counts = np.bincount(data["train"]["y"], minlength=classes)
    if np.any(counts == 0):
        raise ValueError("class absent from training")
    weights = len(data["train"]["y"]) / (classes * counts)
    train = lgb.Dataset(data["train"]["X"], label=data["train"]["y"], weight=weights[data["train"]["y"]],
                        feature_name=names, free_raw_data=False)
    valid_set = lgb.Dataset(data["valid"]["X"], label=data["valid"]["y"], reference=train)
    defaults = args.engine == "lightgbm-defaults"
    k, depth = args.k, 0 if defaults else args.depth
    strategy, prefix = ("lightgbm_defaults", "lgbmdef") if defaults else ("lightgbm", "lgbm")
    rows = []
    for lr in args.lrs:
        rounds = 2**31 - 1 if args.until_convergence else max(args.rounds)
        params = lightgbm_parameters(depth, lr, classes, THREADS, defaults)
        budget_label = f"until convergence (patience={args.early_stopping_rounds})" if args.until_convergence else f"rounds={rounds}"
        print(f"TRAIN {strategy} {family} k={k} depth={depth} LR={lr:g} {budget_label}", flush=True)
        callbacks = [lgb.log_evaluation(100)]
        if args.until_convergence:
            callbacks.append(lgb.early_stopping(args.early_stopping_rounds, verbose=False))
        started = time.monotonic()
        booster = lgb.train(params, train, num_boost_round=rounds, valid_sets=[valid_set],
                            valid_names=["valid"], callbacks=callbacks)
        elapsed = time.monotonic() - started
        budgets = [booster.best_iteration] if args.until_convergence else args.rounds
        for budget in budgets:
            tag = f"{prefix}_{family}_k{k}_d{depth}_lr{lr:g}_r{budget}"
            path = args.out / f"gbdt_{tag}.txt"
            booster.save_model(path, num_iteration=budget)
            valid = booster.predict(data["valid"]["X"], num_iteration=budget)
            loaded = lgb.Booster(model_file=str(path))
            if loaded.feature_name() != names or loaded.current_iteration() != budget:
                raise ValueError("saved model feature schema or tree count differs")
            ncheck = min(128, len(valid))
            np.testing.assert_allclose(loaded.predict(data["valid"]["X"][:ncheck]), valid[:ncheck],
                                       rtol=1e-5, atol=1e-7)
            row = {"tag": tag, "family": family, "k": k, "depth": depth, "lr": lr,
                   "rounds": budget, "trees": budget * classes,
                   "strategy": strategy, "params": params, "model": str(path.resolve()),
                   "valid": scores(data["valid"]["y"], valid, classes),
                   "cost": lightgbm_cost(booster, budget, classes),
                   "fit_seconds": elapsed,
                   "rounds_cap": None if args.until_convergence else rounds,
                   "trained_rounds": booster.current_iteration(),
                   "prefix_verified_rows": len(valid), "reload_verified_rows": ncheck}
            rows.append(row)
            print(f"  {tag}: validation F1 {100 * row['valid']['macro_f1']:.3f}%", flush=True)
    return rows


def fit_models(args, manifest, data):
    if getattr(args, "engine", "xgboost").startswith("lightgbm"):
        return fit_lightgbm(args, manifest, data)
    import xgboost as xgb
    family = manifest["feature_schema"]
    classes = len(manifest["classes"])
    names = data["train"]["names"].tolist()
    if data["valid"]["names"].tolist() != names:
        raise ValueError("feature orders differ")
    counts = np.bincount(data["train"]["y"], minlength=classes)
    if np.any(counts == 0):
        raise ValueError("class absent from training")
    weights = len(data["train"]["y"]) / (classes * counts)
    matrices = {s: xgb.DMatrix(data[s]["X"], label=data[s]["y"], feature_names=names,
                              weight=weights[data[s]["y"]] if s == "train" else None,
                              nthread=THREADS) for s in ("train", "valid")}
    k, depth = args.k, args.depth
    rows = []
    for lr in args.lrs:
        rounds = 2**31 - 1 if args.until_convergence else max(args.rounds)
        params = parameters(depth, lr, classes, args.device, THREADS, args.multi_strategy)
        budget_label = f"until convergence (patience={args.early_stopping_rounds})" if args.until_convergence else f"rounds={rounds}"
        print(f"TRAIN {args.multi_strategy} {family} k={k} depth={depth} LR={lr:g} {budget_label}", flush=True)
        started = time.monotonic()
        booster = xgb.train(params, matrices["train"], num_boost_round=rounds,
                            evals=[(matrices["valid"], "valid")],
                            early_stopping_rounds=args.early_stopping_rounds if args.until_convergence else None,
                            verbose_eval=100)
        elapsed = time.monotonic() - started
        budgets = [booster.best_iteration + 1] if args.until_convergence else args.rounds
        for budget in budgets:
            model = booster[:budget]
            tag = f"{family}_k{k}_d{depth}_lr{lr:g}_t{budget}"
            if args.multi_strategy == "one_output_per_tree":
                tag = f"scalar_{family}_k{k}_d{depth}_lr{lr:g}_r{budget}"
            model.set_attr(protocol=manifest["source_type"], feature_schema=family,
                           packet_budget=str(k), direction=manifest["direction"])
            path = args.out / f"gbdt_{tag}.json"
            model.save_model(path)
            valid = model.predict(matrices["valid"])
            np.testing.assert_allclose(valid, booster.predict(matrices["valid"], iteration_range=(0, budget)),
                                       rtol=1e-6, atol=1e-7)
            loaded = xgb.Booster(model_file=path)
            loaded.set_param({"device": "cpu", "nthread": THREADS})
            if loaded.feature_names != names or loaded.num_boosted_rounds() != budget:
                raise ValueError("saved model feature schema or tree count differs")
            ncheck = min(128, len(valid))
            check = xgb.DMatrix(data["valid"]["X"][:ncheck], feature_names=names, nthread=THREADS)
            np.testing.assert_allclose(loaded.predict(check), valid[:ncheck], rtol=1e-5, atol=1e-7)
            row = {"tag": tag, "family": family, "k": k, "depth": depth, "lr": lr,
                   "rounds": budget, "trees": budget * (classes if args.multi_strategy == "one_output_per_tree" else 1),
                   "strategy": args.multi_strategy, "params": params, "model": str(path.resolve()),
                   "valid": scores(data["valid"]["y"], valid, classes),
                   "cost": model_cost(model, budget - 1, n_class=classes),
                   "fit_seconds": elapsed,
                   "rounds_cap": None if args.until_convergence else rounds, "trained_rounds": booster.num_boosted_rounds(),
                   "prefix_verified_rows": len(valid), "reload_verified_rows": ncheck}
            rows.append(row)
            print(f"  {tag}: validation F1 {100 * row['valid']['macro_f1']:.3f}%", flush=True)
    return rows


def evaluate_test(args, rows, classes, data):
    if getattr(args, "engine", "xgboost").startswith("lightgbm"):
        import lightgbm as lgb
        for row in rows:
            proba = lgb.Booster(model_file=row["model"]).predict(data["X"], num_threads=THREADS)
            row["test"] = scores(data["y"], proba, classes)
        return
    import xgboost as xgb
    # Evaluate held-out test data after all fits finish.
    matrix = xgb.DMatrix(data["X"], feature_names=data["names"].tolist(), nthread=THREADS)
    for row in rows:
        model = xgb.Booster(model_file=row["model"])
        model.set_param({"device": args.device, "nthread": THREADS})
        proba = model.predict(matrix)
        row["test"] = scores(data["y"], proba, classes)


def write_summary(out, result):
    dataset = result["dataset"]
    rows = sorted(result["models"], key=lambda row: (-row["valid"]["macro_f1"], row["trees"], row["lr"]))
    sizes = dataset["split_sizes"]
    split = (f"Random 80/10/10 within each class, seed {dataset['split_seed']}"
             if dataset["type"] == "pcaps" else "Supplied train/validation/test splits")
    lines = ["# Tree training results", "",
             f"Dataset: `{dataset['path']}` ({dataset['type']}).",
             f"{len(dataset['classes'])} classes; first {dataset['k']} packet slots per flow. "
             f"Train: {sizes['train']:,}; validation: {sizes['valid']:,}; test: {sizes['test']:,}.",
             f"Split: {split}.", "",
             "Models are ordered by validation macro-F1. Scores below are percentages.", "",
             "| Model | LR | Rounds kept | Trees | Valid F1 | Test F1 | Test accuracy | Estimated FP32 MiB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        strategy = row.get("strategy") or row["params"]["multi_strategy"]
        kind = {"multi_output_tree": "MoT", "lightgbm": "LightGBM",
                "lightgbm_defaults": "LightGBM defaults"}.get(strategy, "Standard")
        label = f"{kind} d{row['depth']}"
        filename = Path(row["model"]).name
        rounds = row.get("rounds", row["trees"])
        lines.append(f"| [{label}]({filename}) | {row['lr']:g} | {rounds:,} | {row['trees']:,} | "
                     f"{100 * row['valid']['macro_f1']:.3f} | {100 * row['test']['macro_f1']:.3f} | "
                     f"{100 * row['test']['accuracy']:.3f} | {row['cost']['est_model_mb']:.2f} |")
    if rows:
        best = rows[0]
        lines += ["", f"Highest validation macro-F1: [{best['tag']}]({Path(best['model']).name})."]
        if any(row.get("rounds_cap") is None for row in rows):
            lines += ["Convergence runs retain the iteration with the lowest validation log-loss."]
    lines += ["", "FP32 sizes are analytical estimates, not exported blob sizes. "
              "This training run does not measure ARM inference performance.",
              "", "Full settings and scores: [result.json](result.json)."]
    (Path(out) / "RESULTS.md").write_text("\n".join(lines) + "\n")


def write_results(args, rows, manifest):
    rows.sort(key=lambda row: (-row["valid"]["macro_f1"], row["trees"], row["lr"]))
    dataset = {"path": str(args.dataset), "type": args.dataset_type, "k": args.k,
               "features": args.features,
               "split_seed": SPLIT_SEED, "limit_per_class": None,
               "classes": manifest["classes"], "split_sizes": manifest["split_sizes"],
               "split_unit": manifest.get("split_unit", "supplied")}
    result = {"dataset": dataset, "models": rows}
    atomic_json(args.out / "result.json", result)
    write_summary(args.out, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset folder; see --dataset-type")
    parser.add_argument("--dataset-type", choices=("pcaps", "npy"), default="pcaps",
                        help="Class folders of PCAPs, or existing train/valid/test NumPy splits (default: pcaps)")
    parser.add_argument("--features", choices=("sidechannel", "periodic", "packet_bytes"), default="sidechannel",
                        help="sidechannel: signed lengths + 12 summaries; periodic: sidechannel + sin/cos of "
                             "each length at periods 2..4096; packet_bytes: length, TTL, TCP window, "
                             "relative ACK per packet (pcaps only) (default: sidechannel)")
    parser.add_argument("--k", type=int, default=12, help="Packets per flow (default: 12)")
    parser.add_argument("--skip-client-hello", action="store_true",
                        help="Drop client payload packets sent before the first server payload (pcaps only)")
    parser.add_argument("--depth", type=int, default=4, help="Maximum tree depth; 0 means unlimited (default: 4)")
    parser.add_argument("--out", type=Path, default=HERE.parent.parent / "results" / "model" / time.strftime("tree_%Y%m%d_%H%M%S"))
    parser.add_argument("--lrs", nargs="+", type=float, default=[0.1, 0.2])
    parser.add_argument("--trees", "--rounds", dest="rounds", nargs="+", type=int, default=None,
                        help="Boosting rounds; standard multiclass training builds one tree per class per round")
    parser.add_argument("--until-convergence", action="store_true",
                        help="Train until validation log-loss stops improving; no fixed round budget")
    parser.add_argument("--early-stopping-rounds", type=int, default=50,
                        help="Patience for --until-convergence (default: 50)")
    parser.add_argument("--multi-strategy", choices=("multi_output_tree", "one_output_per_tree"),
                        default="multi_output_tree", help="Vector leaves or standard per-class trees")
    parser.add_argument("--engine", choices=("xgboost", "lightgbm", "lightgbm-defaults"), default="xgboost",
                        help="lightgbm: per-class trees with num_leaves=2^depth, CPU only; "
                             "lightgbm-defaults: LightGBM's own tree settings, ignores --depth; "
                             "both ignore --multi-strategy and --device (default: xgboost)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.until_convergence and args.rounds is not None:
        parser.error("choose --until-convergence or --rounds/--trees")
    if args.rounds is None:
        args.rounds = [] if args.until_convergence else [200, 300, 400, 500]
    args.lrs, args.rounds = sorted(set(args.lrs)), sorted(set(args.rounds))
    if args.depth < 0:
        parser.error("depth must be nonnegative (0 means unlimited)")
    if min(args.rounds + [args.k, args.early_stopping_rounds]) <= 0:
        parser.error("round counts, k, and patience must be positive")
    if any(not np.isfinite(lr) or lr <= 0 for lr in args.lrs):
        parser.error("learning rates must be finite and positive")
    if args.dataset_type == "npy" and args.features == "packet_bytes":
        parser.error("packet_bytes needs packet headers; use --dataset-type pcaps")
    args.dataset = args.dataset.resolve()
    if not args.dataset.is_dir():
        parser.error(f"dataset folder does not exist: {args.dataset}")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.dataset_type == "pcaps":
        manifest, data = prepare_captures(args.dataset, seed=SPLIT_SEED, workers=WORKERS, k=args.k,
                                          skip_client_hello=args.skip_client_hello)
    else:
        manifest, data = prepare_npy(args.dataset, k=args.k)
    if args.features != "packet_bytes":
        # Schema names as saved in the models; export_gbdt.py knows "len_stats" only.
        schema, build = {"sidechannel": ("len_stats", sidechannel_features),
                         "periodic": ("len_stats_periodic", build_periodic_length_features)}[args.features]
        manifest["feature_schema"] = schema
        for values in data.values():
            X, names = build(values["lengths"], k=args.k)
            values["X"], values["names"] = X, np.asarray(names)
    classes = len(manifest["classes"])
    rows = fit_models(args, manifest, data)
    evaluate_test(args, rows, classes, data["test"])
    write_results(args, rows, manifest)
    print(f"COMPLETE: {len(rows)} models. Results: {args.out / 'result.json'}", flush=True)



if __name__ == "__main__":
    main()
