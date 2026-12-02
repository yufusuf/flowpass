#!/usr/bin/env python
"""Collect the depth x tree-count study into CSVs and one Markdown summary.

Reads the training runs under results/model/depths_fixed, the export reports
under results/exports, and one Arm bench log. Writes training.csv, bench.csv,
export_formats.csv and depth_trees.md to results/model.

Usage: python tabulate_depth_trees.py BENCH_LOG
"""
import argparse
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent.parent / "results" / "model"
EXPORTS = HERE.parent.parent / "results" / "exports"
FORMATS = ("fp32", "fp16", "int8")


def read_training():
    rows = {}
    for path in sorted(RUNS.glob("depths_*/d*/result.json")):
        run = path.parent.parent.name
        for m in json.loads(path.read_text())["models"]:
            key = (run == "depths_untilconv", m["depth"], m["lr"], m["rounds"])
            # depths_fixed and depths_fixed_low share 100 and 200 trees at lr 0.2;
            # same seed, same numbers, so keep the first.
            rows.setdefault(key, {
                "run": run, "depth": m["depth"], "lr": m["lr"], "trees": m["rounds"],
                "valid_macro_f1": round(100 * m["valid"]["macro_f1"], 2),
                "test_macro_f1": round(100 * m["test"]["macro_f1"], 2),
                "test_accuracy": round(100 * m["test"]["accuracy"], 2),
                "nodes": m["cost"]["n_nodes"], "leaves": m["cost"]["n_leaves"],
                "fp32_mb": m["cost"]["est_model_mb"]})
    return sorted(rows.values(), key=lambda r: (r["run"] != "depths_untilconv", r["depth"], r["lr"], r["trees"]))


def read_bench(path):
    rows, model = [], None
    for line in Path(path).read_text().splitlines():
        m = re.match(r"=== gbdt_len_stats_k\d+_d(\d+)_lr([\d.]+)_t(\d+)", line)
        if m:
            model = (int(m[1]), float(m[2]), int(m[3]))
            continue
        m = re.match(r"(fp32|fp16|int8)\s+w=(\d+)\s+p50\s+(\S+) us\s+p90\s+(\S+) us\s+p99\s+(\S+) us\s+"
                     r"p999\s+(\S+) us\s+\|\s+(\S+) kflows/s\s+(\S+) kflows/s/core", line)
        if m:
            rows.append({"depth": model[0], "lr": model[1], "trees": model[2], "format": m[1],
                         "workers": int(m[2]), "p50_us": float(m[3]), "p90_us": float(m[4]),
                         "p99_us": float(m[5]), "p999_us": float(m[6]),
                         "kflows_total": float(m[7]), "kflows_per_core": float(m[8])})
    return rows


def read_exports():
    rows = []
    for path in sorted(EXPORTS.glob("*/*_export.json")):
        m = re.search(r"_d(\d+)_lr([\d.]+)_t(\d+)_export", path.name)
        report = json.loads(path.read_text())
        for fmt in FORMATS:
            v = report["formats"][fmt]
            rows.append({"depth": int(m[1]), "lr": float(m[2]), "trees": int(m[3]), "format": fmt,
                         "test_macro_f1": round(100 * v["macro_f1"], 2),
                         "test_accuracy": round(100 * v["accuracy"], 2),
                         "argmax_agreement": round(100 * v["argmax_agreement"], 2),
                         "blob_mib": round(v["MiB"], 2)})
    return sorted(rows, key=lambda r: (r["depth"], r["trees"], FORMATS.index(r["format"])))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    lines += ["| " + " | ".join(f"{c:.2f}" if isinstance(c, float) else str(c) for c in row) + " |"
              for row in rows]
    return lines


def grid(train, metric, lr, depths, trees):
    """Depth rows x tree-count columns of one metric from the fixed-budget runs."""
    cell = {(r["depth"], r["trees"]): r[metric] for r in train
            if r["run"] != "depths_untilconv" and r["lr"] == lr}
    return table(["Depth"] + [str(t) for t in trees],
                 [[d] + [f"{cell[(d, t)]:.1f}" if (d, t) in cell else "" for t in trees] for d in depths])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", type=Path)
    args = ap.parse_args()

    train, bench, exports = read_training(), read_bench(args.bench), read_exports()
    write_csv(RUNS / "training.csv", train)
    write_csv(RUNS / "bench.csv", bench)
    write_csv(RUNS / "export_formats.csv", exports)

    first = json.loads(next(RUNS.glob("depths_fixed/d*/result.json")).read_text())["dataset"]
    sizes = first["split_sizes"]
    conv = [r for r in train if r["run"] == "depths_untilconv"]
    fixed = [r for r in train if r["run"] != "depths_untilconv"]
    best = max((r for r in fixed if r["lr"] == 0.2), key=lambda r: r["valid_macro_f1"])
    test_f1 = {(r["depth"], r["trees"]): r["test_macro_f1"] for r in fixed if r["lr"] == 0.2}
    speed = {(r["depth"], r["trees"], r["format"], r["workers"]): r for r in bench}
    fmt_f1 = {(r["depth"], r["trees"], r["format"]): r for r in exports}
    benched = sorted({(r["depth"], r["trees"]) for r in bench})
    all_trees = sorted({r["trees"] for r in fixed})

    md = ["# Tree depth vs tree count", "",
          f"Dataset `{first['path']}`: {len(first['classes'])} classes, first {first['k']} packets per flow, "
          f"side-channel length features. Train {sizes['train']:,}, validation {sizes['valid']:,}, "
          f"test {sizes['test']:,} flows. XGBoost multi-output trees (one tree per round, 120-value leaves).", "",
          "Scores are macro-F1 in percent. Model selection uses validation; test is for reporting.", "",
          "Files: [training.csv](training.csv), [bench.csv](bench.csv), "
          "[export_formats.csv](export_formats.csv).", "",
          "## 1. Training until convergence (lr 0.2, patience 50)", "",
          "Each depth trains until validation log-loss stops improving.", ""]
    md += table(["Depth", "Trees", "Valid F1", "Test F1", "Test acc", "Size fp32 (MB)"],
                [[r["depth"], r["trees"], r["valid_macro_f1"], r["test_macro_f1"], r["test_accuracy"],
                  r["fp32_mb"]] for r in conv])
    md += ["", f"Every converged model has more trees than the best fixed-budget model "
               f"(depth {best['depth']}, {best['trees']} trees, test {best['test_macro_f1']}), "
               f"and none scores higher on test.", "",
           "## 2. Fixed tree budget (lr 0.2)", "", "Validation macro-F1:", ""]
    md += grid(train, "valid_macro_f1", 0.2, range(2, 8), all_trees)
    md += ["", "Test macro-F1:", ""]
    md += grid(train, "test_macro_f1", 0.2, range(2, 8), all_trees)
    md += ["", "Size at fp32 (MB):", ""]
    md += grid(train, "fp32_mb", 0.2, range(2, 8), all_trees)

    low_trees = sorted({r["trees"] for r in fixed if r["lr"] != 0.2})
    md += ["", "## 3. Learning rate at small tree counts (validation macro-F1)", ""]
    for lr in sorted({r["lr"] for r in fixed}):
        md += [f"lr {lr:g}:", ""] + grid(train, "valid_macro_f1", lr, range(5, 8), low_trees) + [""]

    md += ["## 4. Arm inference speed", "",
           "`gbdt_bench` on the BlueField-3 Arm cores: one pinned thread per core, shared model, huge pages, "
           "100k inferences per thread, no cache pressure. Inputs are ready-made feature rows; "
           "packet handling and feature building are not included.", "",
           "### int8, 8 workers (the clean per-core number)", ""]
    md += table(["Depth", "Trees", "Test F1 (fp32)", "p50 (µs)", "p99 (µs)", "Per core (k flows/s)",
                 "Total at 16 cores (k flows/s)"],
                [[d, t, test_f1[(d, t)], speed[(d, t, "int8", 8)]["p50_us"], speed[(d, t, "int8", 8)]["p99_us"],
                  speed[(d, t, "int8", 8)]["kflows_per_core"], speed[(d, t, "int8", 16)]["kflows_total"]]
                 for d, t in benched])
    md += ["", "### Per core by format, 8 workers (k flows/s)", ""]
    md += table(["Depth", "Trees"] + list(FORMATS),
                [[d, t] + [speed[(d, t, f, 8)]["kflows_per_core"] for f in FORMATS] for d, t in benched])
    workers = sorted({r["workers"] for r in bench})
    md += ["", "### int8 per core by worker count (k flows/s)", ""]
    md += table(["Depth", "Trees"] + [f"{w} workers" for w in workers],
                [[d, t] + [speed[(d, t, "int8", w)]["kflows_per_core"] for w in workers] for d, t in benched])

    md += ["", "## 5. Leaf format cost in accuracy (test set)", "",
           "fp32 matches XGBoost exactly on the Arm for every model. fp16 and int8 are scored by the "
           "exporter's reference traversal.", ""]
    md += table(["Depth", "Trees", "fp32 F1", "fp16 F1", "int8 F1", "int8 agrees with fp32 (%)",
                 "int8 blob (MiB)"],
                [[d, t] + [fmt_f1[(d, t, f)]["test_macro_f1"] for f in FORMATS] +
                 [fmt_f1[(d, t, "int8")]["argmax_agreement"], fmt_f1[(d, t, "int8")]["blob_mib"]]
                 for d, t in benched])
    md += ["", f"Bench log: `{args.bench.resolve().relative_to(HERE.parent.parent)}`.", ""]

    (RUNS / "depth_trees.md").write_text("\n".join(md))
    print(f"wrote {RUNS / 'depth_trees.md'} and 3 CSVs")


if __name__ == "__main__":
    main()
