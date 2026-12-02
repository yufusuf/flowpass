#!/bin/bash
# Export the depth x tree-count models to ARM blobs, one folder per model
# (each export writes its own golden_k12.bin, so they cannot share a folder).
# Run on the host from anywhere; then copy results/exports to the BlueField and
# run repro/b_arm.sh there.
set -euo pipefail
cd "$(dirname "$0")"

RUNS=../../results/model
OUT=../../results/exports

# Depths 5-7 at learning rate 0.2, every tree count from 100 up.
models=()
for d in 5 6 7; do
	for t in 100 150 200 300 400 500; do
		run=depths_fixed
		models+=("$run/d$d/gbdt_len_stats_k12_d${d}_lr0.2_t$t.json")
	done
done

for m in "${models[@]}"; do
	tag=$(basename "$m" .json)
	echo "=== $tag"
	mkdir -p "$OUT/$tag"
	python export_gbdt.py --model "$RUNS/$m" --verify --out "$OUT/$tag" 2>&1 | tee "$OUT/$tag/export.log"
done
