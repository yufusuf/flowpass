#!/bin/bash
# Split each depth_trees model's classification time into tree walk and leaf
# work: gbdt_bench_walk (walk only) and gbdt_bench (full) on the same model,
# back to back. The walk is identical for every leaf format, so it runs once
# per model. Override any setting from the environment, e.g.
#   FORMATS="int8" ./arm/bench_walk.sh
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD=${BUILD:-./build/arm}
DIR=${DIR:-results/exports}
LOGDIR=${LOGDIR:-results/arm}
mkdir -p "$LOGDIR"
FORMATS=${FORMATS:-"int8 fp16 fp32"}
WORKERS=${WORKERS:-8}
ITERS=${ITERS:-100000}
LOG=$LOGDIR/bench_walk_$(date +%Y%m%d_%H%M%S).txt

{
	echo "formats=$FORMATS workers=$WORKERS iters=$ITERS"
	for m in "$DIR"/*/; do
		tag=$(basename "$m")
		golden=$m/golden_k12.bin

		echo
		echo "=== $tag"
		echo "--- walk"
		"$BUILD/gbdt_bench_walk" -m "$m/${tag}_int8.blob" -g "$golden" -w "$WORKERS" -n "$ITERS" --huge |
			grep -E "^(fp32|fp16|int8) "
		echo "--- full"
		for f in $FORMATS; do
			"$BUILD/gbdt_bench" -m "$m/${tag}_$f.blob" -g "$golden" -w "$WORKERS" -n "$ITERS" --huge |
				grep -E "^(fp32|fp16|int8) "
		done
	done
} 2>&1 | tee "$LOG"

echo "log: $LOG"
