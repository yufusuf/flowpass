#!/bin/bash
# Bench every model exported by models/tree_classifier/export_depth_trees.sh on
# the Arm cores. Each model is checked against XGBoost (fp32 --verify) first; a
# failed check stops the run. Override any setting from the environment, e.g.
#   PRESSURE=512 WORKERS="8" ./arm/bench_depth_trees.sh
set -euo pipefail
cd "$(dirname "$0")/.."

BENCH=${BENCH:-./build/arm/gbdt_bench}
DIR=${DIR:-results/exports}
LOGDIR=${LOGDIR:-results/arm}
mkdir -p "$LOGDIR"
FORMATS=${FORMATS:-"fp32 fp16 int8"}
WORKERS=${WORKERS:-"2 4 8 16"}
ITERS=${ITERS:-100000}
PRESSURE=${PRESSURE:-0}
LOG=$LOGDIR/bench_$(date +%Y%m%d_%H%M%S).txt

extra=(--huge)
if [ "$PRESSURE" -gt 0 ]; then
	extra+=(--pressure "$PRESSURE")
fi

{
	echo "formats=$FORMATS workers=$WORKERS iters=$ITERS pressure=${PRESSURE}MiB"
	for m in "$DIR"/*/; do
		tag=$(basename "$m")
		golden=$m/golden_k12.bin

		echo
		echo "=== $tag"
		"$BENCH" -m "$m/${tag}_fp32.blob" -g "$golden" --verify | grep -E "margin error|argmax|accuracy"
		for f in $FORMATS; do
			for w in $WORKERS; do
				"$BENCH" -m "$m/${tag}_$f.blob" -g "$golden" -w "$w" -n "$ITERS" "${extra[@]}" |
					grep -E "^(fp32|fp16|int8) "
			done
		done
	done
} 2>&1 | tee "$LOG"

echo "log: $LOG"
