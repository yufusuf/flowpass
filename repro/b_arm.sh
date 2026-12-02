#!/bin/bash
# Level B: inference speed on the BlueField-3 Arm cores, no traffic. Run on the
# BlueField from the flowpass root after building (repro/README.md) and copying
# results/exports from level A. Logs go to results/arm/.
#   repro/b_arm.sh
# 1. Every exported model: checked against XGBoost, then timed with 2/4/8/16
#    threads in each leaf format (18.4 us int8 median with 2 threads,
#    Fig. 3b, the core-scaling sentence).
# 2. Tree walk vs. leaf work, 8 threads (Fig. 2, Table III vector-leaf times).
# 3. One tree per class, 8 threads (Table III, per-class times), if its file
#    is in results/exports_per_class.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/arm

WORKERS="2 4 8 16" FORMATS="fp32 fp16 int8" ITERS=100000 bash arm/bench_depth_trees.sh
WORKERS=8 FORMATS="int8 fp16 fp32" ITERS=100000 bash arm/bench_walk.sh

P=results/exports_per_class
T=gbdt_scalar_len_stats_k12_d6_lr0.2_r198
if [ -f "$P/${T}_fp32.blob" ]; then
	{
		./build/arm/gbdt_bench -m "$P/${T}_fp32.blob" -g "$P/golden_k12.bin" --verify
		./build/arm/gbdt_bench -m "$P/${T}_fp32.blob" -g "$P/golden_k12.bin" -w 8 -n 100000 --huge
		./build/arm/gbdt_bench_walk -m "$P/${T}_fp32.blob" -g "$P/golden_k12.bin" -w 8 -n 100000 --huge
	} 2>&1 | tee results/arm/per_class.txt
fi
