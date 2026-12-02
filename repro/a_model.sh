#!/bin/bash
# Level A: everything that needs only a computer (a GPU makes training faster).
# Trains and exports every model the paper reports and writes the results under
# results/model and results/exports. Run from anywhere:
#   PY=/path/to/python repro/a_model.sh            # all steps
#   PY=/path/to/python repro/a_model.sh table2     # one step
# Steps: table1 table2 depths perclass export short table4 mawi
# Datasets are expected under models/data (see repro/README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
PY=${PY:-python}
DEVICE=${DEVICE:-cuda}
CST=models/data/CSTNET-TLS-1.3/pcaps/raw
OUT=results/model
mkdir -p "$OUT"
export PATH="$(dirname "$(command -v "$PY")"):$PATH"

STEPS=("$@")
want() { [ ${#STEPS[@]} -eq 0 ] || [[ " ${STEPS[*]} " == *" $1 "* ]]; }
fresh() { rm -rf "$1"; }   # train.py refuses to overwrite a run folder

# Table I, tree rows: SUGAR's published per-flow splits of CSTNET-TLS 1.3,
# three balanced training splits, shared test set, depth 6 until convergence.
# The lengths+headers run also writes the split-gain share per field.
if want table1; then
	for run in "lengths 5" "lengths 12" "lengths_headers 5"; do
		set -- $run
		d=$OUT/table1_${1}_k$2; fresh "$d"
		$PY models/tree_classifier/train_sugar_flow.py --datasets tls --modes balanced \
			--features "$1" --k "$2" --depth 6 --until-convergence --device "$DEVICE" --out "$d" \
			2>&1 | tee "$d.log"
	done
fi

# Table II: validation macro-F1 against K, depth 6, 300 rounds, lr 0.2.
if want table2; then
	for k in 4 8 12 16 20; do
		d=$OUT/ksweep/k$k; fresh "$d"; mkdir -p "$OUT/ksweep"
		$PY models/tree_classifier/train.py --dataset $CST --dataset-type pcaps --k $k --depth 6 \
			--lrs 0.2 --trees 300 --device "$DEVICE" --out "$d" 2>&1 | tee "$d.log"
	done
fi

# Depths 4-7 x tree counts at K = 12 (Fig. 3a, the depth paragraph, and the
# deployed model: depth 6, 300 trees).
if want depths; then
	mkdir -p "$OUT/depths_fixed"
	for depth in 4 5 6 7; do
		d=$OUT/depths_fixed/d$depth; fresh "$d"
		$PY models/tree_classifier/train.py --dataset $CST --dataset-type pcaps --k 12 --depth $depth \
			--lrs 0.2 --trees 100 150 200 300 400 500 --device "$DEVICE" --out "$d" 2>&1 | tee "$d.log"
	done
fi

# Table III, F1 of one tree per class: 198 rounds x 120 classes = 23,760 trees.
if want perclass; then
	d=$OUT/per_class; fresh "$d"
	$PY models/tree_classifier/train.py --dataset $CST --dataset-type pcaps --k 12 --depth 6 \
		--lrs 0.2 --trees 198 --multi-strategy one_output_per_tree --device "$DEVICE" --out "$d" \
		2>&1 | tee "$d.log"
fi

# Export depths 5-7 to the Arm runtime's files (fp32/fp16/int8), each checked
# against XGBoost (Fig. 3c, and the blobs level B benches).
if want export; then
	rm -rf results/exports
	bash models/tree_classifier/export_depth_trees.sh
fi

# Flows shorter than K in the test split (124 flows, 83.9% correct).
if want short; then
	$PY models/tree_classifier/eval_short_flows.py --dataset $CST 2>&1 | tee "$OUT/short_flows.txt"
fi

# Table IV, tree columns: NePCO's own CSTNET-120 and CSTNET-20 splits, 5 packets.
if want table4; then
	# CSTNET-20 is the first 20 CSTNET-TLS 1.3 classes in name order.
	if [ ! -d models/data/CSTNET-20 ]; then
		mkdir -p models/data/CSTNET-20
		for c in $(ls "$CST" | LC_ALL=C sort | head -20); do
			ln -s "../CSTNET-TLS-1.3/pcaps/raw/$c" "models/data/CSTNET-20/$c"
		done
	fi
	d=$OUT/table4_cstnet120; fresh "$d"
	(cd models/nepco_baseline && $PY trees_on_nepco_split.py --dataset "$ROOT/$CST" --nepco-seed 10 \
		--k 5 --depth 6 --lrs 0.2 --until-convergence --device "$DEVICE" --out "$ROOT/$d") 2>&1 | tee "$d.log"
	d=$OUT/table4_cstnet20; fresh "$d"
	(cd models/nepco_baseline && $PY trees_on_nepco_split.py --dataset "$ROOT/models/data/CSTNET-20" \
		--nepco-seed 8 --k 5 --depth 6 --lrs 0.2 --until-convergence --device "$DEVICE" --out "$ROOT/$d") \
		2>&1 | tee "$d.log"
fi

# Fig. 4: MAWI trace vs. generated workload. Builds the flow statistics from the
# raw trace (MAWI_PCAP), then plots them against the workload.
if want mawi; then
	: "${MAWI_PCAP:?set MAWI_PCAP to the MAWI trace (samplepoint-F, 2026-08-16 14:00)}"
	M=models/data/mawi
	J=results/mawi/202608161400_tls_flowstats_clean.json
	mkdir -p results/mawi
	$PY $M/mawi_flow_stats.py "$MAWI_PCAP" --port 443 --json results/mawi/202608161400_tls_flowstats.json \
		--json-clean "$J" 2>&1 | tee results/mawi/flowstats.log
	$PY $M/plot_mawi.py "$J" --workload tests/tls_handshake_workload.yaml --handshake 5 --out results/figs/mawi
fi
