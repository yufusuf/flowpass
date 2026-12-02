#!/bin/bash
# Level C: the full system on the two-host testbed. Run on Host A (the host
# behind the classifier's BlueField-3), with the TRex server already running
# on Host B (tests/test_config.yaml) and flowpass built on the BlueField
# (repro/README.md). For each run the script starts the classifier on the
# BlueField, sweeps the offered load with TRex, stops the classifier and puts
# its log next to the TRex/ethtool CSVs under results/system/<run>/.
#   PY=/path/to/python repro/c_system.sh                 # all runs
#   PY=/path/to/python repro/c_system.sh stress_2off     # one run
#   SUFFIX=_rep1 PY=... repro/c_system.sh stress_2off   # repeat, into results/system/stress_2off_rep1
#   SWEEP=../repro/sweep_latency_108k.yaml ...           # replace the run's sweep file (relative to tests/)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
PY=${PY:-python}
BF=${BF:-ubuntu@192.168.100.2}          # ssh target of the BlueField's Arm
BF_DIR=${BF_DIR:-flowpass}               # flowpass checkout on the BlueField, relative to ~
DEV=${DEV:-mlx5_bond_0}                  # IB device of the uplink
OUT_REP=${OUT_REP:-pf0hpf}               # representor towards the host
MODEL=${MODEL:-results/exports/gbdt_len_stats_k12_d6_lr0.2_t300/gbdt_len_stats_k12_d6_lr0.2_t300_int8.blob}
OUT=$ROOT/results/system

# Settings shared by every run: 2^17 flow entries per worker, 2^14-deep feature
# rings, rules for both directions at the K-th packet, removed after 2 s idle.
COMMON="-d $DEV --huge --flow-log 17 --ring-log 14 --poll event --offload --offload-idle-sec 2 --out $OUT_REP -m $MODEL"

# name | sweep file (relative to tests/) | layout
RUNS=(
	"latency_3inf|sweep_latency_handshake.yaml|-w 2 -i 3"
	"latency_4inf|sweep_latency_handshake.yaml|-w 2 -i 4"
	"latency_6inf|sweep_latency_handshake.yaml|-w 2 -i 6"
	"stress_2off|sweep_churn_handshake.yaml|-w 4 -i 8 --offload-threads 2"
	"stress_1off|../repro/sweep_stress_1off.yaml|-w 4 -i 8 --offload-threads 1"
)

stop_classifier() {
	ssh "$BF" 'sudo pkill -INT -x classifier || true
		for _ in $(seq 60); do pgrep -x classifier >/dev/null || exit 0; sleep 1; done
		# After a stress run, shutdown can hang draining the rule queues
		# ("hws flow queue depletion failed"); the measurement is over by then.
		echo "classifier still stopping after 60 s, killing it" >&2
		sudo pkill -KILL -x classifier; sleep 2'
}

run() {
	local name=$1 sweep=$2 layout=$3 log=/tmp/flowpass_$1.log
	local dest=$OUT/$name${SUFFIX:-}
	echo "=== $name${SUFFIX:-}: $layout"
	rm -rf "${dest:?}"; mkdir -p "$dest"
	stop_classifier
	# Only the classifier goes to the background, with all three streams
	# redirected, so ssh returns at once.
	ssh -n "$BF" "cd $BF_DIR; rm -f $log; sudo nohup taskset -c 15 ./build/arm/classifier $COMMON $layout \
		> $log 2>&1 < /dev/null &"
	# Ready once the first per-second report is printed.
	for _ in $(seq 120); do
		ssh "$BF" "grep -q report_loop $log" && break
		ssh "$BF" "pgrep -x classifier >/dev/null" || { ssh "$BF" "tail -20 $log"; exit 1; }
		sleep 1
	done
	(cd tests && "$PY" sweep.py "$sweep" --save --output-dir "$dest")
	local dir; dir=$(ls -d "$dest"/*/ | tail -1)
	scp -q "$BF:$log" "$dir/classifier.log"
	stop_classifier
	echo "$name${SUFFIX:-}: $dir"
}

for r in "${RUNS[@]}"; do
	IFS='|' read -r name sweep layout <<< "$r"
	if [ $# -eq 0 ] || [[ " $* " == *" $name "* ]]; then
		run "$name" "${SWEEP:-$sweep}" "$layout"
	fi
done
