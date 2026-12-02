# FlowPass

Code and results for the NOMS 2027 paper on classifying encrypted flows on a
BlueField-3 DPU. The Arm cores see only the first packets of each flow. A tree
model classifies the flow from its packet lengths, and NIC rules then forward
the rest of the flow in hardware.

To reproduce the paper's numbers, see [repro/README.md](repro/README.md). Each
table and figure has a command. The numbers from our own run are below.
`results/model/` and `results/system/` hold the raw outputs behind them.

| Folder | What it holds |
|---|---|
| `arm/` | Code that runs on the BlueField-3 Arm cores: the classifier (`classifier.c`, `rx_engine.*`, `flow/`), the tree runtime (`gbdt.*`, format in `gbdt-blob-format.md`) and its benchmarks |
| `models/tree_classifier/` | Training (`train.py`, `features.py`), export to the Arm runtime (`export_gbdt.py`), evaluation and plots |
| `models/nepco_baseline/` | Rebuilds NePCO's data splits, so our trees can be trained on them |
| `models/data/` | Scripts that turn the MAWI trace into flow statistics and workloads; dataset download helper |
| `tests/` | Traffic generation (TRex profiles and workloads), test runner, sweeps and plots |
| `repro/` | One script per level of hardware |
| `results/` | Raw outputs of our run: training runs (`model/`) and testbed runs (`system/`) |

## Results of our run

### Models (level A)

**Table I.** SUGAR's flow-level splits of CSTNET-TLS 1.3 (120 classes), mean
over the three splits.

| Trees | Features | Macro-F1 (%) | Accuracy (%) |
|---|---|---:|---:|
| Lengths | first 5 packets | 67.2 | 68.6 |
| Lengths | first 12 packets | 72.0 | 74.6 |
| Lengths + header fields | first 5 packets | 75.9 | 78.1 |

With header fields, the TCP window takes 39.2% of the trees' total gain, the IP
TTL 19.1% and the length statistics 26.0%.

**Table II.** Validation macro-F1 by number of packets K (depth 6, 300 trees).

| K | 4 | 8 | 12 | 16 | 20 |
|---|---:|---:|---:|---:|---:|
| Macro-F1 (%) | 66.5 | 83.3 | 85.2 | 85.3 | 85.6 |

Best validation macro-F1 by tree depth (100–500 trees): depth 4: 84.4,
depth 5: 85.2, depth 6: 85.4, depth 7: 85.3.

**Table III.** K = 12, depth 6. Times are per flow on the Arm cores (fp32, 8
threads).

| Model | Trees | Test macro-F1 (%) | Walk time (µs) | Total time (µs) |
|---|---:|---:|---:|---:|
| Vector leaf | 300 | 84.5 | 8.2 | 47.1 |
| One tree per class | 23,760 | 84.7 | 884.7 | 983.0 |

**Deployed model** (vector leaf, 300 trees, int8 leaves):
- test macro-F1 84.6%; int8 changes macro-F1 by at most 0.2 points (300–500 trees);
- 124 test flows are shorter than K = 12 packets, and 83.9% of them are classified correctly.

**Table IV.** Trees (lengths of the first 5 packets) on NePCO's own splits.

| Dataset | Macro-F1 (%) |
|---|---:|
| CSTNET-120 | 75.6 |
| CSTNET-20 | 90.5 |

**MAWI trace** (samplepoint-F, 2026-08-16 14:00, Fig. 4): 73,221 TCP/443 flows
with 206 packets per flow on average. Flows under 17 packets are 25.7% of flows
but carry 1.28% of packets. Flows over 1,000 packets carry 80.1% of packets.

### Arm cores (level B)

| Measurement | Result |
|---|---|
| Deployed model, time per flow (int8, 2 threads) | median 18.4 µs, p99 26.6 µs |
| Flows per second per core | 50.9k |
| int8 speed-up over fp32, 300–500 trees (8 threads) | 2.17–2.68× |
| Throughput with 16 threads vs. 2, relative to linear | 1.02 |
| Share of time spent on leaf rows, fp32 / int8 | 82.6% / 53.0% |

### System (level C)

**MAWI-shaped run at 108k new flows/s**, by number of inference cores (2
receive cores, 1 offload core each).

| Inference cores | 3 | 4 | 6 |
|---|---:|---:|---:|
| Gbps at the DPU (L1) | 194.6 | 195.1 | 195.2 |
| Mpps at the DPU | 21.66 | 21.74 | 21.74 |
| Packets forwarded in hardware (%) | 92.24 | 92.24 | 92.23 |
| Mpps on the Arm cores | 1.69 | 1.69 | 1.69 |
| Rules installed per second | 156.7k | 157.0k | 157.1k |
| Rejected rules / dropped feature vectors | 0 / 0 | 0 / 0 | 0 / 0 |

**Fig. 5.** Time from a flow's 12th packet to its verdict, median / p99 (µs).

| New flows/s (Gbps) | 3 inference cores | 4 inference cores | 6 inference cores |
|---|---:|---:|---:|
| 25k (46) | 24.6 / 43.0 | 22.5 / 34.8 | 22.5 / 30.7 |
| 50k (92) | 24.6 / 47.1 | 22.5 / 38.9 | 22.5 / 30.7 |
| 100k (185) | 31.7 / 108.5 | 23.6 / 49.2 | 22.5 / 32.8 |
| 108k (195) | 32.8 / 122.9 | 23.6 / 51.2 | 22.5 / 32.8 |

**Fig. 6.** Stress test with 17-packet flows (4 receive, 8 inference, 2 offload
cores).

| New flows/s offered | 200k | 250k | 300k | 350k | 400k | 450k |
|---|---:|---:|---:|---:|---:|---:|
| Classified per second | 200k | 250k | 300k | 350k | 374k | 379k |
| Dropped feature vectors per second | 0 | 0 | 0 | 0 | 26k | 69k |
| Verdict p99 (µs) | 47 | 57 | 72 | 86 | – | – |

The stress test repeated five times (`results/system/stress_2off_rep1` to
`_rep5`). The 95% confidence interval is mean ± t·s/√n, with Student's t at 4
degrees of freedom.

| Measurement | Mean | 95% CI | Range |
|---|---:|---:|---:|
| Verdict p50 at 300k (µs) | 27.8 | 26.2–29.5 | 26.6–29.7 |
| Verdict p99 at 300k (µs) | 71.7 | 66.0–77.3 | 65.5–77.8 |
| Verdict p50 at 350k (µs) | 41.4 | 38.6–44.2 | 38.9–45.1 |
| Verdict p99 at 350k (µs) | 107.7 | 102.8–112.7 | 104.5–114.7 |
| Inference saturation (k/s) | 378.1 | 374.6–381.6 | 374.6–382.2 |
