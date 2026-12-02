# Reproducing the paper

There are three levels, depending on the hardware you have. Each level writes
into `results/`. The numbers from our own run are in the top-level
[README](../README.md); `results/model/` and `results/system/` hold its raw outputs.

| Level | Hardware | Script | Paper items |
|---|---|---|---|
| A | Any computer  | `repro/a_model.sh` | Tables I, II, IV; Table III accuracy; deployed model accuracy; short flows; Fig. 3a, 3c; Fig. 4 |
| B | One BlueField-3 | `repro/b_arm.sh` | Model time per flow; Table III times; Fig. 2; Fig. 3b; scaling with cores |
| C | Two hosts, each with a BlueField-3, connected directly | `repro/c_system.sh` | MAWI-shaped run at 108k new flows/s; Fig. 5 (latency); Fig. 6 (stress test) |

Model files aren't shipped. Levels B and C run the Arm model files that level
A's `depths export` steps write to `results/exports/`, so run those first.

## Software

- **Python 3.11** with `repro/requirements.txt`.
- **BlueField-3:** Ubuntu 24.04, DOCA 3.2.2 (with its DPDK), firmware 32.47.2682, gcc 13.3, meson 1.3.
- **Traffic generator:** TRex v3.08, sending from 24 cores.

## Data

Datasets aren't shipped. Put them under `models/data/`:

| Path | Dataset | Used by |
|---|---|---|
| `models/data/CSTNET-TLS-1.3/pcaps/raw/<class>/*.pcap` | CSTNET-TLS 1.3, ET-BERT's per-flow pcaps (120 classes, 46,372 flows). `models/data/download_cstnet.py` downloads them from the public Google Drive folder named in the script. | Tables II, III, IV, deployed model |
| `models/data/sugar/flow-level-classification/tls/` | SUGAR's published per-flow splits of CSTNET-TLS 1.3 | Table I |
| `models/data/CSTNET-20/` | First 20 CSTNET classes in name order; level A creates it | Table IV |
| MAWI trace, samplepoint-F, 2026-08-16 14:00 | Raw trace, from the MAWI archive; level A's `mawi` step turns it into flow statistics | Fig. 4 |

Downloading CSTNET-TLS 1.3 (about 11 GB):

```sh
curl -sL 'https://drive.google.com/embeddedfolderview?id=1BUo5TMRuXNvTqNYy0RLeHk4l4Q3BuzSk' \
    -o /tmp/cstnet-drive-embedded.html
python models/data/download_cstnet.py index models/data/CSTNET-TLS-1.3/pcaps
python models/data/download_cstnet.py download models/data/CSTNET-TLS-1.3/pcaps
```

## Level A

```sh
MAWI_PCAP=/path/202608161400.pcap.gz PY=python repro/a_model.sh   # all steps; under an hour on one GPU
PY=python repro/a_model.sh table1 table4        # selected steps
MAWI_PCAP=/path/202608161400.pcap.gz PY=python repro/a_model.sh mawi   # Fig. 4 only
```

Steps: `table1 table2 depths perclass export short table4 mawi`. Models go to
`results/model/`, Arm runtime files to `results/exports/`, the Fig. 4 plot to `results/figs/mawi/`.
Every export is checked against XGBoost's own predictions (`export.log`).

After level B, collect the depth × tree-count study (training, export and Arm
timing per model) into `results/model/depth_trees.md` and CSVs:

```sh
python models/tree_classifier/tabulate_depth_trees.py results/arm/bench_<time>.txt
```

## Level B

On the BlueField, from the repository root, with `results/exports/` copied over:

```sh
meson setup build && ninja -C build    # PKG_CONFIG_PATH must include DOCA's DPDK, e.g.
                                       # /opt/mellanox/dpdk/lib/aarch64-linux-gnu/pkgconfig
repro/b_arm.sh                         # about 20 min
```

Logs go to `results/arm/`. `b_arm.sh` times it only if
`results/exports_per_class/` holds that file. Its accuracy is reproduced by level
A (`results/model/per_class`).

## Level C

Host A has the BlueField that runs the classifier. Host B runs the TRex server
and is connected to Host A's BlueField. Set the addresses in
`tests/test_config.yaml` and copy `tests/trex_cfg.yaml` to Host B. Build
flowpass on Host A's BlueField (level B), then run on Host A:

```sh
BF=user@bluefield-address PY=python repro/c_system.sh    # about 25 min
```

The script starts the classifier on the BlueField for each run, sweeps the load
with TRex, stops the classifier and stores its log next to the per-second
counters in `results/system/<run>/`. Runs:

| Run | Classifier cores | Load | Paper |
|---|---|---|---|
| `latency_3inf`, `latency_4inf`, `latency_6inf` | 2 receive, 3/4/6 inference, 1 offload | MAWI-shaped, 25k-108k new flows/s | 108k numbers, Fig. 5 |
| `stress_2off` | 4 receive, 8 inference, 2 offload | 17-packet flows, 200k-450k new flows/s | Fig. 6 |
| `stress_1off` | 4 receive, 8 inference, 1 offload | 17-packet flows, 250k new flows/s | single offload thread |

Tail latency varies from run to run, so the stress test was also repeated five
times. `SUFFIX` writes each repeat to its own folder (`results/system/stress_2off_rep1` to `_rep5`):

```sh
for i in 1 2 3 4 5; do SUFFIX=_rep$i BF=user@bluefield-address PY=python repro/c_system.sh stress_2off; done   # about 30 min
```

## Not covered

The paper uses some numbers that come from other papers. These have no script
here:
- the pretrained-model rows of Table I (from SUGAR, Table 9);
- NePCO's model time and new flows/s (from the NePCO paper).

NePCO's accuracy on our splits comes from our own fine-tuning of NePCO's
released model; those fine-tuning scripts aren't included.

The ONNX Runtime comparison and the single-ring latency comparison aren't
included either.
