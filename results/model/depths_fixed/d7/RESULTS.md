# Tree training results

Dataset: `models/data/CSTNET-TLS-1.3/pcaps/raw` (pcaps).
120 classes; first 12 packet slots per flow. Train: 37,052; validation: 4,632; test: 4,688.
Split: Random 80/10/10 within each class, seed 0.

Models are ordered by validation macro-F1. Scores below are percentages.

| Model | LR | Rounds kept | Trees | Valid F1 | Test F1 | Test accuracy | Estimated FP32 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [MoT d7](gbdt_len_stats_k12_d7_lr0.2_t400.json) | 0.2 | 400 | 400 | 85.315 | 84.631 | 87.137 | 20.77 |
| [MoT d7](gbdt_len_stats_k12_d7_lr0.2_t500.json) | 0.2 | 500 | 500 | 85.217 | 84.685 | 87.201 | 25.21 |
| [MoT d7](gbdt_len_stats_k12_d7_lr0.2_t300.json) | 0.2 | 300 | 300 | 84.975 | 84.368 | 86.924 | 16.01 |
| [MoT d7](gbdt_len_stats_k12_d7_lr0.2_t200.json) | 0.2 | 200 | 200 | 84.497 | 83.670 | 86.412 | 11.04 |
| [MoT d7](gbdt_len_stats_k12_d7_lr0.2_t150.json) | 0.2 | 150 | 150 | 83.626 | 83.091 | 85.922 | 8.38 |
| [MoT d7](gbdt_len_stats_k12_d7_lr0.2_t100.json) | 0.2 | 100 | 100 | 82.915 | 82.030 | 84.919 | 5.72 |

Highest validation macro-F1: [len_stats_k12_d7_lr0.2_t400](gbdt_len_stats_k12_d7_lr0.2_t400.json).

FP32 sizes are analytical estimates, not exported blob sizes. This training run does not measure ARM inference performance.

Full settings and scores: [result.json](result.json).
