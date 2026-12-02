# Tree training results

Dataset: `models/data/CSTNET-TLS-1.3/pcaps/raw` (pcaps).
120 classes; first 12 packet slots per flow. Train: 37,052; validation: 4,632; test: 4,688.
Split: Random 80/10/10 within each class, seed 0.

Models are ordered by validation macro-F1. Scores below are percentages.

| Model | LR | Rounds kept | Trees | Valid F1 | Test F1 | Test accuracy | Estimated FP32 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [MoT d6](gbdt_len_stats_k12_d6_lr0.2_t500.json) | 0.2 | 500 | 500 | 85.426 | 85.005 | 87.287 | 14.44 |
| [MoT d6](gbdt_len_stats_k12_d6_lr0.2_t400.json) | 0.2 | 400 | 400 | 85.193 | 84.815 | 87.052 | 11.63 |
| [MoT d6](gbdt_len_stats_k12_d6_lr0.2_t300.json) | 0.2 | 300 | 300 | 85.180 | 84.537 | 86.967 | 8.78 |
| [MoT d6](gbdt_len_stats_k12_d6_lr0.2_t200.json) | 0.2 | 200 | 200 | 84.694 | 83.729 | 86.199 | 5.89 |
| [MoT d6](gbdt_len_stats_k12_d6_lr0.2_t150.json) | 0.2 | 150 | 150 | 83.833 | 82.734 | 85.452 | 4.42 |
| [MoT d6](gbdt_len_stats_k12_d6_lr0.2_t100.json) | 0.2 | 100 | 100 | 82.688 | 81.532 | 84.151 | 2.95 |

Highest validation macro-F1: [len_stats_k12_d6_lr0.2_t500](gbdt_len_stats_k12_d6_lr0.2_t500.json).

FP32 sizes are analytical estimates, not exported blob sizes. This training run does not measure ARM inference performance.

Full settings and scores: [result.json](result.json).
