# Tree training results

Dataset: `models/data/CSTNET-TLS-1.3/pcaps/raw` (pcaps).
120 classes; first 12 packet slots per flow. Train: 37,052; validation: 4,632; test: 4,688.
Split: Random 80/10/10 within each class, seed 0.

Models are ordered by validation macro-F1. Scores below are percentages.

| Model | LR | Rounds kept | Trees | Valid F1 | Test F1 | Test accuracy | Estimated FP32 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [MoT d5](gbdt_len_stats_k12_d5_lr0.2_t400.json) | 0.2 | 400 | 400 | 85.161 | 84.113 | 86.561 | 5.98 |
| [MoT d5](gbdt_len_stats_k12_d5_lr0.2_t500.json) | 0.2 | 500 | 500 | 85.129 | 84.545 | 87.009 | 7.47 |
| [MoT d5](gbdt_len_stats_k12_d5_lr0.2_t300.json) | 0.2 | 300 | 300 | 84.516 | 83.818 | 86.220 | 4.48 |
| [MoT d5](gbdt_len_stats_k12_d5_lr0.2_t200.json) | 0.2 | 200 | 200 | 83.549 | 82.370 | 84.898 | 2.99 |
| [MoT d5](gbdt_len_stats_k12_d5_lr0.2_t150.json) | 0.2 | 150 | 150 | 83.103 | 81.297 | 83.895 | 2.24 |
| [MoT d5](gbdt_len_stats_k12_d5_lr0.2_t100.json) | 0.2 | 100 | 100 | 80.842 | 78.988 | 81.805 | 1.49 |

Highest validation macro-F1: [len_stats_k12_d5_lr0.2_t400](gbdt_len_stats_k12_d5_lr0.2_t400.json).

FP32 sizes are analytical estimates, not exported blob sizes. This training run does not measure ARM inference performance.

Full settings and scores: [result.json](result.json).
