# Tree training results

Dataset: `models/data/CSTNET-TLS-1.3/pcaps/raw` (pcaps).
120 classes; first 12 packet slots per flow. Train: 37,052; validation: 4,632; test: 4,688.
Split: Random 80/10/10 within each class, seed 0.

Models are ordered by validation macro-F1. Scores below are percentages.

| Model | LR | Rounds kept | Trees | Valid F1 | Test F1 | Test accuracy | Estimated FP32 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [MoT d4](gbdt_len_stats_k12_d4_lr0.2_t500.json) | 0.2 | 500 | 500 | 84.360 | 84.103 | 86.327 | 3.75 |
| [MoT d4](gbdt_len_stats_k12_d4_lr0.2_t400.json) | 0.2 | 400 | 400 | 83.585 | 83.379 | 85.794 | 3.00 |
| [MoT d4](gbdt_len_stats_k12_d4_lr0.2_t300.json) | 0.2 | 300 | 300 | 82.741 | 81.883 | 84.514 | 2.25 |
| [MoT d4](gbdt_len_stats_k12_d4_lr0.2_t200.json) | 0.2 | 200 | 200 | 80.808 | 80.082 | 82.722 | 1.50 |
| [MoT d4](gbdt_len_stats_k12_d4_lr0.2_t150.json) | 0.2 | 150 | 150 | 78.825 | 78.000 | 80.759 | 1.12 |
| [MoT d4](gbdt_len_stats_k12_d4_lr0.2_t100.json) | 0.2 | 100 | 100 | 75.692 | 75.267 | 78.157 | 0.75 |

Highest validation macro-F1: [len_stats_k12_d4_lr0.2_t500](gbdt_len_stats_k12_d4_lr0.2_t500.json).

FP32 sizes are analytical estimates, not exported blob sizes. This training run does not measure ARM inference performance.

Full settings and scores: [result.json](result.json).
