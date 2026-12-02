# Tree training results

Dataset: `models/data/CSTNET-TLS-1.3/pcaps/raw` (pcaps).
120 classes; first 12 packet slots per flow. Train: 37,052; validation: 4,632; test: 4,688.
Split: Random 80/10/10 within each class, seed 0.

Models are ordered by validation macro-F1. Scores below are percentages.

| Model | LR | Rounds kept | Trees | Valid F1 | Test F1 | Test accuracy | Estimated FP32 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Standard d6](gbdt_scalar_len_stats_k12_d6_lr0.2_r198.json) | 0.2 | 198 | 23,760 | 84.959 | 84.741 | 87.201 | 4.31 |

Highest validation macro-F1: [scalar_len_stats_k12_d6_lr0.2_r198](gbdt_scalar_len_stats_k12_d6_lr0.2_r198.json).

FP32 sizes are analytical estimates, not exported blob sizes. This training run does not measure ARM inference performance.

Full settings and scores: [result.json](result.json).
