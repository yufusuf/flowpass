# Tree training results

Dataset: `models/data/CSTNET-TLS-1.3/pcaps/raw` (pcaps).
120 classes; first 5 packet slots per flow. Train: 37,097; validation: 4,638; test: 4,637.
Split: Random 80/10/10 within each class, seed Nepco split (seed 10).

Models are ordered by validation macro-F1. Scores below are percentages.

| Model | LR | Rounds kept | Trees | Valid F1 | Test F1 | Test accuracy | Estimated FP32 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [MoT d6](gbdt_len_stats_k5_d6_lr0.2_t408.json) | 0.2 | 408 | 408 | 74.966 | 75.629 | 76.580 | 12.10 |

Highest validation macro-F1: [len_stats_k5_d6_lr0.2_t408](gbdt_len_stats_k5_d6_lr0.2_t408.json).
Convergence runs retain the iteration with the lowest validation log-loss.

FP32 sizes are analytical estimates, not exported blob sizes. This training run does not measure ARM inference performance.

Full settings and scores: [result.json](result.json).
