# Tree training results

Dataset: `models/data/CSTNET-TLS-1.3/pcaps/raw` (pcaps).
120 classes; first 16 packet slots per flow. Train: 37,052; validation: 4,632; test: 4,688.
Split: Random 80/10/10 within each class, seed 0.

Models are ordered by validation macro-F1. Scores below are percentages.

| Model | LR | Rounds kept | Trees | Valid F1 | Test F1 | Test accuracy | Estimated FP32 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [MoT d6](gbdt_len_stats_k16_d6_lr0.2_t300.json) | 0.2 | 300 | 300 | 85.315 | 83.907 | 86.497 | 8.74 |

Highest validation macro-F1: [len_stats_k16_d6_lr0.2_t300](gbdt_len_stats_k16_d6_lr0.2_t300.json).

FP32 sizes are analytical estimates, not exported blob sizes. This training run does not measure ARM inference performance.

Full settings and scores: [result.json](result.json).
