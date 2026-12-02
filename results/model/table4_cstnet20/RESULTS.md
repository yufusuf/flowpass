# Tree training results

Dataset: `models/data/CSTNET-20` (pcaps).
20 classes; first 5 packet slots per flow. Train: 6,356; validation: 795; test: 794.
Split: Random 80/10/10 within each class, seed Nepco split (seed 8).

Models are ordered by validation macro-F1. Scores below are percentages.

| Model | LR | Rounds kept | Trees | Valid F1 | Test F1 | Test accuracy | Estimated FP32 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [MoT d6](gbdt_len_stats_k5_d6_lr0.2_t286.json) | 0.2 | 286 | 286 | 90.670 | 90.455 | 90.806 | 1.17 |

Highest validation macro-F1: [len_stats_k5_d6_lr0.2_t286](gbdt_len_stats_k5_d6_lr0.2_t286.json).
Convergence runs retain the iteration with the lowest validation log-loss.

FP32 sizes are analytical estimates, not exported blob sizes. This training run does not measure ARM inference performance.

Full settings and scores: [result.json](result.json).
