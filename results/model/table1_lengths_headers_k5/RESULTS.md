lengths_headers trees on SUGAR flow-level splits: first 5 packets, depth 6, until convergence (patience 50). Mean ± std over the 3 published splits; shared test set.

| Dataset | Training | Train flows (mean) | Trees (mean) | Test flows | Test macro-F1 | Test accuracy |
|---|---|---:|---:|---:|---:|---:|
| tls | balanced | 6910 | 347 | 11542 | 75.9 ± 0.5 | 78.1 ± 0.3 |

Test flows whose pcap also appears in a training or validation set: 0 (summed over runs).

Share of total training gain per field type (selected model of each split):

| Dataset | Training | Split | Trees | length_stats | ip_tos | ip_id | ip_flags | ip_ttl | tcp_seq | tcp_ack | tcp_doff | tcp_flags | tcp_window |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tls | balanced | 0 | 311 | 25.6% | 2.7% | 2.9% | 2.3% | 19.1% | 1.7% | 1.9% | 3.0% | 1.3% | 39.6% |
| tls | balanced | 1 | 434 | 26.7% | 2.8% | 3.3% | 2.4% | 18.7% | 1.8% | 1.7% | 3.1% | 0.8% | 38.7% |
| tls | balanced | 2 | 295 | 25.6% | 3.0% | 2.6% | 2.5% | 19.4% | 1.7% | 1.7% | 3.5% | 0.8% | 39.2% |

tls: 42637 distinct flow pcaps, 213185 packets kept, 0 of them UDP (TCP fields NaN). Frames passed over before the k-th packet: non_ipv4 0, not_tcp_udp 0, ip_fragment 0, bad_ip_length 0, short_tcp_header 0.
tls: 418443 of 426370 TCP seq/ack values (98.1%) are not exact in float32, so XGBoost sees them rounded (to 2^(e-23) for values ≥ 2^24).
