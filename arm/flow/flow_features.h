/* Live selected4 and len_stats features; match models/tree_classifier/features.py. */
#ifndef ARM_FLOW_FEATURES_H_
#define ARM_FLOW_FEATURES_H_

#include <stddef.h>
#include <stdint.h>
#include "flow_table.h"

#define FEATURES_SELECTED4_DIM (4 * FLOW_K)
#define FEATURES_LEN_STATS_DIM (FLOW_K + 12)
#define FEATURES_MAX_DIM FEATURES_SELECTED4_DIM

#ifdef __cplusplus
extern "C"
{
#endif

	/* Ethernet (including VLAN tags), IPv4, unfragmented TCP. Returns 0 on success. */
	int features_parse_packet(const uint8_t *frame, size_t length, struct flow_packet *packet);

	/* Field-major: signed IP length, TTL, TCP window, relative ACK; 12 of each.
	 * Absent packet slots and ACK values without the ACK flag remain NaN. */
	void features_build_selected4(const struct flow_entry *entry, float *x);

	/* features.py:build_length_summary_features. The 12 signed lengths, then
	 * n_first_sender, n_peer, size mean/std/max for the first sender and then
	 * the peer, dir_switches, max_run_first_sender, max_run_peer, frac_bytes_peer.
	 * Absent packet slots and size statistics of an absent direction are NaN. */
	void features_build_len_stats(const struct flow_entry *entry, float *x);

#ifdef __cplusplus
}
#endif
#endif
