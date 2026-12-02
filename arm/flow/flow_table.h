/*
 * Per-flow state for the Arm datapath (rte_hash storage is in flow_store.h).
 *
 * One table per RX worker, no locks and no atomics: the DOCA Flow root pipe is
 * configured for symmetric Toeplitz RSS, so both directions of a flow hash to
 * the same queue and therefore to the same worker.  *
 *
 */

#ifndef ARM_FLOW_TABLE_H_
#define ARM_FLOW_TABLE_H_

#include <stdint.h>

#define FLOW_K 12

#define FLOW_STATE_FREE 0
#define FLOW_STATE_LIVE 1
#define FLOW_STATE_DONE                                                                                                \
	2 /* k packets captured and featurised; slot held to                                                           \
	   * absorb later packets when offload is disabled or rejected */

/*
 * Training flows (CSTNET-TLS 1.3) begin at the Server Hello, so the server is
 * the "first sender" there. A flow that opens with a SYN skips the handshake
 * and the Client Hello: nothing is counted until the server's first packet
 * with TCP payload, and the server's lengths are negative. A flow first seen
 * without a SYN (picked up mid-flow, or a replay that starts at the Server
 * Hello) counts from its first packet with the first sender negative.
 */
#define FLOW_PHASE_NEW 0       /* no packet seen yet */
#define FLOW_PHASE_HANDSHAKE 1 /* opened with a SYN; waiting for server payload */
#define FLOW_PHASE_COUNT 2     /* counting toward FLOW_K */

/* Parsed IPv4/TCP fields used by the selected4 model. No payload fields. */
struct flow_packet
{
	uint32_t sip, dip;
	uint32_t seq, ack;
	uint16_t sport, dport;
	uint16_t ip_len, window;
	uint16_t payload_len; /* TCP payload bytes, from the IP and TCP header lengths */
	uint8_t ttl, tcp_flags;
};

struct flow_entry
{
	uint64_t lo, hi;
	uint64_t first_ts, last_ts; /* RX timestamps of the first and latest packet */
	uint32_t seq_base[2];
	int32_t slen[FLOW_K];
	int32_t rel_ack[FLOW_K];
	uint16_t window[FLOW_K];
	uint8_t ttl[FLOW_K];
	uint16_t ack_valid;
	uint8_t proto, state, n, orient;
	uint8_t base_valid;
	uint8_t phase;
} __attribute__((aligned(64)));

static inline int flow_key_build(uint64_t *lo, uint64_t *hi, uint32_t sip, uint16_t sport, uint32_t dip,
				 uint16_t dport) {
	uint64_t ea = ((uint64_t)sip << 16) | sport;
	uint64_t eb = ((uint64_t)dip << 16) | dport;
	uint64_t swap = (ea ^ eb) & -(uint64_t)(ea > eb);

	*lo = ea ^ swap;
	*hi = eb ^ swap;
	return swap != 0;
}

static inline void flow_slot_init(struct flow_entry *e, uint64_t lo, uint64_t hi, uint8_t proto, int orient) {
	e->lo = lo;
	e->hi = hi;
	e->first_ts = e->last_ts = 0;
	e->proto = proto;
	e->state = FLOW_STATE_LIVE;
	e->n = 0;
	e->base_valid = 0;
	e->ack_valid = 0;
	e->orient = (uint8_t)orient;
	e->phase = FLOW_PHASE_NEW;
}

/*
 * Match features.py:selected_features: first counted sender negative; establish
 * each direction's origin from its first sequence or the first ACK from its
 * peer. The origin never changes when later packets arrive or sequences wrap.
 * Returns 1 when the packet was counted, 0 when it was skipped or past FLOW_K.
 */
static inline int flow_append(struct flow_entry *e, const struct flow_packet *p, int orient, uint64_t ts_ns) {
	unsigned i = e->n;
	unsigned dir, peer;

	if (i >= FLOW_K)
		return 0;
	if (e->phase == FLOW_PHASE_NEW) {
		if ((p->tcp_flags & 0x12) == 0x02) {
			/* SYN without ACK comes from the client: the other side is
			 * the server and becomes the negative direction. */
			e->orient = (uint8_t)(orient ^ 1);
			e->phase = FLOW_PHASE_HANDSHAKE;
		}
		else {
			e->orient = (uint8_t)orient;
			e->phase = FLOW_PHASE_COUNT;
		}
	}
	if (e->phase == FLOW_PHASE_HANDSHAKE) {
		if (orient == e->orient && p->payload_len > 0) {
			e->phase = FLOW_PHASE_COUNT;
		}
		else {
			e->last_ts = ts_ns; /* keeps the flow alive for idle eviction */
			return 0;
		}
	}
	dir = orient == e->orient ? 0u : 1u;
	peer = dir ^ 1u;
	if (!(e->base_valid & (1u << dir))) {
		e->seq_base[dir] = p->seq;
		e->base_valid |= (uint8_t)(1u << dir);
	}
	e->slen[i] = dir == 0 ? -(int32_t)p->ip_len : (int32_t)p->ip_len;
	e->ttl[i] = p->ttl;
	e->window[i] = p->window;
	e->rel_ack[i] = 0;
	if (p->tcp_flags & 0x10) {
		uint32_t delta;

		if (!(e->base_valid & (1u << peer))) {
			e->seq_base[peer] = p->ack;
			e->base_valid |= (uint8_t)(1u << peer);
		}
		delta = p->ack - e->seq_base[peer];
		e->rel_ack[i] = (int32_t)((int64_t)delta - (delta > INT32_MAX ? (INT64_C(1) << 32) : 0));
		e->ack_valid |= (uint16_t)(1u << i);
	}
	if (i == 0)
		e->first_ts = ts_ns;
	e->last_ts = ts_ns;
	if (++e->n == FLOW_K)
		e->state = FLOW_STATE_DONE;
	return 1;
}

#endif /* ARM_FLOW_TABLE_H_ */
