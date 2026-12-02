#include "flow_features.h"
#include <math.h>

static uint16_t read_be16(const uint8_t *p) {
	return (uint16_t)((uint16_t)p[0] << 8 | p[1]);
}

static uint32_t read_be32(const uint8_t *p) {
	return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
}

int features_parse_packet(const uint8_t *frame, size_t length, struct flow_packet *packet) {
	size_t offset = 14;
	uint16_t proto, total, frag;
	unsigned ihl, tcp_hlen;
	const uint8_t *ip, *tcp;

	if (length < offset)
		return -1;
	proto = read_be16(frame + 12);
	while (proto == 0x8100 || proto == 0x88a8) {
		if (length - offset < 4)
			return -1;
		proto = read_be16(frame + offset + 2);
		offset += 4;
	}
	if (proto != 0x0800 || length - offset < 20)
		return -1;
	ip = frame + offset;
	ihl = (ip[0] & 15u) * 4u;
	total = read_be16(ip + 2);
	frag = read_be16(ip + 6);
	if (ip[0] >> 4 != 4 || ihl < 20 || total < ihl + 20 || ip[9] != 6 || (frag & 0x3fff) ||
	    length - offset < ihl + 20)
		return -1;
	tcp = ip + ihl;
	tcp_hlen = (tcp[12] >> 4) * 4u;
	if (tcp_hlen < 20 || total < ihl + tcp_hlen)
		return -1;

	packet->sip = read_be32(ip + 12);
	packet->dip = read_be32(ip + 16);
	packet->sport = read_be16(tcp);
	packet->dport = read_be16(tcp + 2);
	packet->seq = read_be32(tcp + 4);
	packet->ack = read_be32(tcp + 8);
	packet->ip_len = total;
	packet->payload_len = (uint16_t)(total - ihl - tcp_hlen);
	packet->ttl = ip[8];
	packet->window = read_be16(tcp + 14);
	packet->tcp_flags = tcp[13];
	return 0;
}

void features_build_selected4(const struct flow_entry *e, float *x) {
	unsigned i;

	for (i = 0; i < FLOW_K; i++) {
		int present = i < e->n;

		x[i] = present ? (float)e->slen[i] : NAN;
		x[FLOW_K + i] = present ? (float)e->ttl[i] : NAN;
		x[2 * FLOW_K + i] = present ? (float)e->window[i] : NAN;
		x[3 * FLOW_K + i] = present && (e->ack_valid & (1u << i)) ? (float)e->rel_ack[i] : NAN;
	}
}

/* Computed in double and rounded once, as NumPy does before its float32 cast. */
void features_build_len_stats(const struct flow_entry *e, float *x) {
	unsigned i, d, n = e->n < FLOW_K ? e->n : FLOW_K;
	unsigned count[2] = {0, 0}, run[2] = {0, 0}, longest[2] = {0, 0};
	unsigned switches = 0;
	double sum[2] = {0, 0}, maximum[2] = {0, 0}, total;

	for (i = 0; i < FLOW_K; i++)
		x[i] = i < n ? (float)e->slen[i] : NAN;

	/* d = 0 first sender (negative), d = 1 peer (positive). */
	for (i = 0; i < n; i++) {
		double size = fabs((double)e->slen[i]);

		d = e->slen[i] > 0;
		count[d]++;
		sum[d] += size;
		if (size > maximum[d])
			maximum[d] = size;
		run[d]++;
		run[d ^ 1] = 0;
		if (run[d] > longest[d])
			longest[d] = run[d];
		if (i > 0 && (e->slen[i] > 0) != (e->slen[i - 1] > 0))
			switches++;
	}

	x[FLOW_K] = (float)count[0];
	x[FLOW_K + 1] = (float)count[1];
	for (d = 0; d < 2; d++) {
		float *out = x + FLOW_K + 2 + 3 * d;
		double mean, variance = 0;

		if (count[d] == 0) {
			out[0] = out[1] = out[2] = NAN;
			continue;
		}
		mean = sum[d] / count[d];
		for (i = 0; i < n; i++) {
			if ((e->slen[i] > 0) == (d == 1)) {
				double delta = fabs((double)e->slen[i]) - mean;

				variance += delta * delta;
			}
		}
		out[0] = (float)mean;
		out[1] = (float)sqrt(variance / count[d]);
		out[2] = (float)maximum[d];
	}
	x[FLOW_K + 8] = (float)switches;
	x[FLOW_K + 9] = (float)longest[0];
	x[FLOW_K + 10] = (float)longest[1];
	total = sum[0] + sum[1];
	x[FLOW_K + 11] = total > 0 ? (float)(sum[1] / total) : NAN;
}
