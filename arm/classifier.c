
#define _GNU_SOURCE

#include <errno.h>
#include <getopt.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <doca_common_defines.h>
#include <doca_log.h>
#include <rte_ring.h>

#include "flow/flow_features.h"
#include "flow/flow_table.h"
#include "flow/flow_store.h"
#include "flow/hash_runtime.h"
#include "gbdt.h"
#include "rx_engine.h"

DOCA_LOG_REGISTER(ARM::CLASSIFIER);

#define NS_PER_SEC 1000000000ULL
#define CACHELINE 64

#define IPPROTO_TCP_ 6

#define EVICT_SCAN_SLOTS 64

#define HIST_BITS 4
#define HIST_BUCKETS (64u * (1u << HIST_BITS))

/* --- feature ring -------------------------------------------------------- */

/*
 * Two rings, each shared by every RX worker and every inference thread
 * (multi-producer, multi-consumer), indexed by flow_feat::complete. Any idle
 * inference thread takes the next vector, so a burst from one worker is spread
 * over all of them instead of queueing behind a single owner.
 */
struct flow_feat
{
	float x[FEATURES_MAX_DIM];
	uint64_t lo, hi;
	uint64_t collect_ns;
	uint64_t handoff_ns;
	uint8_t complete;
};
_Static_assert(sizeof(struct flow_feat) % 4 == 0, "rte_ring element size must be a multiple of 4");

static struct rte_ring *feat_ring[2];

static int feat_ring_init(uint32_t log_depth) {
	static const char *const name[2] = {"classifier_feat_to", "classifier_feat"};
	ssize_t size = rte_ring_get_memsize_elem(sizeof(struct flow_feat), 1u << log_depth);
	int k;

	if (size < 0)
		return -1;
	for (k = 0; k < 2; k++) {
		feat_ring[k] = aligned_alloc(RTE_CACHE_LINE_SIZE, (size_t)size);
		if (feat_ring[k] == NULL)
			return -1;
		if (rte_ring_init(feat_ring[k], name[k], 1u << log_depth, 0) != 0)
			return -1;
	}
	return 0;
}

/* --- per-worker and per-inference-thread state ---------------------------- */

struct worker_ctx
{
	struct flow_store store;
	uint32_t mask;
	uint32_t evict_cursor;
	uint64_t timeout_ns;

	/* Ageing runs in the NIC's timestamp domain, because that is what
	 * flow_entry::last_ts is stamped with. last_ts_sw records CLOCK_MONOTONIC
	 * at the moment last_ts was taken, so a quiet queue can extrapolate --
	 * the two clocks have different epochs but both tick in nanoseconds, so
	 * their deltas are comparable even though their values are not.
	 * Substituting now_ns() for last_ts directly would compare a monotonic
	 * value against a NIC one and evict either everything or nothing. */
	uint64_t last_ts;    /* newest RX timestamp seen (NIC domain) */
	uint64_t last_ts_sw; /* CLOCK_MONOTONIC when last_ts was set */

	uint64_t flows_done;
	uint64_t flows_idle;
	uint64_t flow_insert_failed;
	uint64_t post_done_pkts;
	uint64_t unsupported_packets;
	uint64_t feat_dropped;
} __attribute__((aligned(CACHELINE)));

struct infer_ctx
{
	pthread_t thread;
	const struct gbdt *model;
	uint16_t id;
	uint16_t core;
	bool share_cores;
	bool started;

	uint64_t inferences;
	uint64_t hist[HIST_BUCKETS];
	/* Time to classify, indexed by flow_feat::complete. */
	uint64_t collect_hist[2][HIST_BUCKETS];
	uint64_t wait_hist[2][HIST_BUCKETS];  /* ring wait alone */
	uint64_t wait_ns[2];                  /* summed, for the mean */
	uint64_t queue_hist[2][HIST_BUCKETS]; /* ring wait + model */
	uint64_t total_hist[2][HIST_BUCKETS];
	uint32_t *class_hist;
} __attribute__((aligned(CACHELINE)));

struct classifier_opts
{
	uint16_t nb_workers;
	uint16_t nb_infer;
	uint16_t first_core;
	uint32_t max_burst_size;
	uint32_t max_pkt_size;
	uint32_t rx_rate_mbs;
	uint32_t stats_interval_s;
	uint32_t flow_log;
	uint32_t ring_log;
	uint32_t flow_timeout_ms;
	bool huge;
	bool share_cores;
	bool offload;
	uint32_t offload_rule_log;
	uint32_t offload_idle_sec;
	uint32_t offload_threads;
	enum rx_engine_poll_mode poll_mode;
	char out_rep[DOCA_DEVINFO_IFACE_NAME_SIZE];
	char model[512];
	char verdicts[512];
	char ibdev[DOCA_DEVINFO_IBDEV_NAME_SIZE];
};

static struct rx_engine engine;
static struct worker_ctx *workers;
static struct infer_ctx *infers;
static struct gbdt model;
static void (*build_features)(const struct flow_entry *, float *);
static const char *feature_schema;
static volatile bool force_stop;
static volatile bool infer_stop;
static FILE *verdict_file;

/* --- time and histogram --------------------------------------------------- */

static inline uint64_t now_ns(void) {
	struct timespec t;

	if (clock_gettime(CLOCK_MONOTONIC, &t) != 0)
		return 0;
	return (uint64_t)t.tv_sec * NS_PER_SEC + (uint64_t)t.tv_nsec;
}

static inline unsigned hist_bucket(uint64_t ns) {
	unsigned msb, sub;

	if (ns < (1u << HIST_BITS))
		return (unsigned)ns;

	msb = 63u - (unsigned)__builtin_clzll(ns);
	sub = (unsigned)((ns >> (msb - HIST_BITS)) & ((1u << HIST_BITS) - 1u));
	return msb * (1u << HIST_BITS) + sub;
}

static uint64_t hist_value(unsigned b) {
	unsigned msb = b >> HIST_BITS;
	unsigned sub = b & ((1u << HIST_BITS) - 1u);

	if (msb < HIST_BITS)
		return b;
	return ((uint64_t)(1u << HIST_BITS) + sub) << (msb - HIST_BITS);
}

static double hist_pct(const uint64_t *h, uint64_t total, double p) {
	uint64_t want = (uint64_t)(p * (double)total);
	uint64_t seen = 0;
	unsigned b;

	if (total == 0)
		return 0.0;

	for (b = 0; b < HIST_BUCKETS; b++) {
		seen += h[b];
		if (seen >= want)
			return (double)hist_value(b) / 1000.0; /* us */
	}
	return -1.0;
}

/* --- data path ------------------------------------------------------------ */

/* Hand a finished flow to the inference side. now is in the RX timestamp
 * domain: the completing packet's timestamp, or the eviction time. */
static inline void emit(struct worker_ctx *c, const struct flow_entry *e, uint64_t now) {
	struct flow_feat f;

	build_features(e, f.x);
	f.lo = e->lo;
	f.hi = e->hi;
	f.collect_ns = now > e->first_ts ? now - e->first_ts : 0;
	f.complete = e->state == FLOW_STATE_DONE;
	f.handoff_ns = now_ns();
	/* A full ring is a drop, which is the number this app exists to find. */
	if (rte_ring_mp_enqueue_elem(feat_ring[f.complete], &f, sizeof(f)) != 0)
		c->feat_dropped++;
}

static void evict_idle(struct worker_ctx *c, uint64_t now) {
	uint32_t i;

	for (i = 0; i < EVICT_SCAN_SLOTS; i++) {
		struct flow_entry *e = &c->store.entries[c->evict_cursor & c->mask];
		bool live;

		c->evict_cursor++;

		if (e->state == FLOW_STATE_FREE)
			continue;
		if (now < e->last_ts || now - e->last_ts < c->timeout_ns)
			continue;

		/* Deletion must succeed before the state slot becomes reusable. The
		 * fields remain intact for partial emission on this owner thread. */
		live = e->state == FLOW_STATE_LIVE;
		if (flow_store_remove(&c->store, e) != 0) {
			DOCA_LOG_ERR("Failed to remove expired flow from hash");
			engine.stop = true;
			return;
		}
		/* A flow that ended in its handshake has no counted packet and
		 * nothing to classify. */
		if (live && e->n > 0) {
			emit(c, e, now);
			c->flows_idle++;
		}
	}
}

static void classify_batch(struct rx_worker *w, struct doca_buf **pkt_array, const uint64_t *ts_array,
			   uint16_t nb_pkts) {
	struct worker_ctx *c = &((struct worker_ctx *)w->eng->cfg.user_ctx)[w->id];
	uint16_t i;

	for (i = 0; i < nb_pkts; i++) {
		struct flow_entry *e;
		uint8_t *p; /* packet is forwarded unchanged */
		struct flow_packet packet;
		uint64_t lo, hi, ts;
		size_t len;
		int orient;

		w->classification_flags[i] = 0;

		if (doca_unlikely(doca_buf_get_data(pkt_array[i], (void **)&p) != DOCA_SUCCESS))
			continue;
		if (doca_unlikely(doca_buf_get_data_len(pkt_array[i], &len) != DOCA_SUCCESS))
			continue;

		if (features_parse_packet(p, len, &packet) != 0) {
			c->unsupported_packets++;
			continue;
		}

		ts = ts_array != NULL ? ts_array[i] : 0;
		if (ts > c->last_ts) {
			c->last_ts = ts;
			c->last_ts_sw = now_ns();
		}

		orient = flow_key_build(&lo, &hi, packet.sip, packet.sport, packet.dip, packet.dport);
		e = flow_store_find(&c->store, lo, hi, IPPROTO_TCP_);
		if (e == NULL && flow_store_get(&c->store, lo, hi, IPPROTO_TCP_, orient, &e) != 0) {
			/* Count untracked packets, not unique flows. Full tables preserve
			 * existing state; rx_engine still forwards this packet. */
			c->flow_insert_failed++;
			continue;
		}
		if (e->state == FLOW_STATE_DONE) {
			c->post_done_pkts++;
			e->last_ts = ts;
			continue;
		}

		w->classification_flags[i] = (uint8_t)flow_append(e, &packet, orient, ts);

		if (e->state == FLOW_STATE_DONE) {
			emit(c, e, ts);
			c->flows_done++;
			if (w->eng->offload != NULL && !w->eng->stop) {
				flow_offload_submit(w->eng->offload, w->id, lo, hi, now_ns());
			}
		}
	}

	evict_idle(c, c->last_ts);
}

static void classify_idle(struct rx_worker *w) {
	struct worker_ctx *c = &((struct worker_ctx *)w->eng->cfg.user_ctx)[w->id];

	if (c->last_ts == 0)
		return;

	evict_idle(c, c->last_ts + (now_ns() - c->last_ts_sw));
}

/* --- inference threads ---------------------------------------------------- */

/* "lo hi complete class x0 .. x{n-1}"; lo/hi are flow_key_build's endpoints,
 * (ip << 16) | port, in hex. One fputs per line keeps threads' lines whole. */
static void write_verdict(const struct flow_feat *f, uint32_t n_features, int best) {
	char line[64 + FEATURES_MAX_DIM * 18];
	int len;
	uint32_t i;

	len = snprintf(line, sizeof(line), "%016lx %016lx %u %d", (unsigned long)f->lo, (unsigned long)f->hi,
		       f->complete, best);
	for (i = 0; i < n_features; i++)
		len += snprintf(line + len, sizeof(line) - (size_t)len, " %.9g", f->x[i]);
	snprintf(line + len, sizeof(line) - (size_t)len, "\n");
	fputs(line, verdict_file);
}

static void *infer_main(void *arg) {
	struct infer_ctx *ic = (struct infer_ctx *)arg;
	float margin[GBDT_MAX_CLASSES];
	cpu_set_t cpuset;
	char name[16];

	CPU_ZERO(&cpuset);
	CPU_SET(ic->core, &cpuset);
	if (pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset) != 0)
		DOCA_LOG_WARN("infer %u: failed to pin to core %u", ic->id, ic->core);

	snprintf(name, sizeof(name), "inf%u", ic->id);
	(void)pthread_setname_np(pthread_self(), name);

	while (!infer_stop) {
		struct flow_feat f;
		uint64_t t0, t1, wait, queue;
		int best;

		/* Complete flows first: timed-out ones only when none wait. */
		if (rte_ring_mc_dequeue_elem(feat_ring[1], &f, sizeof(f)) != 0 &&
		    rte_ring_mc_dequeue_elem(feat_ring[0], &f, sizeof(f)) != 0) {
			if (ic->share_cores)
				sched_yield();
			else
				__asm__ volatile("yield" ::: "memory");
			continue;
		}

		t0 = now_ns();
		gbdt_predict_margin(ic->model, f.x, margin);
		t1 = now_ns();
		ic->hist[hist_bucket(t1 - t0)]++;
		wait = t0 > f.handoff_ns ? t0 - f.handoff_ns : 0;
		queue = t1 > f.handoff_ns ? t1 - f.handoff_ns : 0;
		ic->collect_hist[f.complete][hist_bucket(f.collect_ns)]++;
		ic->wait_hist[f.complete][hist_bucket(wait)]++;
		ic->wait_ns[f.complete] += wait;
		ic->queue_hist[f.complete][hist_bucket(queue)]++;
		ic->total_hist[f.complete][hist_bucket(f.collect_ns + queue)]++;

		best = gbdt_argmax_conf(margin, ic->model->n_classes, NULL);
		if (best >= 0 && (uint32_t)best < ic->model->n_classes)
			ic->class_hist[best]++;

		if (verdict_file != NULL)
			write_verdict(&f, ic->model->n_features, best);

		ic->inferences++;
	}

	return NULL;
}

/* --- reporting ------------------------------------------------------------ */

struct totals
{
	uint64_t flows_done, flows_idle, flow_insert_failed, post_done_pkts;
	uint64_t feat_dropped, unsupported_packets, inferences;
};

static void sum_totals(const struct classifier_opts *o, struct totals *t, uint64_t *hist) {
	uint16_t i;
	unsigned b;

	memset(t, 0, sizeof(*t));
	if (hist != NULL)
		memset(hist, 0, sizeof(uint64_t) * HIST_BUCKETS);

	for (i = 0; i < o->nb_workers; i++) {
		t->flows_done += workers[i].flows_done;
		t->flows_idle += workers[i].flows_idle;
		t->flow_insert_failed += workers[i].flow_insert_failed;
		t->post_done_pkts += workers[i].post_done_pkts;
		t->feat_dropped += workers[i].feat_dropped;
		t->unsupported_packets += workers[i].unsupported_packets;
	}
	for (i = 0; i < o->nb_infer; i++) {
		t->inferences += infers[i].inferences;
		if (hist == NULL)
			continue;
		for (b = 0; b < HIST_BUCKETS; b++)
			hist[b] += infers[i].hist[b];
	}
}

static void log_hist(const char *kind, const char *what, const uint64_t *h) {
	char line[512];
	int len = 0;
	unsigned b;

	for (b = 0; b < HIST_BUCKETS; b++) {
		if (h[b] == 0)
			continue;
		len += snprintf(line + len, sizeof(line) - (size_t)len, " %lu:%lu", (unsigned long)hist_value(b),
				(unsigned long)h[b]);
		if (len > (int)sizeof(line) - 48) {
			DOCA_LOG_INFO("classify hist %s %s%s", kind, what, line);
			len = 0;
		}
	}
	if (len > 0)
		DOCA_LOG_INFO("classify hist %s %s%s", kind, what, line);
}

static void report_classify_time(const struct classifier_opts *o) {
	static const char *const kind[2] = {"timed out", "complete"};
	static const char *const hist_kind[2] = {"timed_out", "complete"};
	static const char *const what[4] = {"collect", "queue", "total", "wait"};
	static uint64_t prev[2][4][HIST_BUCKETS], prev_wait_ns[2], delta[HIST_BUCKETS];
	char text[2][192], wait_text[2][96];
	int k;

	for (k = 1; k >= 0; k--) {
		double pct[4][2];
		uint64_t n = 0, wait_ns = 0;
		int f;
		unsigned b;

		for (f = 0; f < 4; f++) {
			for (n = 0, b = 0; b < HIST_BUCKETS; b++) {
				uint64_t sum = 0;
				for (uint16_t i = 0; i < o->nb_infer; i++)
					sum += f == 0   ? infers[i].collect_hist[k][b]
					       : f == 1 ? infers[i].queue_hist[k][b]
					       : f == 2 ? infers[i].total_hist[k][b]
							: infers[i].wait_hist[k][b];
				delta[b] = sum - prev[k][f][b];
				prev[k][f][b] = sum;
				n += delta[b];
			}
			pct[f][0] = hist_pct(delta, n, 0.50);
			pct[f][1] = hist_pct(delta, n, 0.99);
			log_hist(hist_kind[k], what[f], delta);
		}
		snprintf(text[k], sizeof(text[k]),
			 "%s %lu: collect p50 %.1f p99 %.1f"
			 " | queue+model p50 %.1f p99 %.1f | total p50 %.1f p99 %.1f",
			 kind[k], (unsigned long)n, pct[0][0], pct[0][1], pct[1][0], pct[1][1], pct[2][0], pct[2][1]);
		for (uint16_t i = 0; i < o->nb_infer; i++)
			wait_ns += infers[i].wait_ns[k];
		snprintf(wait_text[k], sizeof(wait_text[k]), "%s %lu: mean %.1f p50 %.1f p99 %.1f", kind[k],
			 (unsigned long)n, n ? (double)(wait_ns - prev_wait_ns[k]) / n / 1000.0 : 0.0, pct[3][0],
			 pct[3][1]);
		prev_wait_ns[k] = wait_ns;
	}
	DOCA_LOG_INFO("classify time (us) %s || %s", text[1], text[0]);
	DOCA_LOG_INFO("ring wait (us) %s || %s", wait_text[1], wait_text[0]);
}

static void report_software_forwarding(const struct rx_worker_stats *s) {
	/* Keep feature collection separate from subsequent/fallback forwarding. */
	DOCA_LOG_INFO("forwarding totals: arm_forwarded %lu"
		      " feature_forwarded %lu software_forwarded %lu tx_dropped %lu",
		      (unsigned long)(s->tx_classification_pkts + s->tx_other_pkts),
		      (unsigned long)s->tx_classification_pkts, (unsigned long)s->tx_other_pkts,
		      (unsigned long)s->tx_dropped);
}

static void report_offload(void) {
	struct flow_offload_stats s;
	if (engine.offload == NULL)
		return;
	flow_offload_get_stats(engine.offload, &s);
	DOCA_LOG_INFO("offload totals: submitted_flows %lu ring_full %lu installed_rules %lu"
		      " rejected_rules %lu queue_full %lu aged_rules %lu active_records %lu"
		      " | install_us p50 %u p99 %u max %u | aging_calls %lu aging_cycles %lu"
		      " | add_errors %lu remove_errors %lu progress_errors %lu query_errors %lu"
		      " | hw_packets %lu miss_packets %lu",
		      (unsigned long)s.submitted_flows, (unsigned long)s.ring_full, (unsigned long)s.installed_rules,
		      (unsigned long)s.rejected_rules, (unsigned long)s.queue_full, (unsigned long)s.aged_rules,
		      (unsigned long)s.active_rules, s.install_us_p50, s.install_us_p99, s.install_us_max,
		      (unsigned long)s.aging_calls, (unsigned long)s.aging_cycles, (unsigned long)s.add_errors,
		      (unsigned long)s.remove_errors, (unsigned long)s.progress_errors, (unsigned long)s.query_errors,
		      (unsigned long)s.hw_packets, (unsigned long)s.miss_packets);
}

static void report_loop(const struct classifier_opts *o) {
	struct rx_worker_stats prev_rx = {0}, cur_rx;
	struct totals prev = {0}, cur;
	uint64_t prev_ns = now_ns();
	uint64_t *hist;

	hist = calloc(HIST_BUCKETS, sizeof(*hist));
	if (hist == NULL)
		return;

	while (!force_stop && !engine.stop) {
		uint64_t cur_ns, dt_ns, n;
		double rx_mpps, dt_s;

		sleep(o->stats_interval_s);

		rx_engine_get_stats(&engine, &cur_rx);
		sum_totals(o, &cur, hist);
		cur_ns = now_ns();
		dt_ns = cur_ns - prev_ns;
		if (dt_ns == 0)
			continue;
		dt_s = (double)dt_ns / (double)NS_PER_SEC;

		rx_mpps = (double)(cur_rx.rx_pkts - prev_rx.rx_pkts) / dt_s / 1e6;

		n = cur.inferences - prev.inferences;

		DOCA_LOG_INFO("rx %.3f Mpps | flows done %lu idle %lu flow_insert_failed %lu"
			      " | post_done %lu | unsupported %lu | dropped %lu | infer %.1f k/s p50 %.1f p99 %.1f us",
			      rx_mpps, (unsigned long)(cur.flows_done - prev.flows_done),
			      (unsigned long)(cur.flows_idle - prev.flows_idle),
			      (unsigned long)(cur.flow_insert_failed - prev.flow_insert_failed),
			      (unsigned long)(cur.post_done_pkts - prev.post_done_pkts),
			      (unsigned long)(cur.unsupported_packets - prev.unsupported_packets),
			      (unsigned long)(cur.feat_dropped - prev.feat_dropped), (double)n / dt_s / 1e3,
			      hist_pct(hist, cur.inferences, 0.50), hist_pct(hist, cur.inferences, 0.99));

		if (o->poll_mode == RX_ENGINE_POLL_EVENT)
			DOCA_LOG_INFO("  event sleeps %.1f k/s",
				      (double)(cur_rx.event_sleeps - prev_rx.event_sleeps) / dt_s / 1e3);

		report_classify_time(o);
		prev = cur;
		report_software_forwarding(&cur_rx);
		report_offload();
		printf("\n\n");
		prev_rx = cur_rx;
		prev_ns = cur_ns;
	}

	free(hist);
}

/* --- setup ---------------------------------------------------------------- */

static void signal_handler(int sig) {
	(void)sig;
	force_stop = true;
	engine.stop = true;
}

static uint16_t offload_core(const struct classifier_opts *o) {
	return (uint16_t)(o->first_core + o->nb_workers + (o->share_cores ? 0 : o->nb_infer));
}

static void usage(const char *prog) {
	printf("Usage: %s -d <ibdev> [options]\n"
	       "  -d, --device <name>     IB device, e.g. mlx5_0 (required)\n"
	       "  -w, --workers <n>       RX workers (default 8, max %u)\n"
	       "  -i, --infer <n>         inference threads (default 8, 0 disables)\n"
	       "  -m, --model <path>      k12 GBDT blob, selected4 or len_stats (required)\n"
	       "      --huge              ask for transparent huge pages behind the model\n"
	       "  -c, --first-core <n>    first core to pin to (default 0)\n"
	       "      --poll <busy|event> RX wait strategy (default busy)\n"
	       "      --share-cores       pin inference onto the RX cores instead of after\n"
	       "      --flow-log <n>      log2 flow table entries per worker (default 12)\n"
	       "      --ring-log <n>      log2 depth of each feature ring (default 14)\n"
	       "      --flow-timeout-ms <n>  idle eviction threshold (default 100)\n"
	       "      --offload           directly offload both directions at packet 12\n"
	       "      --offload-rule-log <n> log2 size of the whole rule table (default %u, max %u)\n"
	       "      --offload-idle-sec <n> remove a rule after this long without a hit (default 2)\n"
	       "      --offload-threads <n> offload threads, each with its own pipe queue, on the cores\n"
	       "                          after inference (default 1, max %u, at most -w)\n"
	       "      --out <rep>         with --offload: forward to this representor (e.g. pf0hpf)\n"
	       "                          instead of back to the wire\n"
	       "      --verdicts <path>   write each flow's key, class and features to this file\n"
	       "  -n, --no-swap           compatibility flag; packets always forwarded untouched\n"
	       "  -s, --stats <sec>       stats interval (default 1)\n"
	       "  -p, --pkt-size <n>      max packet size (default 1600)\n"
	       "  -b, --burst <n>         max burst size (default 4096)\n"
	       "  -r, --rate <n>          expected RX rate in MB/s (default 12500)\n"
	       "  -h, --help              this message\n",
	       prog, RX_ENGINE_MAX_WORKERS, RX_ENGINE_DEFAULT_OFFLOAD_RULE_LOG, RX_ENGINE_MAX_OFFLOAD_RULE_LOG,
	       FLOW_OFFLOAD_MAX_THREADS);
}

enum
{
	OPT_HUGE = 0x100,
	OPT_POLL,
	OPT_SHARE,
	OPT_FLOW_LOG,
	OPT_RING_LOG,
	OPT_FLOW_TIMEOUT,
	OPT_OFFLOAD,
	OPT_OFFLOAD_RULE_LOG,
	OPT_OFFLOAD_IDLE,
	OPT_OFFLOAD_THREADS,
	OPT_OUT,
	OPT_VERDICTS,
};

static int parse_offload_uint(const char *s, uint32_t *out) {
	char *end;
	unsigned long n;
	errno = 0;
	n = strtoul(s, &end, 10);
	if (errno || *s < '0' || *s > '9' || *end || n > UINT32_MAX)
		return -1;
	*out = (uint32_t)n;
	return 0;
}

static int parse_args(int argc, char **argv, struct classifier_opts *o) {
	static const struct option lo[] = {
	    {"device", required_argument, NULL, 'd'},
	    {"workers", required_argument, NULL, 'w'},
	    {"infer", required_argument, NULL, 'i'},
	    {"model", required_argument, NULL, 'm'},
	    {"first-core", required_argument, NULL, 'c'},
	    {"stats", required_argument, NULL, 's'},
	    {"pkt-size", required_argument, NULL, 'p'},
	    {"burst", required_argument, NULL, 'b'},
	    {"rate", required_argument, NULL, 'r'},
	    {"huge", no_argument, NULL, OPT_HUGE},
	    {"poll", required_argument, NULL, OPT_POLL},
	    {"share-cores", no_argument, NULL, OPT_SHARE},
	    {"no-swap", no_argument, NULL, 'n'},
	    {"flow-log", required_argument, NULL, OPT_FLOW_LOG},
	    {"ring-log", required_argument, NULL, OPT_RING_LOG},
	    {"flow-timeout-ms", required_argument, NULL, OPT_FLOW_TIMEOUT},
	    {"offload", no_argument, NULL, OPT_OFFLOAD},
	    {"offload-rule-log", required_argument, NULL, OPT_OFFLOAD_RULE_LOG},
	    {"offload-idle-sec", required_argument, NULL, OPT_OFFLOAD_IDLE},
	    {"offload-threads", required_argument, NULL, OPT_OFFLOAD_THREADS},
	    {"out", required_argument, NULL, OPT_OUT},
	    {"verdicts", required_argument, NULL, OPT_VERDICTS},
	    {"help", no_argument, NULL, 'h'},
	    {NULL, 0, NULL, 0},
	};
	int opt;

	memset(o, 0, sizeof(*o));
	o->nb_workers = 8;
	o->nb_infer = 8;
	o->first_core = 0;
	o->max_burst_size = 4096;
	o->max_pkt_size = 1600;
	o->rx_rate_mbs = 12500;
	o->stats_interval_s = 1;
	o->flow_log = 12;
	o->ring_log = 14;
	o->flow_timeout_ms = 100;
	o->offload_rule_log = RX_ENGINE_DEFAULT_OFFLOAD_RULE_LOG;
	o->offload_idle_sec = 2;
	o->offload_threads = 1;
	o->poll_mode = RX_ENGINE_POLL_BUSY;

	while ((opt = getopt_long(argc, argv, "d:w:i:m:c:s:p:b:r:nh", lo, NULL)) != -1) {
		switch (opt) {
		case 'd':
			strncpy(o->ibdev, optarg, sizeof(o->ibdev) - 1);
			break;
		case 'w':
			o->nb_workers = (uint16_t)atoi(optarg);
			break;
		case 'i':
			o->nb_infer = (uint16_t)atoi(optarg);
			break;
		case 'm':
			strncpy(o->model, optarg, sizeof(o->model) - 1);
			break;
		case 'c':
			o->first_core = (uint16_t)atoi(optarg);
			break;
		case 's':
			o->stats_interval_s = (uint32_t)atoi(optarg);
			break;
		case 'p':
			o->max_pkt_size = (uint32_t)atoi(optarg);
			break;
		case 'b':
			o->max_burst_size = (uint32_t)atoi(optarg);
			break;
		case 'r':
			o->rx_rate_mbs = (uint32_t)atoi(optarg);
			break;
		case OPT_HUGE:
			o->huge = true;
			break;
		case OPT_POLL:
			if (strcmp(optarg, "event") == 0) {
				o->poll_mode = RX_ENGINE_POLL_EVENT;
			}
			else if (strcmp(optarg, "busy") == 0) {
				o->poll_mode = RX_ENGINE_POLL_BUSY;
			}
			else {
				fprintf(stderr, "error: --poll takes busy or event\n");
				return -1;
			}
			break;
		case OPT_SHARE:
			o->share_cores = true;
			break;
		case 'n':
			/* Kept for existing command lines; forwarding never swaps MACs. */
			break;
		case OPT_FLOW_LOG:
			o->flow_log = (uint32_t)atoi(optarg);
			break;
		case OPT_RING_LOG:
			o->ring_log = (uint32_t)atoi(optarg);
			break;
		case OPT_FLOW_TIMEOUT:
			o->flow_timeout_ms = (uint32_t)atoi(optarg);
			break;
		case OPT_OFFLOAD:
			o->offload = true;
			break;
		case OPT_OFFLOAD_RULE_LOG:
			if (parse_offload_uint(optarg, &o->offload_rule_log) != 0 || o->offload_rule_log < 1 ||
			    o->offload_rule_log > RX_ENGINE_MAX_OFFLOAD_RULE_LOG) {
				fprintf(stderr, "error: --offload-rule-log must be in [1,%u]\n",
					RX_ENGINE_MAX_OFFLOAD_RULE_LOG);
				return -1;
			}
			break;
		case OPT_OFFLOAD_IDLE:
			if (parse_offload_uint(optarg, &o->offload_idle_sec) != 0 || o->offload_idle_sec == 0 ||
			    o->offload_idle_sec == UINT32_MAX) {
				fprintf(stderr, "error: --offload-idle-sec must be in [1,4294967294]\n");
				return -1;
			}
			break;
		case OPT_OFFLOAD_THREADS:
			if (parse_offload_uint(optarg, &o->offload_threads) != 0 || o->offload_threads == 0 ||
			    o->offload_threads > FLOW_OFFLOAD_MAX_THREADS) {
				fprintf(stderr, "error: --offload-threads must be in [1,%u]\n",
					FLOW_OFFLOAD_MAX_THREADS);
				return -1;
			}
			break;
		case OPT_OUT:
			strncpy(o->out_rep, optarg, sizeof(o->out_rep) - 1);
			break;
		case OPT_VERDICTS:
			strncpy(o->verdicts, optarg, sizeof(o->verdicts) - 1);
			break;
		case 'h':
			usage(argv[0]);
			return 1;
		default:
			usage(argv[0]);
			return -1;
		}
	}

	if (o->ibdev[0] == '\0') {
		fprintf(stderr, "error: -d/--device is required\n");
		usage(argv[0]);
		return -1;
	}
	if (o->model[0] == '\0') {
		fprintf(stderr, "error: -m/--model is required (k12 selected4 or len_stats blob)\n");
		return -1;
	}
	if (o->nb_workers == 0 || o->nb_workers > RX_ENGINE_MAX_WORKERS) {
		fprintf(stderr, "error: --workers must be in [1, %u]\n", RX_ENGINE_MAX_WORKERS);
		return -1;
	}
	if (o->flow_log < 4 || o->flow_log > 22 || o->ring_log < 4 || o->ring_log > 20) {
		fprintf(stderr, "error: --flow-log in [4,22], --ring-log in [4,20]\n");
		return -1;
	}
	if (o->out_rep[0] != '\0' && !o->offload) {
		/* Without --offload the port is not a switch manager and has no representors. */
		fprintf(stderr, "error: --out needs --offload\n");
		return -1;
	}
	if (o->offload && o->offload_threads > o->nb_workers) {
		fprintf(stderr, "error: --offload-threads must be at most -w (each serves its own RX workers)\n");
		return -1;
	}
	if (o->offload && offload_core(o) + o->offload_threads - 1 >= sysconf(_SC_NPROCESSORS_ONLN)) {
		fprintf(stderr,
			"error: --offload needs %u free cores after the RX and inference threads"
			" (cores %u..%u); use fewer -w/-i or --share-cores\n",
			o->offload_threads, offload_core(o), offload_core(o) + o->offload_threads - 1);
		return -1;
	}
	if (o->stats_interval_s == 0)
		o->stats_interval_s = 1;

	return 0;
}

static int state_alloc(const struct classifier_opts *o) {
	size_t entries = (size_t)1 << o->flow_log;
	uint16_t i;

	workers = aligned_alloc(CACHELINE, sizeof(*workers) * o->nb_workers);
	if (workers == NULL)
		return -1;
	memset(workers, 0, sizeof(*workers) * o->nb_workers);

	for (i = 0; i < o->nb_workers; i++) {
		struct worker_ctx *c = &workers[i];
		char name[32];
		int ret;

		snprintf(name, sizeof(name), "classifier_flow_%u", i);
		ret = flow_store_init(&c->store, name, (uint32_t)entries);
		if (ret != 0) {
			DOCA_LOG_ERR("worker %u: flow hash initialization failed: %s", i, strerror(-ret));
			return -1;
		}
		c->mask = (uint32_t)(entries - 1);
		c->timeout_ns = (uint64_t)o->flow_timeout_ms * 1000000ULL;
	}

	if (feat_ring_init(o->ring_log) != 0)
		return -1;

	if (o->nb_infer == 0)
		return 0;

	infers = aligned_alloc(CACHELINE, sizeof(*infers) * o->nb_infer);
	if (infers == NULL)
		return -1;
	memset(infers, 0, sizeof(*infers) * o->nb_infer);

	for (i = 0; i < o->nb_infer; i++) {
		infers[i].class_hist = calloc(model.n_classes, sizeof(uint32_t));
		if (infers[i].class_hist == NULL)
			return -1;
	}

	return 0;
}

static void state_free(const struct classifier_opts *o) {
	uint16_t i;

	for (i = 0; workers != NULL && i < o->nb_workers; i++)
		flow_store_destroy(&workers[i].store);
	for (i = 0; infers != NULL && i < o->nb_infer; i++)
		free(infers[i].class_hist);
	free(workers);
	free(infers);
	free(feat_ring[0]);
	free(feat_ring[1]);
	workers = NULL;
	infers = NULL;
	feat_ring[0] = feat_ring[1] = NULL;
}

static void banner(const struct classifier_opts *o) {
	double leaf_mib = (double)gbdt_leaf_bytes(&model) / (1024 * 1024);
	double tbl_mib = (double)((size_t)1 << o->flow_log) * sizeof(struct flow_entry) * o->nb_workers / (1024 * 1024);
	double ring_mib = 2.0 * (double)((size_t)1 << o->ring_log) * sizeof(struct flow_feat) / (1024 * 1024);

	DOCA_LOG_INFO("model %s (%s features)", o->model, feature_schema);
	DOCA_LOG_INFO("      %u trees, %u leaves x %u classes, %u features, %s leaves", model.n_trees, model.n_leaves,
		      model.n_classes, model.n_features, gbdt_fmt_name(model.fmt));
	DOCA_LOG_INFO("footprint: leaves %.2f MiB (%.0f%% of 16 MB LLC) | "
		      "flow state %.2f MiB (%.0f%%; excludes rte_hash metadata) | rings %.2f MiB (%.0f%%)",
		      leaf_mib, 100.0 * leaf_mib / 16.0, tbl_mib, 100.0 * tbl_mib / 16.0, ring_mib,
		      100.0 * ring_mib / 16.0);
	DOCA_LOG_INFO("layout: %u RX workers on cores %u..%u, %u inference threads on %u..%u", o->nb_workers,
		      o->first_core, o->first_core + o->nb_workers - 1, o->nb_infer,
		      o->share_cores ? o->first_core : o->first_core + o->nb_workers,
		      o->share_cores ? o->first_core + o->nb_infer - 1
				     : o->first_core + o->nb_workers + o->nb_infer - 1);
	DOCA_LOG_INFO("rte_hash %u entries/worker, %zu B flow state/entry, idle timeout %u ms", 1u << o->flow_log,
		      sizeof(struct flow_entry), o->flow_timeout_ms);
}

int main(int argc, char **argv) {
	struct doca_log_backend *sdk_log;
	struct classifier_opts o;
	struct rx_engine_cfg cfg;
	struct totals total;
	doca_error_t result;
	uint16_t i;
	int rc;

	rc = parse_args(argc, argv, &o);
	if (rc != 0)
		return rc < 0 ? EXIT_FAILURE : EXIT_SUCCESS;

	result = doca_log_backend_create_standard();
	if (result != DOCA_SUCCESS)
		return EXIT_FAILURE;
	result = doca_log_backend_create_with_file_sdk(stderr, &sdk_log);
	if (result != DOCA_SUCCESS)
		return EXIT_FAILURE;
	(void)doca_log_backend_set_sdk_level(sdk_log, DOCA_LOG_LEVEL_WARNING);

	signal(SIGINT, signal_handler);
	signal(SIGTERM, signal_handler);

	if (gbdt_load(&model, o.model, o.huge ? GBDT_LOAD_HUGEPAGE : 0) != 0)
		return EXIT_FAILURE;

	if (model.n_features == FEATURES_SELECTED4_DIM) {
		build_features = features_build_selected4;
		feature_schema = "selected4";
	}
	else if (model.n_features == FEATURES_LEN_STATS_DIM) {
		build_features = features_build_len_stats;
		feature_schema = "len_stats";
	}
	else {
		DOCA_LOG_ERR("model wants %u features; this build produces %d (selected4) or %d (len_stats)",
			     model.n_features, FEATURES_SELECTED4_DIM, FEATURES_LEN_STATS_DIM);
		gbdt_unload(&model);
		return EXIT_FAILURE;
	}

	if (o.verdicts[0] != '\0') {
		verdict_file = fopen(o.verdicts, "w");
		if (verdict_file == NULL) {
			DOCA_LOG_ERR("Failed to open %s: %s", o.verdicts, strerror(errno));
			gbdt_unload(&model);
			return EXIT_FAILURE;
		}
		DOCA_LOG_INFO("writing verdicts to %s", o.verdicts);
	}

	if (hash_runtime_init(1u << o.flow_log, o.nb_workers) != 0) {
		DOCA_LOG_ERR("Failed to initialize DPDK hash runtime");
		gbdt_unload(&model);
		return EXIT_FAILURE;
	}
	if (state_alloc(&o) != 0) {
		DOCA_LOG_ERR("Failed to allocate flow tables and rings");
		state_free(&o);
		hash_runtime_cleanup();
		gbdt_unload(&model);
		return EXIT_FAILURE;
	}
	rc = EXIT_FAILURE;

	banner(&o);

	rx_engine_cfg_defaults(&cfg);
	strncpy(cfg.ibdev, o.ibdev, sizeof(cfg.ibdev) - 1);
	cfg.nb_workers = o.nb_workers;
	cfg.first_core = o.first_core;
	cfg.max_burst_size = o.max_burst_size;
	cfg.max_pkt_size = o.max_pkt_size;
	cfg.rx_rate_mbs = o.rx_rate_mbs;
	cfg.forward = true;
	cfg.offload = o.offload;
	cfg.offload_rules = 1u << o.offload_rule_log;
	cfg.offload_idle_sec = o.offload_idle_sec;
	cfg.offload_core = offload_core(&o);
	cfg.offload_threads = (uint16_t)o.offload_threads;
	strncpy(cfg.out_rep, o.out_rep, sizeof(cfg.out_rep) - 1);
	cfg.poll_mode = o.poll_mode;
	cfg.on_batch = classify_batch;
	cfg.on_idle = classify_idle;
	cfg.user_ctx = workers;

	/* Keep the existing timestamp domain for flow ageing; timestamps are not model features. */
	cfg.want_timestamp = true;

	if (o.offload)
		DOCA_LOG_INFO("offload: packet %u, %u directional rules, idle timeout %u s, %u offload thread(s) on"
			      " cores %u..%u; software state kept DONE until idle",
			      FLOW_K, cfg.offload_rules, cfg.offload_idle_sec, cfg.offload_threads, cfg.offload_core,
			      cfg.offload_core + cfg.offload_threads - 1);
	if (o.offload)
		DOCA_LOG_INFO("forwarding to %s", o.out_rep[0] ? o.out_rep : "the wire");
	result = rx_engine_init(&engine, &cfg);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to init RX engine: %s", doca_error_get_descr(result));
		goto out;
	}

	for (i = 0; i < o.nb_infer; i++) {
		infers[i].id = i;
		infers[i].model = &model;
		infers[i].core =
		    o.share_cores ? (uint16_t)(o.first_core + i) : (uint16_t)(o.first_core + o.nb_workers + i);
		infers[i].share_cores = o.share_cores;

		if (pthread_create(&infers[i].thread, NULL, infer_main, &infers[i]) != 0) {
			DOCA_LOG_ERR("Failed to spawn inference thread %u", i);
			goto out;
		}
		infers[i].started = true;
	}

	result = rx_engine_start(&engine);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to start RX engine: %s", doca_error_get_descr(result));
		goto out;
	}

	report_loop(&o);
	rc = EXIT_SUCCESS;

	DOCA_LOG_INFO("Shutting down");
out:
	rx_engine_stop(&engine);

	infer_stop = true;
	for (i = 0; infers != NULL && i < o.nb_infer; i++)
		if (infers[i].started)
			pthread_join(infers[i].thread, NULL);
	if (verdict_file != NULL)
		fclose(verdict_file);

	sum_totals(&o, &total, NULL);
	DOCA_LOG_INFO("total: flows done %lu idle %lu flow_insert_failed %lu | post_done_pkts %lu"
		      " | feat_dropped %lu | unsupported_packets %lu | inferences %lu",
		      (unsigned long)total.flows_done, (unsigned long)total.flows_idle,
		      (unsigned long)total.flow_insert_failed, (unsigned long)total.post_done_pkts,
		      (unsigned long)total.feat_dropped, (unsigned long)total.unsupported_packets,
		      (unsigned long)total.inferences);

	report_offload();

	/* Cleanup may progress final RX/TX callbacks: retain flow state until done. */
	rx_engine_cleanup(&engine);
	{
		struct rx_worker_stats final_rx;
		rx_engine_get_stats(&engine, &final_rx);
		report_software_forwarding(&final_rx);
	}
	state_free(&o);
	hash_runtime_cleanup();
	gbdt_unload(&model);
	return rc;
}
