/* Offload threads with hardware ageing, DOCA 3.2.2, unchanged same-port reflection.
 * Each thread owns one pipe queue and the rules on it, as the per-core queues
 * of DOCA's upf_accel and simple_fwd_vnf applications do. */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <doca_log.h>
#include "flow_offload.h"

DOCA_LOG_REGISTER(ARM::OFFLOAD);
#define MAX_WORKERS 16
#define NS 1000000000ULL
#define COUNTER_INTERVAL_NS NS
#define AGING_QUOTA_US 50
#define AGING_PAUSE_NS 100000000ULL
#define RING_SIZE 4096
#define HIST_US 10000 /* install delay, 1 us bins, last bin = overflow */

enum rule_state
{
	RULE_FREE,
	RULE_ADDING,
	RULE_LIVE,
	RULE_DOOMED,
	RULE_DELETING
};

struct rule
{
	struct doca_flow_pipe_entry *entry;
	uint64_t submit_ns;
	uint32_t idx;
	uint8_t state;
	uint8_t owner; /* offload thread whose queue the rule lives on */
};

struct ring_slot
{
	uint64_t lo, hi, ns;
};

/* Single producer (RX worker w), single consumer (its offload thread). */
struct submit_ring
{
	_Alignas(64) atomic_uint_fast32_t head; /* consumer */
	_Alignas(64) atomic_uint_fast32_t tail; /* producer */
	atomic_uint_fast64_t submitted, full;   /* producer */
	_Alignas(64) struct ring_slot slots[RING_SIZE];
};

struct offload_thread
{
	_Alignas(64) struct flow_offload *o;
	uint16_t id, queue;
	uint32_t lo, cap;
	uint32_t *free_stack, nfree;
	uint32_t *doomed, ndoomed;
	uint32_t in_flight;
	uint64_t next_aging_ns, next_query_ns;
	pthread_t thread;
	bool started;

	/* One writer (this thread); atomics let the reporting thread read. */
	atomic_uint_fast64_t installed, rejected, queue_full, aged, active;
	atomic_uint_fast64_t add_errors, remove_errors, progress_errors;
	atomic_uint_fast64_t aging_calls, aging_cycles, hist_n;
	atomic_uint_fast64_t hist[HIST_US + 1];
};

struct flow_offload
{
	struct doca_flow_port *port;
	struct doca_flow_pipe *pipe, *counter_pipe;
	struct doca_flow_pipe_entry *counter_entry;
	uint16_t workers, nthreads;
	uint32_t idle_sec;
	struct submit_ring *rings;
	struct rule *rules;
	uint32_t cap;
	struct offload_thread *threads;
	volatile bool stop;

	/* Written by thread 0 only. */
	atomic_uint_fast64_t hw_packets, miss_packets, query_errors;
};

/* The entry callback carries only the rule; there is one offload instance. */
static struct flow_offload *g_offload;

static inline uint64_t now_ns(void) {
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return (uint64_t)t.tv_sec * NS + (uint64_t)t.tv_nsec;
}

static inline void bump(atomic_uint_fast64_t *c, uint64_t n) {
	atomic_store_explicit(c, atomic_load_explicit(c, memory_order_relaxed) + n, memory_order_relaxed);
}

static void doom(struct offload_thread *t, struct rule *r) {
	r->state = RULE_DOOMED;
	t->doomed[t->ndoomed++] = r->idx;
}

void flow_offload_entry_cb(struct doca_flow_pipe_entry *entry, uint16_t queue, enum doca_flow_entry_status status,
			   enum doca_flow_entry_op op, void *ctx) {
	struct flow_offload *o = g_offload;
	struct rule *r = ctx;
	struct offload_thread *t;
	bool ok = status == DOCA_FLOW_ENTRY_STATUS_SUCCESS;

	(void)queue;
	if (r == NULL || o == NULL)
		return;
	t = &o->threads[r->owner];
	r->entry = entry;
	switch (op) {
	case DOCA_FLOW_ENTRY_OP_ADD:
		t->in_flight--;
		if (!ok) {
			bump(&t->add_errors, 1);
			doom(t, r);
			break;
		}
		r->state = RULE_LIVE;
		bump(&t->installed, 1);
		{
			uint64_t us = (now_ns() - r->submit_ns) / 1000;

			bump(&t->hist[us < HIST_US ? us : HIST_US], 1);
			bump(&t->hist_n, 1);
		}
		break;
	case DOCA_FLOW_ENTRY_OP_DEL:
		t->in_flight--;
		if (!ok) {
			bump(&t->remove_errors, 1);
			doom(t, r);
			break;
		}
		r->state = RULE_FREE;
		t->free_stack[t->nfree++] = r->idx;
		bump(&t->active, (uint64_t)-1);
		break;
	case DOCA_FLOW_ENTRY_OP_AGED:
		if (r->state != RULE_LIVE)
			break;
		bump(&t->aged, 1);
		doom(t, r);
		break;
	default:
		break;
	}
}
static bool queue_has_room(struct offload_thread *t, uint32_t n) {
	if (t->in_flight + n <= FLOW_OFFLOAD_QUEUE_DEPTH)
		return true;
	if (doca_flow_entries_process(t->o->port, t->queue, 0, 0) != DOCA_SUCCESS)
		bump(&t->progress_errors, 1);
	return t->in_flight + n <= FLOW_OFFLOAD_QUEUE_DEPTH;
}

static void install(struct offload_thread *t, uint64_t src, uint64_t dst, uint64_t submit_ns) {
	struct flow_offload *o = t->o;
	struct doca_flow_match match = {0};
	struct doca_flow_monitor monitor = {.aging_sec = o->idle_sec};
	struct rule *r = &o->rules[t->free_stack[--t->nfree]];

	r->state = RULE_ADDING;
	r->submit_ns = submit_ns;
	match.outer.ip4.src_ip = htonl(src >> 16);
	match.outer.ip4.dst_ip = htonl(dst >> 16);
	match.outer.tcp.l4_port.src_port = htons((uint16_t)src);
	match.outer.tcp.l4_port.dst_port = htons((uint16_t)dst);
	if (doca_flow_pipe_add_entry(t->queue, o->pipe, &match, 0, NULL, &monitor, NULL, DOCA_FLOW_WAIT_FOR_BATCH, r,
				     &r->entry) != DOCA_SUCCESS) {
		bump(&t->add_errors, 1);
		r->state = RULE_FREE;
		t->free_stack[t->nfree++] = r->idx;
		return;
	}
	t->in_flight++;
	bump(&t->active, 1);
}
static void drain_rings(struct offload_thread *t) {
	struct flow_offload *o = t->o;

	for (uint16_t w = t->id; w < o->workers; w += o->nthreads) {
		struct submit_ring *q = &o->rings[w];
		uint32_t h = atomic_load_explicit(&q->head, memory_order_relaxed);
		uint32_t tail = atomic_load_explicit(&q->tail, memory_order_acquire);

		for (; h != tail; h++) {
			const struct ring_slot *s = &q->slots[h & (RING_SIZE - 1)];

			if (!queue_has_room(t, 2)) {
				bump(&t->queue_full, 1);
				break;
			}
			if (t->nfree < 2) {
				bump(&t->rejected, 2);
				continue;
			}
			/* One rule per direction of the flow. */
			install(t, s->lo, s->hi, s->ns);
			install(t, s->hi, s->lo, s->ns);
		}
		atomic_store_explicit(&q->head, h, memory_order_release);
	}
}

static void push_removes(struct offload_thread *t) {
	while (t->ndoomed && queue_has_room(t, 1)) {
		struct rule *r = &t->o->rules[t->doomed[t->ndoomed - 1]];

		if (doca_flow_pipe_remove_entry(t->queue, DOCA_FLOW_WAIT_FOR_BATCH, r->entry) != DOCA_SUCCESS) {
			/* Stays doomed; retried next round. */
			bump(&t->remove_errors, 1);
			break;
		}
		r->state = RULE_DELETING;
		t->in_flight++;
		t->ndoomed--;
	}
}

static void query_counters(struct flow_offload *o) {
	struct doca_flow_resource_query query = {0};

	if (doca_flow_resource_query_entry(o->counter_entry, &query) == DOCA_SUCCESS)
		atomic_store_explicit(&o->hw_packets, query.counter.total_pkts, memory_order_relaxed);
	else
		bump(&o->query_errors, 1);
	if (doca_flow_resource_query_pipe_miss(o->pipe, &query) == DOCA_SUCCESS)
		atomic_store_explicit(&o->miss_packets, query.counter.total_pkts, memory_order_relaxed);
	else
		bump(&o->query_errors, 1);
}

static void *offload_main(void *arg) {
	struct offload_thread *t = arg;
	struct flow_offload *o = t->o;

	while (!o->stop) {
		uint64_t now;

		drain_rings(t);

		now = now_ns();
		if (now >= t->next_aging_ns) {
			int aged = doca_flow_aging_handle(o->port, t->queue, AGING_QUOTA_US, 0);

			bump(&t->aging_calls, 1);
			if (aged == -1) {
				bump(&t->aging_cycles, 1);
				t->next_aging_ns = now_ns() + AGING_PAUSE_NS;
			}
		}

		push_removes(t);

		if (doca_flow_entries_process(o->port, t->queue, 0, 0) != DOCA_SUCCESS)
			bump(&t->progress_errors, 1);

		if (t->id == 0 && now >= t->next_query_ns) {
			query_counters(o);
			t->next_query_ns = now + COUNTER_INTERVAL_NS;
		}
	}
	return NULL;
}

doca_error_t flow_offload_start(struct flow_offload *o, uint16_t first_core) {
	for (uint16_t i = 0; i < o->nthreads; i++) {
		struct offload_thread *t = &o->threads[i];
		uint16_t core = (uint16_t)(first_core + i);
		pthread_attr_t attr;
		cpu_set_t cpuset;
		char name[16];
		int rc;

		CPU_ZERO(&cpuset);
		CPU_SET(core, &cpuset);
		if (pthread_attr_init(&attr) != 0)
			return DOCA_ERROR_OPERATING_SYSTEM;
		if (pthread_attr_setaffinity_np(&attr, sizeof(cpuset), &cpuset) != 0)
			DOCA_LOG_WARN("offload thread %u: failed to set affinity to core %u", i, core);
		rc = pthread_create(&t->thread, &attr, offload_main, t);
		pthread_attr_destroy(&attr);
		if (rc != 0)
			return DOCA_ERROR_OPERATING_SYSTEM; /* flow_offload_stop joins the started ones */
		t->started = true;
		snprintf(name, sizeof(name), "offload%u", i);
		(void)pthread_setname_np(t->thread, name);
		DOCA_LOG_INFO("offload thread %u on core %u (queue %u): workers %u..%u step %u, rule records %u,"
			      " idle timeout %u s",
			      i, core, t->queue, i, o->workers - 1, o->nthreads, t->cap, o->idle_sec);
	}
	return DOCA_SUCCESS;
}

void flow_offload_stop(struct flow_offload *o) {
	if (o == NULL || o->threads == NULL)
		return;
	o->stop = true;
	for (uint16_t i = 0; i < o->nthreads; i++) {
		if (!o->threads[i].started)
			continue;
		(void)pthread_join(o->threads[i].thread, NULL);
		o->threads[i].started = false;
	}
}

void flow_offload_submit(struct flow_offload *o, uint16_t worker, uint64_t lo, uint64_t hi, uint64_t submit_ns) {
	struct submit_ring *q = &o->rings[worker];
	uint32_t t = atomic_load_explicit(&q->tail, memory_order_relaxed);
	struct ring_slot *s;

	if (t - atomic_load_explicit(&q->head, memory_order_acquire) >= RING_SIZE) {
		bump(&q->full, 1);
		return;
	}
	s = &q->slots[t & (RING_SIZE - 1)];
	s->lo = lo;
	s->hi = hi;
	s->ns = submit_ns;
	atomic_store_explicit(&q->tail, t + 1, memory_order_release);
	bump(&q->submitted, 1);
}

#define TRY(call)                                                                                                      \
	do {                                                                                                           \
		result = (call);                                                                                       \
		if (result != DOCA_SUCCESS) {                                                                          \
			DOCA_LOG_ERR("%s: %s", #call, doca_error_get_descr(result));                                   \
			goto out;                                                                                      \
		}                                                                                                      \
	} while (0)

doca_error_t flow_offload_create(struct doca_flow_port *port, struct doca_flow_pipe *miss, uint16_t wire_port,
				 uint16_t workers, uint16_t threads, uint32_t rules, uint32_t idle_sec,
				 struct flow_offload **out) {
	struct flow_offload *o;
	struct doca_flow_pipe_cfg *cfg = NULL;
	struct doca_flow_match match = {0};
	struct doca_flow_monitor monitor = {.counter_type = DOCA_FLOW_RESOURCE_TYPE_NON_SHARED};
	struct doca_flow_fwd fwd = {.type = DOCA_FLOW_FWD_PORT, .port_id = wire_port};
	struct doca_flow_fwd miss_fwd = {.type = DOCA_FLOW_FWD_PIPE, .next_pipe = miss};
	doca_error_t result;

	*out = NULL;
	if (!workers || workers > MAX_WORKERS || !threads || threads > FLOW_OFFLOAD_MAX_THREADS || threads > workers ||
	    !idle_sec || rules < 2 * threads || (rules & (rules - 1)))
		return DOCA_ERROR_INVALID_VALUE;
	o = calloc(1, sizeof(*o));
	if (!o)
		return DOCA_ERROR_NO_MEMORY;
	*out = o;
	g_offload = o;
	o->port = port;
	o->workers = workers;
	o->nthreads = threads;
	o->idle_sec = idle_sec;
	o->cap = rules;
	o->rings = aligned_alloc(64, sizeof(*o->rings) * workers);
	o->rules = calloc(rules, sizeof(*o->rules));
	o->threads = aligned_alloc(64, sizeof(*o->threads) * threads);
	if (!o->rings || !o->rules || !o->threads)
		return DOCA_ERROR_NO_MEMORY;
	memset(o->rings, 0, sizeof(*o->rings) * workers);
	memset(o->threads, 0, sizeof(*o->threads) * threads);
	/* Each thread gets an equal slice of the rule records. */
	for (uint16_t i = 0; i < threads; i++) {
		struct offload_thread *t = &o->threads[i];
		uint32_t lo = (uint32_t)((uint64_t)rules * i / threads);
		uint32_t hi = (uint32_t)((uint64_t)rules * (i + 1) / threads);

		t->o = o;
		t->id = i;
		t->queue = (uint16_t)(FLOW_OFFLOAD_FIRST_QUEUE + i);
		t->lo = lo;
		t->cap = hi - lo;
		t->free_stack = malloc(sizeof(uint32_t) * t->cap);
		t->doomed = malloc(sizeof(uint32_t) * t->cap);
		if (!t->free_stack || !t->doomed)
			return DOCA_ERROR_NO_MEMORY;
		for (uint32_t k = 0; k < t->cap; k++) {
			o->rules[lo + k].idx = lo + k;
			o->rules[lo + k].owner = (uint8_t)i;
			t->free_stack[k] = hi - 1 - k;
		}
		t->nfree = t->cap;
	}

	/* Count actual bypass packets in one downstream rule. */
	TRY(doca_flow_pipe_cfg_create(&cfg, port));
	TRY(doca_flow_pipe_cfg_set_name(cfg, "OFFLOAD_WIRE"));
	TRY(doca_flow_pipe_cfg_set_type(cfg, DOCA_FLOW_PIPE_BASIC));
	TRY(doca_flow_pipe_cfg_set_is_root(cfg, false));
	TRY(doca_flow_pipe_cfg_set_match(cfg, &match, NULL));
	TRY(doca_flow_pipe_cfg_set_monitor(cfg, &monitor));
	TRY(doca_flow_pipe_create(cfg, &fwd, NULL, &o->counter_pipe));
	doca_flow_pipe_cfg_destroy(cfg);
	cfg = NULL;
	TRY(doca_flow_pipe_add_entry(0, o->counter_pipe, &match, 0, NULL, NULL, NULL, DOCA_FLOW_NO_WAIT, NULL,
				     &o->counter_entry));
	TRY(doca_flow_entries_process(port, 0, 10000, 1));
	if (doca_flow_pipe_entry_get_status(o->counter_entry) != DOCA_FLOW_ENTRY_STATUS_SUCCESS) {
		result = DOCA_ERROR_DRIVER;
		goto out;
	}
	match.parser_meta.outer_l3_type = DOCA_FLOW_L3_META_IPV4;
	match.parser_meta.outer_l4_type = DOCA_FLOW_L4_META_TCP;
	match.outer.l3_type = DOCA_FLOW_L3_TYPE_IP4;
	match.outer.l4_type_ext = DOCA_FLOW_L4_TYPE_EXT_TCP;
	match.outer.ip4.src_ip = match.outer.ip4.dst_ip = UINT32_MAX;
	match.outer.tcp.l4_port.src_port = match.outer.tcp.l4_port.dst_port = UINT16_MAX;
	fwd.type = DOCA_FLOW_FWD_PIPE;
	fwd.next_pipe = o->counter_pipe;
	/* Per-entry ageing: each rule sets its own aging_sec. */
	memset(&monitor, 0, sizeof(monitor));
	monitor.aging_sec = UINT32_MAX;
	TRY(doca_flow_pipe_cfg_create(&cfg, port));
	TRY(doca_flow_pipe_cfg_set_name(cfg, "OFFLOAD_TCP"));
	TRY(doca_flow_pipe_cfg_set_type(cfg, DOCA_FLOW_PIPE_BASIC));
	TRY(doca_flow_pipe_cfg_set_is_root(cfg, false));
	TRY(doca_flow_pipe_cfg_set_nr_entries(cfg, rules));
	TRY(doca_flow_pipe_cfg_set_match(cfg, &match, NULL));
	TRY(doca_flow_pipe_cfg_set_monitor(cfg, &monitor));
	TRY(doca_flow_pipe_cfg_set_miss_counter(cfg, true));
	TRY(doca_flow_pipe_create(cfg, &fwd, &miss_fwd, &o->pipe));
out:
	if (cfg)
		doca_flow_pipe_cfg_destroy(cfg);
	return result;
}
#undef TRY

struct doca_flow_pipe *flow_offload_pipe(struct flow_offload *o) {
	return o->pipe;
}

void flow_offload_destroy_pipes(struct flow_offload *o) {
	if (!o)
		return;
	flow_offload_stop(o);
	if (o->pipe)
		doca_flow_pipe_destroy(o->pipe);
	if (o->counter_pipe)
		doca_flow_pipe_destroy(o->counter_pipe);
	o->pipe = o->counter_pipe = NULL;
}

void flow_offload_free(struct flow_offload *o) {
	if (!o)
		return;
	if (g_offload == o)
		g_offload = NULL;
	if (o->threads) {
		for (uint16_t i = 0; i < o->nthreads; i++) {
			free(o->threads[i].free_stack);
			free(o->threads[i].doomed);
		}
	}
	free(o->threads);
	free(o->rings);
	free(o->rules);
	free(o);
}

/* Percentile over every thread's install-delay histogram. */
static uint32_t hist_pct(const struct flow_offload *o, uint64_t n, double p) {
	uint64_t want, seen = 0;

	if (n == 0)
		return 0;
	want = (uint64_t)(p * (double)(n - 1));
	for (uint32_t i = 0; i <= HIST_US; i++) {
		for (uint16_t k = 0; k < o->nthreads; k++)
			seen += atomic_load_explicit(&o->threads[k].hist[i], memory_order_relaxed);
		if (seen > want)
			return i;
	}
	return HIST_US;
}

void flow_offload_get_stats(const struct flow_offload *o, struct flow_offload_stats *s) {
	uint64_t n = 0;

	memset(s, 0, sizeof(*s));
	if (!o)
		return;
	for (uint16_t w = 0; w < o->workers; w++) {
		s->submitted_flows += atomic_load_explicit(&o->rings[w].submitted, memory_order_relaxed);
		s->ring_full += atomic_load_explicit(&o->rings[w].full, memory_order_relaxed);
	}
#define SUM(field, counter) s->field += atomic_load_explicit(&t->counter, memory_order_relaxed)
	for (uint16_t i = 0; i < o->nthreads; i++) {
		const struct offload_thread *t = &o->threads[i];

		SUM(installed_rules, installed);
		SUM(rejected_rules, rejected);
		SUM(queue_full, queue_full);
		SUM(aged_rules, aged);
		SUM(active_rules, active);
		SUM(add_errors, add_errors);
		SUM(remove_errors, remove_errors);
		SUM(progress_errors, progress_errors);
		SUM(aging_calls, aging_calls);
		SUM(aging_cycles, aging_cycles);
		n += atomic_load_explicit(&t->hist_n, memory_order_relaxed);
	}
#undef SUM
	s->hw_packets = atomic_load_explicit(&o->hw_packets, memory_order_relaxed);
	s->miss_packets = atomic_load_explicit(&o->miss_packets, memory_order_relaxed);
	s->query_errors = atomic_load_explicit(&o->query_errors, memory_order_relaxed);
	s->install_us_p50 = hist_pct(o, n, 0.50);
	s->install_us_p99 = hist_pct(o, n, 0.99);
	s->install_us_max = hist_pct(o, n, 1.0);
}
