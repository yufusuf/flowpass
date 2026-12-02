#ifndef ARM_RX_ENGINE_H_
#define ARM_RX_ENGINE_H_

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>

#include <doca_buf.h>
#include <doca_ctx.h>
#include <doca_dev.h>
#include <doca_error.h>
#include <doca_eth_rxq.h>
#include <doca_eth_rxq_cpu_data_path.h>
#include <doca_eth_txq.h>
#include <doca_eth_txq_cpu_data_path.h>
#include <doca_flow.h>
#include <doca_mmap.h>
#include <doca_pe.h>

#include "flow/flow_offload.h"

#define RX_ENGINE_MAX_WORKERS 16
#define RX_ENGINE_CACHELINE 64
#define RX_ENGINE_DEFAULT_OFFLOAD_RULE_LOG 22
#define RX_ENGINE_MAX_OFFLOAD_RULE_LOG 24

enum rx_engine_entry
{
	RX_ENGINE_ENTRY_UDP,
	RX_ENGINE_ENTRY_TCP,
	RX_ENGINE_ENTRY_REST,
	RX_ENGINE_NUM_ENTRIES,
};

struct rx_engine;
struct rx_worker;

typedef void (*rx_batch_handler_t)(struct rx_worker *w, struct doca_buf **pkt_array, const uint64_t *ts_array,
				   uint16_t nb_pkts);

typedef void (*rx_idle_handler_t)(struct rx_worker *w);

/*
 * How a worker waits for packets.
 *
 * BUSY spins on doca_pe_progress and owns its core outright. EVENT drains the
 * PE, then sleeps on its notification handle once the queue has been dry for
 * cfg::idle_spins rounds, which returns the core to anything else pinned to it.
 * Below saturation that is the difference between an RX worker costing a core
 * and costing what it actually uses; at line rate the PE never goes dry and the
 * two converge.
 */
enum rx_engine_poll_mode
{
	RX_ENGINE_POLL_BUSY,
	RX_ENGINE_POLL_EVENT,
};

struct rx_engine_cfg
{
	char ibdev[DOCA_DEVINFO_IBDEV_NAME_SIZE]; /* e.g. "mlx5_0" */
	uint16_t nb_workers;                      /* one RXQ + TXQ + core each */
	uint16_t first_core;                      /* workers pin to first_core + i */
	uint32_t max_burst_size;                  /* RXQ/TXQ burst size */
	uint32_t max_pkt_size;                    /* bytes */
	uint32_t rx_rate_mbs;                     /* MB/s, RX buffer sizing hint */
	uint16_t pkt_max_process_time;            /* us, RX buffer sizing hint */
	bool forward;                             /* send the batch back out the TXQ */
	bool want_timestamp;                      /* deliver HW RX timestamps to on_batch */
	bool offload;                             /* direct submission at feature completion */
	/* offload only: representor netdev (e.g. "pf0hpf") that receives every
	 * forwarded packet, hardware and software, instead of the wire. Empty
	 * keeps the wire. */
	char out_rep[DOCA_DEVINFO_IFACE_NAME_SIZE];
	uint32_t offload_rules;    /* whole rule table, power of two */
	uint32_t offload_idle_sec; /* rule ages out after this long without a hit */
	uint16_t offload_core;     /* first offload thread and DOCA service threads */
	uint16_t offload_threads;  /* offload threads on offload_core + i, own pipe queues */
	bool want_rx_hash;         /* enable RSS hash in the CQE */

	/* Hash function for every RSS config. SYMMETRIC_TOEPLITZ sorts src/dst
	 * before hashing, putting both directions of a flow on one worker. */
	enum doca_flow_rss_hash_function rss_hash_func;

	enum rx_engine_poll_mode poll_mode;
	uint32_t idle_spins;  /* EVENT: dry rounds before sleeping */
	int event_timeout_ms; /* EVENT: epoll_wait cap */

	rx_batch_handler_t on_batch;
	rx_idle_handler_t on_idle; /* optional; every poll round */
	void *user_ctx;            /* opaque, reachable from the handler */
};

struct rx_worker_stats
{
	uint64_t rx_pkts;
	uint64_t rx_batches;
	uint64_t tx_pkts;
	uint64_t tx_classification_pkts; /* successful sends used for feature collection */
	uint64_t tx_other_pkts;          /* successful sends not used for feature collection */
	uint64_t tx_dropped;             /* allocation, submission or per-packet completion failure */
	uint64_t event_sleeps;           /* EVENT mode: times the core was handed back */
};

struct rx_worker
{
	struct rx_engine *eng;
	uint16_t id;
	uint16_t queue_id;
	uint16_t core;

	struct doca_pe *pe;

	struct doca_eth_rxq *rxq;
	struct doca_ctx *rxq_ctx;

	struct doca_eth_txq *txq;
	struct doca_ctx *txq_ctx;

	struct doca_mmap *mmap;
	uint8_t *mmap_buf;
	uint32_t mmap_size;

	pthread_t thread;
	bool thread_started;

	struct rx_worker_stats stats;
	/* Scratch for the current RX batch (registered with a 128-event maximum).
	 * on_batch marks packets appended to a feature window. Copied into each
	 * TX task's user data before submission, so later RX batches cannot alter it. */
	uint8_t classification_flags[128];
} __attribute__((aligned(RX_ENGINE_CACHELINE)));

struct rx_engine
{
	struct rx_engine_cfg cfg;

	struct doca_dev *dev;

	struct doca_flow_port *df_port;
	struct doca_flow_port *steering_port; /* switch manager when offload is enabled */
	struct doca_dev_rep *out_dev_rep;     /* cfg.out_rep, when set */
	struct doca_flow_port *out_port;      /* started on out_dev_rep */
	uint16_t out_port_id;                 /* forwarding target: 0 wire, 1 out_port */
	struct flow_offload *offload;
	struct doca_flow_pipe *egress_pipe;
	struct doca_flow_pipe_entry *egress_entry;

	struct doca_flow_pipe *root_pipe;
	struct doca_flow_pipe_entry *root_entry;
	struct doca_flow_pipe *l4_pipe;
	struct doca_flow_pipe_entry *l4_entries[RX_ENGINE_NUM_ENTRIES];
	bool flow_inited;

	uint16_t rss_queue_ids[RX_ENGINE_MAX_WORKERS];

	volatile bool stop;

	struct rx_worker workers[RX_ENGINE_MAX_WORKERS];
};

void rx_engine_cfg_defaults(struct rx_engine_cfg *cfg);

doca_error_t rx_engine_init(struct rx_engine *eng, const struct rx_engine_cfg *cfg);

doca_error_t rx_engine_start(struct rx_engine *eng);

void rx_engine_stop(struct rx_engine *eng);

void rx_engine_cleanup(struct rx_engine *eng);

void rx_engine_get_stats(const struct rx_engine *eng, struct rx_worker_stats *out);

#endif /* ARM_RX_ENGINE_H_ */
