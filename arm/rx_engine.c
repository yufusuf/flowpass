#define _GNU_SOURCE

#include <errno.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <doca_common_defines.h>
#include <doca_log.h>

#include "rx_engine.h"

DOCA_LOG_REGISTER(ARM::RX_ENGINE);

#define HUGEPAGE_BSIZE (2 * 1024 * 1024)
/* The bypass entry and the miss counter, for the hw/miss packet split. Each
 * offload rule needs one more for ageing. Without offload nothing counts. */
#define OFFLOAD_COUNTERS_NUM 2
#define FLOW_ENTRIES_PROCESS_TIMEOUT_US 10000
#define FLOW_ENTRIES_PROCESS_MAX 4

/* --- device open --------------------------------------------------------- */

static doca_error_t dev_supports_cpu_datapath(struct doca_devinfo *devinfo) {
	doca_error_t result;

	result = doca_eth_rxq_cap_is_type_supported(devinfo, DOCA_ETH_RXQ_TYPE_MANAGED_MEMPOOL,
						    DOCA_ETH_RXQ_DATA_PATH_TYPE_CPU);
	if (result != DOCA_SUCCESS)
		return result;

	return doca_eth_txq_cap_is_type_supported(devinfo, DOCA_ETH_TXQ_TYPE_REGULAR, DOCA_ETH_TXQ_DATA_PATH_TYPE_CPU);
}

static doca_error_t open_dev_by_ibdev_name(const char *name, struct doca_dev **out) {
	struct doca_devinfo **dev_list;
	uint32_t nb_devs, i;
	doca_error_t result;

	result = doca_devinfo_create_list(&dev_list, &nb_devs);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to list DOCA devices: %s", doca_error_get_descr(result));
		return result;
	}

	for (i = 0; i < nb_devs; i++) {
		char ibdev_name[DOCA_DEVINFO_IBDEV_NAME_SIZE] = {0};

		if (doca_devinfo_get_ibdev_name(dev_list[i], ibdev_name, sizeof(ibdev_name)) != DOCA_SUCCESS)
			continue;

		if (strncmp(ibdev_name, name, sizeof(ibdev_name)) != 0)
			continue;

		result = dev_supports_cpu_datapath(dev_list[i]);
		if (result != DOCA_SUCCESS) {
			DOCA_LOG_ERR("Device %s lacks Eth RXQ/TXQ CPU data path support: %s", name,
				     doca_error_get_descr(result));
			break;
		}

		result = doca_dev_open(dev_list[i], out);
		if (result != DOCA_SUCCESS)
			DOCA_LOG_ERR("Failed to open device %s: %s", name, doca_error_get_descr(result));

		doca_devinfo_destroy_list(dev_list);
		return result;
	}

	doca_devinfo_destroy_list(dev_list);
	DOCA_LOG_ERR("No usable DOCA device named %s", name);
	return DOCA_ERROR_NOT_FOUND;
}

/* --- data path callbacks ------------------------------------------------- */

/*
 * Successful RX batch. Runs on the worker thread, from doca_pe_progress().
 *
 * The packets stay in the RXQ's managed mempool the whole time: the handler
 * mutates them in place, and forwarding hands the very same doca_bufs to the
 * TXQ. Nothing is copied except the doca_buf pointer array itself, which the
 * TX API requires us to own.
 */
static void rx_batch_success_cb(struct doca_eth_rxq_event_batch_managed_recv *event_batch, uint16_t events_number,
				union doca_data event_batch_user_data, doca_error_t status,
				struct doca_buf **pkt_array) {
	struct rx_worker *w = (struct rx_worker *)event_batch_user_data.ptr;
	struct doca_buf **batch_pkt_array;
	union doca_data *task_user_data_array;
	struct doca_task_batch *task_batch;
	union doca_data task_batch_data;
	const uint64_t *ts_array = NULL;
	doca_error_t result;

	(void)status;

	if (w->eng->cfg.want_timestamp)
		(void)doca_eth_rxq_event_batch_managed_recv_get_timestamp_array(event_batch, &ts_array);

	memset(w->classification_flags, 0, events_number);
	if (w->eng->cfg.on_batch != NULL)
		w->eng->cfg.on_batch(w, pkt_array, ts_array, events_number);

	w->stats.rx_pkts += events_number;
	w->stats.rx_batches++;

	/* Once stopping, the TXQ is stopped alongside the RXQ: batches drained
	 * now have nowhere to go. */
	if (!w->eng->cfg.forward || w->eng->stop) {
		doca_eth_rxq_event_batch_managed_recv_pkt_array_free(pkt_array);
		return;
	}

	/* Stashing pkt_array in the task batch's user data is how the TX
	 * completion callback gets to release the RX buffers. */
	task_batch_data.ptr = pkt_array;

	result = doca_eth_txq_task_batch_send_allocate(w->txq, events_number, task_batch_data, &batch_pkt_array,
						       &task_user_data_array, &task_batch);
	if (doca_unlikely(result != DOCA_SUCCESS)) {
		w->stats.tx_dropped += events_number;
		doca_eth_rxq_event_batch_managed_recv_pkt_array_free(pkt_array);
		return;
	}

	memcpy(batch_pkt_array, pkt_array, sizeof(struct doca_buf *) * events_number);
	for (uint16_t i = 0; i < events_number; i++)
		task_user_data_array[i].u64 = w->classification_flags[i];

	/* Data path: the allocate above already validated the batch. */
	result = doca_task_batch_submit(task_batch);
	if (doca_unlikely(result != DOCA_SUCCESS)) {
		w->stats.tx_dropped += events_number;
		doca_eth_rxq_event_batch_managed_recv_pkt_array_free(pkt_array);
		doca_task_batch_free(task_batch);
	}
}

static void rx_batch_error_cb(struct doca_eth_rxq_event_batch_managed_recv *event_batch, uint16_t events_number,
			      union doca_data event_batch_user_data, doca_error_t status, struct doca_buf **pkt_array) {
	struct rx_worker *w = (struct rx_worker *)event_batch_user_data.ptr;
	enum doca_ctx_states ctx_state;

	(void)event_batch;
	(void)events_number;
	(void)pkt_array;

	(void)doca_ctx_get_state(w->rxq_ctx, &ctx_state);

	/* Expected while draining on shutdown. */
	if (ctx_state != DOCA_CTX_STATE_STOPPING) {
		DOCA_LOG_ERR("worker %u: RX failed: %s", w->id, doca_error_get_name(status));
		w->eng->stop = true;
	}
}

static void count_tx_completions(struct rx_worker *w, uint16_t tasks_num, const union doca_data *task_data,
				 const doca_error_t *statuses) {
	uint64_t classification = 0, other = 0, failed = 0;
	for (uint16_t i = 0; i < tasks_num; i++) {
		if (statuses != NULL && statuses[i] != DOCA_SUCCESS)
			failed++;
		else if (task_data[i].u64 != 0)
			classification++;
		else
			other++;
	}
	w->stats.tx_classification_pkts += classification;
	w->stats.tx_other_pkts += other;
	w->stats.tx_pkts += classification + other;
	w->stats.tx_dropped += failed;
}

static void tx_batch_success_cb(struct doca_task_batch *task_batch, uint16_t tasks_num, union doca_data ctx_user_data,
				union doca_data task_batch_user_data, union doca_data *task_user_data_array,
				struct doca_buf **pkt_array, doca_error_t *status_array) {
	struct rx_worker *w = (struct rx_worker *)ctx_user_data.ptr;

	(void)pkt_array;
	(void)status_array;

	count_tx_completions(w, tasks_num, task_user_data_array, NULL);
	doca_eth_rxq_event_batch_managed_recv_pkt_array_free((struct doca_buf **)task_batch_user_data.ptr);
	doca_task_batch_free(task_batch);
}

static void tx_batch_error_cb(struct doca_task_batch *task_batch, uint16_t tasks_num, union doca_data ctx_user_data,
			      union doca_data task_batch_user_data, union doca_data *task_user_data_array,
			      struct doca_buf **pkt_array, doca_error_t *status_array) {
	struct rx_worker *w = (struct rx_worker *)ctx_user_data.ptr;
	enum doca_ctx_states ctx_state;

	(void)pkt_array;

	/* A failed batch can still contain successfully sent packets. */
	count_tx_completions(w, tasks_num, task_user_data_array, status_array);
	(void)doca_ctx_get_state(w->txq_ctx, &ctx_state);

	/* Expected while draining on shutdown. */
	if (ctx_state != DOCA_CTX_STATE_STOPPING) {
		DOCA_LOG_ERR("worker %u: TX batch of %u failed", w->id, tasks_num);
		w->eng->stop = true;
	}

	doca_eth_rxq_event_batch_managed_recv_pkt_array_free((struct doca_buf **)task_batch_user_data.ptr);
	doca_task_batch_free(task_batch);
}

/* --- per-worker setup ---------------------------------------------------- */

static doca_error_t worker_create_mmap(struct rx_engine *eng, struct rx_worker *w) {
	doca_error_t result;

	result = doca_eth_rxq_estimate_packet_buf_size(DOCA_ETH_RXQ_TYPE_MANAGED_MEMPOOL, eng->cfg.rx_rate_mbs,
						       eng->cfg.pkt_max_process_time, eng->cfg.max_pkt_size,
						       eng->cfg.max_burst_size, 15, 0, 0, &w->mmap_size);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to estimate packet buffer size: %s", w->id,
			     doca_error_get_descr(result));
		return result;
	}

	if (posix_memalign((void **)&w->mmap_buf, HUGEPAGE_BSIZE, w->mmap_size) != 0 || w->mmap_buf == NULL) {
		DOCA_LOG_ERR("worker %u: failed to allocate %u B packet buffer", w->id, w->mmap_size);
		return DOCA_ERROR_NO_MEMORY;
	}

	if (madvise(w->mmap_buf, w->mmap_size, MADV_HUGEPAGE) != 0)
		DOCA_LOG_WARN("worker %u: MADV_HUGEPAGE rejected; landing zone will use 4 KB pages", w->id);

	DOCA_LOG_INFO("worker %u: landing zone %u B (%.2f MiB) at %p", w->id, w->mmap_size, w->mmap_size / 1048576.0,
		      (void *)w->mmap_buf);

	result = doca_mmap_create(&w->mmap);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to create mmap: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	result = doca_mmap_set_permissions(w->mmap, DOCA_ACCESS_FLAG_LOCAL_READ_WRITE);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to set mmap permissions: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	result = doca_mmap_set_memrange(w->mmap, w->mmap_buf, w->mmap_size);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to set mmap memrange: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	result = doca_mmap_set_max_num_devices(w->mmap, 1);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to set mmap device count: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	result = doca_mmap_add_dev(w->mmap, eng->dev);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to add device to mmap: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	result = doca_mmap_start(w->mmap);
	if (result != DOCA_SUCCESS)
		DOCA_LOG_ERR("worker %u: failed to start mmap: %s", w->id, doca_error_get_descr(result));

	return result;
}

static doca_error_t worker_init_txq(struct rx_engine *eng, struct rx_worker *w) {
	union doca_data ctx_user_data;
	doca_error_t result;

	result = doca_eth_txq_create(eng->dev, eng->cfg.max_burst_size, &w->txq);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to create TXQ: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	result = doca_eth_txq_set_type(w->txq, DOCA_ETH_TXQ_TYPE_REGULAR);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to set TXQ type: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	/* One TX batch per RX batch, which can be as small as the RX minimum
	 * (16, worker_init_rxq): enough of those to fill the TXQ, so the pool
	 * never runs out before the queue itself does. */
	result = doca_eth_txq_task_batch_send_set_conf(w->txq, DOCA_TASK_BATCH_MAX_TASKS_NUMBER_128,
						       (uint16_t)(eng->cfg.max_burst_size / 16), tx_batch_success_cb,
						       tx_batch_error_cb);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to configure TX task batches: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	w->txq_ctx = doca_eth_txq_as_doca_ctx(w->txq);
	if (w->txq_ctx == NULL) {
		DOCA_LOG_ERR("worker %u: failed to get TXQ as DOCA context", w->id);
		return DOCA_ERROR_UNEXPECTED;
	}

	ctx_user_data.ptr = w;
	result = doca_ctx_set_user_data(w->txq_ctx, ctx_user_data);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to set TXQ user data: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	result = doca_pe_connect_ctx(w->pe, w->txq_ctx);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to connect TXQ to PE: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	result = doca_ctx_start(w->txq_ctx);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to start TXQ: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	result = doca_eth_txq_apply_queue_id(w->txq, w->queue_id);
	if (result != DOCA_SUCCESS)
		DOCA_LOG_ERR("worker %u: failed to apply TXQ queue id %u: %s", w->id, w->queue_id,
			     doca_error_get_descr(result));

	return result;
}

static doca_error_t worker_init_rxq(struct rx_engine *eng, struct rx_worker *w) {
	union doca_data event_user_data;
	doca_error_t result;

	result = doca_eth_rxq_create(eng->dev, eng->cfg.max_burst_size, eng->cfg.max_pkt_size, &w->rxq);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to create RXQ: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	result = doca_eth_rxq_set_type(w->rxq, DOCA_ETH_RXQ_TYPE_MANAGED_MEMPOOL);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to set RXQ type: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	result = doca_eth_rxq_set_pkt_buf(w->rxq, w->mmap, 0, w->mmap_size);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to set RXQ packet buffer: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	if (eng->cfg.want_timestamp) {
		result = doca_eth_rxq_set_timestamp(w->rxq, 1);
		if (result != DOCA_SUCCESS) {
			DOCA_LOG_ERR("worker %u: failed to enable RX timestamps: %s", w->id,
				     doca_error_get_descr(result));
			return result;
		}
	}

	if (eng->cfg.want_rx_hash) {
		result = doca_eth_rxq_set_rx_hash(w->rxq, 1);
		if (result != DOCA_SUCCESS) {
			DOCA_LOG_ERR("worker %u: failed to enable RX hash: %s", w->id, doca_error_get_descr(result));
			return result;
		}
	}

	event_user_data.ptr = w;
	result = doca_eth_rxq_event_batch_managed_recv_register(w->rxq, DOCA_EVENT_BATCH_EVENTS_NUMBER_128,
								DOCA_EVENT_BATCH_EVENTS_NUMBER_16, event_user_data,
								rx_batch_success_cb, rx_batch_error_cb);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to register managed recv event batch: %s", w->id,
			     doca_error_get_descr(result));
		return result;
	}

	w->rxq_ctx = doca_eth_rxq_as_doca_ctx(w->rxq);
	if (w->rxq_ctx == NULL) {
		DOCA_LOG_ERR("worker %u: failed to get RXQ as DOCA context", w->id);
		return DOCA_ERROR_UNEXPECTED;
	}

	result = doca_pe_connect_ctx(w->pe, w->rxq_ctx);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to connect RXQ to PE: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	result = doca_ctx_start(w->rxq_ctx);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to start RXQ: %s", w->id, doca_error_get_descr(result));
		return result;
	}

	result = doca_eth_rxq_apply_queue_id(w->rxq, w->queue_id);
	if (result != DOCA_SUCCESS)
		DOCA_LOG_ERR("worker %u: failed to apply RXQ queue id %u: %s", w->id, w->queue_id,
			     doca_error_get_descr(result));

	return result;
}

static doca_error_t worker_init(struct rx_engine *eng, struct rx_worker *w, uint16_t id) {
	doca_error_t result;

	w->eng = eng;
	w->id = id;
	w->queue_id = id;
	w->core = eng->cfg.first_core + id;

	result = doca_pe_create(&w->pe);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("worker %u: failed to create PE: %s", id, doca_error_get_descr(result));
		return result;
	}

	result = worker_create_mmap(eng, w);
	if (result != DOCA_SUCCESS)
		return result;

	/* TXQ before RXQ: the RX callback forwards into a TXQ that must already
	 * be running by the time the first packet arrives. */
	result = worker_init_txq(eng, w);
	if (result != DOCA_SUCCESS)
		return result;

	return worker_init_rxq(eng, w);
}

/* --- DOCA Flow: one root pipe, RSS over every worker's queue id ---------- */

static doca_error_t flow_init(const struct rx_engine_cfg *cfg) {
	struct doca_flow_cfg *flow_cfg;
	uint32_t nr_counters = cfg->offload ? cfg->offload_rules + OFFLOAD_COUNTERS_NUM : 0;
	doca_error_t result, tmp_result;

	result = doca_flow_cfg_create(&flow_cfg);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to create doca_flow_cfg: %s", doca_error_get_descr(result));
		return result;
	}

	result =
	    doca_flow_cfg_set_pipe_queues(flow_cfg, cfg->offload ? FLOW_OFFLOAD_FIRST_QUEUE + cfg->offload_threads : 1);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to set pipe queues: %s", doca_error_get_descr(result));
		goto destroy_cfg;
	}

	/* isolated: only traffic our pipe steers reaches the RXQs. */
	result = doca_flow_cfg_set_mode_args(flow_cfg, cfg->offload ? "switch,hws,isolated,expert" : "vnf,isolated");
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to set mode args: %s", doca_error_get_descr(result));
		goto destroy_cfg;
	}

	if (cfg->offload)
		DOCA_LOG_INFO("offload resources: %u directional rules, %u counters requested", cfg->offload_rules,
			      nr_counters);
	result = doca_flow_cfg_set_nr_counters(flow_cfg, nr_counters);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to set counters: %s", doca_error_get_descr(result));
		goto destroy_cfg;
	}

	if (cfg->offload) {
		result = doca_flow_cfg_set_cb_entry_process(flow_cfg, flow_offload_entry_cb);
		if (result != DOCA_SUCCESS)
			goto destroy_cfg;
		result = doca_flow_cfg_set_queue_depth(flow_cfg, FLOW_OFFLOAD_QUEUE_DEPTH);
		if (result != DOCA_SUCCESS)
			goto destroy_cfg;
	}
	result = doca_flow_init(flow_cfg);
	if (result != DOCA_SUCCESS)
		DOCA_LOG_ERR("Failed to init doca_flow: %s", doca_error_get_descr(result));

destroy_cfg:
	tmp_result = doca_flow_cfg_destroy(flow_cfg);
	if (tmp_result != DOCA_SUCCESS)
		DOCA_ERROR_PROPAGATE(result, tmp_result);

	return result;
}

static doca_error_t flow_start_port(struct rx_engine *eng) {
	struct doca_flow_port_cfg *port_cfg;
	doca_error_t result, tmp_result;

	result = doca_flow_port_cfg_create(&port_cfg);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to create doca_flow_port_cfg: %s", doca_error_get_descr(result));
		return result;
	}

	result = doca_flow_port_cfg_set_port_id(port_cfg, 0);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to set flow port id: %s", doca_error_get_descr(result));
		goto destroy_port_cfg;
	}

	result = doca_flow_port_cfg_set_dev(port_cfg, eng->dev);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to set flow port dev: %s", doca_error_get_descr(result));
		goto destroy_port_cfg;
	}

	/* DOCA's counter cache thread defaults to core 0, an RX core. Ageing
	 * gives every rule a counter, so keep that work on the offload core.
	 * On its own core (tried core 15) it made inference queue wait jumpy
	 * at 350k NFPS. */
	if (eng->cfg.offload) {
		result = doca_flow_port_cfg_set_service_threads_core(port_cfg, eng->cfg.offload_core);
		if (result != DOCA_SUCCESS) {
			DOCA_LOG_ERR("Failed to set service threads core: %s", doca_error_get_descr(result));
			goto destroy_port_cfg;
		}
	}

	result = doca_flow_port_start(port_cfg, &eng->df_port);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to start flow port: %s", doca_error_get_descr(result));
	}
	else {
		eng->steering_port = eng->cfg.offload ? doca_flow_port_switch_get(eng->df_port) : eng->df_port;
		if (eng->steering_port == NULL) {
			DOCA_LOG_ERR("No switch manager port for offload");
			result = DOCA_ERROR_NOT_SUPPORTED;
		}
	}

destroy_port_cfg:
	tmp_result = doca_flow_port_cfg_destroy(port_cfg);
	if (tmp_result != DOCA_SUCCESS)
		DOCA_ERROR_PROPAGATE(result, tmp_result);

	return result;
}

/* The representor whose netdev is @iface, among those of @dev's switch. */
static doca_error_t open_rep_by_iface(struct doca_dev *dev, const char *iface, struct doca_dev_rep **out) {
	struct doca_devinfo_rep **list;
	char name[DOCA_DEVINFO_IFACE_NAME_SIZE];
	uint32_t n, i;
	doca_error_t result;

	*out = NULL;
	result = doca_devinfo_rep_create_list(dev, DOCA_DEVINFO_REP_FILTER_NET, &list, &n);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to list representors: %s", doca_error_get_descr(result));
		return result;
	}

	result = DOCA_ERROR_NOT_FOUND;
	for (i = 0; i < n; i++) {
		if (doca_devinfo_rep_get_iface_name(list[i], name, sizeof(name)) != DOCA_SUCCESS)
			continue;
		if (strcmp(name, iface) == 0) {
			result = doca_dev_rep_open(list[i], out);
			break;
		}
		DOCA_LOG_INFO("representor %s is not %s", name, iface);
	}
	doca_devinfo_rep_destroy_list(list);

	if (result != DOCA_SUCCESS)
		DOCA_LOG_ERR("Failed to open representor %s: %s", iface, doca_error_get_descr(result));
	return result;
}

static doca_error_t flow_start_out_port(struct rx_engine *eng) {
	struct doca_flow_port_cfg *port_cfg;
	doca_error_t result, tmp_result;

	result = open_rep_by_iface(eng->dev, eng->cfg.out_rep, &eng->out_dev_rep);
	if (result != DOCA_SUCCESS)
		return result;

	result = doca_flow_port_cfg_create(&port_cfg);
	if (result != DOCA_SUCCESS)
		return result;
	result = doca_flow_port_cfg_set_port_id(port_cfg, 1);
	if (result == DOCA_SUCCESS)
		result = doca_flow_port_cfg_set_dev_rep(port_cfg, eng->out_dev_rep);
	if (result == DOCA_SUCCESS)
		result = doca_flow_port_cfg_set_service_threads_core(port_cfg, eng->cfg.offload_core);
	if (result == DOCA_SUCCESS)
		result = doca_flow_port_start(port_cfg, &eng->out_port);
	if (result != DOCA_SUCCESS)
		DOCA_LOG_ERR("Failed to start output port %s: %s", eng->cfg.out_rep, doca_error_get_descr(result));
	else
		eng->out_port_id = 1;

	tmp_result = doca_flow_port_cfg_destroy(port_cfg);
	if (tmp_result != DOCA_SUCCESS)
		DOCA_ERROR_PROPAGATE(result, tmp_result);
	return result;
}

/* L4_META_NONE leaves the match zeroed, i.e. matches everything. */
static doca_error_t flow_add_rss_entry(struct rx_engine *eng, enum rx_engine_entry which, uint32_t priority,
				       enum doca_flow_l4_meta l4_meta, uint32_t rss_outer_flags, const char *what) {
	struct doca_flow_match match;
	struct doca_flow_fwd fwd;
	doca_error_t result;

	memset(&match, 0, sizeof(match));
	memset(&fwd, 0, sizeof(fwd));

	if (l4_meta != DOCA_FLOW_L4_META_NONE) {
		match.parser_meta.outer_l3_type = DOCA_FLOW_L3_META_IPV4;
		match.parser_meta.outer_l4_type = l4_meta;
	}

	fwd.type = DOCA_FLOW_FWD_RSS;
	fwd.rss_type = DOCA_FLOW_RESOURCE_TYPE_NON_SHARED;
	fwd.rss.queues_array = eng->rss_queue_ids;
	fwd.rss.nr_queues = eng->cfg.nb_workers;
	fwd.rss.outer_flags = rss_outer_flags;
	fwd.rss.rss_hash_func = eng->cfg.rss_hash_func;

	result = doca_flow_pipe_control_add_entry(0, priority, eng->l4_pipe, &match, NULL, /* match_mask */
						  NULL,                                    /* condition */
						  NULL,                                    /* actions */
						  NULL,                                    /* actions_mask */
						  NULL,                                    /* action_descs */
						  NULL,                                    /* monitor */
						  &fwd, NULL,                              /* usr_ctx */
						  &eng->l4_entries[which]);
	if (result != DOCA_SUCCESS)
		DOCA_LOG_ERR("Failed to add %s RSS entry: %s", what, doca_error_get_descr(result));

	return result;
}

static doca_error_t flow_create_l4_pipe(struct rx_engine *eng) {
	struct doca_flow_pipe_cfg *pipe_cfg;
	doca_error_t result;

	result = doca_flow_pipe_cfg_create(&pipe_cfg, eng->steering_port);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to create L4 pipe cfg: %s", doca_error_get_descr(result));
		return result;
	}

	result = doca_flow_pipe_cfg_set_name(pipe_cfg, "L4_RSS_PIPE");
	if (result != DOCA_SUCCESS)
		goto destroy_pipe_cfg;

	result = doca_flow_pipe_cfg_set_type(pipe_cfg, DOCA_FLOW_PIPE_CONTROL);
	if (result != DOCA_SUCCESS)
		goto destroy_pipe_cfg;

	result = doca_flow_pipe_cfg_set_is_root(pipe_cfg, false);
	if (result != DOCA_SUCCESS)
		goto destroy_pipe_cfg;

	result = doca_flow_pipe_create(pipe_cfg, NULL, NULL, &eng->l4_pipe);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to create L4 pipe: %s", doca_error_get_descr(result));
		goto destroy_pipe_cfg;
	}

	doca_flow_pipe_cfg_destroy(pipe_cfg);

	/* Lower priority wins; only the catch-all needs to sort below the rest. */
	result = flow_add_rss_entry(eng, RX_ENGINE_ENTRY_UDP, 0, DOCA_FLOW_L4_META_UDP,
				    DOCA_FLOW_RSS_IPV4 | DOCA_FLOW_RSS_UDP, "IPv4/UDP");
	if (result != DOCA_SUCCESS)
		return result;

	result = flow_add_rss_entry(eng, RX_ENGINE_ENTRY_TCP, 0, DOCA_FLOW_L4_META_TCP,
				    DOCA_FLOW_RSS_IPV4 | DOCA_FLOW_RSS_TCP, "IPv4/TCP");
	if (result != DOCA_SUCCESS)
		return result;

	return flow_add_rss_entry(eng, RX_ENGINE_ENTRY_REST, 1, DOCA_FLOW_L4_META_NONE, DOCA_FLOW_RSS_IPV4,
				  "catch-all");

destroy_pipe_cfg:
	DOCA_LOG_ERR("Failed to configure L4 pipe: %s", doca_error_get_descr(result));
	doca_flow_pipe_cfg_destroy(pipe_cfg);
	return result;
}

static doca_error_t flow_create_root_pipe(struct rx_engine *eng) {
	struct doca_flow_pipe_cfg *pipe_cfg;
	struct doca_flow_match match_all;
	doca_error_t result;

	struct doca_flow_fwd fwd = {
	    .type = DOCA_FLOW_FWD_PIPE,
	    .next_pipe = eng->offload ? flow_offload_pipe(eng->offload) : eng->l4_pipe,
	};

	memset(&match_all, 0, sizeof(match_all));

	result = doca_flow_pipe_cfg_create(&pipe_cfg, eng->steering_port);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to create root pipe cfg: %s", doca_error_get_descr(result));
		return result;
	}

	result = doca_flow_pipe_cfg_set_name(pipe_cfg, "ROOT_PIPE");
	if (result != DOCA_SUCCESS)
		goto destroy_pipe_cfg;

	result = doca_flow_pipe_cfg_set_type(pipe_cfg, DOCA_FLOW_PIPE_BASIC);
	if (result != DOCA_SUCCESS)
		goto destroy_pipe_cfg;

	result = doca_flow_pipe_cfg_set_is_root(pipe_cfg, true);
	if (result != DOCA_SUCCESS)
		goto destroy_pipe_cfg;

	result = doca_flow_pipe_cfg_set_match(pipe_cfg, &match_all, NULL);
	if (result != DOCA_SUCCESS)
		goto destroy_pipe_cfg;

	result = doca_flow_pipe_create(pipe_cfg, &fwd, NULL, &eng->root_pipe);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to create root pipe: %s", doca_error_get_descr(result));
		goto destroy_pipe_cfg;
	}

	doca_flow_pipe_cfg_destroy(pipe_cfg);

	result =
	    doca_flow_pipe_add_entry(0, eng->root_pipe, &match_all, 0, NULL, NULL, NULL, 0, NULL, &eng->root_entry);
	if (result != DOCA_SUCCESS)
		DOCA_LOG_ERR("Failed to add root entry: %s", doca_error_get_descr(result));

	return result;

destroy_pipe_cfg:
	DOCA_LOG_ERR("Failed to configure root pipe: %s", doca_error_get_descr(result));
	doca_flow_pipe_cfg_destroy(pipe_cfg);
	return result;
}

static doca_error_t flow_create_egress_pipe(struct rx_engine *eng) {
	struct doca_flow_pipe_cfg *cfg = NULL;
	struct doca_flow_match match = {0};
	struct doca_flow_fwd fwd = {.type = DOCA_FLOW_FWD_PORT, .port_id = eng->out_port_id};
	doca_error_t result;

#define SET(call)                                                                                                      \
	do {                                                                                                           \
		result = (call);                                                                                       \
		if (result != DOCA_SUCCESS)                                                                            \
			goto out;                                                                                      \
	} while (0)
	SET(doca_flow_pipe_cfg_create(&cfg, eng->steering_port));
	SET(doca_flow_pipe_cfg_set_name(cfg, "SOFTWARE_TX_WIRE"));
	SET(doca_flow_pipe_cfg_set_type(cfg, DOCA_FLOW_PIPE_BASIC));
	SET(doca_flow_pipe_cfg_set_is_root(cfg, true));
	SET(doca_flow_pipe_cfg_set_domain(cfg, DOCA_FLOW_PIPE_DOMAIN_EGRESS));
	SET(doca_flow_pipe_cfg_set_match(cfg, &match, NULL));
	SET(doca_flow_pipe_create(cfg, &fwd, NULL, &eng->egress_pipe));
	SET(doca_flow_pipe_add_entry(0, eng->egress_pipe, &match, 0, NULL, NULL, NULL, DOCA_FLOW_NO_WAIT, NULL,
				     &eng->egress_entry));
	SET(doca_flow_entries_process(eng->steering_port, 0, FLOW_ENTRIES_PROCESS_TIMEOUT_US, 1));
	if (doca_flow_pipe_entry_get_status(eng->egress_entry) != DOCA_FLOW_ENTRY_STATUS_SUCCESS)
		result = DOCA_ERROR_DRIVER;
out:
	if (cfg != NULL)
		doca_flow_pipe_cfg_destroy(cfg);
	return result;
#undef SET
}

static doca_error_t flow_create_rss_pipe(struct rx_engine *eng) {
	doca_error_t result;
	uint16_t i;

	for (i = 0; i < eng->cfg.nb_workers; i++)
		eng->rss_queue_ids[i] = eng->workers[i].queue_id;

	result = flow_create_l4_pipe(eng);
	if (result != DOCA_SUCCESS)
		return result;
	result =
	    doca_flow_entries_process(eng->steering_port, 0, FLOW_ENTRIES_PROCESS_TIMEOUT_US, RX_ENGINE_NUM_ENTRIES);
	if (result != DOCA_SUCCESS)
		return result;
	for (i = 0; i < RX_ENGINE_NUM_ENTRIES; i++)
		if (doca_flow_pipe_entry_get_status(eng->l4_entries[i]) != DOCA_FLOW_ENTRY_STATUS_SUCCESS)
			return DOCA_ERROR_DRIVER;

	if (eng->cfg.offload) {
		result = flow_create_egress_pipe(eng);
		if (result != DOCA_SUCCESS)
			return result;
		result = flow_offload_create(eng->steering_port, eng->l4_pipe, eng->out_port_id, eng->cfg.nb_workers,
					     eng->cfg.offload_threads, eng->cfg.offload_rules,
					     eng->cfg.offload_idle_sec, &eng->offload);
		if (result != DOCA_SUCCESS)
			return result;
	}
	result = flow_create_root_pipe(eng);
	if (result != DOCA_SUCCESS)
		return result;
	result = doca_flow_entries_process(eng->steering_port, 0, FLOW_ENTRIES_PROCESS_TIMEOUT_US, 1);
	if (result != DOCA_SUCCESS)
		return result;
	if (doca_flow_pipe_entry_get_status(eng->root_entry) != DOCA_FLOW_ENTRY_STATUS_SUCCESS)
		return DOCA_ERROR_DRIVER;

	DOCA_LOG_INFO("RSS up over %u queues: UDP/TCP 5-tuple, rest by IP pair", eng->cfg.nb_workers);
	return DOCA_SUCCESS;
}

/* --- worker thread ------------------------------------------------------- */

/*
 * Busy-poll: the PE owns the core outright, whether or not packets are arriving.
 */
static void worker_poll_busy(struct rx_worker *w) {
	while (!w->eng->stop) {
		(void)doca_pe_progress(w->pe);
		if (w->eng->cfg.on_idle != NULL)
			w->eng->cfg.on_idle(w);
	}
}

static void worker_poll_event(struct rx_worker *w) {
	struct epoll_event ev = {.events = EPOLLIN, .data.fd = 0};
	doca_notification_handle_t handle;
	uint32_t spins = 0;
	int epoll_fd;

	if (doca_pe_set_event_mode(w->pe, DOCA_PE_EVENT_MODE_PROGRESS_ALL) != DOCA_SUCCESS ||
	    doca_pe_get_notification_handle(w->pe, &handle) != DOCA_SUCCESS) {
		DOCA_LOG_WARN("worker %u: no PE notification handle, busy-polling", w->id);
		worker_poll_busy(w);
		return;
	}

	epoll_fd = epoll_create1(0);
	if (epoll_fd < 0 || epoll_ctl(epoll_fd, EPOLL_CTL_ADD, handle, &ev) != 0) {
		DOCA_LOG_WARN("worker %u: epoll setup failed (%d), busy-polling", w->id, errno);
		if (epoll_fd >= 0)
			close(epoll_fd);
		worker_poll_busy(w);
		return;
	}

	while (!w->eng->stop) {
		int progressed = doca_pe_progress(w->pe);
		if (progressed != 0) {
			spins = 0;
			continue;
		}

		if (w->eng->cfg.on_idle != NULL)
			w->eng->cfg.on_idle(w);

		if (++spins < w->eng->cfg.idle_spins)
			continue;

		if (doca_pe_request_notification(w->pe) != DOCA_SUCCESS)
			break;

		/* A timeout rather than an indefinite wait so eng->stop is
		 * still observed on a link that has gone silent. */
		if (epoll_wait(epoll_fd, &ev, 1, w->eng->cfg.event_timeout_ms) < 0 && errno != EINTR)
			break;

		w->stats.event_sleeps++;
		spins = 0;
	}

	close(epoll_fd);
}

static void *worker_main(void *arg) {
	struct rx_worker *w = (struct rx_worker *)arg;
	cpu_set_t cpuset;
	char name[16];

	CPU_ZERO(&cpuset);
	CPU_SET(w->core, &cpuset);
	if (pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset) != 0)
		DOCA_LOG_WARN("worker %u: failed to pin to core %u", w->id, w->core);

	snprintf(name, sizeof(name), "rxw%u", w->id);
	(void)pthread_setname_np(pthread_self(), name);

	DOCA_LOG_INFO("worker %u polling on core %u (queue %u), %s mode", w->id, w->core, w->queue_id,
		      w->eng->cfg.poll_mode == RX_ENGINE_POLL_EVENT ? "event" : "busy");

	if (w->eng->cfg.poll_mode == RX_ENGINE_POLL_EVENT)
		worker_poll_event(w);
	else
		worker_poll_busy(w);

	return NULL;
}

/* --- public API ---------------------------------------------------------- */

void rx_engine_cfg_defaults(struct rx_engine_cfg *cfg) {
	memset(cfg, 0, sizeof(*cfg));

	cfg->nb_workers = 4;
	cfg->first_core = 0;
	cfg->max_burst_size = 4096;
	cfg->max_pkt_size = 1600;
	cfg->rx_rate_mbs = 12500; /* 100 Gbps */
	cfg->pkt_max_process_time = 1;
	cfg->forward = true;
	cfg->offload_rules = 1u << RX_ENGINE_DEFAULT_OFFLOAD_RULE_LOG;
	cfg->offload_idle_sec = 2;
	cfg->offload_threads = 1;
	cfg->want_timestamp = false;
	cfg->want_rx_hash = false;

	cfg->rss_hash_func = DOCA_FLOW_RSS_HASH_FUNCTION_SYMMETRIC_TOEPLITZ;

	cfg->poll_mode = RX_ENGINE_POLL_BUSY;
	cfg->idle_spins = 1024;
	cfg->event_timeout_ms = 1;
}

doca_error_t rx_engine_init(struct rx_engine *eng, const struct rx_engine_cfg *cfg) {
	doca_error_t result;
	uint16_t i;

	if (cfg->nb_workers == 0 || cfg->nb_workers > RX_ENGINE_MAX_WORKERS) {
		DOCA_LOG_ERR("nb_workers must be in [1, %u]", RX_ENGINE_MAX_WORKERS);
		return DOCA_ERROR_INVALID_VALUE;
	}

	if (cfg->offload && (cfg->offload_rules < 2 || (cfg->offload_rules & (cfg->offload_rules - 1)) ||
			     cfg->offload_rules > UINT32_MAX - OFFLOAD_COUNTERS_NUM || !cfg->offload_idle_sec ||
			     !cfg->offload_threads || cfg->offload_threads > FLOW_OFFLOAD_MAX_THREADS ||
			     cfg->offload_threads > cfg->nb_workers)) {
		DOCA_LOG_ERR("Invalid offload capacity/idle timeout/threads (rules: power of two;"
			     " threads in [1, %u] and at most the RX workers)",
			     FLOW_OFFLOAD_MAX_THREADS);
		return DOCA_ERROR_INVALID_VALUE;
	}

	/* Creating the SQ's TIS and the DOCA Flow steering objects goes through
	 * DevX, which the firmware rejects for unprivileged callers with an
	 * opaque syndrome. Fail here instead, where the cause is legible. */
	if (geteuid() != 0) {
		DOCA_LOG_ERR("must run as root (DevX object creation requires it)");
		return DOCA_ERROR_NOT_PERMITTED;
	}

	memset(eng, 0, sizeof(*eng));
	eng->cfg = *cfg;

	result = open_dev_by_ibdev_name(cfg->ibdev, &eng->dev);
	if (result != DOCA_SUCCESS)
		return result;

	result = flow_init(cfg);
	if (result != DOCA_SUCCESS)
		return result;
	eng->flow_inited = true;

	/* Queue IDs must be applied to every context before the RSS pipe that
	 * references them is created. */
	for (i = 0; i < cfg->nb_workers; i++) {
		result = worker_init(eng, &eng->workers[i], i);
		if (result != DOCA_SUCCESS)
			return result;
	}

	result = flow_start_port(eng);
	if (result != DOCA_SUCCESS)
		return result;

	if (cfg->offload && cfg->out_rep[0] != '\0') {
		result = flow_start_out_port(eng);
		if (result != DOCA_SUCCESS)
			return result;
	}

	return flow_create_rss_pipe(eng);
}

doca_error_t rx_engine_start(struct rx_engine *eng) {
	uint16_t i;

	if (eng->offload != NULL && flow_offload_start(eng->offload, eng->cfg.offload_core) != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to spawn offload threads");
		eng->stop = true;
		return DOCA_ERROR_OPERATING_SYSTEM;
	}

	for (i = 0; i < eng->cfg.nb_workers; i++) {
		struct rx_worker *w = &eng->workers[i];

		if (pthread_create(&w->thread, NULL, worker_main, w) != 0) {
			DOCA_LOG_ERR("Failed to spawn worker %u", i);
			eng->stop = true;
			rx_engine_stop(eng);
			return DOCA_ERROR_OPERATING_SYSTEM;
		}
		w->thread_started = true;
	}

	return DOCA_SUCCESS;
}

void rx_engine_stop(struct rx_engine *eng) {
	uint16_t i;

	eng->stop = true;

	for (i = 0; i < eng->cfg.nb_workers; i++) {
		if (!eng->workers[i].thread_started)
			continue;
		(void)pthread_join(eng->workers[i].thread, NULL);
		eng->workers[i].thread_started = false;
	}
	flow_offload_stop(eng->offload);
}

void rx_engine_get_stats(const struct rx_engine *eng, struct rx_worker_stats *out) {
	uint16_t i;

	memset(out, 0, sizeof(*out));

	for (i = 0; i < eng->cfg.nb_workers; i++) {
		out->rx_pkts += eng->workers[i].stats.rx_pkts;
		out->rx_batches += eng->workers[i].stats.rx_batches;
		out->tx_pkts += eng->workers[i].stats.tx_pkts;
		out->tx_classification_pkts += eng->workers[i].stats.tx_classification_pkts;
		out->tx_other_pkts += eng->workers[i].stats.tx_other_pkts;
		out->tx_dropped += eng->workers[i].stats.tx_dropped;
		out->event_sleeps += eng->workers[i].stats.event_sleeps;
	}
}

static void worker_drain_and_stop(struct rx_worker *w) {
	enum doca_ctx_states state;
	int in_progress = 0;
	doca_error_t result;

	if (w->rxq_ctx != NULL) {
		result = doca_ctx_stop(w->rxq_ctx);
		if (result == DOCA_ERROR_IN_PROGRESS)
			in_progress++;
		else
			w->rxq_ctx = NULL;
	}

	if (w->txq_ctx != NULL) {
		result = doca_ctx_stop(w->txq_ctx);
		if (result == DOCA_ERROR_IN_PROGRESS)
			in_progress++;
		else
			w->txq_ctx = NULL;
	}

	while (in_progress > 0) {
		(void)doca_pe_progress(w->pe);

		if (w->rxq_ctx != NULL && doca_ctx_get_state(w->rxq_ctx, &state) == DOCA_SUCCESS &&
		    state == DOCA_CTX_STATE_IDLE) {
			w->rxq_ctx = NULL;
			in_progress--;
		}

		if (w->txq_ctx != NULL && doca_ctx_get_state(w->txq_ctx, &state) == DOCA_SUCCESS &&
		    state == DOCA_CTX_STATE_IDLE) {
			w->txq_ctx = NULL;
			in_progress--;
		}
	}
}

void rx_engine_cleanup(struct rx_engine *eng) {
	uint16_t i;

	rx_engine_stop(eng);

	if (eng->root_pipe != NULL) {
		doca_flow_pipe_destroy(eng->root_pipe);
		eng->root_pipe = NULL;
	}

	flow_offload_destroy_pipes(eng->offload);

	if (eng->egress_pipe != NULL) {
		doca_flow_pipe_destroy(eng->egress_pipe);
		eng->egress_pipe = NULL;
	}

	if (eng->l4_pipe != NULL) {
		doca_flow_pipe_destroy(eng->l4_pipe);
		eng->l4_pipe = NULL;
	}

	if (eng->out_port != NULL) {
		(void)doca_flow_port_stop(eng->out_port);
		eng->out_port = NULL;
	}

	if (eng->df_port != NULL) {
		(void)doca_flow_port_stop(eng->df_port);
		eng->df_port = NULL;
	}

	for (i = 0; i < eng->cfg.nb_workers; i++) {
		struct rx_worker *w = &eng->workers[i];

		worker_drain_and_stop(w);

		if (w->rxq != NULL) {
			(void)doca_eth_rxq_destroy(w->rxq);
			w->rxq = NULL;
		}

		if (w->txq != NULL) {
			(void)doca_eth_txq_destroy(w->txq);
			w->txq = NULL;
		}

		if (w->mmap != NULL) {
			(void)doca_mmap_stop(w->mmap);
			(void)doca_mmap_destroy(w->mmap);
			w->mmap = NULL;
		}

		free(w->mmap_buf);
		w->mmap_buf = NULL;

		if (w->pe != NULL) {
			doca_pe_destroy(w->pe);
			w->pe = NULL;
		}
	}

	if (eng->flow_inited) {
		doca_flow_destroy();
		eng->flow_inited = false;
	}

	flow_offload_free(eng->offload);
	eng->offload = NULL;
	eng->steering_port = NULL;
	eng->out_port_id = 0;

	if (eng->out_dev_rep != NULL) {
		(void)doca_dev_rep_close(eng->out_dev_rep);
		eng->out_dev_rep = NULL;
	}

	if (eng->dev != NULL) {
		(void)doca_dev_close(eng->dev);
		eng->dev = NULL;
	}
}
