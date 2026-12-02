#ifndef ARM_FLOW_OFFLOAD_H_
#define ARM_FLOW_OFFLOAD_H_

#include <stdbool.h>
#include <stdint.h>
#include <doca_flow.h>

#define FLOW_OFFLOAD_QUEUE_DEPTH 1024
#define FLOW_OFFLOAD_FIRST_QUEUE 1
#define FLOW_OFFLOAD_MAX_THREADS 4

struct flow_offload;
struct flow_offload_stats
{
	uint64_t submitted_flows, ring_full, installed_rules, rejected_rules, queue_full;
	uint64_t aged_rules, active_rules, add_errors, remove_errors, progress_errors;
	uint64_t aging_calls, aging_cycles;
	uint32_t install_us_p50, install_us_p99, install_us_max;
	uint64_t hw_packets, miss_packets, query_errors;
};

doca_error_t flow_offload_create(struct doca_flow_port *port, struct doca_flow_pipe *miss, uint16_t wire_port,
				 uint16_t workers, uint16_t threads, uint32_t rules, uint32_t idle_sec,
				 struct flow_offload **out);
struct doca_flow_pipe *flow_offload_pipe(struct flow_offload *o);

void flow_offload_submit(struct flow_offload *o, uint16_t worker, uint64_t lo, uint64_t hi, uint64_t submit_ns);

doca_error_t flow_offload_start(struct flow_offload *o, uint16_t first_core);
void flow_offload_stop(struct flow_offload *o);

void flow_offload_get_stats(const struct flow_offload *o, struct flow_offload_stats *out);
void flow_offload_destroy_pipes(struct flow_offload *o);
void flow_offload_free(struct flow_offload *o);
void flow_offload_entry_cb(struct doca_flow_pipe_entry *entry, uint16_t queue, enum doca_flow_entry_status status,
			   enum doca_flow_entry_op op, void *ctx);

#endif
