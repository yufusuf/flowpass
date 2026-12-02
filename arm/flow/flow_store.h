#ifndef ARM_FLOW_STORE_H_
#define ARM_FLOW_STORE_H_

#include "flow_table.h"

struct rte_hash;

/* One owner thread. Hash positions index stable flow state, even when cuckoo
 * insertion relocates bucket metadata. No concurrent-reader reclamation. */
struct flow_store
{
	struct rte_hash *hash;
	struct flow_entry *entries;
	uint32_t capacity;
};

/* EAL must already be initialized. Capacity must be a power of two >= 16. */
int flow_store_init(struct flow_store *s, const char *name, uint32_t capacity);
void flow_store_destroy(struct flow_store *s);

/* Lookup only; NULL when absent. */
struct flow_entry *flow_store_find(struct flow_store *s, uint64_t lo, uint64_t hi, uint8_t proto);

/* Lookup or insert. Returns a negative errno on failure without evicting any
 * existing flow; *out is NULL on failure. lo/hi are from flow_key_build(). */
int flow_store_get(struct flow_store *s, uint64_t lo, uint64_t hi, uint8_t proto, int orient, struct flow_entry **out);

/* Remove the key before marking its state slot reusable. */
int flow_store_remove(struct flow_store *s, struct flow_entry *e);

#endif
