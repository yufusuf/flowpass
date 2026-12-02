#include "flow_store.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#include <rte_errno.h>
#include <rte_hash.h>
#include <rte_jhash.h>
#include <rte_memory.h>

/* No implicit padding: rte_hash compares every byte of this fixed-size key. */
struct flow_store_key
{
	uint64_t lo, hi, proto;
};

int flow_store_init(struct flow_store *s, const char *name, uint32_t capacity) {
	struct rte_hash_parameters params = {
	    .name = name,
	    .entries = capacity,
	    .key_len = sizeof(struct flow_store_key),
	    .hash_func = rte_jhash,
	    .socket_id = SOCKET_ID_ANY,
	    .extra_flag = RTE_HASH_EXTRA_FLAGS_EXT_TABLE,
	};

	memset(s, 0, sizeof(*s));
	if (capacity < 16 || (capacity & (capacity - 1)) != 0)
		return -EINVAL;
	s->hash = rte_hash_create(&params);
	if (s->hash == NULL)
		return -rte_errno;
	s->entries = aligned_alloc(64, (size_t)capacity * sizeof(*s->entries));
	if (s->entries == NULL) {
		flow_store_destroy(s);
		return -ENOMEM;
	}
	memset(s->entries, 0, (size_t)capacity * sizeof(*s->entries));
	s->capacity = capacity;
	return 0;
}

void flow_store_destroy(struct flow_store *s) {
	if (s->hash != NULL)
		rte_hash_free(s->hash);
	free(s->entries);
	memset(s, 0, sizeof(*s));
}

struct flow_entry *flow_store_find(struct flow_store *s, uint64_t lo, uint64_t hi, uint8_t proto) {
	const struct flow_store_key key = {lo, hi, proto};
	int32_t pos = rte_hash_lookup(s->hash, &key);

	return pos >= 0 ? &s->entries[pos] : NULL;
}

int flow_store_get(struct flow_store *s, uint64_t lo, uint64_t hi, uint8_t proto, int orient, struct flow_entry **out) {
	const struct flow_store_key key = {lo, hi, proto};
	int32_t pos;

	*out = NULL;
	pos = rte_hash_lookup(s->hash, &key);
	if (pos >= 0) {
		*out = &s->entries[pos];
		return 0;
	}
	if (pos != -ENOENT)
		return pos;
	pos = rte_hash_add_key(s->hash, &key);
	if (pos < 0)
		return pos;
	*out = &s->entries[pos];
	flow_slot_init(*out, lo, hi, proto, orient);
	return 0;
}

int flow_store_remove(struct flow_store *s, struct flow_entry *e) {
	const struct flow_store_key key = {e->lo, e->hi, e->proto};
	int32_t pos = rte_hash_del_key(s->hash, &key);

	if (pos < 0)
		return pos;
	e->state = FLOW_STATE_FREE;
	return 0;
}
