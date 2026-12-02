#ifndef ARM_HASH_RUNTIME_H_
#define ARM_HASH_RUNTIME_H_

#include <stdint.h>

int hash_runtime_init(uint32_t entries_per_worker, uint16_t workers);
void hash_runtime_cleanup(void);

#endif
