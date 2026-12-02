#define _GNU_SOURCE
#include "hash_runtime.h"

#include <sched.h>
#include <stdio.h>
#include <unistd.h>

#include <rte_eal.h>

int hash_runtime_init(uint32_t entries_per_worker, uint16_t workers) {
	cpu_set_t affinity;
	char lcores[32], memory_mb[32];
	uint64_t metadata_bytes = (uint64_t)entries_per_worker * workers * 128;
	char arg0[] = "classifier-hash";
	char arg1[] = "--lcores";
	char arg2[] = "--no-pci";
	char arg3[] = "--no-huge";
	char arg4[] = "--no-shconf";
	char arg5[] = "--no-telemetry";
	char arg6[] = "-m";
	char *args[] = {arg0, arg1, lcores, arg2, arg3, arg4, arg5, arg6, memory_mb, NULL};
	int cpu, rc;

	if (sched_getaffinity(0, sizeof(affinity), &affinity) != 0)
		return -1;
	for (cpu = 0; cpu < CPU_SETSIZE; cpu++)
		if (CPU_ISSET(cpu, &affinity))
			break;
	if (cpu == CPU_SETSIZE)
		return -1;
	/* Map logical lcore 0 to an allowed CPU, including CPU IDs > RTE_MAX_LCORE. */
	snprintf(lcores, sizeof(lcores), "0@%d", cpu);
	/* --no-huge uses a fixed EAL heap. Reserve conservatively for keys,
	 * primary/overflow buckets and free-slot rings, plus EAL overhead.
	 * Flow entries themselves are separate, ordinary aligned allocations. */
	snprintf(memory_mb, sizeof(memory_mb), "%llu", (unsigned long long)(32 + (metadata_bytes + 1048575) / 1048576));
	rc = rte_eal_init(9, args);
	/* EAL pins the calling thread. Restore its mask before pthread creation. */
	if (sched_setaffinity(0, sizeof(affinity), &affinity) != 0) {
		if (rc >= 0)
			(void)rte_eal_cleanup();
		return -1;
	}
	return rc < 0 ? -1 : 0;
}

void hash_runtime_cleanup(void) {
	(void)rte_eal_cleanup();
}
